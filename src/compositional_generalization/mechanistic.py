"""Exploratory attention, probing, ablation, and controlled activation patching."""

import argparse
from contextlib import contextmanager
import copy
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import DatasetConfig, SerializationConfig, VariableBindingDataset, config_dict, resolve, serialize_input
from .experiment_data import EncodedRecords, read_records, semantic_key
from .experiments import CONDITIONS, head_configs, state_digest
from .feedback_diagnostics import evaluate_feedback
from .models.transformer import BindingTransformer, TransformerConfig
from .training.runner import evaluate, seed_everything


def device_inputs(batch, device):
    return {name: value.to(device) for name, value in batch["model_inputs"].items()}


def stratified_evaluation(model, dataset, device):
    result = evaluate_feedback(model, dataset.batches(32), device)
    return {key: result[key] for key in ("loss", "accuracy", "count", "accuracy_by_depth", "shortcut_inconsistent_by_depth")}


@torch.no_grad()
def attention_weights(model, batch, device):
    collected = []
    originals = []
    for layer in model.layers:
        original = layer.self_attn.forward
        originals.append(original)
        def wrapped(*args, _original=original, **kwargs):
            kwargs.update(need_weights=True, average_attn_weights=False)
            output = _original(*args, **kwargs)
            collected.append(output[1].detach().cpu())
            return output
        layer.self_attn.forward = wrapped
    try:
        model(**device_inputs(batch, device))
    finally:
        for layer, original in zip(model.layers, originals, strict=True):
            layer.self_attn.forward = original
    return torch.stack(collected)


@torch.no_grad()
def ablate_heads(model, dataset, device):
    baseline = stratified_evaluation(model, dataset, device)
    rows = []
    width = model.config.embedding_dim // model.config.num_heads
    for layer_index, layer in enumerate(model.layers):
        original = layer.self_attn.out_proj.weight.detach().clone()
        for head in range(model.config.num_heads):
            try:
                layer.self_attn.out_proj.weight[:, head * width:(head + 1) * width] = 0
                result = stratified_evaluation(model, dataset, device)
                rows.append({"layer": layer_index + 1, "head": head + 1, "baseline_accuracy": baseline["accuracy"],
                             "ablated_accuracy": result["accuracy"], "accuracy_drop": baseline["accuracy"] - result["accuracy"],
                             "count": result["count"], "shortcut_inconsistent_by_depth": result["shortcut_inconsistent_by_depth"]})
            finally:
                layer.self_attn.out_proj.weight.copy_(original)
    restored = stratified_evaluation(model, dataset, device)
    if restored != baseline:
        raise AssertionError("head ablation restoration changed the baseline")
    return {"baseline": baseline, "head_interventions": rows, "restoration_control_exact": True}


@contextmanager
def projected_head_outputs(model, handler):
    """Expose additive projected contributions using an explicit attention path."""
    originals = []
    previous = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    for index, layer in enumerate(model.layers):
        attention = layer.self_attn
        original = attention.forward
        originals.append(original)
        def wrapped(*args, _attention=attention, _original=original, _index=index, **kwargs):
            kwargs.update(need_weights=True, average_attn_weights=False)
            output, weights = _original(*args, **kwargs)
            dimension = _attention.embed_dim
            bias = _attention.in_proj_bias[2 * dimension:] if _attention.in_proj_bias is not None else None
            values = F.linear(args[2], _attention.in_proj_weight[2 * dimension:], bias)
            batch, length, _ = values.shape
            width = dimension // _attention.num_heads
            values = values.reshape(batch, length, _attention.num_heads, width).permute(0, 2, 1, 3)
            head_values = weights @ values
            projection = _attention.out_proj.weight.reshape(dimension, _attention.num_heads, width).permute(1, 0, 2)
            contributions = torch.einsum("bhtk,hdk->bhtd", head_values, projection)
            return handler(_index, output, contributions), weights
        attention.forward = wrapped
    try:
        yield
    finally:
        for layer, original in zip(model.layers, originals, strict=True):
            layer.self_attn.forward = original
        torch.backends.mha.set_fastpath_enabled(previous)


@torch.no_grad()
def mean_ablate_heads(model, dataset, reference, device):
    sums = [None] * len(model.layers)
    def collect(index, output, contributions):
        summed = contributions.sum(0).cpu()
        sums[index] = summed if sums[index] is None else sums[index] + summed
        return output
    with projected_head_outputs(model, collect):
        for batch in reference.batches(32):
            model(**device_inputs(batch, device))
    means = [summed.to(device) / len(reference) for summed in sums]
    with projected_head_outputs(model, lambda _index, output, _contributions: output):
        baseline = stratified_evaluation(model, dataset, device)
    rows = []
    for layer in range(len(model.layers)):
        for head in range(model.config.num_heads):
            def replace_head(index, output, contributions):
                return output - contributions[:, head] + means[index][head] if index == layer else output
            with projected_head_outputs(model, replace_head):
                result = stratified_evaluation(model, dataset, device)
            rows.append({"layer": layer + 1, "head": head + 1, "baseline_accuracy": baseline["accuracy"],
                         "ablated_accuracy": result["accuracy"], "accuracy_drop": baseline["accuracy"] - result["accuracy"],
                         "count": result["count"], "shortcut_inconsistent_by_depth": result["shortcut_inconsistent_by_depth"]})
    differences = [row["accuracy_drop"] for row in rows]
    return {"baseline": baseline, "head_interventions": rows, "reference_examples": len(reference),
            "intervention": "replace one projected head contribution by its position-wise reference mean",
            "uniform_random_single_head_control": {"mean_accuracy_drop": float(np.mean(differences)),
                "sample_sd_across_heads": float(np.std(differences, ddof=1)), "head_count": len(rows)}}


def collect_features(model, dataset, device):
    representations = {"CLS": [], "input_bag": []}
    if model.config.input_representation == "flat":
        representations["query_position"] = []
    with torch.no_grad():
        for batch in dataset.batches(64):
            output = model(**device_inputs(batch, device))
            representations["CLS"].append(torch.stack([hidden[:, 0] for hidden in output["hidden_states"]], dim=1).cpu())
            if "query_position" in representations:
                position = batch["model_inputs"]["input_ids"].shape[1] - 1
                representations["query_position"].append(torch.stack([hidden[:, position] for hidden in output["hidden_states"]], dim=1).cpu())
            embedded = model.embedding(batch["model_inputs"]["input_ids"].to(device))
            if embedded.ndim == 4:
                embedded = torch.cat((embedded[:, :, 0], embedded[:, :, 1]), dim=-1)
            representations["input_bag"].append(embedded.mean(1).unsqueeze(1).cpu())
    return {name: torch.cat(values) for name, values in representations.items()}


def linear_probes(model, training, validation, device, updates=200):
    train_locations = collect_features(model, training, device)
    validation_locations = collect_features(model, validation, device)
    rows = []
    tasks = [(location, layer) for location, features in train_locations.items() for layer in range(features.shape[1])]
    for location, layer in tasks:
        train_features = train_locations[location]
        validation_features = validation_locations[location]
        mean = train_features[:, layer].mean(0)
        scale = train_features[:, layer].std(0).clamp_min(1e-5)
        x = ((train_features[:, layer] - mean) / scale).to(device)
        z = ((validation_features[:, layer] - mean) / scale).to(device)
        for target in range(3):
            labels = training.states[:, target]
            test_labels = validation.states[:, target]
            prior = torch.bincount(labels, minlength=80)
            for control in (False, True):
                generator = torch.Generator().manual_seed(8100 + target)
                y = labels[torch.randperm(len(labels), generator=generator)] if control else labels
                v = test_labels[torch.randperm(len(test_labels), generator=generator)] if control else test_labels
                torch.manual_seed(9100 + 10 * layer + target)
                probe = nn.Linear(x.shape[-1], 80).to(device)
                optimizer = torch.optim.AdamW(probe.parameters(), lr=0.01, weight_decay=0.01)
                y, v = y.to(device), v.to(device)
                for _ in range(updates):
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(probe(x), y)
                    loss.backward()
                    optimizer.step()
                with torch.no_grad():
                    rows.append({"layer": layer + 1 if location != "input_bag" else 0, "location": location,
                                 "dereference_target": target + 1, "label_shuffle_control": control,
                                 "train_accuracy": (probe(x).argmax(-1) == y).float().mean().item(),
                                 "validation_accuracy": (probe(z).argmax(-1) == v).float().mean().item(),
                                 "majority_validation_accuracy": (v == prior.argmax().to(device)).float().mean().item(),
                                 "train_count": len(y), "validation_count": len(v), "probe_updates": updates})
    return rows


def terminal_counterfactuals(records, seed, serialization=None):
    rng = np.random.default_rng(seed)
    result = []
    for original in records:
        record = copy.deepcopy(original)
        terminal_variable = record["trajectory"][-1]["variable"]
        old_value = int(record["answer"].removeprefix("val"))
        new_value = f"val{(old_value + int(rng.integers(1, 16))) % 16}"
        for binding in record["bindings"]:
            if binding["variable"] == terminal_variable:
                binding["target"] = new_value
        record["trajectory"] = resolve(record["bindings"], record["query"])
        record["answer"] = new_value
        record["input_text"] = serialize_input(record["bindings"], record["query"], serialization or SerializationConfig())
        result.append(record)
    return result


def query_swap_pairs(records, seed, maximum=128, serialization=None):
    rng = np.random.default_rng(seed)
    clean, corrupt = [], []
    eligible = 0
    for record in records:
        alternatives = []
        for binding in record["bindings"]:
            path = resolve(record["bindings"], binding["variable"])
            if len(path) == record["chain_length"] and path[-1]["target"] != record["answer"]:
                alternatives.append((binding["variable"], path))
        if not alternatives:
            continue
        eligible += 1
        if len(clean) >= maximum:
            continue
        query, path = alternatives[int(rng.integers(len(alternatives)))]
        variant = {**record, "query": query, "trajectory": path, "answer": path[-1]["target"]}
        variant["input_text"] = serialize_input(variant["bindings"], query, serialization or SerializationConfig())
        clean.append(record)
        corrupt.append(variant)
    return clean, corrupt, {"eligible_contexts": eligible, "examined_contexts": len(records), "selected_pairs": len(clean), "seed": seed}


def patch_output(output, clean, positions):
    if positions is None:
        return clean.clone()
    result = output.clone()
    rows = torch.arange(len(output), device=output.device)
    result[rows, positions] = clean[rows, positions]
    return result


@torch.no_grad()
def activation_patching(model, clean, corrupted, device, extra_sites=None):
    measurements = []
    baseline = []
    for start in range(0, len(clean), 32):
        indices = list(range(start, min(start + 32, len(clean))))
        left = clean.batch(indices)
        right = corrupted.batch(indices)
        left_output = model(**device_inputs(left, device))
        right_output = model(**device_inputs(right, device))
        y = left["targets"]["answer"].to(device)
        alternative = right["targets"]["answer"].to(device)
        rows = torch.arange(len(indices), device=device)
        clean_logits = left_output["logits"]["answer"]
        corrupt_logits = right_output["logits"]["answer"]
        left_diff = clean_logits[rows, y] - clean_logits[rows, alternative]
        right_diff = corrupt_logits[rows, y] - corrupt_logits[rows, alternative]
        changed = (left["model_inputs"]["input_ids"] != right["model_inputs"]["input_ids"])
        if changed.ndim == 3:
            changed = changed.any(-1)
        if not torch.all(changed.sum(1) == 1):
            raise AssertionError("counterfactual must change exactly one input token")
        changed_positions = changed.long().argmax(1).to(device)
        length = changed.shape[1]
        random_positions = (torch.arange(start, start + len(indices), device=device) * 13 + 7) % (length - 1) + 1
        random_positions = torch.where(random_positions == changed_positions, random_positions % (length - 1) + 1, random_positions)
        eligible = (clean_logits.argmax(-1) == y) & (corrupt_logits.argmax(-1) == alternative)
        for row in range(len(indices)):
            baseline.append({"example": indices[row], "clean_logit_difference": left_diff[row].item(),
                             "corrupt_logit_difference": right_diff[row].item(), "both_predictions_correct": eligible[row].item(),
                             "clean_correct": (clean_logits.argmax(-1)[row] == y[row]).item(),
                             "corrupt_correct": (corrupt_logits.argmax(-1)[row] == alternative[row]).item(),
                             "unrelated_donor_example": indices[(row - 1) % len(indices)],
                             "unrelated_donor_same_answer": (y[row] == y[(row - 1) % len(indices)]).item()})
        for layer_index, layer in enumerate(model.layers):
            sites = ["CLS", "changed_token", "random_token", "all_tokens", "sham", "unrelated_CLS"] + list(extra_sites or {})
            for site in sites:
                if site == "unrelated_CLS" and len(indices) < 2:
                    continue
                positions = {"CLS": torch.zeros(len(indices), dtype=torch.long, device=device),
                             "changed_token": changed_positions, "random_token": random_positions,
                             "unrelated_CLS": torch.zeros(len(indices), dtype=torch.long, device=device), "all_tokens": None}.get(site)
                if extra_sites is not None and site in extra_sites:
                    positions = torch.tensor([extra_sites[site][index] for index in indices], dtype=torch.long, device=device)
                def hook(_module, _inputs, output):
                    donor = left_output["hidden_states"][layer_index]
                    if site == "unrelated_CLS":
                        donor = donor.roll(1, 0)
                    return output if site == "sham" else patch_output(output, donor, positions)
                handle = layer.register_forward_hook(hook)
                try:
                    logits = model(**device_inputs(right, device))["logits"]["answer"]
                finally:
                    handle.remove()
                if site == "sham":
                    torch.testing.assert_close(logits, corrupt_logits, rtol=0, atol=0)
                if site == "all_tokens" or (site == "CLS" and layer_index == len(model.layers) - 1):
                    torch.testing.assert_close(logits, clean_logits, atol=1e-5, rtol=1e-5)
                diff = logits[rows, y] - logits[rows, alternative]
                for row in range(len(indices)):
                    measurements.append({"example": indices[row], "layer": layer_index + 1, "site": site,
                                         "patched_logit_difference": diff[row].item(),
                                         "clean_answer_prediction": (logits.argmax(-1)[row] == y[row]).item()})
    return {"baseline_pairs": baseline, "interventions": measurements,
            "controls": "exact sham, full-layer restoration, final-CLS positive control, matched one-token control"}


def binding_sites(records, representation, prefix):
    sites = {f"{prefix}_hop{hop + 1}_binding": [] for hop in range(3)}
    for record in records:
        positions = {binding["variable"]: index for index, binding in enumerate(record["bindings"])}
        for hop in range(3):
            binding = record["trajectory"][min(hop, len(record["trajectory"]) - 1)]
            index = positions[binding["variable"]]
            sites[f"{prefix}_hop{hop + 1}_binding"].append(1 + index if representation == "binding_pairs" else 1 + 4 * index)
    return sites


def run(root, seed):
    seed_everything(1234, True)
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    directory = root / "data" / f"seed{seed}"
    manifest = json.loads((directory / "manifest.json").read_text())
    for experiment in ("A", "B"):
        entry = manifest["splits"][f"{experiment}_train"]
        config = DatasetConfig.from_dict(entry["config"])
        first_state = torch.load(root / "runs" / f"{experiment}_final_seed{seed}" / "last.pt", map_location="cpu", weights_only=False)
        representation = first_state["config"]["model"].get("input_representation", "flat")
        probe_config = replace(config, num_examples=1536, chain_lengths=(3,), seed=81000 + seed + (0 if experiment == "A" else 1000))
        probe_records = list(VariableBindingDataset(probe_config))
        used = set()
        for split in manifest["splits"].values():
            used.update(semantic_key(record) for record in read_records(directory / split["file"]))
        probe_keys = [semantic_key(record) for record in probe_records]
        if used.intersection(probe_keys) or len(set(probe_keys)) != len(probe_keys):
            raise AssertionError("probe examples overlap with primary splits or each other")
        validation_records = [record for record in read_records(directory / manifest["splits"][f"{experiment}_validation"]["file"]) if record["chain_length"] == 3]
        training = EncodedRecords(probe_records[:1024], config, representation=representation)
        validation = EncodedRecords(probe_records[1024:], config, representation=representation)
        intervention_data = EncodedRecords(validation_records[:256], config, representation=representation)
        clean = EncodedRecords(validation_records[:128], config, representation=representation)
        corrupted = EncodedRecords(terminal_counterfactuals(validation_records[:128], seed + 12300, config.serialization), config, representation=representation)
        query_clean, query_corrupt, query_selection = query_swap_pairs(validation_records, seed + 13400, serialization=config.serialization)
        saved_data = directory / f"mechanistic_{experiment}"
        saved_data.mkdir(exist_ok=True)
        terminal_variants = terminal_counterfactuals(validation_records[:128], seed + 12300, config.serialization)
        collections = {"probe_records": probe_records,
                       "terminal_pairs": [{"clean": left, "counterfactual": right} for left, right in zip(validation_records[:128], terminal_variants, strict=True)],
                       "query_pairs": [{"clean": left, "counterfactual": right} for left, right in zip(query_clean, query_corrupt, strict=True)]}
        data_manifest = {}
        for name, records in collections.items():
            path = saved_data / f"{name}.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                for record in records:
                    stream.write(json.dumps(record, sort_keys=True) + "\n")
            data_manifest[name] = {"file": path.name, "count": len(records), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        (saved_data / "manifest.json").write_text(json.dumps({"probe_config": config_dict(probe_config), "collections": data_manifest,
            "intervention_source": f"{experiment}_validation, depth 3", "query_selection": query_selection}, indent=2))
        query_left = EncodedRecords(query_clean, config, representation=representation) if query_clean else None
        query_right = EncodedRecords(query_corrupt, config, representation=representation) if query_corrupt else None
        torch.manual_seed(seed)
        initial_model = BindingTransformer(len(training.tokenizer.tokens), TransformerConfig(**first_state["config"]["model"]), head_configs()).cuda().eval()
        if state_digest(initial_model) != first_state["config"]["initialization_sha256"]:
            raise AssertionError("step-zero probe baseline does not match actual model initialization")
        initial_probes = None
        for condition in CONDITIONS:
            run_directory = root / "runs" / f"{experiment}_{condition}_seed{seed}"
            state = torch.load(run_directory / "last.pt", map_location="cpu", weights_only=False)
            destination = run_directory / "mechanistic"
            destination.mkdir(exist_ok=True)
            if (destination / "complete.json").exists() and json.loads((destination / "complete.json").read_text())["step"] == state["counters"]["step"]:
                continue
            model = BindingTransformer(len(training.tokenizer.tokens), TransformerConfig(**state["config"]["model"]), head_configs()).cuda().eval()
            model.load_state_dict(state["model"])
            weights = attention_weights(model, validation.batch([0]), "cuda")
            np.savez_compressed(destination / "attention.npz", weights=weights.numpy(), input_ids=validation.inputs[:1].numpy())
            initial_weights = attention_weights(initial_model, validation.batch([0]), "cuda")
            np.savez_compressed(destination / "attention_initial.npz", weights=initial_weights.numpy())
            if query_left is not None:
                np.savez_compressed(destination / "attention_query_pair.npz",
                    clean=attention_weights(model, query_left.batch([0]), "cuda").numpy(),
                    counterfactual=attention_weights(model, query_right.batch([0]), "cuda").numpy())
                (destination / "attention_query_pair.json").write_text(json.dumps({"clean": query_clean[0], "counterfactual": query_corrupt[0]}, indent=2))
            (destination / "attention_example.json").write_text(json.dumps(probe_records[1024], indent=2))
            (destination / "ablations.json").write_text(json.dumps(ablate_heads(model, intervention_data, "cuda"), indent=2))
            (destination / "ablations_mean.json").write_text(json.dumps(mean_ablate_heads(model, intervention_data, training, "cuda"), indent=2))
            terminal_sites = binding_sites(validation_records[:128], representation, "query")
            (destination / "patching.json").write_text(json.dumps(activation_patching(model, clean, corrupted, "cuda", terminal_sites), indent=2))
            if query_left is not None:
                sites = {**binding_sites(query_clean, representation, "original"), **binding_sites(query_corrupt, representation, "counterfactual")}
                (destination / "patching_query_denoise.json").write_text(json.dumps(activation_patching(model, query_left, query_right, "cuda", sites), indent=2))
                (destination / "patching_query_noise.json").write_text(json.dumps(activation_patching(model, query_right, query_left, "cuda", sites), indent=2))
            (destination / "query_pair_selection.json").write_text(json.dumps(query_selection, indent=2))
            (destination / "probes.json").write_text(json.dumps(linear_probes(model, training, validation, "cuda"), indent=2))
            if initial_probes is None:
                initial_probes = linear_probes(initial_model, training, validation, "cuda")
            (destination / "probes_initial.json").write_text(json.dumps(initial_probes, indent=2))
            (destination / "probe_data.json").write_text(json.dumps({"config": config_dict(probe_config),
                "fit_indices": [0, 1024], "evaluation_indices": [1024, 1536], "primary_training_records_used_for_probe_fit": 0,
                "saved_data_manifest": str((saved_data / "manifest.json").resolve())}, indent=2))
            (destination / "complete.json").write_text(json.dumps({"step": state["counters"]["step"], "seed": seed, "evaluation_source": "validation depth 3"}))
            print(f"MECHANISTIC {run_directory.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/study"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    args = parser.parse_args()
    for seed in args.seeds:
        run(args.root, seed)


if __name__ == "__main__":
    main()
