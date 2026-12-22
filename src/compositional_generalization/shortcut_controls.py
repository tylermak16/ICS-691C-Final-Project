"""Validation diagnostics and query/decoy interventions on frozen models."""

import argparse
from collections import Counter, defaultdict
import copy
from dataclasses import replace
import json
from pathlib import Path
import random

import torch

from .data import DatasetConfig, SerializationConfig, resolve, serialize_input
from .experiment_data import EncodedRecords, basin_choices, read_records, semantic_key
from .experiments import CONDITIONS, head_configs
from .models.transformer import BindingTransformer, TransformerConfig
from .study_report import baselines
from .training.runner import evaluate, seed_everything


def inconsistent_subset(records):
    return [record for record in records if basin_choices(record) != {record["answer"]}]


def decoy_records(config, per_depth=1024, seed=61011, chains_per_context=None):
    rng = random.Random(seed)
    records = []
    for depth in range(1, 9):
        chains = chains_per_context or max(2, min(4, config.num_bindings // depth))
        if chains * depth > config.num_bindings:
            raise ValueError("context cannot contain two matched decoy chains")
        for _ in range(per_depth):
            variables = [f"v{i}" for i in rng.sample(range(config.variable_pool_size), config.num_bindings)]
            values = [f"val{i}" for i in rng.sample(range(config.value_pool_size), chains)]
            bindings = []
            for chain in range(chains):
                path = variables[chain * depth:(chain + 1) * depth]
                bindings.extend({"variable": path[i], "kind": "reference", "target": path[i + 1]} for i in range(depth - 1))
                bindings.append({"variable": path[-1], "kind": "terminal", "target": values[chain]})
            query_chain = rng.randrange(chains)
            query = variables[query_chain * depth]
            for variable in variables[chains * depth:]:
                reference = rng.random() < config.distractor_reference_probability
                target = rng.choice(bindings)["variable"] if reference else f"val{rng.randrange(config.value_pool_size)}"
                bindings.append({"variable": variable, "kind": "reference" if reference else "terminal", "target": target})
            rng.shuffle(bindings)
            trajectory = resolve(bindings, query)
            records.append({"schema_version": 1, "example_id": len(records), "chain_length": depth,
                            "query": query, "bindings": bindings, "trajectory": trajectory,
                            "answer": trajectory[-1]["target"], "input_text": serialize_input(bindings, query, config.serialization),
                            "matched_chains": chains})
    return records


@torch.no_grad()
def predictions(model, dataset):
    result = []
    model.eval()
    for batch in dataset.batches(64):
        logits = model(**{key: value.cuda() for key, value in batch["model_inputs"].items()})["logits"]["answer"]
        result.extend(logits.argmax(-1).cpu().tolist())
    return result


def all_queries(records, serialization=None):
    result = []
    for context_index, record in enumerate(records):
        for binding in record["bindings"]:
            variant = {**record, "query": binding["variable"]}
            variant["trajectory"] = resolve(record["bindings"], variant["query"])
            variant["answer"] = variant["trajectory"][-1]["target"]
            variant["chain_length"] = len(variant["trajectory"])
            variant["input_text"] = serialize_input(record["bindings"], variant["query"], serialization or SerializationConfig())
            variant["source_context"] = context_index
            result.append(variant)
    return result


def query_sensitivity(predicted, gold, context_size=16, depths=None):
    different_gold = different_prediction = both_correct = 0
    by_depth = defaultdict(lambda: {"different_gold_pairs": 0, "predictions_differ_pairs": 0, "both_predictions_correct_pairs": 0})
    for start in range(0, len(predicted), context_size):
        for left in range(context_size):
            for right in range(left + 1, context_size):
                if gold[start + left] != gold[start + right]:
                    different_gold += 1
                    different_prediction += predicted[start + left] != predicted[start + right]
                    both_correct += predicted[start + left] == gold[start + left] and predicted[start + right] == gold[start + right]
                    if depths is not None:
                        entry = by_depth[str(max(depths[start + left], depths[start + right]))]
                        entry["different_gold_pairs"] += 1
                        entry["predictions_differ_pairs"] += predicted[start + left] != predicted[start + right]
                        entry["both_predictions_correct_pairs"] += predicted[start + left] == gold[start + left] and predicted[start + right] == gold[start + right]
    for entry in by_depth.values():
        entry["sensitivity"] = entry["predictions_differ_pairs"] / entry["different_gold_pairs"]
        entry["different_gold_pair_accuracy"] = entry["both_predictions_correct_pairs"] / entry["different_gold_pairs"]
    return {"different_gold_pairs": different_gold, "predictions_differ_pairs": different_prediction,
            "sensitivity": different_prediction / different_gold if different_gold else None,
            "both_predictions_correct_pairs": both_correct,
            "different_gold_pair_accuracy": both_correct / different_gold if different_gold else None,
            "by_maximum_pair_depth": dict(by_depth)}


def prediction_metrics(predicted, gold, depths, mask=None):
    groups = defaultdict(lambda: {"correct": 0, "count": 0})
    for index, (prediction, target, depth) in enumerate(zip(predicted, gold, depths, strict=True)):
        if mask is not None and not mask[index]:
            continue
        groups[str(depth)]["correct"] += prediction == target
        groups[str(depth)]["count"] += 1
    count = sum(entry["count"] for entry in groups.values())
    for entry in groups.values():
        entry["accuracy"] = entry["correct"] / entry["count"]
    return {"count": count, "accuracy": sum(entry["correct"] for entry in groups.values()) / count if count else None,
            "accuracy_by_depth": dict(groups)}


def load_model(path, vocabulary_size):
    state = torch.load(path / "last.pt", map_location="cpu", weights_only=False)
    model = BindingTransformer(vocabulary_size, TransformerConfig(**state["config"]["model"]), head_configs()).cuda().eval()
    model.load_state_dict(state["model"])
    return model, state


def validation_diagnostics(root, seed):
    directory = root / "data" / f"seed{seed}"
    manifest = json.loads((directory / "manifest.json").read_text())
    results = {}
    for experiment in ("A", "B"):
        config = DatasetConfig.from_dict(manifest["splits"][f"{experiment}_train"]["config"])
        training_records = read_records(directory / manifest["splits"][f"{experiment}_train"]["file"])
        records = read_records(directory / manifest["splits"][f"{experiment}_validation"]["file"])
        subset = inconsistent_subset(records)
        state = torch.load(root / "runs" / f"{experiment}_final_seed{seed}" / "last.pt", map_location="cpu", weights_only=False)
        representation = state["config"]["model"].get("input_representation", "flat")
        validation = EncodedRecords(records, config, representation=representation)
        subset_data = EncodedRecords(subset, config, representation=representation) if subset else None
        training_sample = EncodedRecords(training_records[:1536], config, representation=representation)
        baseline = baselines(training_records, records)
        for condition in CONDITIONS:
            run_directory = root / "runs" / f"{experiment}_{condition}_seed{seed}"
            model, state = load_model(run_directory, len(validation.tokenizer.tokens))
            result = {"step": state["counters"]["step"], "validation": evaluate(model, validation.batches(), "cuda"),
                      "training_sample": evaluate(model, training_sample.batches(), "cuda"),
                      "shortcut_inconsistent": evaluate(model, subset_data.batches(), "cuda") if subset_data else None,
                      "validation_baselines": baseline}
            (run_directory / f"validation_diagnostics_{state['counters']['step']}.json").write_text(json.dumps(result, indent=2))
            results[run_directory.name] = result
            print(f"VALIDATION DIAGNOSTIC {run_directory.name}", flush=True)
    (root / f"validation_diagnostics_seed{seed}.json").write_text(json.dumps(results, indent=2))
    return results


def test_controls(root, seed):
    directory = root / "data" / f"seed{seed}"
    manifest = json.loads((directory / "manifest.json").read_text())
    records = read_records(directory / manifest["splits"]["test"]["file"])
    config = DatasetConfig.from_dict(manifest["splits"]["test"]["config"])
    first_state = torch.load(root / "runs" / f"A_final_seed{seed}" / "last.pt", map_location="cpu", weights_only=False)
    representation = first_state["config"]["model"].get("input_representation", "flat")
    subset = inconsistent_subset(records)
    subset_data = EncodedRecords(subset, config, representation=representation)
    decoys = decoy_records(config, seed=61000 + seed)
    decoy_data = EncodedRecords(decoys, config, representation=representation)
    constant_decoys = decoy_records(config, seed=62000 + seed, chains_per_context=2)
    constant_data = EncodedRecords(constant_decoys, config, representation=representation)
    variants = all_queries(records, config.serialization)
    variant_data = EncodedRecords(variants, config, representation=representation)
    context_directory = directory / "shortcut_controls"
    context_directory.mkdir(exist_ok=True)
    import gzip
    with gzip.open(context_directory / "decoys.jsonl.gz", "wt", encoding="utf-8") as stream:
        for record in decoys:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    with gzip.open(context_directory / "two_chain_decoys.jsonl.gz", "wt", encoding="utf-8") as stream:
        for record in constant_decoys:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    reference_training = read_records(directory / manifest["splits"]["A_train"]["file"])
    (context_directory / "definitions.json").write_text(json.dumps({
        "decoy_seed": 61000 + seed, "decoy_count": len(decoys), "counterfactual_queries": len(variants),
        "counterfactual_definition": "all 16 bound variables, in saved binding order, in each persisted original test context",
        "shortcut_inconsistent_count": len(subset), "prior_training_reference": "A_train",
        "decoy_baselines": baselines(reference_training, decoys),
        "shortcut_inconsistent_baselines": baselines(reference_training, subset),
        "two_chain_decoy_baselines": baselines(reference_training, constant_decoys)}, indent=2))
    for experiment in ("A", "B"):
        for condition in CONDITIONS:
            output = root / "runs" / f"{experiment}_{condition}_seed{seed}"
            model, state = load_model(output, len(decoy_data.tokenizer.tokens))
            report_path = output / "shortcut_controls.json"
            if report_path.exists() and json.loads(report_path.read_text())["step"] == state["counters"]["step"]:
                continue
            predicted = predictions(model, variant_data)
            report = {"step": state["counters"]["step"],
                      "decoy_depth_accuracy": evaluate(model, decoy_data.batches(), "cuda"),
                      "two_chain_decoy_depth_accuracy": evaluate(model, constant_data.batches(), "cuda"),
                      "shortcut_inconsistent": evaluate(model, subset_data.batches(), "cuda"),
                      "all_queries": prediction_metrics(predicted, variant_data.answers.tolist(), variant_data.depths.tolist()),
                      "all_queries_shortcut_inconsistent": prediction_metrics(predicted, variant_data.answers.tolist(), variant_data.depths.tolist(),
                                                                                 (~variant_data.shortcut_consistent).tolist()),
                      "query_sensitivity": query_sensitivity(predicted, variant_data.answers.tolist(), depths=variant_data.depths.tolist())}
            report_path.write_text(json.dumps(report, indent=2))
            print(f"SHORTCUT CONTROLS {output.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "test"))
    parser.add_argument("--root", type=Path, default=Path("outputs/study"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    args = parser.parse_args()
    torch.set_num_threads(4)
    seed_everything(1234, True)
    for seed in args.seeds:
        (validation_diagnostics if args.stage == "validation" else test_controls)(args.root, seed)


if __name__ == "__main__":
    main()
