"""Exploratory cross-context CLS interchange with explicit recipient-context targets."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import torch

from .data import DatasetConfig, resolve
from .experiment_data import EncodedRecords, read_records
from .experiments import CONDITIONS, head_configs
from .mechanistic import device_inputs
from .models.transformer import BindingTransformer, TransformerConfig
from .training.runner import seed_everything


def select_pairs(records, layer_index, seed, maximum=128):
    """Use gold states for evaluation design, independently of model predictions."""
    rng = random.Random(seed)
    donors = defaultdict(list)
    for index, record in enumerate(records):
        donors[record["trajectory"][layer_index]["target"]].append(index)
    cases = []
    eligible = 0
    remaining = 2 - layer_index
    for receiver, record in enumerate(records):
        same_state = record["trajectory"][layer_index]["target"]
        same_candidates = [index for index in donors[same_state] if index != receiver and records[index]["answer"] != record["answer"]]
        if not same_candidates:
            continue
        candidates = []
        for binding in record["bindings"]:
            path = resolve(record["bindings"], binding["variable"])
            if len(path) != remaining or path[-1]["target"] == record["answer"]:
                continue
            sources = [index for index in donors[binding["variable"]] if index != receiver and records[index]["answer"] != path[-1]["target"]]
            if sources:
                candidates.append((binding["variable"], path[-1]["target"], sources))
        if not candidates:
            continue
        eligible += 1
        if len(cases) >= maximum:
            continue
        state, answer, sources = rng.choice(candidates)
        cases.append({"recipient_index": receiver, "changed_state_donor_index": rng.choice(sources),
                      "same_state_donor_index": rng.choice(same_candidates), "original_state": same_state,
                      "changed_state": state, "original_answer": record["answer"], "expected_changed_answer": answer})
    return cases, {"layer": layer_index + 1, "remaining_lookups": remaining, "eligible_recipients": eligible,
                   "available_recipients": len(records), "selected": len(cases), "seed": seed}


@torch.no_grad()
def interchange(model, recipients, changed_sources, same_sources, cases, layer_index, device):
    rows = []
    vocabulary = recipients.vocabulary
    ids = {value: index for index, value in enumerate(vocabulary)}
    for start in range(0, len(cases), 32):
        indices = list(range(start, min(start + 32, len(cases))))
        recipient = recipients.batch(indices)
        changed = changed_sources.batch(indices)
        same = same_sources.batch(indices)
        base_output = model(**device_inputs(recipient, device))
        changed_output = model(**device_inputs(changed, device))
        same_output = model(**device_inputs(same, device))
        base_logits = base_output["logits"]["answer"]
        baseline = base_logits.argmax(-1).cpu().tolist()
        outputs = {}
        for name, source in (("self", base_output), ("same_state_other_context", same_output), ("changed_state_other_context", changed_output)):
            donor = source["hidden_states"][layer_index][:, 0]
            def hook(_module, _inputs, output):
                patched = output.clone()
                patched[:, 0] = donor
                return patched
            handle = model.layers[layer_index].register_forward_hook(hook)
            try:
                logits = model(**device_inputs(recipient, device))["logits"]["answer"]
            finally:
                handle.remove()
            if name == "self":
                torch.testing.assert_close(logits, base_logits, atol=0, rtol=0)
            outputs[name] = logits
        for local, index in enumerate(indices):
            case = cases[index]
            original = ids[case["original_answer"]]
            expected = ids[case["expected_changed_answer"]]
            changed_logits = outputs["changed_state_other_context"][local]
            same_prediction = outputs["same_state_other_context"][local].argmax().item()
            changed_prediction = changed_logits.argmax().item()
            donor_answer = changed_sources.answers[index].item()
            all_correct = (baseline[local] == original
                           and changed_output["logits"]["answer"][local].argmax().item() == donor_answer
                           and same_output["logits"]["answer"][local].argmax().item() == same_sources.answers[index].item())
            rows.append({**case, "baseline_prediction": vocabulary[baseline[local]],
                         "same_state_prediction": vocabulary[same_prediction], "changed_state_prediction": vocabulary[changed_prediction],
                         "donor_own_answer": vocabulary[donor_answer], "baseline_correct": baseline[local] == original,
                         "same_state_recipient_answer_correct": same_prediction == original,
                         "changed_state_recipient_answer_correct": changed_prediction == expected,
                         "changed_state_copies_donor_answer": changed_prediction == donor_answer,
                         "all_three_original_predictions_correct": all_correct,
                         "changed_vs_original_logit_difference_before": (base_logits[local, expected] - base_logits[local, original]).item(),
                         "changed_vs_original_logit_difference_after": (changed_logits[expected] - changed_logits[original]).item()})
    def fraction(field, selected):
        return sum(row[field] for row in selected) / len(selected) if selected else None
    eligible = [row for row in rows if row["all_three_original_predictions_correct"]]
    fields = ("baseline_correct", "same_state_recipient_answer_correct", "changed_state_recipient_answer_correct", "changed_state_copies_donor_answer")
    return {"layer": layer_index + 1, "count": len(rows), "self_restoration_exact": True,
            "all_pairs": {field: fraction(field, rows) for field in fields},
            "all_originally_correct_subset": {"count": len(eligible), **{field: fraction(field, eligible) for field in fields}},
            "cases": rows}


def run(root, seed):
    directory = root / "data" / f"seed{seed}"
    manifest = json.loads((directory / "manifest.json").read_text())
    for experiment in ("A", "B"):
        config = DatasetConfig.from_dict(manifest["splits"][f"{experiment}_train"]["config"])
        records = [record for record in read_records(directory / manifest["splits"][f"{experiment}_validation"]["file"]) if record["chain_length"] == 3]
        first = torch.load(root / "runs" / f"{experiment}_final_seed{seed}" / "last.pt", map_location="cpu", weights_only=False)
        representation = first["config"]["model"].get("input_representation", "flat")
        for layer_index in (0, 1):
            cases, selection = select_pairs(records, layer_index, seed + 83000 + layer_index)
            if not cases:
                continue
            recipients = EncodedRecords([records[case["recipient_index"]] for case in cases], config, representation=representation)
            changed = EncodedRecords([records[case["changed_state_donor_index"]] for case in cases], config, representation=representation)
            same = EncodedRecords([records[case["same_state_donor_index"]] for case in cases], config, representation=representation)
            for condition in CONDITIONS:
                output = root / "runs" / f"{experiment}_{condition}_seed{seed}"
                state = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
                model = BindingTransformer(len(recipients.tokenizer.tokens), TransformerConfig(**state["config"]["model"]), head_configs()).cuda().eval()
                model.load_state_dict(state["model"])
                report = interchange(model, recipients, changed, same, cases, layer_index, "cuda")
                report.update(step=state["counters"]["step"], selection=selection,
                              interpretation="whole-CLS state interchange across contexts; exploratory causal abstraction diagnostic")
                destination = output / "mechanistic"
                destination.mkdir(exist_ok=True)
                (destination / f"state_interchange_layer{layer_index + 1}.json").write_text(json.dumps(report, indent=2))
                print(f"STATE INTERCHANGE {output.name} layer {layer_index + 1}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/study_table"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    args = parser.parse_args()
    seed_everything(1234, True)
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    for seed in args.seeds:
        run(args.root, seed)


if __name__ == "__main__":
    main()
