"""Explicitly simplified DBCA-inspired diagnostics on named dereference paths.

Source: Keysers et al. (2020), Section 2, https://arxiv.org/pdf/1912.09713.
The Chernoff formulas match the paper. Our unweighted path windows differ from
its weighted rule-application subgraphs and greedy MCD split construction.
"""

from collections import Counter
from dataclasses import replace
import gzip
import hashlib
import json
import math
from pathlib import Path

from .data import DatasetConfig, VariableBindingDataset
from .experiment_data import read_records, semantic_key, split_statistics


def chernoff_divergence(train: Counter, test: Counter, alpha: float):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    if any(value < 0 for value in train.values()) or any(value < 0 for value in test.values()):
        raise ValueError("feature counts must be nonnegative")
    total_train, total_test = sum(train.values()), sum(test.values())
    if not total_train or not total_test:
        return None
    similarity = math.fsum((train[key] / total_train)**alpha * (test[key] / total_test)**(1 - alpha)
                           for key in train.keys() & test.keys())
    return min(1.0, max(0.0, 1 - similarity))


def binding_key(binding):
    return (binding["variable"], binding["kind"], binding["target"])


def path_windows(record, size):
    path = [binding_key(binding) for binding in record["trajectory"]]
    return [tuple(path[start:start + size]) for start in range(len(path) - size + 1)]


def feature_counts(records):
    counts = {name: Counter() for name in ("symbols_context", "symbols_path", "bindings_context", "bindings_path",
              "operations", "path2", "path3", "kind_path2", "kind_path3", "structural_path2", "structural_path3")}
    counts.update(context_path2=Counter(), context_path3=Counter(), kind_context_path2=Counter(), kind_context_path3=Counter())
    for record in records:
        table = {binding["variable"]: binding for binding in record["bindings"]}
        counts["symbols_context"][("variable", record["query"])] += 1
        counts["symbols_path"][("variable", record["query"])] += 1
        for binding in record["bindings"]:
            counts["symbols_context"][("variable", binding["variable"])] += 1
            counts["symbols_context"][(binding["kind"], binding["target"])] += 1
            counts["bindings_context"][binding_key(binding)] += 1
            window = []
            current = binding
            for _ in range(3):
                window.append(current)
                if current["kind"] == "terminal":
                    break
                current = table[current["target"]]
            for size in (2, 3):
                if len(window) >= size:
                    counts[f"context_path{size}"][tuple(binding_key(item) for item in window[:size])] += 1
                    counts[f"kind_context_path{size}"][tuple(item["kind"] for item in window[:size])] += 1
        for binding in record["trajectory"]:
            counts["symbols_path"][(binding["kind"], binding["target"])] += 1
            counts["bindings_path"][binding_key(binding)] += 1
            counts["operations"][binding["kind"]] += 1
        counts["path2"].update(path_windows(record, 2))
        counts["path3"].update(path_windows(record, 3))
        indegrees = Counter(binding["target"] for binding in record["bindings"] if binding["kind"] == "reference")
        multiplicity = Counter(binding["target"] for binding in record["bindings"] if binding["kind"] == "terminal")
        structural = [(binding["kind"], indegrees[binding["variable"]],
                       multiplicity[binding["target"]] if binding["kind"] == "terminal" else 0)
                      for binding in record["trajectory"]]
        for size in (2, 3):
            for start in range(len(structural) - size + 1):
                window = structural[start:start + size]
                counts[f"kind_path{size}"][tuple(item[0] for item in window)] += 1
                counts[f"structural_path{size}"][tuple(window)] += 1
    return counts


def compare_features(train, test):
    result = {}
    for name in train:
        alpha = 0.1 if "path2" in name or "path3" in name else 0.5
        total_test = sum(test[name].values())
        unseen = sum(value for key, value in test[name].items() if not train[name][key])
        result[name] = {"alpha": alpha, "divergence": chernoff_divergence(train[name], test[name], alpha),
                        "unseen_test_mass": unseen / total_test if total_test else None,
                        "train_support": len(train[name]), "test_support": len(test[name])}
    return result


def create_composition_sets(directory: Path, experiment: str, per_group=512):
    """Match depth and answer counts, vary observed two-binding combinations."""
    manifest = json.loads((directory / "manifest.json").read_text())
    destination = directory / f"composition_{experiment}"
    if (destination / "manifest.json").exists():
        return json.loads((destination / "manifest.json").read_text())
    destination.mkdir(exist_ok=True)
    entry = manifest["splits"][f"{experiment}_train"]
    training = read_records(directory / entry["file"])
    features = feature_counts(training)
    matched_features = feature_counts(record for record in training if record["chain_length"] == 3)
    forbidden = set()
    for split in manifest["splits"].values():
        forbidden.update(semantic_key(record) for record in read_records(directory / split["file"]))
    config = DatasetConfig.from_dict(entry["config"])
    seed = 70000 + manifest["requested"]["seed"] + (0 if experiment == "A" else 1000)
    config = replace(config, num_examples=200000, chain_lengths=(3,), seed=seed)
    groups = {name: [] for name in ("familiar_pairs", "mixed_pairs", "novel_pairs")}
    per_answer = per_group // config.value_pool_size
    if per_answer * config.value_pool_size != per_group:
        raise ValueError("composition group size must be divisible by value vocabulary size")
    answer_counts = {name: Counter() for name in groups}
    considered = 0
    for record in VariableBindingDataset(config):
        considered += 1
        if any(not features["bindings_context"][binding_key(binding)] for binding in record["trajectory"]):
            continue
        if features["context_path3"][tuple(binding_key(binding) for binding in record["trajectory"])]:
            continue
        seen_pairs = sum(features["context_path2"][window] > 0 for window in path_windows(record, 2))
        name = {2: "familiar_pairs", 1: "mixed_pairs", 0: "novel_pairs"}[seen_pairs]
        if answer_counts[name][record["answer"]] >= per_answer:
            continue
        key = semantic_key(record)
        if key in forbidden:
            continue
        forbidden.add(key)
        groups[name].append(record)
        answer_counts[name][record["answer"]] += 1
        if all(len(records) == per_group for records in groups.values()):
            break
    report = {"experiment": experiment, "depth": 3, "requested_per_group": per_group,
              "candidate_seed": seed, "candidates_examined": considered,
              "definition": "unweighted contiguous named query-path windows; simplified DBCA-inspired",
              "selection_reference": "two-binding compositions anywhere in training contexts; complete three-binding query paths absent anywhere in those contexts",
              "groups": {}}
    null_comparisons = []
    null_config = replace(config, seed=seed + 2000, num_examples=20 * per_group)
    null_records = list(VariableBindingDataset(null_config))
    null_keys = [semantic_key(record) for record in null_records]
    if forbidden.intersection(null_keys) or len(set(null_keys)) != len(null_keys):
        raise AssertionError("same-generator null overlaps primary/composition collections or itself")
    null_reference = null_records[:per_group]
    with gzip.open(destination / "same_generator_null.jsonl.gz", "wt", encoding="utf-8") as stream:
        for record in null_reference:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    for repeat in range(20):
        sample = null_records[repeat * per_group:(repeat + 1) * per_group]
        null_comparisons.append(compare_features(features, feature_counts(sample)))
    import numpy as np
    null_summary = {}
    for feature in features:
        values = [comparison[feature]["divergence"] for comparison in null_comparisons]
        valid = [value for value in values if value is not None]
        null_summary[feature] = {"median": float(np.median(valid)) if valid else None,
                                 "q05": float(np.quantile(valid, 0.05)) if valid else None,
                                 "q95": float(np.quantile(valid, 0.95)) if valid else None}
    report["conditional_same_generator_null"] = {"train_reference": "fixed actual training set", "test_size": per_group,
          "repeats": 20, "seed": null_config.seed, "features": null_summary,
          "reference_file": "same_generator_null.jsonl.gz",
          "reference_sha256": hashlib.sha256((destination / "same_generator_null.jsonl.gz").read_bytes()).hexdigest(),
          "comparisons": null_comparisons}
    for name, records in groups.items():
        filename = f"{name}.jsonl.gz"
        with gzip.open(destination / filename, "wt", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        measured = compare_features(features, feature_counts(records))
        report["groups"][name] = {"file": filename, "count": len(records),
            "sha256": hashlib.sha256((destination / filename).read_bytes()).hexdigest(),
            "divergences": measured,
            "matched_depth3_train_divergences": compare_features(matched_features, feature_counts(records)),
            "divergence_minus_null_median": {feature: (entry["divergence"] - null_summary[feature]["median"]
              if entry["divergence"] is not None and null_summary[feature]["median"] is not None else None)
              for feature, entry in measured.items()},
            "statistics": split_statistics(records), "all_query_bindings_seen_in_training": True,
            "full_query_paths_unseen_in_training": True,
            "complete_query_path_absent_from_any_training_context": True}
    (destination / "manifest.json").write_text(json.dumps(report, indent=2))
    return report


def evaluate_compositions(root, seed):
    import torch
    from .experiment_data import EncodedRecords
    from .experiments import CONDITIONS, head_configs
    from .models.transformer import BindingTransformer, TransformerConfig
    from .training.runner import evaluate

    directory = root / "data" / f"seed{seed}"
    primary = json.loads((directory / "manifest.json").read_text())
    for experiment in ("A", "B"):
        destination = directory / f"composition_{experiment}"
        manifest = json.loads((destination / "manifest.json").read_text())
        first = torch.load(root / "runs" / f"{experiment}_final_seed{seed}" / "last.pt", map_location="cpu", weights_only=False)
        representation = first["config"]["model"].get("input_representation", "flat")
        config = DatasetConfig.from_dict(primary["splits"][f"{experiment}_train"]["config"])
        datasets = {name: EncodedRecords(read_records(destination / entry["file"]), config, representation=representation)
                    for name, entry in manifest["groups"].items() if entry["count"]}
        null_file = manifest["conditional_same_generator_null"]["reference_file"]
        datasets["same_generator_null"] = EncodedRecords(read_records(destination / null_file), config, representation=representation)
        for condition in CONDITIONS:
            run_directory = root / "runs" / f"{experiment}_{condition}_seed{seed}"
            state = torch.load(run_directory / "last.pt", map_location="cpu", weights_only=False)
            path = run_directory / "composition_test.json"
            if path.exists() and json.loads(path.read_text())["step"] == state["counters"]["step"]:
                continue
            model = BindingTransformer(len(datasets["same_generator_null"].tokenizer.tokens),
                                       TransformerConfig(**state["config"]["model"]), head_configs()).cuda().eval()
            model.load_state_dict(state["model"])
            results = {name: evaluate(model, data.batches(), "cuda") for name, data in datasets.items()}
            path.write_text(json.dumps({"step": state["counters"]["step"], "groups": results,
                                        "dataset_manifest": str((destination / "manifest.json").resolve())}, indent=2))
            print(f"COMPOSITION EVALUATED {run_directory.name}", flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("--root", type=Path, default=Path("outputs/study_table"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    args = parser.parse_args()
    if args.stage == "evaluate":
        import torch
        from .training.runner import seed_everything
        torch.set_num_threads(4)
        seed_everything(1234, True)
    for seed in args.seeds:
        if args.stage == "prepare":
            for experiment in ("A", "B"):
                result = create_composition_sets(args.root / "data" / f"seed{seed}", experiment)
                print(json.dumps({"seed": seed, "experiment": experiment,
                                  "counts": {name: group["count"] for name, group in result["groups"].items()}}), flush=True)
        else:
            evaluate_compositions(args.root, seed)


if __name__ == "__main__":
    main()
