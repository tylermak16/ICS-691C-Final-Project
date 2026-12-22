"""Frozen-checkpoint binding-order and identity-equivariance checks."""

import argparse
import copy
import json
from pathlib import Path
import random

import torch

from .data import DatasetConfig, SerializationConfig, resolve, serialize_input
from .experiment_data import EncodedRecords, read_records
from .experiments import CONDITIONS, head_configs
from .models.transformer import BindingTransformer, TransformerConfig
from .shortcut_controls import prediction_metrics, predictions
from .study_figures import aggregate, save_figure
from .study_report import COLORS, LABELS, write_csv
from .training.runner import seed_everything


def transform_records(records, seed, variant, serialization=None):
    rng = random.Random(seed)
    mapping = {}
    for prefix, size in (("v", 64), ("val", 16)):
        names = [f"{prefix}{index}" for index in range(size)]
        destinations = names.copy()
        rng.shuffle(destinations)
        mapping.update(zip(names, destinations, strict=True))
    transformed = copy.deepcopy(records)
    for record in transformed:
        if variant == "binding_order":
            rng.shuffle(record["bindings"])
        elif variant == "identity_renaming":
            record["query"] = mapping[record["query"]]
            for binding in record["bindings"]:
                binding["variable"] = mapping[binding["variable"]]
                binding["target"] = mapping[binding["target"]]
        else:
            raise ValueError("unknown invariance transformation")
        record["trajectory"] = resolve(record["bindings"], record["query"])
        record["answer"] = record["trajectory"][-1]["target"]
        record["input_text"] = serialize_input(record["bindings"], record["query"], serialization or SerializationConfig())
    return transformed, mapping if variant == "identity_renaming" else {name: name for name in mapping}


def run(root, seeds):
    rows = []
    for seed in seeds:
        directory = root / "data" / f"seed{seed}"
        manifest = json.loads((directory / "manifest.json").read_text())
        split_entry = manifest["splits"]["test"]
        records = read_records(directory / split_entry["file"])
        config = DatasetConfig.from_dict(split_entry["config"])
        original = EncodedRecords(records, config, representation="binding_pairs")
        transformed = {name: transform_records(records, 95000 + seed, name, config.serialization) for name in ("binding_order", "identity_renaming")}
        datasets = {name: EncodedRecords(pair[0], config, representation="binding_pairs") for name, pair in transformed.items()}
        vocabulary_ids = {name: index for index, name in enumerate(original.vocabulary)}
        for experiment in ("A", "B"):
            for condition in CONDITIONS:
                run_directory = root / "runs" / f"{experiment}_{condition}_seed{seed}"
                state = torch.load(run_directory / "last.pt", map_location="cpu", weights_only=False)
                model = BindingTransformer(len(original.tokenizer.tokens), TransformerConfig(**state["config"]["model"]), head_configs()).cuda().eval()
                model.load_state_dict(state["model"])
                base = predictions(model, original)
                report = {"step": state["counters"]["step"], "seed": 95000 + seed, "source_split_sha256": split_entry["sha256"], "transformations": {}}
                for name, dataset in datasets.items():
                    predicted = predictions(model, dataset)
                    mapping = transformed[name][1]
                    expected = [vocabulary_ids[mapping[original.vocabulary[value]]] for value in base]
                    consistency = prediction_metrics(predicted, expected, dataset.depths.tolist())
                    metrics = prediction_metrics(predicted, dataset.answers.tolist(), dataset.depths.tolist())
                    report["transformations"][name] = {"metrics": metrics, "prediction_equivariance": consistency,
                                                       "identity_mapping": mapping, "original_predictions": base, "transformed_predictions": predicted}
                    for depth, depth_entry in metrics["accuracy_by_depth"].items():
                        rows.append({"run": run_directory.name, "experiment": experiment, "condition": condition, "seed": seed,
                                     "transformation": name, "depth": int(depth), **depth_entry,
                                     "prediction_equivariance": consistency["accuracy_by_depth"][depth]["accuracy"]})
                (run_directory / "invariance.json").write_text(json.dumps(report, indent=2))
                print(f"INVARIANCE {run_directory.name}", flush=True)
    destination = root / "analysis"
    destination.mkdir(exist_ok=True)
    write_csv(destination / "invariance_by_run.csv", rows)
    means = aggregate(rows, ("experiment", "condition", "transformation", "depth"))
    write_csv(destination / "invariance_aggregate.csv", means)
    write_csv(destination / "invariance_equivariance_aggregate.csv", aggregate(rows, ("experiment", "condition", "transformation", "depth"), "prediction_equivariance"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), sharey=True, constrained_layout=True)
    for row, experiment in enumerate(("A", "B")):
        for column, transformation in enumerate(("binding_order", "identity_renaming")):
            axis = axes[row, column]
            for condition, color in COLORS.items():
                selected = sorted((entry for entry in means if entry["experiment"] == experiment and entry["condition"] == condition and entry["transformation"] == transformation),
                                  key=lambda entry: entry["depth"])
                axis.errorbar([entry["depth"] for entry in selected], [entry["mean"] for entry in selected],
                              yerr=[entry["sample_sd"] or 0 for entry in selected], marker="o", color=color, label=LABELS[condition], capsize=2)
            axis.set(title=f"{experiment} · {transformation.replace('_', ' ')}", xlabel="Query lookup depth", xticks=range(1, 9), ylim=(0, 1.02))
        axes[row, 0].set_ylabel("Final-answer accuracy")
    axes[0, 1].legend(fontsize=8)
    save_figure(figure, destination, "order_and_identity_generalization")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/study_table"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    args = parser.parse_args()
    torch.set_num_threads(4)
    seed_everything(1234, True)
    run(args.root, args.seeds)


if __name__ == "__main__":
    main()
