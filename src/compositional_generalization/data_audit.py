"""Describe saved data distributions and graph shortcuts, without changing splits."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from .experiment_data import read_records, split_statistics
from .experiment_data import output_vocabulary, trajectory_labels
from .data import DatasetConfig
from .study_figures import save_figure
from .study_report import write_csv


def entropy(values):
    counts = Counter(values)
    size = sum(counts.values())
    return -sum((count / size) * math.log2(count / size) for count in counts.values()) if size else None


def mutual_information(left, right):
    return entropy(left) + entropy(right) - entropy(list(zip(left, right, strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/study_table"))
    root = parser.parse_args().root
    destination = root / "analysis"
    destination.mkdir(exist_ok=True)
    rows, depth_rows, entropy_rows, correlation_rows, overlap_rows = [], [], [], [], []
    for directory in sorted((root / "data").glob("seed*")):
        manifest = json.loads((directory / "manifest.json").read_text())
        for pair, count in manifest["queried_path_intersections"].items():
            left, right = pair.split("|")
            overlap_rows.append({"seed": directory.name, "left_split": left, "right_split": right,
                                 "shared_unique_named_query_paths": count,
                                 "definition": "query path only; distinct from full-context duplicate audit"})
        for split, entry in manifest["splits"].items():
            for feature, values in entry["statistics"]["distributions"].items():
                for value, count in values.items():
                    rows.append({"seed": directory.name, "split": split, "feature": feature, "value": value,
                                 "count": count, "fraction": count / sum(values.values())})
            if split.endswith("_train"):
                records = read_records(directory / entry["file"])
                config = DatasetConfig.from_dict(entry["config"])
                vocabulary = output_vocabulary(config)
                states = [trajectory_labels(record, vocabulary) for record in records]
                answers = [record["answer"] for record in records]
                for condition in ("final", "repeated", "intermediate"):
                    for layer in ((3,) if condition == "final" else (1, 2, 3)):
                        labels = [row[layer - 1] for row in states] if condition == "intermediate" else answers
                        entropy_rows.append({"seed": directory.name, "split": split, "condition": condition, "layer": layer,
                                             "count": len(labels), "marginal_target_entropy_bits": entropy(labels),
                                             "distinct_target_classes": len(set(labels))})
                positions = [next(index for index, binding in enumerate(record["bindings"]) if binding["variable"] == record["trajectory"][-1]["variable"])
                             for record in records]
                queries = [record["query"] for record in records]
                rng = np.random.default_rng(93000 + int(directory.name.removeprefix("seed")))
                for feature, values in (("query_variable", queries), ("answer_binding_position", positions)):
                    nulls = [mutual_information(values, rng.permutation(answers).tolist()) for _ in range(20)]
                    correlation_rows.append({"seed": directory.name, "split": split, "feature": feature, "count": len(records),
                        "empirical_answer_mutual_information_bits": mutual_information(values, answers),
                        "permutation_null_mean_bits": float(np.mean(nulls)), "permutation_null_q95_bits": float(np.quantile(nulls, .95)),
                        "interpretation": "descriptive finite-sample association; position is an oracle audit label, not an input feature"})
        groups = defaultdict(list)
        for record in read_records(directory / manifest["splits"]["test"]["file"]):
            groups[record["chain_length"]].append(record)
        for depth, records in groups.items():
            statistics = split_statistics(records)["distributions"]
            for feature in ("terminal_bindings", "distractor_references", "distractor_terminals", "distractors_joining_query", "maximum_graph_depth"):
                values = statistics[feature]
                depth_rows.append({"seed": directory.name, "depth": depth, "feature": feature,
                                   "mean": sum(float(value) * count for value, count in values.items()) / len(records),
                                   "count": len(records)})
    write_csv(destination / "data_distributions.csv", rows)
    write_csv(destination / "graph_structure_by_depth.csv", depth_rows)
    write_csv(destination / "marginal_target_entropy.csv", entropy_rows)
    write_csv(destination / "identity_position_associations.csv", correlation_rows)
    write_csv(destination / "queried_path_overlaps.csv", overlap_rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(2, 3, figsize=(12, 6.5), constrained_layout=True)
    fields = (("query_variable", "Query variable identities", 64), ("answer", "Terminal answer identities", 16),
              ("answer_position", "Answer binding row in shuffled context", 16))
    for row, experiment in enumerate(("A", "B")):
        for column, (feature, label, cardinality) in enumerate(fields):
            axis = axes[row, column]
            selected = [entry for entry in rows if entry["split"] == f"{experiment}_train" and entry["feature"] == feature]
            groups = defaultdict(list)
            for entry in selected:
                groups[int(entry["value"].removeprefix("val").removeprefix("v"))].append(entry["fraction"])
            x = sorted(groups)
            y = [np.mean(groups[value]) for value in x]
            axis.bar(x, y, color="#0072B2", alpha=.8)
            axis.axhline(1 / cardinality, color="0.4", linestyle=":", label="Uniform reference")
            axis.set(title=f"{experiment} · {label}", xlabel="Identity or row index", ylabel="Training fraction (seed mean)")
    save_figure(figure, destination, "data_identity_and_position_distributions")
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for feature, label in (("terminal_bindings", "Terminal bindings"), ("distractor_references", "Distractor references"),
                           ("distractors_joining_query", "Direct distractor joins to queried path"), ("maximum_graph_depth", "Maximum graph depth")):
        selected = [entry for entry in depth_rows if entry["feature"] == feature]
        means = [np.mean([entry["mean"] for entry in selected if entry["depth"] == depth]) for depth in range(1, 9)]
        axes[0].plot(range(1, 9), means, marker="o", label=label)
    axes[0].set(xlabel="Query lookup depth", ylabel="Mean count or depth", xticks=range(1, 9), title="Graph distribution changes with query depth")
    axes[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -.25), ncol=2)
    baseline_path = destination / "baselines.json"
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())
        for feature, label in (("uniform_distinct_context_values_expectation", "Context-restricted chance"),
                               ("context_terminal_mode_ignores_query", "Terminal value mode"),
                               ("largest_attractor_basin_ignores_query", "Largest basin"), ("deepest_path_ignores_query", "Deepest path")):
            axes[1].plot(range(1, 9), [np.mean([entry[str(depth)][feature] for key, entry in baseline.items() if key.startswith("A_")])
                         for depth in range(1, 9)], marker="o", label=label)
        axes[1].set(xlabel="Query lookup depth", ylabel="Expected accuracy", xticks=range(1, 9), ylim=(0, 1.02), title="Query-independent baselines")
        axes[1].legend(fontsize=8)
    save_figure(figure, destination, "data_structure_and_shortcuts")
    plt.close(figure)
    print(f"Saved data audit in {destination}")


if __name__ == "__main__":
    main()
