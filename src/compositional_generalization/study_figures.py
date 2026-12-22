"""Supplementary controlled-evaluation figures and paired machine-readable summaries."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .study_report import COLORS, LABELS, mean_sd, write_csv


def load_runs(root):
    return [(path.parent, json.loads(path.read_text())) for path in sorted((root / "runs").glob("*/summary.json"))]


def aggregate(rows, keys, value="accuracy"):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for key, entries in groups.items():
        summary = {**dict(zip(keys, key, strict=True)), **mean_sd([entry[value] for entry in entries])}
        if all("count" in entry for entry in entries):
            summary.update(evaluation_count_total=sum(entry["count"] for entry in entries),
                           minimum_count_per_seed=min(entry["count"] for entry in entries),
                           maximum_count_per_seed=max(entry["count"] for entry in entries))
        result.append(summary)
    return result


def save_figure(figure, directory, name):
    for suffix in ("png", "pdf"):
        figure.savefig(directory / f"{name}.{suffix}", dpi=300)


def controlled_accuracy(root, destination, plt):
    rows, pairs, depth_pairs = [], [], []
    for directory, summary in load_runs(root):
        path = directory / "shortcut_controls.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        for name, field in (("Adaptive decoys", "decoy_depth_accuracy"), ("Two-chain decoys", "two_chain_decoy_depth_accuracy"),
                            ("All counterfactual queries", "all_queries"), ("Original shortcut-inconsistent", "shortcut_inconsistent"),
                            ("Counterfactual shortcut-inconsistent", "all_queries_shortcut_inconsistent")):
            for depth, entry in report[field]["accuracy_by_depth"].items():
                rows.append({"run": directory.name, "experiment": summary["experiment"], "condition": summary["condition"],
                             "seed": summary["seed"], "evaluation": name, "depth": int(depth), **entry})
        pairs.append({"run": directory.name, "experiment": summary["experiment"], "condition": summary["condition"],
                      "seed": summary["seed"], **{key: value for key, value in report["query_sensitivity"].items() if key != "by_maximum_pair_depth"}})
        for depth, entry in report["query_sensitivity"].get("by_maximum_pair_depth", {}).items():
            depth_pairs.append({"run": directory.name, "experiment": summary["experiment"], "condition": summary["condition"],
                                "seed": summary["seed"], "maximum_pair_depth": int(depth), **entry})
    write_csv(destination / "controlled_accuracy_by_run.csv", rows)
    write_csv(destination / "query_pair_correctness.csv", pairs)
    write_csv(destination / "query_pair_correctness_by_depth.csv", depth_pairs)
    if not rows:
        return rows
    averaged = aggregate(rows, ("experiment", "condition", "evaluation", "depth"))
    write_csv(destination / "controlled_accuracy_aggregate.csv", averaged)
    figure, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharey=True, constrained_layout=True)
    for row, experiment in enumerate(("A", "B")):
        for column, evaluation in enumerate(("Adaptive decoys", "Two-chain decoys", "All counterfactual queries")):
            axis = axes[row, column]
            for condition, color in COLORS.items():
                selected = sorted((entry for entry in averaged if entry["experiment"] == experiment and entry["condition"] == condition
                                   and entry["evaluation"] == evaluation and entry["depth"] <= 8), key=lambda entry: entry["depth"])
                if selected:
                    x = np.array([entry["depth"] for entry in selected])
                    y = np.array([entry["mean"] for entry in selected])
                    sd = np.array([entry["sample_sd"] or 0 for entry in selected])
                    axis.plot(x, y, marker="o", color=color, label=LABELS[condition])
                    axis.fill_between(x, np.maximum(0, y - sd), np.minimum(1, y + sd), color=color, alpha=0.15)
            if evaluation == "Two-chain decoys":
                axis.axhline(0.5, linestyle=":", color="0.4", label="Query-blind ceiling")
            elif evaluation == "Adaptive decoys":
                axis.plot(range(1, 9), [1 / max(2, min(4, 16 // depth)) for depth in range(1, 9)], linestyle=":", color="0.4", label="Query-blind ceiling")
            axis.set(title=f"{experiment} · {evaluation}", xlabel="Query lookup depth", xticks=range(1, 9), ylim=(0, 1.02))
        axes[row, 0].set_ylabel("Final-answer accuracy")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    labels[-1] = "Query-blind ceiling (decoys)"
    figure.legend(handles, labels, fontsize=8, loc="outside lower center", ncol=4)
    save_figure(figure, destination, "controlled_depth_generalization")
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharey=True, constrained_layout=True)
    for row, experiment in enumerate(("A", "B")):
        for column, evaluation in enumerate(("Original shortcut-inconsistent", "Counterfactual shortcut-inconsistent")):
            axis = axes[row, column]
            for condition, color in COLORS.items():
                selected = sorted((entry for entry in averaged if entry["experiment"] == experiment and entry["condition"] == condition
                                   and entry["evaluation"] == evaluation and entry["depth"] <= 8), key=lambda entry: entry["depth"])
                if selected:
                    x = [entry["depth"] for entry in selected]
                    y = [entry["mean"] for entry in selected]
                    error = [entry["sample_sd"] or 0 for entry in selected]
                    axis.errorbar(x, y, yerr=error, marker="o", color=color, capsize=2, label=LABELS[condition])
            axis.set(title=f"{experiment} · {evaluation}", xlabel="Query lookup depth", xticks=range(1, 9), ylim=(0, 1.02))
        axes[row, 0].set_ylabel("Accuracy on the indicated stratum")
        axes[row, 1].legend(fontsize=8)
    save_figure(figure, destination, "shortcut_inconsistent_accuracy")
    plt.close(figure)
    return rows


def composition_accuracy(root, destination, plt):
    rows = []
    for directory, summary in load_runs(root):
        path = directory / "composition_test.json"
        if not path.exists():
            continue
        results = json.loads(path.read_text())
        manifest = json.loads((root / "data" / f"seed{summary['seed']}" / f"composition_{summary['experiment']}" / "manifest.json").read_text())
        for group, metrics in results["groups"].items():
            divergences = (manifest["conditional_same_generator_null"]["comparisons"][0] if group == "same_generator_null"
                           else manifest["groups"][group]["divergences"])
            rows.append({"run": directory.name, "experiment": summary["experiment"], "condition": summary["condition"], "seed": summary["seed"],
                         "group": group, "accuracy": metrics["accuracy"], "count": metrics["count"],
                         **{f"divergence_{name}": values["divergence"] for name, values in divergences.items()},
                         "pair_null_median": manifest["conditional_same_generator_null"]["features"]["path2"]["median"]})
    write_csv(destination / "composition_accuracy_by_run.csv", rows)
    if not rows:
        return rows
    groups = defaultdict(list)
    for entry in rows:
        groups[(entry["experiment"], entry["condition"], entry["group"])].append(entry)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, constrained_layout=True)
    markers = {"familiar_pairs": "o", "mixed_pairs": "s", "novel_pairs": "^", "same_generator_null": "x"}
    for axis, experiment in zip(axes, ("A", "B"), strict=True):
        for (current, condition, group), entries in groups.items():
            if current != experiment:
                continue
            x = [entry["divergence_path2"] for entry in entries]
            y = [entry["accuracy"] for entry in entries]
            axis.errorbar(np.mean(x), np.mean(y), xerr=np.std(x, ddof=1) if len(x) > 1 else 0,
                          yerr=np.std(y, ddof=1) if len(y) > 1 else 0, color=COLORS[condition], marker=markers[group],
                          linestyle="none", capsize=2, markersize=7)
        axis.set(title=f"{experiment} · matched depth 3", xlabel="Named query-path pair divergence (α = 0.1)", xlim=(0, 1.03), ylim=(0, 1.03))
    axes[0].set_ylabel("Final-answer accuracy")
    from matplotlib.lines import Line2D
    condition_handles = [Line2D([0], [0], color=color, label=LABELS[name]) for name, color in COLORS.items()]
    group_handles = [Line2D([0], [0], color="0.3", marker=marker, linestyle="none", label=group.replace("_", " ")) for group, marker in markers.items()]
    axes[1].legend(handles=condition_handles + group_handles, fontsize=8, loc="lower left")
    save_figure(figure, destination, "accuracy_vs_compound_divergence")
    plt.close(figure)
    return rows


def paired_differences(root, destination):
    rows = []
    grouped = defaultdict(dict)
    distributions = defaultdict(dict)
    for directory, summary in load_runs(root):
        path = directory / "test.json"
        if path.exists():
            for depth, entry in json.loads(path.read_text())["metrics"]["accuracy_by_depth"].items():
                grouped[(summary["experiment"], summary["seed"], int(depth))][summary["condition"]] = entry["accuracy"]
                distributions[(summary["condition"], summary["seed"], int(depth))][summary["experiment"]] = entry["accuracy"]
    for (experiment, seed, depth), entries in grouped.items():
        for left, right in (("intermediate", "final"), ("intermediate", "repeated"), ("repeated", "final")):
            if left in entries and right in entries:
                rows.append({"experiment": experiment, "seed": seed, "depth": depth, "contrast": f"{left}_minus_{right}", "difference": entries[left] - entries[right]})
    write_csv(destination / "paired_condition_differences.csv", rows)
    write_csv(destination / "paired_condition_differences_aggregate.csv", aggregate(rows, ("experiment", "depth", "contrast"), "difference"))
    distribution_rows = [{"condition": condition, "seed": seed, "depth": depth, "contrast": "B_minus_A", "difference": entries["B"] - entries["A"]}
                         for (condition, seed, depth), entries in distributions.items() if "A" in entries and "B" in entries]
    write_csv(destination / "paired_training_distribution_differences.csv", distribution_rows)
    write_csv(destination / "paired_training_distribution_differences_aggregate.csv", aggregate(distribution_rows, ("condition", "depth", "contrast"), "difference"))


def divergence_controls(root, destination, plt):
    rows = []
    for directory in sorted((root / "data").glob("seed*")):
        for experiment in ("A", "B"):
            path = directory / f"composition_{experiment}" / "manifest.json"
            if not path.exists():
                continue
            manifest = json.loads(path.read_text())
            for group, entry in manifest["groups"].items():
                for reference, field in (("all_training_depths", "divergences"), ("depth3_training_only", "matched_depth3_train_divergences")):
                    for feature, values in entry[field].items():
                        rows.append({"seed": directory.name, "experiment": experiment, "group": group, "reference": reference,
                                     "feature": feature, **values,
                                     "same_generator_null_median": manifest["conditional_same_generator_null"]["features"][feature]["median"]
                                         if reference == "all_training_depths" else None})
    write_csv(destination / "composition_divergences.csv", rows)
    if not rows:
        return
    figure, axes = plt.subplots(2, 5, figsize=(15, 6), constrained_layout=True)
    features = (("symbols_context", "Context symbols"), ("bindings_context", "Single bindings"), ("path2", "Named query pairs"),
                ("context_path2", "All-context pairs"), ("structural_path2", "Local structure pairs"))
    group_names = ("familiar_pairs", "mixed_pairs", "novel_pairs")
    for row, experiment in enumerate(("A", "B")):
        for column, (feature, label) in enumerate(features):
            axis = axes[row, column]
            selected = [entry for entry in rows if entry["experiment"] == experiment and entry["feature"] == feature and entry["reference"] == "all_training_depths"]
            y = [[entry["divergence"] for entry in selected if entry["group"] == group] for group in group_names]
            means = [np.mean(values) for values in y]
            deviations = [np.std(values, ddof=1) if len(values) > 1 else 0 for values in y]
            axis.errorbar(range(3), means, yerr=deviations, marker="o", color="#0072B2", capsize=2)
            if selected:
                axis.axhline(np.mean([entry["same_generator_null_median"] for entry in selected]), color="0.4", linestyle=":", label="Same-generator null")
            axis.set(title=f"{experiment} · {label}", xticks=range(3), xticklabels=["Familiar", "Mixed", "Novel"],
                     ylabel="Empirical divergence", ylim=(0, max(.01, max(means) + max(deviations) + .01)))
            axis.tick_params(axis="x", rotation=20)
    axes[0, 0].legend(fontsize=7)
    save_figure(figure, destination, "composition_divergence_controls")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/study_table"))
    root = parser.parse_args().root
    destination = root / "analysis"
    destination.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    controlled_accuracy(root, destination, plt)
    composition_accuracy(root, destination, plt)
    divergence_controls(root, destination, plt)
    paired_differences(root, destination)
    print(f"Saved controlled figures in {destination}")


if __name__ == "__main__":
    main()
