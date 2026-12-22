"""Render frozen exploratory diagnostics, retaining counts and control labels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .study_figures import aggregate, load_runs, save_figure
from .study_report import COLORS, LABELS, write_csv


def heatmaps(rows, destination, plt, name, value, row_key, column_key, row_values, column_values,
             label, lower=0, upper=1, cmap="viridis"):
    figure, axes = plt.subplots(2, 3, figsize=(14, 7.2) if row_key == "site" else (11, 5.8), constrained_layout=True)
    for erow, experiment in enumerate(("A", "B")):
        for ccol, condition in enumerate(COLORS):
            axis = axes[erow, ccol]
            matrix = np.full((len(row_values), len(column_values)), np.nan)
            for row in rows:
                if row["experiment"] == experiment and row["condition"] == condition:
                    matrix[row_values.index(row[row_key]), column_values.index(row[column_key])] = row[value]
            rendered = axis.imshow(matrix, vmin=lower, vmax=upper, cmap=cmap, aspect="auto")
            title = f"{experiment} · {LABELS[condition]}"
            if row_key == "site":
                entries = [entry for entry in rows if entry["experiment"] == experiment and entry["condition"] == condition]
                if entries:
                    seeds = min(entry["n_seeds"] for entry in entries)
                    smallest = min(entry["minimum_count_per_seed"] for entry in entries)
                    largest = max(entry["maximum_count_per_seed"] for entry in entries)
                    title += f"\n{seeds} contributing seed{'s' if seeds != 1 else ''}; {smallest}–{largest} pairs/seed"
                else:
                    title += "\nNo common correct pairs"
            axis.set(title=title, xticks=range(len(column_values)),
                     xticklabels=column_values, yticks=range(len(row_values)),
                     yticklabels=[str(value).replace("_binding", "").replace("_", " ") for value in row_values],
                     xlabel=column_key.replace("_", " "), ylabel=row_key.replace("_", " "))
            if matrix.size <= 15:
                for index, entry in np.ndenumerate(matrix):
                    if np.isfinite(entry):
                        color = rendered.cmap(rendered.norm(entry))
                        luminance = .299 * color[0] + .587 * color[1] + .114 * color[2]
                        axis.text(index[1], index[0], f"{entry:.2f}", ha="center", va="center",
                                  color="white" if luminance < .6 else "black", fontsize=8)
    figure.colorbar(rendered, ax=axes, label=label, shrink=.8)
    save_figure(figure, destination, name)
    plt.close(figure)


def probe_figures(root, destination, plt):
    rows = []
    for directory, summary in load_runs(root):
        for family, filename in (("trained", "probes.json"), ("initial", "probes_initial.json")):
            path = directory / "mechanistic" / filename
            if path.exists():
                for row in json.loads(path.read_text()):
                    rows.append({"run": directory.name, "experiment": summary["experiment"], "condition": summary["condition"],
                                 "seed": summary["seed"], "model_state": family, **row})
    write_csv(destination / "probes_by_run.csv", rows)
    if not rows:
        return
    means = aggregate(rows, ("experiment", "condition", "model_state", "location", "layer", "dereference_target", "label_shuffle_control"), "validation_accuracy")
    write_csv(destination / "probes_aggregate.csv", means)
    for family in ("trained", "initial"):
        selected = [row for row in means if row["model_state"] == family and row["location"] == "CLS" and not row["label_shuffle_control"]]
        heatmaps(selected, destination, plt, f"probes_{family}_CLS", "mean", "layer", "dereference_target", [1, 2, 3], [1, 2, 3],
                 "Held-out probe accuracy (seed mean)")
    shuffled = [row for row in means if row["model_state"] == "trained" and row["location"] == "CLS" and row["label_shuffle_control"]]
    heatmaps(shuffled, destination, plt, "probes_shuffled_labels", "mean", "layer", "dereference_target", [1, 2, 3], [1, 2, 3],
             "Held-out label-shuffle control accuracy")


def ablation_figures(root, destination, plt):
    rows = []
    for directory, summary in load_runs(root):
        for intervention, filename in (("zero", "ablations.json"), ("mean", "ablations_mean.json")):
            path = directory / "mechanistic" / filename
            if path.exists():
                report = json.loads(path.read_text())
                for row in report["head_interventions"]:
                    rows.append({"run": directory.name, "experiment": summary["experiment"], "condition": summary["condition"],
                                 "seed": summary["seed"], "intervention": intervention, **{key: value for key, value in row.items() if not isinstance(value, dict)}})
    write_csv(destination / "head_ablations_by_run.csv", rows)
    if not rows:
        return
    means = aggregate(rows, ("experiment", "condition", "intervention", "layer", "head"), "accuracy_drop")
    write_csv(destination / "head_ablations_aggregate.csv", means)
    for intervention in ("zero", "mean"):
        heatmaps([row for row in means if row["intervention"] == intervention], destination, plt, f"head_ablation_{intervention}",
                 "mean", "layer", "head", [1, 2, 3], [1, 2, 3, 4], "Accuracy drop (seed mean)", -.2, 1, "coolwarm")


def patching_figures(root, destination, plt):
    rows = []
    families = (("terminal", "patching.json"), ("query_denoise", "patching_query_denoise.json"), ("query_noise", "patching_query_noise.json"))
    eligible_sets = defaultdict(list)
    for directory, summary in load_runs(root):
        for family, filename in families:
            path = directory / "mechanistic" / filename
            if path.exists():
                report = json.loads(path.read_text())
                eligible_sets[summary["experiment"], summary["seed"], family].append({row["example"] for row in report["baseline_pairs"]
                    if row["both_predictions_correct"] and row["clean_logit_difference"] - row["corrupt_logit_difference"] > 1e-4})
    common_eligible = {key: set.intersection(*sets) for key, sets in eligible_sets.items() if len(sets) == 3}
    for directory, summary in load_runs(root):
        for family, filename in families:
            path = directory / "mechanistic" / filename
            if not path.exists():
                continue
            report = json.loads(path.read_text())
            baseline = {row["example"]: row for row in report["baseline_pairs"]}
            grouped = defaultdict(list)
            for row in report["interventions"]:
                grouped[row["layer"], row["site"]].append(row)
            for (layer, site), entries in grouped.items():
                for subset in ("all_pairs", "both_correct_positive_gap", "all_conditions_correct_common_pairs"):
                    common = common_eligible.get((summary["experiment"], summary["seed"], family), set())
                    selected = [row for row in entries if subset == "all_pairs" or
                                (subset == "all_conditions_correct_common_pairs" and row["example"] in common) or
                                (subset == "both_correct_positive_gap" and baseline[row["example"]]["both_predictions_correct"]
                                and baseline[row["example"]]["clean_logit_difference"] - baseline[row["example"]]["corrupt_logit_difference"] > 1e-4)]
                    numerator = sum(row["patched_logit_difference"] - baseline[row["example"]]["corrupt_logit_difference"] for row in selected)
                    denominator = sum(baseline[row["example"]]["clean_logit_difference"] - baseline[row["example"]]["corrupt_logit_difference"] for row in selected)
                    rows.append({"run": directory.name, "experiment": summary["experiment"], "condition": summary["condition"],
                        "seed": summary["seed"], "intervention": family, "layer": layer, "site": site, "subset": subset,
                        "count": len(selected), "available_pairs": len(entries),
                        "mean_logit_difference_change": numerator / len(selected) if selected else None,
                        "mean_clean_corrupt_gap": denominator / len(selected) if selected else None,
                        "restored_fraction": numerator / denominator if denominator > 1e-4 else None,
                        "clean_answer_prediction_fraction": np.mean([row["clean_answer_prediction"] for row in selected]).item() if selected else None})
    write_csv(destination / "patching_by_run.csv", rows)
    valid = [row for row in rows if row["subset"] == "all_conditions_correct_common_pairs" and row["restored_fraction"] is not None]
    if not valid:
        return
    means = aggregate(valid, ("experiment", "condition", "intervention", "layer", "site"), "restored_fraction")
    write_csv(destination / "patching_aggregate.csv", means)
    for family in ("terminal", "query_denoise", "query_noise"):
        sites = (["query_hop1_binding", "query_hop2_binding", "query_hop3_binding"] if family == "terminal" else
                 ["original_hop1_binding", "original_hop2_binding", "original_hop3_binding",
                  "counterfactual_hop1_binding", "counterfactual_hop2_binding", "counterfactual_hop3_binding"])
        sites += ["random_token", "unrelated_CLS", "sham", "CLS", "all_tokens"]
        heatmaps([row for row in means if row["intervention"] == family and row["site"] in sites], destination, plt,
                 f"patching_{family}", "mean", "site", "layer", sites, [1, 2, 3],
                 "Source-preference transfer (common correct pairs; seed mean)", -1, 1, "coolwarm")


def attention_figures(root, destination, plt):
    for experiment in ("A", "B"):
        for family in ("trained", "initial", "query_difference"):
            figure, axes = plt.subplots(3, 3, figsize=(14, 7), constrained_layout=True)
            plotted = False
            for row, condition in enumerate(COLORS):
                directory = root / "runs" / f"{experiment}_{condition}_seed11" / "mechanistic"
                name = {"trained": "attention.npz", "initial": "attention_initial.npz", "query_difference": "attention_query_pair.npz"}[family]
                if not (directory / name).exists():
                    continue
                stored = np.load(directory / name)
                weights = stored["clean"] - stored["counterfactual"] if family == "query_difference" else stored["weights"]
                if family == "query_difference":
                    example = json.loads((directory / "attention_query_pair.json").read_text())["clean"]
                else:
                    example = json.loads((directory / "attention_example.json").read_text())
                labels = [f"Q:{example['query']}"] + [f"{binding['variable']}:{binding['target']}" for binding in example["bindings"]]
                for layer in range(3):
                    axis = axes[row, layer]
                    matrix = weights[layer, 0, :, 0, :]
                    rendered = axis.imshow(matrix, vmin=-1 if family == "query_difference" else 0, vmax=1,
                                           cmap="coolwarm" if family == "query_difference" else "viridis", aspect="auto")
                    axis.set(title=f"{LABELS[condition]} · layer {layer + 1}", yticks=range(4), yticklabels=range(1, 5),
                             ylabel="Attention head", xticks=range(len(labels)), xticklabels=labels)
                    axis.tick_params(axis="x", rotation=90, labelsize=6)
                    path_variables = {step["variable"] for step in example["trajectory"]}
                    for index, binding in enumerate(example["bindings"], start=1):
                        if binding["variable"] in path_variables:
                            axis.axvline(index, color="red", alpha=.35, linewidth=1)
                    plotted = True
            if plotted:
                figure.colorbar(rendered, ax=axes, shrink=.7, label="CLS attention difference" if family == "query_difference" else "CLS outgoing attention")
                save_figure(figure, destination, f"attention_{experiment}_{family}_seed11")
            plt.close(figure)


def reuse_figures(root, destination, plt):
    rows = []
    for directory, summary in load_runs(root):
        for path in (directory / "mechanistic").glob("state_interchange_layer*.json"):
            report = json.loads(path.read_text())
            for subset in ("all_pairs", "all_originally_correct_subset"):
                entry = report[subset]
                for measure, value in entry.items():
                    if measure != "count" and value is not None:
                        rows.append({"run": directory.name, "experiment": summary["experiment"], "condition": summary["condition"],
                                     "seed": summary["seed"], "layer": report["layer"], "subset": subset,
                                     "measure": measure, "accuracy": value, "count": entry.get("count", report["count"])})
    write_csv(destination / "state_interchange_by_run.csv", rows)
    if not rows:
        return
    means = aggregate(rows, ("experiment", "condition", "layer", "subset", "measure"))
    write_csv(destination / "state_interchange_aggregate.csv", means)
    figure, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True, constrained_layout=True)
    measures = {"same_state_recipient_answer_correct": "Same-state: recipient answer", "changed_state_recipient_answer_correct": "Changed-state: recipient answer",
                "changed_state_copies_donor_answer": "Changed-state: donor answer"}
    for row, experiment in enumerate(("A", "B")):
        for column, (measure, label) in enumerate(measures.items()):
            axis = axes[row, column]
            for condition, color in COLORS.items():
                selected = sorted((entry for entry in means if entry["experiment"] == experiment and entry["condition"] == condition and
                    entry["measure"] == measure and entry["subset"] == "all_pairs"), key=lambda entry: entry["layer"])
                axis.errorbar([entry["layer"] for entry in selected], [entry["mean"] for entry in selected],
                    yerr=[entry["sample_sd"] or 0 for entry in selected], color=color, marker="o", label=LABELS[condition], capsize=2)
            axis.set(title=f"{experiment} · {label}", xlabel="Patched layer", xticks=[1, 2], ylim=(0, 1.02))
        axes[row, 0].set_ylabel("Fraction of selected recipient cases")
    axes[0, 2].legend(fontsize=8)
    save_figure(figure, destination, "state_interchange")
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
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    probe_figures(root, destination, plt)
    ablation_figures(root, destination, plt)
    patching_figures(root, destination, plt)
    attention_figures(root, destination, plt)
    reuse_figures(root, destination, plt)
    print(f"Saved exploratory diagnostic figures in {destination}")


if __name__ == "__main__":
    main()
