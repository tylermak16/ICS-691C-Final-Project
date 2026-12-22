"""Read frozen artifacts and produce machine-readable summaries and figures."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .experiment_data import read_records


COLORS = {"final": "#0072B2", "repeated": "#D55E00", "intermediate": "#009E73"}
LABELS = {"final": "Final only", "repeated": "Repeated final", "intermediate": "Intermediate"}


def baselines(training, testing):
    prior = Counter(record["answer"] for record in training)
    majority = sorted(prior, key=lambda value: (-prior[value], value))[0]
    groups = defaultdict(list)
    for record in testing:
        groups[record["chain_length"]].append(record)
    result = {}
    for depth, records in groups.items():
        mode_correct = basin_correct = deepest_correct = bounded_correct = context_chance = 0.0
        inconsistent = 0
        for record in records:
            terminal_counts = Counter(binding["target"] for binding in record["bindings"] if binding["kind"] == "terminal")
            table = {binding["variable"]: binding for binding in record["bindings"]}
            basin = Counter()
            deepest = Counter()
            bounded = Counter()
            for binding in record["bindings"]:
                lookups = 1
                while binding["kind"] == "reference":
                    lookups += 1
                    binding = table[binding["target"]]
                basin[binding["target"]] += 1
                deepest[binding["target"]] = max(deepest[binding["target"]], lookups)
                if lookups <= 3:
                    bounded[binding["target"]] += 1
            def tied_values(scores):
                return {value for value, score in scores.items() if score == max(scores.values())}
            def fractional(scores):
                choices = tied_values(scores)
                return int(record["answer"] in choices) / len(choices)
            mode_correct += fractional(terminal_counts)
            basin_correct += fractional(basin)
            deepest_correct += fractional(deepest)
            bounded_correct += fractional(bounded)
            context_chance += 1 / len(terminal_counts)
            choices = tied_values(basin)
            inconsistent += not (len(choices) == 1 and record["answer"] in choices)
        result[str(depth)] = {
            "count": len(records), "uniform_all_80_classes": 1 / 80, "uniform_terminal_16_classes": 1 / 16,
            "training_majority": sum(record["answer"] == majority for record in records) / len(records),
            "training_majority_class": majority,
            "training_prior_random_expectation": sum(prior[record["answer"]] / len(training) for record in records) / len(records),
            "context_terminal_mode_ignores_query": mode_correct / len(records),
            "largest_attractor_basin_ignores_query": basin_correct / len(records),
            "deepest_path_ignores_query": deepest_correct / len(records),
            "up_to_three_lookup_basin_ignores_query": bounded_correct / len(records),
            "uniform_distinct_context_values_expectation": context_chance / len(records),
            "not_unique_largest_basin_count": inconsistent,
        }
    return result


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def mean_sd(values):
    return {"mean": float(np.mean(values)), "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None, "n_seeds": len(values)}


def estimated_flops(examples, supervised_heads, layers=3, tokens=68, dimension=64, ff=128, classes=80):
    # Dense matrix multiply estimate. Multiply-add counts as two FLOPs.
    forward_backbone = 2 * layers * (4 * tokens * dimension**2 + 2 * tokens**2 * dimension + 2 * tokens * dimension * ff)
    forward_head = 2 * dimension * classes
    return examples * (3 * forward_backbone + (3 + 2 * supervised_heads) * forward_head)


def summarize(root):
    rows, efficiency, resources, histories, summaries = [], [], [], {}, {}
    for path in sorted((root / "runs").glob("*/summary.json")):
        summary = json.loads(path.read_text())
        name = path.parent.name
        summaries[name] = summary
        history = [json.loads(line) for line in (path.parent / "metrics.jsonl").read_text().splitlines()]
        histories[name] = history
        training_events = [event for event in history if event["event"] == "train"]
        resources.append({"run": name, "experiment": summary["experiment"], "condition": summary["condition"], "seed": summary["seed"],
            **{key: summary.get(key) for key in ("step", "examples_processed", "train_seconds", "wall_seconds", "parameter_count", "peak_cuda_memory_bytes",
                "examples_per_second", "steps_per_second", "end_to_end_examples_per_second")},
            "sequence_length": summary.get("sequence_length", 68),
            "estimated_dense_training_flops": estimated_flops(summary["examples_processed"], 1 if summary["condition"] == "final" else 3,
                                                               tokens=summary.get("sequence_length", 68)),
            "fraction_logged_steps_gradient_clipped": np.mean([event["gradient_clipped"] for event in training_events if "gradient_clipped" in event]).item()
                if any("gradient_clipped" in event for event in training_events) else None,
            "mean_sampled_gpu_utilization_percent": np.mean([event["gpu_utilization_percent"] for event in training_events if "gpu_utilization_percent" in event]).item()
                if any("gpu_utilization_percent" in event for event in training_events) else None})
        for stratum, field in (("ordinary_depth3", "accuracy_by_depth"), ("shortcut_inconsistent_depth3", "shortcut_inconsistent_by_depth")):
            observed = [record for record in history if record["event"] == "validation"
                        and record.get(field, {}).get("3", {}).get("accuracy") is not None]
            for threshold in (0.25, 0.5, 0.75, 0.9, 0.95):
                hits = [record for record in observed if record[field]["3"]["accuracy"] >= threshold]
                hit = hits[0] if hits else {}
                efficiency.append({"run": name, "experiment": summary["experiment"], "condition": summary["condition"],
                    "seed": summary["seed"], "stratum": stratum, "depth3_threshold": threshold, "reached": bool(hits),
                    "status": "reached" if hits else ("not_reached" if observed else "not_logged"),
                    "observation_start_step": observed[0]["step"] if observed else None,
                    **{key: hit.get(key) for key in ("step", "examples_processed", "train_seconds", "wall_seconds")},
                    "censoring_step": summary["step"], "criterion": "first observed validation crossing; unsustained"})
        test_path = path.parent / "test.json"
        if not test_path.exists():
            continue
        test = json.loads(test_path.read_text())
        if test["step"] != summary["step"]:
            raise ValueError("test checkpoint step does not match final summary")
        for depth, entry in test["metrics"]["accuracy_by_depth"].items():
            rows.append({"run": name, "experiment": summary["experiment"], "condition": summary["condition"],
                "seed": summary["seed"], "depth": int(depth), **entry,
                "steps": summary["step"], "examples_processed": summary["examples_processed"],
                "active_train_seconds": summary["train_seconds"], "wall_train_seconds": summary["wall_seconds"],
                "estimated_dense_training_flops": estimated_flops(summary["examples_processed"], 1 if summary["condition"] == "final" else 3,
                                                                    tokens=summary.get("sequence_length", 68))})
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["experiment"], row["condition"], row["depth"])].append(row["accuracy"])
    aggregate = [{"experiment": key[0], "condition": key[1], "depth": key[2], **mean_sd(values)} for key, values in sorted(grouped.items())]
    destination = root / "analysis"
    destination.mkdir(exist_ok=True)
    write_csv(destination / "accuracy_by_run.csv", rows)
    write_csv(destination / "accuracy_aggregate.csv", aggregate)
    write_csv(destination / "efficiency_thresholds.csv", efficiency)
    threshold_groups = defaultdict(list)
    for row in efficiency:
        threshold_groups[row["experiment"], row["condition"], row["stratum"], row["depth3_threshold"]].append(row)
    threshold_aggregate = []
    for (experiment, condition, stratum, threshold), entries in threshold_groups.items():
        reached = [entry for entry in entries if entry["reached"]]
        row = {"experiment": experiment, "condition": condition, "stratum": stratum, "threshold": threshold,
               "n_seeds": len(entries), "n_reached": len(reached), "all_seeds_reached": len(reached) == len(entries),
               "censoring_step": max(entry["censoring_step"] for entry in entries)}
        for measure in ("step", "examples_processed", "train_seconds", "wall_seconds"):
            values = [entry[measure] for entry in reached]
            result = mean_sd(values) if len(reached) == len(entries) else {"mean": None, "sample_sd": None}
            row.update({f"{measure}_{key}": result[key] for key in ("mean", "sample_sd")})
        threshold_aggregate.append(row)
    write_csv(destination / "efficiency_thresholds_aggregate.csv", threshold_aggregate)
    write_csv(destination / "resources_by_run.csv", resources)
    configurations = []
    for name in summaries:
        run_directory = root / "runs" / name
        import torch
        state = torch.load(run_directory / "last.pt", map_location="cpu", weights_only=False)
        config = state["config"]
        configurations.append({"run": name, "experiment": config["experiment"], "condition": config["condition"],
            "initialization_sha256": config["initialization_sha256"],
            **{f"model_{key}": value for key, value in config["model"].items()},
            **{f"training_{key}": value for key, value in config["training"].items()},
            "losses": json.dumps(config["losses"], sort_keys=True), "train_split_sha256": config["train_split_sha256"],
            "validation_split_sha256": config["validation_split_sha256"], "output_vocabulary": json.dumps(config["output_vocabulary"])})
    write_csv(destination / "experimental_configurations.csv", configurations)
    (destination / "summaries.json").write_text(json.dumps(summaries, indent=2))
    baseline_results = {}
    for directory in sorted((root / "data").glob("seed*")):
        manifest = json.loads((directory / "manifest.json").read_text())
        testing = read_records(directory / manifest["splits"]["test"]["file"])
        for experiment in ("A", "B"):
            training = read_records(directory / manifest["splits"][f"{experiment}_train"]["file"])
            baseline_results[f"{experiment}_{directory.name}"] = baselines(training, testing)
    (destination / "baselines.json").write_text(json.dumps(baseline_results, indent=2))
    figures(destination, aggregate, histories, summaries, baseline_results)
    return {"run_count": len(summaries), "evaluated_runs": len({row['run'] for row in rows}), "aggregate": aggregate}


def figures(destination, aggregate, histories, summaries, baseline_results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.dpi": 300})
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True, constrained_layout=True)
    for axis, experiment in zip(axes, ("A", "B"), strict=True):
        for condition, color in COLORS.items():
            selected = sorted((row for row in aggregate if row["experiment"] == experiment and row["condition"] == condition), key=lambda row: row["depth"])
            if not selected:
                continue
            x = np.array([row["depth"] for row in selected])
            y = np.array([row["mean"] for row in selected])
            sd = np.array([row["sample_sd"] or 0 for row in selected])
            axis.plot(x, y, color=color, marker="o", label=LABELS[condition])
            axis.fill_between(x, np.maximum(0, y - sd), np.minimum(1, y + sd), color=color, alpha=0.15)
            for name, summary in summaries.items():
                if summary["experiment"] == experiment and summary["condition"] == condition:
                    test_path = destination.parent / "runs" / name / "test.json"
                    if test_path.exists():
                        entries = json.loads(test_path.read_text())["metrics"]["accuracy_by_depth"]
                        axis.plot(range(1, 9), [entries[str(depth)]["accuracy"] for depth in range(1, 9)],
                                  color=color, linewidth=0.6, alpha=0.25)
        for key, label, style in (("uniform_distinct_context_values_expectation", "Context-restricted chance", ":"),
                                  ("context_terminal_mode_ignores_query", "Context value mode", "--"),
                                  ("largest_attractor_basin_ignores_query", "Largest basin", "-.")):
            relevant = [values for name, values in baseline_results.items() if name.startswith(experiment + "_")]
            if relevant:
                axis.plot(range(1, 9), [np.mean([values[str(depth)][key] for values in relevant]) for depth in range(1, 9)],
                          color="0.25" if key.startswith("largest") else "0.6", linestyle=style, linewidth=1, label=label)
        axis.axvspan(2.7 if experiment == "A" else 0.7, 3.3, color="0.7", alpha=0.1)
        axis.set(title=f"{experiment} · training depth {'3' if experiment == 'A' else '1–3'}", xlabel="Dereferencing depth", xticks=range(1, 9), ylim=(0, 1.02))
    axes[0].set_ylabel("Final-answer test accuracy")
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, fontsize=8, loc="outside lower center", ncol=3)
    for suffix in ("png", "pdf"):
        figure.savefig(destination / f"accuracy_vs_depth.{suffix}")
    plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharey=True, constrained_layout=True)
    loss_figure, loss_axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for row, experiment in enumerate(("A", "B")):
        for condition, color in COLORS.items():
            names = [name for name, summary in summaries.items() if summary["experiment"] == experiment and summary["condition"] == condition]
            if not names:
                continue
            grouped = defaultdict(list)
            for name in names:
                for event in histories[name]:
                    if event["event"] == "validation":
                        grouped[event["step"]].append(event)
            common = [(step, events) for step, events in sorted(grouped.items()) if len(events) == len(names)]
            means = np.array([np.mean([event["accuracy_by_depth"]["3"]["accuracy"] for event in events]) for _, events in common])
            deviations = np.array([np.std([event["accuracy_by_depth"]["3"]["accuracy"] for event in events], ddof=1) if len(events) > 1 else 0 for _, events in common])
            for column, key in enumerate(("step", "examples_processed", "wall_seconds")):
                x = [np.mean([event[key] for event in events]) for _, events in common]
                axes[row, column].plot(x, means, color=color, label=LABELS[condition])
                axes[row, column].fill_between(x, np.maximum(0, means - deviations), np.minimum(1, means + deviations), color=color, alpha=0.15)
            training_losses = []
            for name in names:
                losses = [event["loss_answer/answer/cross_entropy"] for event in histories[name] if event["event"] == "train"]
                training_losses.append(losses)
            length = min(map(len, training_losses))
            window = min(100, length)
            smoothed_seeds = np.array([np.convolve(losses[:length], np.ones(window) / window, mode="valid") for losses in training_losses])
            smooth = np.mean(smoothed_seeds, axis=0)
            smooth_sd = np.std(smoothed_seeds, axis=0, ddof=1) if len(training_losses) > 1 else np.zeros_like(smooth)
            loss_axes[row].plot(range(window, length + 1), smooth, color=color, label=f"{LABELS[condition]} · train")
            loss_axes[row].fill_between(range(window, length + 1), np.maximum(0, smooth - smooth_sd), smooth + smooth_sd, color=color, alpha=.1)
            validation_loss = np.array([np.mean([event["loss"] for event in events]) for _, events in common])
            validation_sd = np.array([np.std([event["loss"] for event in events], ddof=1) if len(events) > 1 else 0 for _, events in common])
            loss_axes[row].plot([step for step, _ in common], validation_loss,
                                color=color, linestyle="--", label=f"{LABELS[condition]} · validation")
            loss_axes[row].fill_between([step for step, _ in common], np.maximum(0, validation_loss - validation_sd), validation_loss + validation_sd, color=color, alpha=.08)
        for column, label in enumerate(("Optimization steps", "Training examples presented", "Mean elapsed training seconds")):
            axes[row, column].set(xlabel=label, ylim=(0, 1.02))
        from matplotlib.ticker import FuncFormatter
        axes[row, 1].xaxis.set_major_formatter(FuncFormatter(lambda value, _position: f"{value / 1000:g}k"))
        axes[row, 0].set_ylabel(f"{experiment} · depth-three validation accuracy")
        axes[row, 2].legend(fontsize=8)
        loss_axes[row].set(title=f"Experiment {experiment}", xlabel="Optimization steps", ylabel="Final-head cross-entropy")
        loss_axes[row].legend(fontsize=7)
    for suffix in ("png", "pdf"):
        figure.savefig(destination / f"learning_efficiency.{suffix}")
        loss_figure.savefig(destination / f"learning_losses.{suffix}")
    plt.close(figure)
    plt.close(loss_figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/study"))
    print(json.dumps(summarize(parser.parse_args().root), indent=2))


if __name__ == "__main__":
    main()
