"""Evaluate frozen one-seed sensitivity models without further tuning."""

import argparse
import json
from pathlib import Path

import torch

from .data import DatasetConfig
from .experiment_data import EncodedRecords, read_records
from .experiments import head_configs
from .feedback_diagnostics import evaluate_feedback
from .models.transformer import BindingTransformer, TransformerConfig
from .loss_sensitivity import sensitivity_batch
from .study_figures import save_figure
from .study_report import COLORS, LABELS, write_csv
from .training.runner import seed_everything


def summarize(root):
    seed = 11
    directory = root / "data" / f"seed{seed}"
    manifest = json.loads((directory / "manifest.json").read_text())
    datasets = {}
    for name, path in (("original", directory / manifest["splits"]["test"]["file"]),
                       ("two_chain_decoys", directory / "shortcut_controls" / "two_chain_decoys.jsonl.gz")):
        config = DatasetConfig.from_dict(manifest["splits"]["test"]["config"])
        datasets[name] = EncodedRecords(read_records(path), config, representation="binding_pairs")
    rows, histories = [], []
    variants = {"primary": root, **{variant: root.parent / f"{root.name}_{variant}"
                for variant in ("early_mask", "termination_mask", "weak_auxiliary")}}
    for variant, source in variants.items():
        for path in sorted((source / "runs").glob(f"*_seed{seed}/summary.json")):
            summary = json.loads(path.read_text())
            run_directory = path.parent
            state = torch.load(run_directory / "last.pt", map_location="cpu", weights_only=False)
            result_path = run_directory / "sensitivity_test.json"
            if result_path.exists() and json.loads(result_path.read_text())["step"] == state["counters"]["step"]:
                results = json.loads(result_path.read_text())
            else:
                model = BindingTransformer(len(datasets["original"].tokenizer.tokens), TransformerConfig(**state["config"]["model"]), head_configs()).cuda().eval()
                model.load_state_dict(state["model"])
                def batches(dataset):
                    for start in range(0, len(dataset), 32):
                        yield sensitivity_batch(dataset, list(range(start, min(start + 32, len(dataset)))), summary["condition"], variant)
                results = {"step": state["counters"]["step"], "variant": variant,
                           "auxiliary_target_definition": "condition-specific absorbing labels with sensitivity masks; intermediate auxiliary targets beyond depth 3 ignored; final-only unused auxiliaries are terminal-answer diagnostics",
                           "datasets": {name: evaluate_feedback(model, batches(dataset), "cuda") for name, dataset in datasets.items()}}
                result_path.write_text(json.dumps(results, indent=2))
            for evaluation, metrics in results["datasets"].items():
                for stratum, field in (("all", "accuracy_by_depth"), ("shortcut_inconsistent", "shortcut_inconsistent_by_depth")):
                    for depth, entry in metrics[field].items():
                        rows.append({"variant": variant, "run": run_directory.name, "experiment": summary["experiment"],
                                     "condition": summary["condition"], "seed": seed, "steps": summary["step"],
                                     "evaluation": evaluation, "stratum": stratum, "depth": int(depth), **entry})
            for line in (run_directory / "metrics.jsonl").read_text().splitlines():
                event = json.loads(line)
                if event["event"] == "validation":
                    histories.append({"variant": variant, "experiment": summary["experiment"], "condition": summary["condition"],
                                      "step": event["step"], "accuracy": event["accuracy_by_depth"]["3"]["accuracy"]})
            print(f"SENSITIVITY EVALUATED {variant} {run_directory.name}", flush=True)
    destination = root / "analysis"
    write_csv(destination / "sensitivity_accuracy_by_run.csv", rows)
    write_csv(destination / "sensitivity_validation_curves.csv", histories)
    return rows, histories


def figures(root, rows, histories):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharey=True, constrained_layout=True)
    styles = {"primary": "-", "early_mask": "--", "termination_mask": ":", "weak_auxiliary": "-."}
    for row, experiment in enumerate(("A", "B")):
        for column, condition in enumerate(("repeated", "intermediate")):
            axis = axes[row, column]
            for variant, style in styles.items():
                selected = sorted((event for event in histories if event["experiment"] == experiment and event["condition"] == condition and event["variant"] == variant),
                                  key=lambda event: event["step"])
                if selected:
                    axis.plot([event["step"] for event in selected], [event["accuracy"] for event in selected], linestyle=style,
                              color=COLORS[condition], label=variant.replace("_", " "))
            final = sorted((event for event in histories if event["experiment"] == experiment and event["condition"] == "final"), key=lambda event: event["step"])
            axis.plot([event["step"] for event in final], [event["accuracy"] for event in final], color=COLORS["final"], alpha=.7, label="Final only reference")
            axis.set(title=f"{experiment} · {LABELS[condition]} · seed 11", xlabel="Optimization steps", ylim=(0, 1.02))
            axis.legend(fontsize=8)
        axes[row, 0].set_ylabel("Depth-three validation accuracy")
    save_figure(figure, root / "analysis", "loss_sensitivity_learning")
    plt.close(figure)
    figure, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharey=True, constrained_layout=True)
    for row, experiment in enumerate(("A", "B")):
        for column, evaluation in enumerate(("original", "two_chain_decoys")):
            axis = axes[row, column]
            for condition, color in COLORS.items():
                for variant, style in styles.items():
                    selected = sorted((entry for entry in rows if entry["experiment"] == experiment and entry["condition"] == condition
                        and entry["variant"] == variant and entry["evaluation"] == evaluation and entry["stratum"] == "all"), key=lambda entry: entry["depth"])
                    if selected:
                        axis.plot([entry["depth"] for entry in selected], [entry["accuracy"] for entry in selected], color=color, linestyle=style,
                                  label=f"{LABELS[condition]} · {variant.replace('_', ' ')}")
            axis.set(title=f"{experiment} · {evaluation.replace('_', ' ')} · seed 11", xlabel="Query lookup depth", xticks=range(1, 9), ylim=(0, 1.02))
            if evaluation == "two_chain_decoys":
                axis.axhline(.5, linestyle=":", color="0.5")
        axes[row, 0].set_ylabel("Final-answer test accuracy")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", fontsize=7, ncol=4)
    save_figure(figure, root / "analysis", "loss_sensitivity_generalization")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/study_table"))
    root = parser.parse_args().root
    seed_everything(1234, True)
    torch.set_num_threads(4)
    rows, histories = summarize(root)
    figures(root, rows, histories)


if __name__ == "__main__":
    main()
