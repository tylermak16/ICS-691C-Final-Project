"""Audit completed study artifacts before declaring the overnight work finished."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .experiments import CONDITIONS


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(root):
    checked = []
    def require(condition, message):
        if not condition:
            raise AssertionError(message)
        checked.append(message)
    for seed in (11, 22, 33):
        data_directory = root / "data" / f"seed{seed}"
        for experiment in ("A", "B"):
            composition_directory = data_directory / f"composition_{experiment}"
            composition = read_json(composition_directory / "manifest.json")
            for name, entry in composition["groups"].items():
                require(entry["count"] == 512, f"{seed}/{experiment}/{name}: 512 examples")
                require(hashlib.sha256((composition_directory / entry["file"]).read_bytes()).hexdigest() == entry["sha256"], f"{seed}/{experiment}/{name}: data checksum")
            for condition in CONDITIONS:
                name = f"{experiment}_{condition}_seed{seed}"
                directory = root / "runs" / name
                summary = read_json(directory / "summary.json")
                require(summary["step"] == 20000 and summary["examples_processed"] == 640000, f"{name}: common final budget")
                require(all((directory / filename).exists() for filename in ("last.pt", "step_5000.pt", "step_10000.pt", "metrics.jsonl", "gpu.jsonl")), f"{name}: resumable evidence and milestones")
                testing = read_json(directory / "test.json")
                require(testing["step"] == 20000 and set(testing["metrics"]["accuracy_by_depth"]) == set(map(str, range(1, 9))), f"{name}: all test depths")
                require(all(entry["count"] == 1024 and 0 <= entry["accuracy"] <= 1 for entry in testing["metrics"]["accuracy_by_depth"].values()), f"{name}: test counts and valid accuracies")
                controls = read_json(directory / "shortcut_controls.json")
                require(controls["step"] == 20000 and controls["all_queries"]["count"] == 131072, f"{name}: complete all-query control")
                require(controls["two_chain_decoy_depth_accuracy"]["count"] == 8192, f"{name}: complete two-chain decoys")
                compositions = read_json(directory / "composition_test.json")
                require(compositions["step"] == 20000 and len(compositions["groups"]) == 4 and all(entry["count"] == 512 for entry in compositions["groups"].values()), f"{name}: complete composition evaluations")
                mechanisms = directory / "mechanistic"
                require(read_json(mechanisms / "complete.json")["step"] == 20000, f"{name}: mechanistic stage complete")
                weights = np.load(mechanisms / "attention.npz")["weights"]
                require(weights.shape == (3, 1, 4, 17, 17) and np.isfinite(weights).all() and np.allclose(weights.sum(-1), 1, atol=1e-5), f"{name}: normalized attention arrays")
                for filename in ("probes.json", "probes_initial.json"):
                    probes = read_json(mechanisms / filename)
                    require(len(probes) == 24 and all(row["train_count"] == 1024 and row["validation_count"] == 512 for row in probes), f"{name}/{filename}: probe controls and samples")
                for filename in ("ablations.json", "ablations_mean.json"):
                    require(len(read_json(mechanisms / filename)["head_interventions"]) == 12, f"{name}/{filename}: exhaustive head sweep")
                require(read_json(mechanisms / "ablations.json")["restoration_control_exact"], f"{name}: restored zero-ablation baseline")
                for filename in ("patching.json", "patching_query_denoise.json", "patching_query_noise.json"):
                    require(len(read_json(mechanisms / filename)["baseline_pairs"]) > 0, f"{name}/{filename}: intervention cases present")
                for layer in (1, 2):
                    state = read_json(mechanisms / f"state_interchange_layer{layer}.json")
                    require(state["count"] > 0 and state["self_restoration_exact"], f"{name}: layer-{layer} interchange controls")
                invariant = read_json(directory / "invariance.json")
                require(invariant["step"] == 20000 and len(invariant["transformations"]) == 2, f"{name}: order and identity controls")
    for variant, expected in (("early_mask", 4), ("termination_mask", 2), ("weak_auxiliary", 2)):
        files = list((root.parent / f"{root.name}_{variant}" / "runs").glob("*/summary.json"))
        require(len(files) == expected and all(read_json(path)["step"] == 20000 for path in files), f"{variant}: complete matched exploratory budgets")
        require(all((path.parent / "sensitivity_test.json").exists() for path in files), f"{variant}: frozen sensitivity evaluation")
        for path in files:
            state = torch.load(path.parent / "last.pt", map_location="cpu", weights_only=False)
            primary = torch.load(root / "runs" / path.parent.name / "last.pt", map_location="cpu", weights_only=False)
            for field in ("initialization_sha256", "train_split_sha256", "validation_split_sha256", "model", "heads", "training", "output_vocabulary"):
                require(state["config"][field] == primary["config"][field], f"{variant}/{path.parent.name}: matched {field}")
            require(state["batch_stream"] == primary["batch_stream"], f"{variant}/{path.parent.name}: matched batch cursor")
            require(torch.equal(state["rng"]["torch"], primary["rng"]["torch"]) and
                    all(torch.equal(left, right) for left, right in zip(state["rng"]["cuda"], primary["rng"]["cuda"], strict=True)),
                    f"{variant}/{path.parent.name}: matched dropout RNG streams")
    figures = ("accuracy_vs_depth", "learning_efficiency", "learning_losses", "controlled_depth_generalization", "shortcut_inconsistent_accuracy",
               "accuracy_vs_compound_divergence", "composition_divergence_controls", "data_structure_and_shortcuts", "probes_trained_CLS",
               "head_ablation_zero", "head_ablation_mean", "patching_query_denoise", "state_interchange", "order_and_identity_generalization",
               "loss_sensitivity_learning", "loss_sensitivity_generalization")
    for name in figures:
        require(all((root / "analysis" / f"{name}.{suffix}").stat().st_size > 1000 for suffix in ("png", "pdf")), f"{name}: PNG and vector PDF")
    integrity = read_json(root / "matched_controls.json")
    require(integrity["cross_seed_and_split_collisions"] == 0 and len(integrity["matched_groups"]) == 6, "Exact matched controls and no primary context collisions")
    report = {"passed": True, "checks": len(checked), "evidence": checked,
              "scope": "artifact completeness and mechanical consistency; not independent scientific validation"}
    (root / "deliverable_verification.json").write_text(json.dumps(report, indent=2))
    inventory = []
    roots = [root, *(root.parent / f"{root.name}_{variant}" for variant in ("early_mask", "termination_mask", "weak_auxiliary"))]
    for source in roots:
        for path in sorted(source.rglob("*")):
            if path.is_file() and not any(part in {"source_snapshots", "tensorboard", "__pycache__"} for part in path.parts) and path.name not in {"artifact_inventory.json", "final_verification.log", "finalization_status.jsonl"}:
                inventory.append({"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (root / "artifact_inventory.json").write_text(json.dumps({"files": inventory,
        "excluded": "source snapshot contents, TensorBoard events, Python caches, self inventory, active finalization status and verification stdout"}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/study_table"))
    report = verify(parser.parse_args().root)
    print(f"Passed {report['checks']} deliverable checks")


if __name__ == "__main__":
    main()
