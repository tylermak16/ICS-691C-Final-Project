"""One-seed, explicitly exploratory checks of early-head masking and loss weight."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from .experiment_data import FullBatchStream
from .experiments import load_encoded, head_configs, snapshot_source, state_digest
from .feedback_diagnostics import component_gradients, evaluate_feedback
from .models.transformer import BindingTransformer, LossConfig, TransformerConfig
from .training.runner import TrainingConfig, seed_everything, train


def write_protocol(root, variant, seed, steps):
    destination = root.parent / f"{root.name}_{variant}"
    destination.mkdir(exist_ok=True)
    policies = {"early_mask": "ignore layer 1 where depth > 1 in both repeated and intermediate",
                "termination_mask": "ignore layer 2 on depth-1 examples in both repeated and intermediate; final always active",
                "weak_auxiliary": "repeated-final only; normalized head weights (1/12, 1/12, 10/12)"}
    report = {"variant": variant, "seed": seed, "steps": steps, "primary_root": str(root.resolve()),
              "base_target_construction": "absorbing", "effective_supervision": policies[variant],
              "normalization": "average active heads per example, then examples" if variant != "weak_auxiliary" else "fixed normalized head weights, then example mean",
              "checkpoint_policy_note": "checkpoint termination_policy describes inherited absorbing base labels; sensitivity_variant applies the documented mask/weights"}
    (destination / "protocol.json").write_text(json.dumps(report, indent=2))
    return destination


def sensitivity_batch(dataset, indices, condition, variant):
    batch = dataset.batch(indices, condition)
    if variant in {"early_mask", "termination_mask"}:
        if variant == "early_mask":
            batch["targets"]["state1"] = batch["targets"]["state1"].masked_fill(batch["depths"] > 1, -100)
        else:
            batch["targets"]["state2"] = batch["targets"]["state2"].masked_fill(batch["depths"] == 1, -100)
        names = ("state1", "state2", "answer")
        active = torch.stack([batch["targets"][name] != -100 for name in names], dim=1)
        denominator = active.sum(1).clamp_min(1)
        for column, name in enumerate(names):
            batch["targets"][f"{name}_weights"] = active[:, column].float() / denominator
    return batch


def run(root, variant, seed, steps):
    destination = write_protocol(root, variant, seed, steps)
    source_directory = root / "data" / f"seed{seed}"
    manifest = json.loads((source_directory / "manifest.json").read_text())
    for experiment in (("B",) if variant == "termination_mask" else ("A", "B")):
        baseline = torch.load(root / "runs" / f"{experiment}_final_seed{seed}" / "last.pt", map_location="cpu", weights_only=False)
        model_config = TransformerConfig(**baseline["config"]["model"])
        settings = TrainingConfig(**{**baseline["config"]["training"], "max_steps": steps})
        training = load_encoded(source_directory, manifest, f"{experiment}_train", model_config.input_representation)
        validation = load_encoded(source_directory, manifest, f"{experiment}_validation", model_config.input_representation)
        conditions = ("repeated", "intermediate") if variant in {"early_mask", "termination_mask"} else ("repeated",)
        for condition in conditions:
            output = destination / "runs" / f"{experiment}_{condition}_seed{seed}"
            if (output / "summary.json").exists() and json.loads((output / "summary.json").read_text())["step"] >= steps:
                continue
            seed_everything(seed, True)
            model = BindingTransformer(len(training.tokenizer.tokens), model_config, head_configs())
            if state_digest(model) != baseline["config"]["initialization_sha256"]:
                raise AssertionError("sensitivity initialization differs from the primary comparison")
            if variant in {"early_mask", "termination_mask"}:
                losses = [LossConfig("layer1", "state1", kind="weighted_cross_entropy"),
                          LossConfig("layer2", "state2", kind="weighted_cross_entropy"),
                          LossConfig("answer", "answer", kind="weighted_cross_entropy")]
            else:
                losses = [LossConfig("layer1", "state1", 1 / 12), LossConfig("layer2", "state2", 1 / 12),
                          LossConfig("answer", "answer", 10 / 12)]
            def make_batch(indices):
                return sensitivity_batch(training, indices, condition, variant)
            def validation_batches():
                for start in range(0, len(validation), settings.batch_size):
                    yield sensitivity_batch(validation, list(range(start, min(start + settings.batch_size, len(validation)))), condition, variant)
            resolved = {**baseline["config"], "condition": condition, "sensitivity_variant": variant,
                        "losses": [asdict(spec) for spec in losses], "training": asdict(settings)}
            fixed = make_batch(list(range(256)))
            resume = output / "last.pt" if (output / "last.pt").exists() else None
            summary = train(model, FullBatchStream(training, settings.batch_size, seed), make_batch, validation_batches,
                            losses, settings, output, resolved, {**training.tokenizer.state_dict(), "output_vocabulary": training.vocabulary},
                            resume=resume, provenance={"primary_root": str(root.resolve()), "source_snapshot": str(snapshot_source(destination))},
                            evaluation_function=evaluate_feedback,
                            diagnostics_callback=lambda current: component_gradients(current, fixed, losses, "cuda"),
                            milestone_steps=(5000, 10000, 20000))
            summary.update(experiment=experiment, condition=condition, seed=seed, sensitivity_variant=variant,
                           sequence_length=training.inputs.shape[1], initialization_sha256=resolved["initialization_sha256"])
            (output / "summary.json").write_text(json.dumps(summary, indent=2))
            print(f"SENSITIVITY {variant} {experiment} {condition} completed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("early_mask", "termination_mask", "weak_auxiliary"))
    parser.add_argument("--root", type=Path, default=Path("outputs/study_table"))
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.root, args.variant, args.seed, args.steps)


if __name__ == "__main__":
    main()
