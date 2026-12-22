"""Staged, resumable matched-feedback experiments. Test evaluation is a separate stage."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil

import torch
import yaml

from .data import DatasetConfig
from .experiment_data import EncodedRecords, FullBatchStream, prepare_splits, read_records
from .feedback_diagnostics import component_gradients, evaluate_feedback
from .models.transformer import BindingTransformer, HeadConfig, LossConfig, TransformerConfig
from .training.runner import TrainingConfig, evaluate, seed_everything, train


CONDITIONS = ("final", "repeated", "intermediate")


def head_configs():
    return {"layer1": HeadConfig(1, 80), "layer2": HeadConfig(2, 80), "answer": HeadConfig(3, 80)}


def feedback_losses(condition):
    if condition == "final":
        return [LossConfig("answer", "answer")]
    if condition not in CONDITIONS:
        raise ValueError("unknown feedback condition")
    return [LossConfig("layer1", "state1", 1 / 3), LossConfig("layer2", "state2", 1 / 3), LossConfig("answer", "answer", 1 / 3)]


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def load_encoded(directory, manifest, split, representation="flat"):
    entry = manifest["splits"][split]
    records = read_records(directory / entry["file"])
    return EncodedRecords(records, DatasetConfig.from_dict(entry["config"]), representation=representation)


def run_one(root, data_directory, manifest, experiment, condition, seed, steps, cache, overfit=False, embedding_scale=None, representation="flat"):
    name = f"{experiment}_{condition}_seed{seed}"
    output = root / ("preflight" if overfit else "runs") / name
    if (output / "summary.json").exists():
        summary = json.loads((output / "summary.json").read_text())
        if summary["step"] >= steps:
            return summary
    settings = TrainingConfig(max_steps=steps, batch_size=32, seed=seed, log_every=100,
                              validate_every=250 if not overfit else 100, checkpoint_every=250,
                              warmup_steps=10, device="cuda", cpu_threads=4)
    torch.set_num_threads(settings.cpu_threads)
    seed_everything(seed, True)
    model_config = TransformerConfig(num_layers=3, embedding_scale=embedding_scale, input_representation=representation)
    training = cache[f"{experiment}_train"]
    validation = training if overfit else cache[f"{experiment}_validation"]
    heads = head_configs()
    model = BindingTransformer(len(training.tokenizer.tokens), model_config, heads)
    initialization = state_digest(model)
    loss_specs = feedback_losses(condition)
    resolved = {
        "experiment": experiment, "condition": condition, "training": asdict(settings),
        "model": asdict(model_config), "heads": {name: asdict(head) for name, head in heads.items()},
        "losses": [asdict(spec) for spec in loss_specs], "initialization_sha256": initialization,
        "train_split_sha256": manifest["splits"][f"{experiment}_train"]["sha256"],
        "validation_split_sha256": manifest["splits"][f"{experiment}_validation"]["sha256"],
        "output_vocabulary": training.vocabulary, "termination_policy": "absorbing",
        "train_data": manifest["splits"][f"{experiment}_train"]["config"],
        "validation_data": manifest["splits"][f"{experiment}_validation"]["config"],
        "overfit_training_validation_identity": overfit,
    }
    tokenizer = {**training.tokenizer.state_dict(), "output_vocabulary": training.vocabulary}
    resume = output / "last.pt" if (output / "last.pt").exists() else None
    print(f"START {name} | target steps {steps} | resume {resume is not None}", flush=True)
    diagnostic_batch = training.batch(list(range(min(256, len(training)))), condition)
    summary = train(model, FullBatchStream(training, 32, seed), lambda indices: training.batch(indices, condition),
                    lambda: validation.batches(32, condition), loss_specs, settings, output, resolved, tokenizer,
                    resume=resume, provenance={"initialization_sha256": initialization,
                        "split_manifest": str((data_directory / "manifest.json").resolve()),
                        "source_snapshot": str(snapshot_source(root).resolve())},
                    evaluation_function=evaluate_feedback,
                    diagnostics_callback=lambda current: component_gradients(current, diagnostic_batch, loss_specs, "cuda"),
                    milestone_steps=(5000, 10000))
    summary["initialization_sha256"] = initialization
    summary["experiment"] = experiment
    summary["condition"] = condition
    summary["seed"] = seed
    summary["sequence_length"] = training.inputs.shape[1]
    summary["input_representation"] = representation
    summary["training_head_accuracy"] = head_accuracy(model, training, condition) if overfit else None
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"DONE {name} | validation {summary['validation']['accuracy']:.4f}", flush=True)
    return summary


@torch.no_grad()
def head_accuracy(model, dataset, condition):
    model.eval()
    counts = {name: 0 for name in head_configs()}
    for batch in dataset.batches(32, condition):
        logits = model(**{key: value.cuda() for key, value in batch["model_inputs"].items()})["logits"]
        targets = {"layer1": batch["targets"]["state1"], "layer2": batch["targets"]["state2"], "answer": batch["targets"]["answer"]}
        for name in counts:
            counts[name] += (logits[name].argmax(-1).cpu() == targets[name]).sum().item()
    return {name: count / len(dataset) for name, count in counts.items()}


def snapshot_source(root):
    repository = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in sorted((repository / "src").rglob("*.py")):
        digest.update(path.read_bytes())
    destination = root / "source_snapshots" / digest.hexdigest()[:16]
    if destination.exists():
        return destination
    destination.mkdir(parents=True)
    for path in (repository / "src").rglob("*.py"):
        target = destination / path.relative_to(repository)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    for path in (repository / "configs").glob("*.yaml"):
        target = destination / "configs" / path.name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(path, target)
    shutil.copy2(repository / "uv.lock", destination / "uv.lock")
    return destination


def preflight(root, steps=600, embedding_scale=None, representation="flat"):
    directory = root / "preflight_data"
    manifest = prepare_splits(directory, 909, train_a=32, train_b=33, validation=6, test_per_depth=4)
    cache = {"A_train": load_encoded(directory, manifest, "A_train", representation)}
    results = {}
    for condition in CONDITIONS:
        results[condition] = run_one(root, directory, manifest, "A", condition, 909, steps, cache, overfit=True, embedding_scale=embedding_scale, representation=representation)
        state = torch.load(root / "preflight" / f"A_{condition}_seed909" / "last.pt", map_location="cpu", weights_only=False)
        model = BindingTransformer(len(cache["A_train"].tokenizer.tokens), TransformerConfig(num_layers=3, embedding_scale=embedding_scale,
                                   input_representation=representation), head_configs()).cuda()
        model.load_state_dict(state["model"])
        results[condition]["training_head_accuracy"] = head_accuracy(model, cache["A_train"], condition)
    passed = all(result["validation"]["accuracy"] >= 0.95 for result in results.values())
    passed = passed and all(results[condition]["training_head_accuracy"][name] >= 0.95
                            for condition in ("repeated", "intermediate") for name in head_configs())
    report = {"passed_final_answer_memorization": passed, "steps": steps,
              "accuracy": {condition: result["validation"]["accuracy"] for condition, result in results.items()},
              "head_accuracy": {condition: result["training_head_accuracy"] for condition, result in results.items()}}
    (root / "preflight.json").write_text(json.dumps(report, indent=2))
    if not passed:
        raise RuntimeError("overfitting preflight failed; inspect before full training")
    return report


def train_stage(root, seeds, steps, embedding_scale=None, representation="flat"):
    if not (root / "preflight.json").exists() or not json.loads((root / "preflight.json").read_text())["passed_final_answer_memorization"]:
        raise RuntimeError("passing preflight is required")
    for seed in seeds:
        directory = root / "data" / f"seed{seed}"
        manifest = prepare_splits(directory, seed)
        for experiment in ("A", "B"):
            cache = {name: load_encoded(directory, manifest, name, representation) for name in (f"{experiment}_train", f"{experiment}_validation")}
            for condition in CONDITIONS:
                run_one(root, directory, manifest, experiment, condition, seed, steps, cache, embedding_scale=embedding_scale, representation=representation)
    summaries = {path.parent.name: json.loads(path.read_text()) for path in (root / "runs").glob("*/summary.json")}
    (root / f"validation_gate_{steps}.json").write_text(json.dumps(summaries, indent=2))


def evaluate_stage(root, seeds):
    for seed in seeds:
        directory = root / "data" / f"seed{seed}"
        manifest = json.loads((directory / "manifest.json").read_text())
        first = torch.load(root / "runs" / f"A_final_seed{seed}" / "last.pt", map_location="cpu", weights_only=False)
        dataset = load_encoded(directory, manifest, "test", first["config"]["model"].get("input_representation", "flat"))
        for experiment in ("A", "B"):
            for condition in CONDITIONS:
                output = root / "runs" / f"{experiment}_{condition}_seed{seed}"
                state = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
                report_path = output / "test.json"
                if report_path.exists() and json.loads(report_path.read_text())["step"] == state["counters"]["step"]:
                    continue
                model = BindingTransformer(len(dataset.tokenizer.tokens), TransformerConfig(**state["config"]["model"]), head_configs()).cuda()
                model.load_state_dict(state["model"])
                report = {"step": state["counters"]["step"], "metrics": evaluate(model, dataset.batches(32), "cuda"),
                          "split_sha256": manifest["splits"]["test"]["sha256"]}
                report_path.write_text(json.dumps(report, indent=2))
                print(f"EVALUATED {output.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "train", "evaluate"))
    parser.add_argument("--root", type=Path, default=Path("outputs/study"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--embedding-scale", type=float)
    parser.add_argument("--representation", choices=("flat", "binding_pairs"), default="flat")
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    snapshot_source(args.root)
    if args.stage == "preflight":
        print(json.dumps(preflight(args.root, args.steps, args.embedding_scale, args.representation), indent=2))
    elif args.stage == "train":
        train_stage(args.root, args.seeds, args.steps, args.embedding_scale, args.representation)
    else:
        seed_everything(1234, True)
        torch.set_num_threads(4)
        evaluate_stage(args.root, args.seeds)


if __name__ == "__main__":
    main()
