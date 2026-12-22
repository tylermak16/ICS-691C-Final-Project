# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch==2.14.1", "numpy", "matplotlib", "pyyaml", "tensorboard"]
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Small CPU walkthrough of Experiment B. Run with uv run scripts/quick_demo.py."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile

import matplotlib
import torch

matplotlib.use("Agg")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from compositional_generalization.data import DatasetConfig
from compositional_generalization.experiment_data import (
    EncodedRecords, FullBatchStream, prepare_splits, read_records,
)
from compositional_generalization.experiments import (
    CONDITIONS, feedback_losses, head_configs, load_encoded, state_digest,
)
from compositional_generalization.models.transformer import BindingTransformer, TransformerConfig
from compositional_generalization.shortcut_controls import decoy_records
from compositional_generalization.study_report import baselines
from compositional_generalization.training.runner import TrainingConfig, evaluate, seed_everything, train


def run(directory, steps):
    settings = TrainingConfig(device="cpu", seed=11, max_steps=steps, log_every=steps,
                              validate_every=max(1, steps // 2), checkpoint_every=steps)
    torch.set_num_threads(settings.cpu_threads)
    config = TransformerConfig(num_layers=3, embedding_scale=1.0, input_representation="binding_pairs")
    data = directory / "data"
    manifest = prepare_splits(data, settings.seed, train_a=96, train_b=384,
                              validation=96, test_per_depth=32)
    training, validation = [
        load_encoded(data, manifest, split, config.input_representation)
        for split in ("B_train", "B_validation")
    ]
    report = {"purpose": "CPU demonstration only", "training": asdict(settings),
              "model": asdict(config), "conditions": {}}
    print(f"Experiment B demo: {len(training)} training, {len(validation)} validation, "
          f"{steps} updates per condition. CPU only.", flush=True)

    def new_model():
        return BindingTransformer(len(training.tokenizer.tokens), config, head_configs())

    for condition in CONDITIONS:
        print(f"Training {condition}", flush=True)
        seed_everything(settings.seed, settings.deterministic)
        model = new_model()
        losses = feedback_losses(condition)
        resolved = {"training": asdict(settings), "model": asdict(config), "condition": condition,
                    "losses": [asdict(loss) for loss in losses], "initialization": state_digest(model)}
        summary = train(
            model, FullBatchStream(training, settings.batch_size, settings.seed),
            lambda indices: training.batch(indices, condition),
            lambda: validation.batches(settings.batch_size), losses, settings,
            directory / condition, resolved, training.tokenizer.state_dict(),
        )
        report["conditions"][condition] = {
            "initialization": resolved["initialization"], "validation": summary["validation"]
        }

    # Test only after all three matched models have finished training.
    test = manifest["splits"]["test"]
    test_config = DatasetConfig.from_dict(test["config"])
    original = read_records(data / test["file"])
    decoy_seed = 62000 + settings.seed
    controls = decoy_records(test_config, per_depth=32, seed=decoy_seed, chains_per_context=2)
    report["two_chain_seed"] = decoy_seed
    train_records = read_records(data / manifest["splits"]["B_train"]["file"])
    for name, records in (("original", original), ("two_chain", controls)):
        dataset = EncodedRecords(records, test_config, representation=config.input_representation)
        reference = baselines(train_records, records)
        report[name + "_baselines"] = reference
        for condition in CONDITIONS:
            checkpoint = torch.load(directory / condition / "last.pt", map_location="cpu", weights_only=False)
            model = new_model()
            model.load_state_dict(checkpoint["model"])
            report["conditions"][condition][name] = evaluate(model, dataset.batches(), "cpu")
        print(f"\n{name} test accuracy (32 per depth)")
        print("depth    final  repeated  intermediate  query-blind basin")
        for depth in map(str, range(1, 9)):
            scores = [item[name]["accuracy_by_depth"][depth]["accuracy"]
                      for item in report["conditions"].values()]
            basin = reference[depth]["largest_attractor_basin_ignores_query"]
            print(f"{depth:>5} {scores[0]:8.1%} {scores[1]:9.1%} {scores[2]:13.1%} {basin:18.1%}")
    result = directory / "results.json"
    result.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nPipeline check only. Use the full study for research conclusions.\nResults: {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100, help="updates per condition (default 100)")
    parser.add_argument("--output", type=Path, default=REPO / "outputs" / "quick_demo",
                        help="parent directory for a fresh run folder")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    parent = args.output.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    run(Path(tempfile.mkdtemp(prefix="run-", dir=parent)), args.steps)
