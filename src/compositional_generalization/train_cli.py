"""Run an explicitly configured final-answer pilot or a continuation."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import torch
import yaml

from .data import DatasetConfig, VariableBindingDataset, config_dict
from .dataset_cli import _source_metadata
from .models.transformer import BindingTransformer, HeadConfig, LossConfig, TransformerConfig
from .training.batching import BatchStream, InputTokenizer, collate_records
from .training.runner import TrainingConfig, seed_everything, train


def load_config(path: Path) -> dict:
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    expected = {"train_data", "validation_data", "tokenizer", "model", "heads", "losses", "prediction_head", "training"}
    if not isinstance(values, dict) or set(values) != expected:
        raise ValueError(f"run config needs exactly these keys: {sorted(expected)}")
    for key in ("train_data", "validation_data"):
        data = dict(values[key])
        base_path = (path.parent / data.pop("config")).resolve()
        base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        base.update(data)
        values[key] = config_dict(DatasetConfig.from_dict(base))
    return values


def audit_datasets(train_dataset, validation_dataset) -> dict:
    def fingerprint(record):
        context = {"query": record["query"], "bindings": sorted(record["bindings"], key=lambda binding: binding["variable"])}
        return hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()

    train_keys = {fingerprint(record) for record in train_dataset}
    validation_keys = {fingerprint(record) for record in validation_dataset}
    return {
        "canonical_context_overlap": len(train_keys & validation_keys),
        "duplicate_train_contexts": len(train_dataset) - len(train_keys),
        "duplicate_validation_contexts": len(validation_dataset) - len(validation_keys),
        "train_examples": len(train_dataset), "validation_examples": len(validation_dataset),
    }


def run(config: dict, output: Path, resume=None) -> dict:
    settings = TrainingConfig(**config["training"])
    torch.set_num_threads(settings.cpu_threads)
    seed_everything(settings.seed, settings.deterministic)
    train_config = DatasetConfig.from_dict(config["train_data"])
    validation_config = DatasetConfig.from_dict(config["validation_data"])
    train_dataset = VariableBindingDataset(train_config)
    validation_dataset = VariableBindingDataset(validation_config)
    tokenizer = InputTokenizer(train_config, **config["tokenizer"])
    if tokenizer.state_dict() != InputTokenizer(validation_config, **config["tokenizer"]).state_dict():
        raise ValueError("training and validation must share the tokenizer vocabulary and serialization")
    model_config = TransformerConfig(**config["model"])
    heads = {name: HeadConfig(**head) for name, head in config["heads"].items()}
    prediction_head = config["prediction_head"]
    if prediction_head not in heads:
        raise ValueError("prediction_head must name a configured head")
    if heads[prediction_head].num_classes != train_config.value_pool_size or heads[prediction_head].readout == "token":
        raise ValueError("the accuracy head must classify the terminal-value vocabulary")
    model = BindingTransformer(len(tokenizer.tokens), model_config, heads)
    losses = [LossConfig(**spec) for spec in config["losses"]]
    for spec in losses:
        if spec.head not in heads:
            raise ValueError(f"unknown loss head {spec.head}")
        if spec.target != "answer":
            raise ValueError("CLI batches supply answer targets. Supply a custom make_batch callback to the training API for other targets.")
    # Freeze all defaults in the resolved run record.
    resolved = {
        "train_data": config_dict(train_config), "validation_data": config_dict(validation_config),
        "tokenizer": {"mode": tokenizer.mode}, "model": asdict(model_config),
        "heads": {name: asdict(head) for name, head in heads.items()},
        "losses": [asdict(spec) for spec in losses], "prediction_head": prediction_head,
        "training": asdict(settings),
    }

    def make_batch(records):
        return collate_records(records, tokenizer, model_config.max_length)

    def validation_batches():
        for start in range(0, len(validation_dataset), settings.batch_size):
            yield make_batch([validation_dataset[i] for i in range(start, min(start + settings.batch_size, len(validation_dataset)))])

    audit = audit_datasets(train_dataset, validation_dataset)
    provenance = {
        **_source_metadata(), "torch_version": torch.__version__, "cuda_runtime": torch.version.cuda,
        "platform": platform.platform(), "device": settings.device,
        "gpu_name": torch.cuda.get_device_name() if settings.device == "cuda" else None,
        "source_sha256": {
            str(path.relative_to(Path(__file__).parent)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in Path(__file__).parent.rglob("*.py")
        },
        "data_audit": audit,
    }
    summary = train(
        model, BatchStream(train_dataset, settings.batch_size, settings.seed), make_batch,
        validation_batches, losses, settings, output, resolved, tokenizer.state_dict(), prediction_head, resume,
        provenance=provenance,
    )
    summary["data_audit"] = audit
    (Path(output) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--resume", type=Path)
    arguments = parser.parse_args(argv)
    try:
        config = load_config(arguments.config.resolve())
        if arguments.steps is not None:
            config["training"]["max_steps"] = arguments.steps
        if arguments.device is not None:
            config["training"]["device"] = arguments.device
        summary = run(config, arguments.output, arguments.resume)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
