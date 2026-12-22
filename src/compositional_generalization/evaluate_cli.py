"""Evaluate a local run checkpoint on an explicitly configured dataset."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import yaml

from .data import DatasetConfig, VariableBindingDataset, config_dict
from .experiment_data import EncodedRecords, output_vocabulary
from .models.transformer import BindingTransformer, HeadConfig, TransformerConfig
from .training.batching import InputTokenizer, collate_records
from .training.runner import TrainingConfig, evaluate, seed_everything


def evaluate_checkpoint(checkpoint: Path, data_config: DatasetConfig, device: str, batch_size: int = 32) -> dict:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state["checkpoint_version"] != 1:
        raise ValueError("unsupported checkpoint version")
    config = state["config"]
    settings = TrainingConfig(**config["training"])
    torch.set_num_threads(settings.cpu_threads)
    seed_everything(settings.seed, settings.deterministic)
    tokenizer = InputTokenizer(data_config, **config.get("tokenizer", {"mode": "lexical"}))
    saved_tokenizer = {key: value for key, value in state["tokenizer"].items() if key != "output_vocabulary"}
    if tokenizer.state_dict() != saved_tokenizer:
        raise ValueError("evaluation vocabulary or serialization differs from the checkpoint")
    model_config = TransformerConfig(**config["model"])
    heads = {name: HeadConfig(**head) for name, head in config["heads"].items()}
    model = BindingTransformer(len(tokenizer.tokens), model_config, heads)
    model.load_state_dict(state["model"])
    model.to(device)
    dataset = VariableBindingDataset(data_config)
    experimental = "output_vocabulary" in config
    encoded = None
    if experimental:
        if output_vocabulary(data_config) != config["output_vocabulary"]:
            raise ValueError("experimental output vocabulary differs from the checkpoint")
        encoded = EncodedRecords(list(dataset), data_config, model_config.max_length, model_config.input_representation)
    def batches():
        if encoded is not None:
            yield from encoded.batches(batch_size)
            return
        for start in range(0, len(dataset), batch_size):
            records = [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))]
            yield collate_records(records, tokenizer, model_config.max_length)
    return {
        "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        "checkpoint_step": state["counters"]["step"], "device": device,
        "data_config": config_dict(data_config),
        "metrics": evaluate(model, batches(), device, config.get("prediction_head", "answer")),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-config", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chain-lengths", nargs="+", type=int)
    parser.add_argument("--num-examples", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        values = yaml.safe_load(args.data_config.read_text(encoding="utf-8"))
        for name in ("chain_lengths", "num_examples", "seed"):
            if getattr(args, name) is not None:
                values[name] = getattr(args, name)
        report = evaluate_checkpoint(args.checkpoint, DatasetConfig.from_dict(values), args.device, args.batch_size)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, indent=2) + "\n")
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
