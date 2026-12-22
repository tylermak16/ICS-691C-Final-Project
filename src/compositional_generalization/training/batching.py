"""Tokenization and batching through an explicit model-input boundary."""

from dataclasses import asdict
import random
import re

import torch

from ..data import DatasetConfig, SerializationConfig, serialize_input


def model_text(record: dict, serialization: SerializationConfig) -> str:
    # Copy only context fields. Saved input_text, targets, depth, and trajectories
    # cannot enter this serialization through extra record or binding fields.
    bindings = [
        {name: binding[name] for name in ("variable", "kind", "target")}
        for binding in record["bindings"]
    ]
    return serialize_input(bindings, record["query"], serialization)


class InputTokenizer:
    def __init__(self, config: DatasetConfig, mode: str = "lexical"):
        if mode not in {"lexical", "character"}:
            raise ValueError("tokenizer mode must be lexical or character")
        self.mode = mode
        self.serialization = config.serialization
        self.values = [f"{config.serialization.value_prefix}{i}" for i in range(config.value_pool_size)]
        variables = [f"{config.serialization.variable_prefix}{i}" for i in range(config.variable_pool_size)]
        sample = [
            {"variable": variables[0], "kind": "reference", "target": variables[0]},
            {"variable": variables[0], "kind": "terminal", "target": self.values[0]},
        ]
        syntax = serialize_input(sample, variables[0], self.serialization)
        tokens = set(self.split(syntax))
        for identifier in variables + self.values:
            tokens.update(self.split(identifier))
        self.tokens = ["<PAD>", "<CLS>"] + sorted(tokens)
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}
        self.value_to_id = {value: index for index, value in enumerate(self.values)}

    def split(self, text: str) -> list[str]:
        if self.mode == "character":
            return list(text)
        return re.findall(r"[A-Za-z_][A-Za-z_0-9]*|[^\s]", text)

    def encode(self, text: str) -> list[int]:
        try:
            return [1] + [self.token_to_id[token] for token in self.split(text)]
        except KeyError as error:
            raise ValueError(f"input contains a token outside the declared vocabulary: {error}") from error

    def state_dict(self) -> dict:
        return {"mode": self.mode, "tokens": self.tokens, "values": self.values, "serialization": asdict(self.serialization)}


def collate_records(records: list[dict], tokenizer: InputTokenizer, max_length: int) -> dict:
    sequences = [tokenizer.encode(model_text(record, tokenizer.serialization)) for record in records]
    length = max(map(len, sequences))
    if length > max_length:
        raise ValueError(f"input needs {length} tokens, exceeding max_length={max_length}. Inputs are never truncated.")
    input_ids = torch.zeros(len(records), length, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for row, sequence in enumerate(sequences):
        input_ids[row, :len(sequence)] = torch.tensor(sequence)
        attention_mask[row, :len(sequence)] = True
    return {
        "model_inputs": {"input_ids": input_ids, "attention_mask": attention_mask},
        "targets": {"answer": torch.tensor([tokenizer.value_to_id[record["answer"]] for record in records])},
        "depths": torch.tensor([record["chain_length"] for record in records]),
    }


class BatchStream:
    """Single-process shuffled epochs with an exact checkpointable cursor."""

    def __init__(self, dataset, batch_size: int, seed: int):
        if not len(dataset) or type(batch_size) is not int or batch_size < 1:
            raise ValueError("dataset and batch_size must be nonempty and positive")
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.offset = 0
        self._shuffle()

    def _shuffle(self):
        self.order = list(range(len(self.dataset)))
        random.Random(f"binding-batches:{self.seed}:{self.epoch}").shuffle(self.order)

    def next_records(self) -> list[dict]:
        if self.offset == len(self.dataset):
            self.epoch += 1
            self.offset = 0
            self._shuffle()
        indices = self.order[self.offset:self.offset + self.batch_size]
        self.offset += len(indices)
        return [self.dataset[index] for index in indices]

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "offset": self.offset, "size": len(self.dataset), "batch_size": self.batch_size, "seed": self.seed}

    def load_state_dict(self, state: dict):
        if (state["size"], state["batch_size"], state["seed"]) != (len(self.dataset), self.batch_size, self.seed):
            raise ValueError("checkpoint batch stream does not match this dataset, batch size, and seed")
        if not 0 <= state["offset"] <= len(self.dataset) or state["epoch"] < 0:
            raise ValueError("invalid batch cursor")
        self.epoch, self.offset = state["epoch"], state["offset"]
        self._shuffle()
