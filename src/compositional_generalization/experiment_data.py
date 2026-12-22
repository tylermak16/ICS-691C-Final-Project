"""Shared experimental splits, semantic audits, and cached input/target boundaries."""

from collections import Counter
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path

import torch

from .data import DatasetConfig, VariableBindingDataset, config_dict
from .training.batching import BatchStream, InputTokenizer, collate_records


def semantic_key(record):
    content = {"query": record["query"], "bindings": sorted(record["bindings"], key=lambda item: item["variable"])}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def path_key(record):
    return hashlib.sha256(json.dumps(record["trajectory"], sort_keys=True).encode()).hexdigest()


def output_vocabulary(config):
    return ([f"{config.serialization.variable_prefix}{i}" for i in range(config.variable_pool_size)]
            + [f"{config.serialization.value_prefix}{i}" for i in range(config.value_pool_size)])


def trajectory_labels(record, vocabulary, policy="absorbing"):
    path = record["trajectory"]
    if not 1 <= len(path) <= 3:
        raise ValueError("training trajectories must have one to three lookups")
    index = {value: i for i, value in enumerate(vocabulary)}
    labels = []
    for layer in range(3):
        if layer < 2 and layer >= len(path) and policy == "mask":
            labels.append(-100)
        else:
            labels.append(index[path[min(layer, len(path) - 1)]["target"]])
    if policy not in {"absorbing", "mask"}:
        raise ValueError("unknown termination policy")
    return labels


def basin_choices(record):
    table = {binding["variable"]: binding for binding in record["bindings"]}
    counts = Counter()
    for binding in record["bindings"]:
        while binding["kind"] == "reference":
            binding = table[binding["target"]]
        counts[binding["target"]] += 1
    return {value for value, count in counts.items() if count == max(counts.values())}


class EncodedRecords:
    """Cache reconstructed input tensors separately from ground-truth labels."""

    def __init__(self, records, config, max_length=256, representation="flat"):
        self.tokenizer = InputTokenizer(config)
        self.vocabulary = output_vocabulary(config)
        output_ids = {value: index for index, value in enumerate(self.vocabulary)}
        inputs, masks, answers, states, depths = [], [], [], [], []
        for record in records:
            if representation == "binding_pairs":
                ids = self.tokenizer.token_to_id
                # Query identity is already public input. Each following row packs
                # one public (left-hand variable, right-hand target) binding.
                rows = [[ids[record["query"]], 0]] + [[ids[binding["variable"]], ids[binding["target"]]] for binding in record["bindings"]]
                if len(rows) > max_length:
                    raise ValueError("binding rows exceed maximum sequence length")
                inputs.append(torch.tensor(rows, dtype=torch.long))
                masks.append(torch.ones(len(rows), dtype=torch.bool))
            elif representation == "flat":
                batch = collate_records([record], self.tokenizer, max_length)
                inputs.append(batch["model_inputs"]["input_ids"][0])
                masks.append(batch["model_inputs"]["attention_mask"][0])
            else:
                raise ValueError("unknown input representation")
            answers.append(output_ids[record["answer"]])
            states.append(trajectory_labels(record, self.vocabulary) if record["chain_length"] <= 3 else [-100] * 3)
            depths.append(record["chain_length"])
        self.inputs = torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True)
        self.masks = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True)
        self.answers = torch.tensor(answers, dtype=torch.long)
        self.states = torch.tensor(states, dtype=torch.long)
        self.depths = torch.tensor(depths, dtype=torch.long)
        self.shortcut_consistent = torch.tensor([basin_choices(record) == {record["answer"]} for record in records])

    def __len__(self):
        return len(self.answers)

    def __getitem__(self, index):
        return index

    def batch(self, indices, condition="final"):
        indices = torch.tensor(indices, dtype=torch.long)
        targets = {"answer": self.answers[indices]}
        for layer in range(3):
            targets[f"state{layer + 1}"] = self.states[indices, layer] if condition == "intermediate" else self.answers[indices]
        return {"model_inputs": {"input_ids": self.inputs[indices], "attention_mask": self.masks[indices]},
                "targets": targets, "depths": self.depths[indices], "shortcut_consistent": self.shortcut_consistent[indices]}

    def batches(self, batch_size=32, condition="final"):
        for start in range(0, len(self), batch_size):
            yield self.batch(list(range(start, min(start + batch_size, len(self)))), condition)


class FullBatchStream(BatchStream):
    """Wrap epoch boundaries to keep the exact presentation budget matched."""

    def next_records(self):
        result = []
        while len(result) < self.batch_size:
            if self.offset == len(self.dataset):
                self.epoch += 1
                self.offset = 0
                self._shuffle()
            take = min(self.batch_size - len(result), len(self.dataset) - self.offset)
            indices = self.order[self.offset:self.offset + take]
            self.offset += take
            result.extend(self.dataset[index] for index in indices)
        return result


def read_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def split_statistics(records):
    fields = {name: Counter() for name in (
        "depth", "query_variable", "binding_variable", "reference_target", "terminal_value", "answer",
        "answer_position", "terminal_bindings", "answer_terminal_multiplicity", "distractor_references",
        "distractor_terminals", "distractors_joining_query", "maximum_graph_depth",
    )}
    path_counts = Counter()
    for record in records:
        bindings = record["bindings"]
        table = {item["variable"]: item for item in bindings}
        path_variables = {item["variable"] for item in record["trajectory"]}
        distractors = [item for item in bindings if item["variable"] not in path_variables]
        fields["depth"][record["chain_length"]] += 1
        fields["query_variable"][record["query"]] += 1
        fields["answer"][record["answer"]] += 1
        for position, binding in enumerate(bindings):
            fields["binding_variable"][binding["variable"]] += 1
            fields["reference_target" if binding["kind"] == "reference" else "terminal_value"][binding["target"]] += 1
            if binding["variable"] == record["trajectory"][-1]["variable"]:
                fields["answer_position"][position] += 1
        terminals = sum(item["kind"] == "terminal" for item in bindings)
        fields["terminal_bindings"][terminals] += 1
        fields["answer_terminal_multiplicity"][sum(item["kind"] == "terminal" and item["target"] == record["answer"] for item in bindings)] += 1
        fields["distractor_references"][sum(item["kind"] == "reference" for item in distractors)] += 1
        fields["distractor_terminals"][sum(item["kind"] == "terminal" for item in distractors)] += 1
        fields["distractors_joining_query"][sum(item["kind"] == "reference" and item["target"] in path_variables for item in distractors)] += 1
        maximum_depth = 0
        for item in bindings:
            depth = 1
            while item["kind"] == "reference":
                depth += 1
                item = table[item["target"]]
            maximum_depth = max(maximum_depth, depth)
        fields["maximum_graph_depth"][maximum_depth] += 1
        path_counts[path_key(record)] += 1
    return {"count": len(records), "distributions": {name: dict(counter) for name, counter in fields.items()},
            "unique_queried_paths": len(path_counts), "repeated_queried_paths": len(records) - len(path_counts)}


def prepare_splits(directory: Path, seed: int, train_a=32768, train_b=32769, validation=1536, test_per_depth=1024):
    """Save exact split membership and reject full-context semantic collisions."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    requested = dict(seed=seed, train_a=train_a, train_b=train_b, validation=validation, test_per_depth=test_per_depth)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["requested"] != requested:
            raise ValueError("existing split settings differ")
        for name, entry in manifest["splits"].items():
            if hashlib.sha256((directory / entry["file"]).read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"split checksum failed for {name}")
        return manifest
    base = DatasetConfig(num_examples=train_a, chain_lengths=(3,), seed=10000 + seed, length_sampling="balanced",
                         num_bindings=16, variable_pool_size=64, value_pool_size=16, distractor_reference_probability=0.5)
    definitions = {
        "A_train": base,
        "A_validation": replace(base, num_examples=validation, seed=30000 + seed),
        "B_train": replace(base, num_examples=train_b, chain_lengths=(1, 2, 3), seed=20000 + seed),
        "B_validation": replace(base, num_examples=validation, chain_lengths=(1, 2, 3), seed=40000 + seed),
        "test": replace(base, num_examples=8 * test_per_depth, chain_lengths=tuple(range(1, 9)), seed=50000 + seed),
    }
    manifest = {"requested": requested, "splits": {}, "semantic_cross_split_collisions": 0, "queried_path_intersections": {}}
    seen = set()
    paths = {}
    for name, config in definitions.items():
        records = list(VariableBindingDataset(config))
        keys = [semantic_key(record) for record in records]
        if len(set(keys)) != len(keys) or seen.intersection(keys):
            raise ValueError(f"semantic duplicate or leakage in {name}")
        seen.update(keys)
        paths[name] = {path_key(record) for record in records}
        filename = f"{name}.jsonl.gz"
        with gzip.open(directory / filename, "wt", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        manifest["splits"][name] = {"file": filename, "sha256": hashlib.sha256((directory / filename).read_bytes()).hexdigest(),
                                     "config": config_dict(config), "statistics": split_statistics(records)}
    for left in paths:
        for right in paths:
            if left < right:
                manifest["queried_path_intersections"][f"{left}|{right}"] = len(paths[left] & paths[right])
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
