"""Reproducible variable-binding examples with complete lookup trajectories."""

from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import random
import re


SCHEMA_VERSION = 1
GENERATOR_VERSION = "variable-binding-v1"
CHAIN_LENGTH_CONVENTION = "binding_lookups_including_terminal"


@dataclass(frozen=True)
class SerializationConfig:
    format: str = "assignments"
    query_position: str = "last"
    shuffle_bindings: bool = True
    binding_separator: str = " ; "
    assignment_separator: str = " = "
    query_prefix: str = "query = "
    variable_prefix: str = "v"
    value_prefix: str = "val"

    def __post_init__(self):
        if self.format not in {"assignments", "json"}:
            raise ValueError("serialization.format must be assignments or json")
        if self.query_position not in {"first", "last"}:
            raise ValueError("query_position must be first or last")
        if type(self.shuffle_bindings) is not bool:
            raise ValueError("shuffle_bindings must be a boolean")
        for name in ("binding_separator", "assignment_separator", "query_prefix"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("variable_prefix", "value_prefix"):
            value = getattr(self, name)
            if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", value):
                raise ValueError(f"{name} must be an identifier prefix")


@dataclass(frozen=True)
class DatasetConfig:
    num_examples: int
    chain_lengths: tuple[int, ...]
    seed: int
    length_sampling: str
    num_bindings: int
    variable_pool_size: int
    value_pool_size: int
    distractor_reference_probability: float
    serialization: SerializationConfig = field(default_factory=SerializationConfig)

    def __post_init__(self):
        for name in ("num_examples", "num_bindings", "variable_pool_size", "value_pool_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if (
            not isinstance(self.chain_lengths, tuple)
            or not self.chain_lengths
            or any(type(length) is not int or length < 1 for length in self.chain_lengths)
            or len(set(self.chain_lengths)) != len(self.chain_lengths)
        ):
            raise ValueError("chain_lengths must contain distinct positive integers")
        if self.length_sampling not in {"balanced", "uniform"}:
            raise ValueError("length_sampling must be balanced or uniform")
        if self.length_sampling == "balanced" and self.num_examples % len(self.chain_lengths):
            raise ValueError("balanced sampling requires num_examples divisible by the number of lengths")
        if self.num_bindings < max(self.chain_lengths):
            raise ValueError("num_bindings must cover the longest chain")
        if self.variable_pool_size < self.num_bindings:
            raise ValueError("variable_pool_size must be at least num_bindings")
        probability = self.distractor_reference_probability
        if (
            type(probability) not in (int, float)
            or not math.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise ValueError("distractor_reference_probability must be between 0 and 1")
        if not isinstance(self.serialization, SerializationConfig):
            raise ValueError("serialization must be a SerializationConfig")
        variables = {f"{self.serialization.variable_prefix}{i}" for i in range(self.variable_pool_size)}
        values = {f"{self.serialization.value_prefix}{i}" for i in range(self.value_pool_size)}
        if variables & values:
            raise ValueError("variable and terminal value vocabularies must be disjoint")

    @classmethod
    def from_dict(cls, values: Mapping):
        if not isinstance(values, Mapping):
            raise ValueError("dataset configuration must be a mapping")
        fields = dict(values)
        try:
            fields["chain_lengths"] = tuple(fields["chain_lengths"])
            fields["serialization"] = SerializationConfig(**fields.get("serialization", {}))
            return cls(**fields)
        except (KeyError, TypeError) as error:
            raise ValueError(f"invalid dataset configuration: {error}") from error


def _rng(seed: int, stream: str) -> random.Random:
    material = f"{GENERATOR_VERSION}:{seed}:{stream}".encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(material).digest(), "big"))


def resolve(bindings: list[dict], query: str) -> list[dict]:
    """Return every visited binding, including the final terminal lookup."""
    table = {}
    for binding in bindings:
        if set(binding) != {"variable", "kind", "target"}:
            raise ValueError("a binding needs variable, kind, and target fields")
        if any(not isinstance(binding[name], str) or not binding[name] for name in binding):
            raise ValueError("binding fields must be nonempty strings")
        if binding["kind"] not in {"reference", "terminal"}:
            raise ValueError("binding kind must be reference or terminal")
        variable = binding["variable"]
        if variable in table:
            raise ValueError(f"duplicate binding for {variable}")
        table[variable] = binding
    for binding in bindings:
        if binding["kind"] == "reference" and binding["target"] not in table:
            raise ValueError(f"undefined reference {binding['target']}")
        if binding["kind"] == "terminal" and binding["target"] in table:
            raise ValueError("terminal values and variables must be disjoint")

    trajectory = []
    visited = set()
    variable = query
    while True:
        if variable not in table:
            raise ValueError(f"undefined query or reference {variable}")
        if variable in visited:
            raise ValueError(f"cycle encountered at {variable}")
        visited.add(variable)
        binding = table[variable]
        trajectory.append(dict(binding))
        if binding["kind"] == "terminal":
            return trajectory
        variable = binding["target"]


def serialize_input(bindings: list[dict], query: str, config: SerializationConfig) -> str:
    """Serialize only the context and query, in the supplied binding order."""
    if config.format == "json":
        canonical_bindings = [
            {"variable": binding["variable"], "kind": binding["kind"], "target": binding["target"]}
            for binding in bindings
        ]
        content = {"bindings": canonical_bindings, "query": query}
        if config.query_position == "first":
            content = {"query": query, "bindings": canonical_bindings}
        return json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    statements = [
        f"{binding['variable']}{config.assignment_separator}{binding['target']}"
        for binding in bindings
    ]
    query_text = f"{config.query_prefix}{query}"
    if config.query_position == "first":
        statements.insert(0, query_text)
    else:
        statements.append(query_text)
    return config.binding_separator.join(statements)


class VariableBindingDataset:
    """Map-style dataset, independent of global RNG state and access order.

    Items are plain dictionaries. Tokenization and batching can be added later.
    """

    def __init__(self, config: DatasetConfig):
        self.config = config
        rng = _rng(config.seed, "lengths")
        if config.length_sampling == "balanced":
            lengths = list(config.chain_lengths) * (config.num_examples // len(config.chain_lengths))
            rng.shuffle(lengths)
        else:
            lengths = rng.choices(config.chain_lengths, k=config.num_examples)
        self.lengths = tuple(lengths)

    def __len__(self) -> int:
        return self.config.num_examples

    def __iter__(self) -> Iterator[dict]:
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index: int) -> dict:
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError("example index is outside the dataset")
        config = self.config
        rng = _rng(config.seed, f"example:{index}")
        length = self.lengths[index]
        variable_ids = rng.sample(range(config.variable_pool_size), config.num_bindings)
        variables = [f"{config.serialization.variable_prefix}{value}" for value in variable_ids]

        def terminal_value():
            return f"{config.serialization.value_prefix}{rng.randrange(config.value_pool_size)}"

        bindings = [
            {"variable": variables[i], "kind": "reference", "target": variables[i + 1]}
            for i in range(length - 1)
        ]
        bindings.append({"variable": variables[length - 1], "kind": "terminal", "target": terminal_value()})

        # New distractors can point only to existing nodes, which guarantees a DAG.
        for variable in variables[length:]:
            if rng.random() < config.distractor_reference_probability:
                target = rng.choice(bindings)["variable"]
                kind = "reference"
            else:
                target = terminal_value()
                kind = "terminal"
            bindings.append({"variable": variable, "kind": kind, "target": target})
        if config.serialization.shuffle_bindings:
            rng.shuffle(bindings)
        query = variables[0]
        trajectory = resolve(bindings, query)
        return {
            "schema_version": SCHEMA_VERSION,
            "example_id": index,
            "chain_length": length,
            "query": query,
            "bindings": bindings,
            "input_text": serialize_input(bindings, query, config.serialization),
            "answer": trajectory[-1]["target"],
            "trajectory": trajectory,
        }


def validate_record(record: dict, config: DatasetConfig) -> None:
    """Check a loaded record against its bindings and serialization configuration."""
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported record schema version")
    if type(record["example_id"]) is not int or record["example_id"] < 0:
        raise ValueError("example_id must be a nonnegative integer")
    bindings = record["bindings"]
    trajectory = resolve(bindings, record["query"])
    if type(record["chain_length"]) is not int or record["chain_length"] not in config.chain_lengths:
        raise ValueError("chain length is outside configured lengths")
    if len(bindings) != config.num_bindings or len(trajectory) != record["chain_length"]:
        raise ValueError("binding count or trajectory length is inconsistent")
    if trajectory != record["trajectory"] or trajectory[-1]["target"] != record["answer"]:
        raise ValueError("trajectory or answer does not match the bindings")
    for binding in bindings:
        resolve(bindings, binding["variable"])
    expected_input = serialize_input(bindings, record["query"], config.serialization)
    if expected_input != record["input_text"]:
        raise ValueError("input_text does not match the configured serialization")


def config_dict(config: DatasetConfig) -> dict:
    """Return JSON-compatible configuration metadata."""
    values = asdict(config)
    values["chain_lengths"] = list(config.chain_lengths)
    return values
