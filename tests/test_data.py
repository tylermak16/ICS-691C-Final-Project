from collections import Counter
import json
from pathlib import Path
import random

import pytest
import yaml

from compositional_generalization.data import (
    DatasetConfig,
    SerializationConfig,
    VariableBindingDataset,
    config_dict,
    resolve,
    serialize_input,
    validate_record,
)
from compositional_generalization.dataset_cli import inspect_dataset, main, write_dataset


def config(**overrides):
    values = {
        "num_examples": 12,
        "chain_lengths": (1, 2, 3),
        "seed": 42,
        "length_sampling": "balanced",
        "num_bindings": 12,
        "variable_pool_size": 32,
        "value_pool_size": 8,
        "distractor_reference_probability": 0.5,
    }
    values.update(overrides)
    return DatasetConfig(**values)


def independent_walk(bindings, query):
    """Small test oracle, bounded so a cycle fails instead of hanging."""
    table = {binding["variable"]: binding for binding in bindings}
    path = []
    for _ in range(len(bindings)):
        binding = table[query]
        path.append(binding)
        if binding["kind"] == "terminal":
            return path
        query = binding["target"]
    raise AssertionError("walk did not terminate")


def test_lookup_count_includes_terminal():
    bindings = [
        {"variable": "c", "kind": "terminal", "target": "VALUE"},
        {"variable": "a", "kind": "reference", "target": "b"},
        {"variable": "b", "kind": "reference", "target": "c"},
    ]
    assert [step["variable"] for step in resolve(bindings, "a")] == ["a", "b", "c"]
    assert resolve(bindings, "c") == [bindings[0]]


@pytest.mark.parametrize("seed", [0, 1, -7, 913])
@pytest.mark.parametrize("length", [1, 3, 4, 8, 12])
def test_generated_paths_and_all_distractors_terminate(seed, length):
    settings = config(seed=seed, chain_lengths=(length,))
    for record in VariableBindingDataset(settings):
        bindings = record["bindings"]
        assert len({binding["variable"] for binding in bindings}) == settings.num_bindings
        path = independent_walk(bindings, record["query"])
        assert record["trajectory"] == path
        assert len(path) == length
        assert record["answer"] == path[-1]["target"]
        assert all(step["kind"] == "reference" for step in path[:-1])
        assert path[-1]["kind"] == "terminal"
        for binding in bindings:
            independent_walk(bindings, binding["variable"])
        validate_record(record, settings)


def test_experiment_presets():
    root = Path(__file__).resolve().parents[1]
    for experiment, expected in (("a", {3: 12}), ("b", {1: 4, 2: 4, 3: 4})):
        values = yaml.safe_load((root / "configs" / f"train_{experiment}.yaml").read_text())
        dataset = VariableBindingDataset(DatasetConfig.from_dict(values))
        lengths = [record["chain_length"] for record in dataset]
        assert Counter(lengths) == expected
        if experiment == "b":
            assert lengths != sorted(lengths)


def test_reproducibility_random_access_and_rng_isolation():
    state = random.getstate()
    first = VariableBindingDataset(config())
    expected = list(first)
    second = VariableBindingDataset(config())
    assert [second[index] for index in reversed(range(len(second)))][::-1] == expected
    assert first[0] == first[0]
    assert random.getstate() == state
    assert list(VariableBindingDataset(config(seed=43))) != expected
    modified = first[0]
    modified["trajectory"][0]["target"] = "mutated"
    assert first[0] == expected[0]
    for index in (-1, len(first), True, "0"):
        with pytest.raises(IndexError):
            first[index]


def test_uniform_lengths_and_distractor_probability_extremes():
    uniform = VariableBindingDataset(config(num_examples=11, length_sampling="uniform"))
    assert len(uniform) == 11
    assert set(uniform.lengths) <= {1, 2, 3}
    assert uniform.lengths == VariableBindingDataset(uniform.config).lengths
    for probability in (0, 1):
        dataset = VariableBindingDataset(config(distractor_reference_probability=probability))
        for record in dataset:
            terminals = sum(binding["kind"] == "terminal" for binding in record["bindings"])
            expected = 1 if probability == 1 else dataset.config.num_bindings - record["chain_length"] + 1
            assert terminals == expected


@pytest.mark.parametrize("query_position", ["first", "last"])
@pytest.mark.parametrize("format", ["assignments", "json"])
def test_serialization_contains_context_and_query(query_position, format):
    serialization = SerializationConfig(
        format=format,
        query_position=query_position,
        shuffle_bindings=False,
        binding_separator="\n",
        assignment_separator=" := ",
        query_prefix="resolve ",
        variable_prefix="var_",
        value_prefix="value_",
    )
    record = VariableBindingDataset(config(serialization=serialization))[0]
    text = record["input_text"]
    if format == "json":
        content = json.loads(text)
        assert set(content) == {"query", "bindings"}
        assert content["bindings"] == record["bindings"]
        assert list(content)[0 if query_position == "first" else -1] == "query"
    else:
        lines = text.splitlines()
        assert len(lines) == 13
        assert lines[0 if query_position == "first" else -1] == f"resolve {record['query']}"
        assert " := " in text
    assert text == serialize_input(record["bindings"], record["query"], serialization)
    validate_record(record, config(serialization=serialization))


@pytest.mark.parametrize("overrides", [
    {"num_examples": 0}, {"num_examples": True}, {"num_examples": 11},
    {"chain_lengths": ()}, {"chain_lengths": (0,)}, {"chain_lengths": (1, 1)},
    {"chain_lengths": (True,)}, {"chain_lengths": (13,)},
    {"num_bindings": 2}, {"variable_pool_size": 4}, {"value_pool_size": 0},
    {"seed": 1.5}, {"length_sampling": "unknown"},
    {"distractor_reference_probability": -0.1}, {"distractor_reference_probability": 1.1},
    {"distractor_reference_probability": float("nan")},
    {"serialization": SerializationConfig(variable_prefix="val")},
])
def test_invalid_generation_settings_are_rejected(overrides):
    with pytest.raises(ValueError):
        config(**overrides)


@pytest.mark.parametrize("overrides", [
    {"format": "unknown"}, {"query_position": "middle"}, {"shuffle_bindings": "true"},
    {"assignment_separator": ""}, {"variable_prefix": "bad prefix"},
])
def test_invalid_serialization_settings_are_rejected(overrides):
    with pytest.raises(ValueError):
        SerializationConfig(**overrides)


def test_configuration_round_trip_and_unknown_fields():
    settings = config()
    assert DatasetConfig.from_dict(json.loads(json.dumps(config_dict(settings)))) == settings
    with pytest.raises(ValueError, match="invalid dataset configuration"):
        DatasetConfig.from_dict({**config_dict(settings), "typo": 123})


@pytest.mark.parametrize("bindings,query", [
    ([{"variable": "a", "kind": "reference", "target": "a"}], "a"),
    ([{"variable": "a", "kind": "reference", "target": "b"},
      {"variable": "b", "kind": "reference", "target": "a"}], "a"),
    ([{"variable": "a", "kind": "reference", "target": "missing"}], "a"),
    ([{"variable": "a", "kind": "terminal", "target": "a"}], "a"),
    ([{"variable": "a", "kind": "terminal", "target": "value"}] * 2, "a"),
    ([{"variable": "a", "kind": "terminal", "target": "value"}], "missing"),
    ([{"variable": "a", "kind": "unknown", "target": "value"}], "a"),
])
def test_invalid_bindings_are_rejected(bindings, query):
    with pytest.raises(ValueError):
        resolve(bindings, query)


def test_write_inspect_and_reproduce_bytes(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    settings = config()
    first_manifest = write_dataset(settings, first)
    second_manifest = write_dataset(settings, second)
    assert (first / "examples.jsonl").read_bytes() == (second / "examples.jsonl").read_bytes()
    assert first_manifest["records_sha256"] == second_manifest["records_sha256"]
    report = inspect_dataset(first, num_previews=2)
    assert report["num_examples"] == 12
    assert report["chain_length_counts"] == {1: 4, 2: 4, 3: 4}
    assert len(report["examples"]) == 2
    assert first_manifest["source"]["source_sha256"]["data.py"]
    with pytest.raises(FileExistsError):
        write_dataset(settings, first)
    assert json.loads((first / "manifest.json").read_text()) == first_manifest


@pytest.mark.parametrize("corruption", ["checksum", "truncated", "trajectory", "answer", "input_text"])
def test_inspection_detects_corruption(tmp_path, corruption):
    directory = tmp_path / "dataset"
    write_dataset(config(), directory)
    path = directory / "examples.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    if corruption == "checksum":
        lines[0] = b" " + lines[0]
    elif corruption == "truncated":
        lines.pop()
    else:
        record = json.loads(lines[0])
        record[corruption] = [] if corruption == "trajectory" else "corrupted"
        lines[0] = (json.dumps(record) + "\n").encode()
    path.write_bytes(b"".join(lines))
    with pytest.raises(ValueError):
        inspect_dataset(directory)


def test_failed_write_does_not_publish_partial_dataset(tmp_path, monkeypatch):
    def failed_iteration(self):
        yield self[0]
        raise RuntimeError("simulated interrupted generation")

    monkeypatch.setattr(VariableBindingDataset, "__iter__", failed_iteration)
    with pytest.raises(RuntimeError, match="interrupted"):
        write_dataset(config(), tmp_path / "dataset")
    assert list(tmp_path.iterdir()) == []


def test_cli_overrides_for_longer_evaluation(tmp_path, capsys):
    root = Path(__file__).resolve().parents[1]
    destination = tmp_path / "evaluation"
    main([
        "generate", "--config", str(root / "configs" / "train_b.yaml"),
        "--output", str(destination), "--num-examples", "10", "--chain-lengths", "4", "8",
        "--seed", "300", "--format", "json",
    ])
    assert json.loads(capsys.readouterr().out)["num_examples"] == 10
    main(["inspect", str(destination), "--examples", "0"])
    report = json.loads(capsys.readouterr().out)
    assert report["chain_length_counts"] == {"4": 5, "8": 5}
    assert report["examples"] == []
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["config"]["seed"] == 300
    assert manifest["config"]["serialization"]["format"] == "json"


def test_cli_reports_invalid_settings_without_creating_output(tmp_path, capsys):
    root = Path(__file__).resolve().parents[1]
    with pytest.raises(SystemExit) as error:
        main([
            "generate", "--config", str(root / "configs" / "train_b.yaml"),
            "--output", str(tmp_path / "invalid"), "--chain-lengths", "17",
        ])
    assert error.value.code == 2
    assert "longest chain" in capsys.readouterr().err
    assert not (tmp_path / "invalid").exists()
