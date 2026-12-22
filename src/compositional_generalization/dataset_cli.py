"""Generate and inspect versioned JSONL datasets from explicit YAML settings."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile

import yaml

from .data import (
    CHAIN_LENGTH_CONVENTION,
    GENERATOR_VERSION,
    SCHEMA_VERSION,
    DatasetConfig,
    VariableBindingDataset,
    config_dict,
    validate_record,
)


def _source_metadata() -> dict:
    source_directory = Path(__file__).resolve().parent
    repository = source_directory.parents[1]
    metadata = {
        "python_version": platform.python_version(),
        "source_sha256": {
            name: hashlib.sha256((source_directory / name).read_bytes()).hexdigest()
            for name in ("data.py", "dataset_cli.py")
        },
        "git_commit": None,
        "git_dirty": None,
    }
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository, capture_output=True, text=True, check=True
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repository, capture_output=True, text=True, check=True
        )
        metadata.update(git_commit=commit.stdout.strip(), git_dirty=bool(status.stdout.strip()))
    except (OSError, subprocess.CalledProcessError):
        pass
    return metadata


def write_dataset(config: DatasetConfig, output: Path) -> dict:
    """Publish a complete dataset directory, refusing to replace existing output."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        directory = Path(temporary)
        with (directory / "examples.jsonl").open("wb") as stream:
            for record in VariableBindingDataset(config):
                line = (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
                stream.write(line)
                digest.update(line)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "generator_version": GENERATOR_VERSION,
            "chain_length_convention": CHAIN_LENGTH_CONVENTION,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": config_dict(config),
            "records_sha256": digest.hexdigest(),
            "source": _source_metadata(),
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        directory.rename(output)
    return manifest


def inspect_dataset(directory: Path, num_previews: int = 3) -> dict:
    """Validate all records and the checksum, then return counts and previews."""
    if num_previews < 0:
        raise ValueError("number of previews must be nonnegative")
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["schema_version"] != SCHEMA_VERSION
        or manifest["generator_version"] != GENERATOR_VERSION
        or manifest["chain_length_convention"] != CHAIN_LENGTH_CONVENTION
    ):
        raise ValueError("unsupported dataset schema, generator, or chain-length convention")
    config = DatasetConfig.from_dict(manifest["config"])
    expected_lengths = VariableBindingDataset(config).lengths
    digest = hashlib.sha256()
    lengths = Counter()
    answers = Counter()
    terminal_counts = Counter()
    input_hashes = set()
    previews = []
    count = 0
    with (directory / "examples.jsonl").open("rb") as stream:
        for index, line in enumerate(stream):
            digest.update(line)
            try:
                record = json.loads(line)
                validate_record(record, config)
                if index >= len(expected_lengths) or record["example_id"] != index:
                    raise ValueError("unexpected example index or extra record")
                if record["chain_length"] != expected_lengths[index]:
                    raise ValueError("chain length does not match the seeded schedule")
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"invalid record at line {index + 1}: {error}") from error
            count += 1
            lengths[record["chain_length"]] += 1
            answers[record["answer"]] += 1
            num_terminals = sum(binding["kind"] == "terminal" for binding in record["bindings"])
            terminal_counts[num_terminals] += 1
            input_hashes.add(hashlib.sha256(record["input_text"].encode("utf-8")).digest())
            if len(previews) < num_previews:
                previews.append(record)
    if count != config.num_examples:
        raise ValueError(f"expected {config.num_examples} records, found {count}")
    if digest.hexdigest() != manifest["records_sha256"]:
        raise ValueError("examples.jsonl checksum does not match manifest")
    return {
        "num_examples": count,
        "chain_length_convention": CHAIN_LENGTH_CONVENTION,
        "chain_length_counts": dict(sorted(lengths.items())),
        "answer_counts": dict(sorted(answers.items())),
        "terminal_binding_counts": dict(sorted(terminal_counts.items())),
        "duplicate_serialized_inputs": count - len(input_hashes),
        "records_sha256": digest.hexdigest(),
        "examples": previews,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="write a new dataset directory")
    generate.add_argument("--config", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--num-examples", type=int)
    generate.add_argument("--seed", type=int)
    generate.add_argument("--chain-lengths", type=int, nargs="+")
    generate.add_argument("--num-bindings", type=int)
    generate.add_argument("--format", choices=("assignments", "json"))
    inspect = commands.add_parser("inspect", help="validate records and display a summary")
    inspect.add_argument("directory", type=Path)
    inspect.add_argument("--examples", type=int, default=3)
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "inspect":
            result = inspect_dataset(arguments.directory, arguments.examples)
        else:
            values = yaml.safe_load(arguments.config.read_text(encoding="utf-8"))
            if not isinstance(values, dict):
                raise ValueError("configuration must be a YAML mapping")
            for key in ("num_examples", "seed", "chain_lengths", "num_bindings"):
                override = getattr(arguments, key)
                if override is not None:
                    values[key] = override
            if arguments.format is not None:
                values.setdefault("serialization", {})["format"] = arguments.format
            manifest = write_dataset(DatasetConfig.from_dict(values), arguments.output)
            result = {
                "directory": str(arguments.output.resolve()),
                "num_examples": manifest["config"]["num_examples"],
                "records_sha256": manifest["records_sha256"],
            }
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
