"""Verify matched initialization, data, RNG streams, and persisted split identity."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch
import numpy as np

from .experiment_data import FullBatchStream, read_records, semantic_key
from .experiments import CONDITIONS


def verify(root, seeds):
    report = {"matched_groups": [], "splits": {}}
    seen_examples, seen_contexts = set(), set()
    for seed in seeds:
        directory = root / "data" / f"seed{seed}"
        manifest = json.loads((directory / "manifest.json").read_text())
        split_depths = {}
        seed_initialization = None
        for name, entry in manifest["splits"].items():
            records = read_records(directory / entry["file"])
            split_depths[name] = [record["chain_length"] for record in records]
            examples = [semantic_key(record) for record in records]
            contexts = [hashlib.sha256(json.dumps(sorted(record["bindings"], key=lambda binding: binding["variable"]), sort_keys=True).encode()).hexdigest()
                        for record in records]
            if len(set(examples)) != len(examples) or seen_examples.intersection(examples):
                raise AssertionError("semantic examples collide within/across primary splits or seeds")
            if len(set(contexts)) != len(contexts) or seen_contexts.intersection(contexts):
                raise AssertionError("binding contexts collide within/across primary splits or seeds")
            seen_examples.update(examples)
            seen_contexts.update(contexts)
            if hashlib.sha256((directory / entry["file"]).read_bytes()).hexdigest() != entry["sha256"]:
                raise AssertionError("split file checksum mismatch")
            canonical = hashlib.sha256()
            for record in records:
                canonical.update((json.dumps(record, sort_keys=True) + "\n").encode())
            membership = hashlib.sha256("\n".join(sorted(semantic_key(record) for record in records)).encode()).hexdigest()
            report["splits"][f"seed{seed}/{name}"] = {"count": len(records), "canonical_records_sha256": canonical.hexdigest(),
                                                        "order_invariant_membership_sha256": membership}
        for experiment in ("A", "B"):
            states = [torch.load(root / "runs" / f"{experiment}_{condition}_seed{seed}" / "last.pt",
                                 map_location="cpu", weights_only=False) for condition in CONDITIONS]
            configs = [state["config"] for state in states]
            if seed_initialization is None:
                seed_initialization = configs[0]["initialization_sha256"]
            elif configs[0]["initialization_sha256"] != seed_initialization:
                raise AssertionError("initialization differs between A and B within a seed")
            for key in ("initialization_sha256", "train_split_sha256", "validation_split_sha256", "model", "heads", "training", "output_vocabulary"):
                if any(config[key] != configs[0][key] for config in configs[1:]):
                    raise AssertionError(f"matched control mismatch for {experiment}, seed {seed}, {key}")
            for state in states[1:]:
                if state["batch_stream"] != states[0]["batch_stream"]:
                    raise AssertionError("batch cursors differ")
                if not torch.equal(state["rng"]["torch"], states[0]["rng"]["torch"]):
                    raise AssertionError("CPU random streams differ")
                if any(not torch.equal(left, right) for left, right in zip(state["rng"]["cuda"], states[0]["rng"]["cuda"], strict=True)):
                    raise AssertionError("CUDA random streams differ")
                if state["rng"]["python"] != states[0]["rng"]["python"]:
                    raise AssertionError("Python random streams differ")
                left, right = state["rng"]["numpy"], states[0]["rng"]["numpy"]
                if left[0] != right[0] or not np.array_equal(left[1], right[1]) or left[2:] != right[2:]:
                    raise AssertionError("NumPy random streams differ")
            stream = FullBatchStream(list(range(manifest["splits"][f"{experiment}_train"]["config"]["num_examples"])), 32, seed)
            first_batches = [stream.next_records() for _ in range(3)]
            stream = FullBatchStream(list(range(len(split_depths[f"{experiment}_train"]))), 32, seed)
            presentations = Counter()
            depths = split_depths[f"{experiment}_train"]
            for _ in range(states[0]["counters"]["step"]):
                presentations.update(depths[index] for index in stream.next_records())
            report["matched_groups"].append({"experiment": experiment, "seed": seed, "conditions": list(CONDITIONS),
                "initialization_sha256": configs[0]["initialization_sha256"], "steps": states[0]["counters"]["step"],
                "examples_presented": states[0]["counters"]["examples_processed"], "rng_streams_exact": True,
                "first_three_batch_indices": first_batches, "training_presentations_by_depth": dict(presentations)})
    report.update(unique_semantic_examples=len(seen_examples), unique_binding_contexts=len(seen_contexts),
                  cross_seed_and_split_collisions=0, context_definition="complete named bindings sorted by variable; query excluded")
    (root / "matched_controls.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/study"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.seeds), indent=2))


if __name__ == "__main__":
    main()
