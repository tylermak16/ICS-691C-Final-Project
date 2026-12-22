"""Verify the public snapshot and reproduce the primary accuracy summaries without PyTorch."""
import csv
import hashlib
from itertools import product
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

DATA = Path(__file__).resolve().parents[1] / "results" / "2026-12-07"


def rows(file):
    with (DATA / file).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    files = json.loads((DATA / "SNAPSHOT.json").read_text())["files"]
    for item in files:
        path = DATA / item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Checksum mismatch: {path.name}")
    cells = list(product("AB", ["final", "repeated", "intermediate"], range(1, 9)))
    scores = {cell: {} for cell in cells}
    for row in rows("accuracy_by_run.csv"):
        key = row["experiment"], row["condition"], int(row["depth"])
        seed = int(row["seed"])
        if seed in scores[key] or (int(row["steps"]), int(row["examples_processed"]), int(row["count"])) != (20000, 640000, 1024):
            raise ValueError(f"Duplicate or unexpected budget: {key}, seed {seed}")
        score = int(row["correct"]) / 1024
        if not 0 <= score <= 1 or not isclose(score, float(row["accuracy"])):
            raise ValueError(f"Inconsistent accuracy: {key}, seed {seed}")
        scores[key][seed] = score
    pending = set(cells)
    for row in rows("accuracy_aggregate.csv"):
        key = row["experiment"], row["condition"], int(row["depth"])
        pending.remove(key)
        values = scores[key]
        if set(values) != {11, 22, 33} or int(row["n_seeds"]) != 3:
            raise ValueError(f"Missing or unexpected seed: {key}")
        for field, statistic in (("mean", mean), ("sample_sd", stdev)):
            if not isclose(statistic(values.values()), float(row[field]), abs_tol=1e-12):
                raise ValueError(f"Aggregate mismatch: {key}, {field}")
    if pending:
        raise ValueError(f"Missing summaries: {pending}")
    print(f"Verified {len(files)} file hashes and {len(cells)} accuracy summaries across 18 runs.")
    print("Original depth 3 test accuracy (mean +/- sample SD)")
    for (experiment, condition, depth), values in scores.items():
        if depth == 3:
            print(f"{experiment} {condition:13} {mean(values.values()):6.1%} +/- {stdev(values.values()):.1%}")


if __name__ == "__main__":
    main()
