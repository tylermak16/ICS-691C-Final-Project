"""Capture the software and CUDA runtime used for reproducibility."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch

from .experiments import snapshot_source
from .training.runner import seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/study_table"))
    root = parser.parse_args().root
    seed_everything(1234, True)
    properties = torch.cuda.get_device_properties(0)
    driver = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True, check=True)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    report = {"recorded_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
        "torch": torch.__version__, "torch_cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "gpu": {"name": properties.name, "compute_capability": [properties.major, properties.minor],
                "total_memory_bytes": properties.total_memory, "multiprocessors": properties.multi_processor_count},
        "nvidia_smi": driver.stdout.strip(), "git_head_at_snapshot": git.stdout.strip(),
        "base_commit": "9895470", "source_snapshot": str(snapshot_source(root).resolve()),
        "packages": {distribution.metadata["Name"]: distribution.version for distribution in importlib.metadata.distributions()}}
    (root / "environment_snapshot.json").write_text(json.dumps(report, indent=2))
    print(f"Saved environment snapshot in {root}")


if __name__ == "__main__":
    main()
