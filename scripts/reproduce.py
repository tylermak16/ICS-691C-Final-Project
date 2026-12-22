"""Run the paper's fixed protocol or just the short GPU memorization check."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "outputs" / "study_table"
SEEDS = ["--seeds", "11", "22", "33"]
MODEL = ["--embedding-scale", "1", "--representation", "binding_pairs"]


def run(module, *arguments):
    command = [sys.executable, "-m", "compositional_generalization." + module,
               *arguments, "--root", str(ROOT)]
    print("Running", module, *arguments, flush=True)
    subprocess.run(command, cwd=REPO, check=True,
                   env={**os.environ, "PYTHONPATH": str(REPO / "src")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["preflight", "train", "evaluate", "all"])
    stage = parser.parse_args().stage
    if stage in {"preflight", "train", "all"}:
        run("experiments", "preflight", "--steps", "600", *MODEL)
    if stage in {"train", "all"}:
        for steps in ("5000", "10000", "20000"):
            run("experiments", "train", *SEEDS, "--steps", steps, *MODEL)
    if stage in {"evaluate", "all"}:
        import json
        for seed in SEEDS[1:]:
            for experiment in ("A", "B"):
                for feedback in ("final", "repeated", "intermediate"):
                    name = f"{experiment}_{feedback}_seed{seed}"
                    summary = ROOT / "runs" / name / "summary.json"
                    if not summary.exists() or json.loads(summary.read_text())["step"] != 20000:
                        raise SystemExit(f"Finish training before evaluation. Incomplete run: {name}")
        run("study_integrity", *SEEDS)
        run("experiments", "evaluate", *SEEDS)
        run("shortcut_controls", "test", *SEEDS)
        for action in ("prepare", "evaluate"):
            run("composition", action, *SEEDS)
        for module in ("mechanistic", "causal_reuse", "invariance"):
            run(module, *SEEDS)
        for variant in ("early_mask", "termination_mask", "weak_auxiliary"):
            run("loss_sensitivity", variant, "--seed", "11", "--steps", "20000")
        for module in ("study_report", "data_audit", "study_figures",
                       "mechanistic_figures", "sensitivity_report", "verify_deliverables"):
            run(module)
        print("Analysis saved in", ROOT / "analysis")


if __name__ == "__main__":
    main()
