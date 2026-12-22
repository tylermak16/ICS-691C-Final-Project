"""Exercise the CPU walkthrough in isolation, including checkpoint reload."""
import json
from pathlib import Path
import subprocess
import sys


def test_quick_demo(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "quick_demo.py"
    subprocess.run(
        [sys.executable, str(script), "--steps", "2", "--output", str(tmp_path)],
        cwd=tmp_path, check=True, timeout=180,
    )
    directory, = tmp_path.glob("run-*")
    report = json.loads((directory / "results.json").read_text())
    assert report["training"]["device"] == "cpu"
    conditions = report["conditions"]
    assert set(conditions) == {"final", "repeated", "intermediate"}
    assert len({item["initialization"] for item in conditions.values()}) == 1
    for condition, item in conditions.items():
        assert (directory / condition / "last.pt").is_file()
        assert (directory / condition / "learning_curves.png").is_file()
        assert item["validation"]["count"] == 96
        for name in ("original", "two_chain"):
            rows = item[name]["accuracy_by_depth"]
            assert set(rows) == set(map(str, range(1, 9)))
            assert all(row["count"] == 32 and 0 <= row["correct"] <= 32 for row in rows.values())
            assert set(report[name + "_baselines"]) == set(rows)
