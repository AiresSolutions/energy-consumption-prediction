"""Run the full pipeline: download -> preprocess -> train -> evaluate -> demo forecast."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

steps = [
    ("download_data.py", []),
    ("preprocess.py", []),
    ("train.py", []),
    ("evaluate.py", []),
    ("predict.py", ["--hours", "24"]),
]

for script, extra in steps:
    cmd = [PY, str(ROOT / "src" / script), *extra]
    print(f"\n{'#'*70}\n# {script}\n{'#'*70}")
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(f"step failed: {script} (exit {rc})")
print("\nAll steps finished. See outputs/ for plots and metrics.csv.")
