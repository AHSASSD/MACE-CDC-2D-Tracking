"""Run the bundled observed-hit demo using the CPU."""

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
output = root / "result.json"
if output.exists():
    output = root / f"result-{datetime.now():%Y%m%d-%H%M%S-%f}.json"

subprocess.run(
    [
        sys.executable, "-X", "utf8", str(root / "两级寻迹补轨.py"),
        "--event", "0", "--input-npz", str(root / "example_event.npz"),
        "--output", str(output),
    ],
    env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
    check=True,
)
with output.open(encoding="utf-8") as stream:
    candidates = json.load(stream)["candidates"]
seeds = sum(candidate["seed_ready"] for candidate in candidates)
print(f"{len(candidates)} candidates, {seeds} coarse 3D seeds")
print(output)
