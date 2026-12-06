"""Run the bundled observed-hit demo using the CPU."""

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent


def compatible_python():
    active = os.environ.get("CONDA_PREFIX")
    conda = Path(sys.base_prefix) / "envs"
    candidates = [Path(sys.executable)]
    if active:
        candidates.insert(0, Path(active) / "python.exe")
    candidates.extend(sorted(conda.glob("*/python.exe")))
    candidates.append(root / ".venv" / "Scripts" / "python.exe")
    check = "import torch, torch_geometric, numpy, scipy, networkx, pandas, sklearn"
    for python in dict.fromkeys(candidates):
        if python.is_file() and subprocess.run(
            [str(python), "-c", check],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        ).returncode == 0:
            return python
    return None


if "--reuse-environment" in sys.argv:
    python = compatible_python()
    if python is None:
        sys.exit(3)
    print(f"Using Python: {python}", flush=True)
    result = subprocess.run([str(python), "-X", "utf8", str(__file__)], check=False)
    sys.exit(0 if result.returncode == 0 else 1)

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
