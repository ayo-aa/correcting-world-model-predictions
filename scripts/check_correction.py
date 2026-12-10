"""Run the CPU adapter, gradient, loss, checkpoint and token-layout checks."""

import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q",
                              "tests/test_correction.py"], cwd=root))
