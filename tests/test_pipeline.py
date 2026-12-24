import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.runner import COLS

ROOT = Path(__file__).resolve().parents[1]


def test_quick_is_deterministic_and_schema():
    out = ROOT / "results" / "quick" / "e2_universality.csv"
    runs = []
    for _ in range(2):
        subprocess.run([sys.executable, "run_all.py", "--quick", "--only", "e2"], cwd=ROOT, check=True, capture_output=True)
        runs.append(out.read_bytes())
    assert runs[0] == runs[1]
    df = pd.read_csv(out)
    assert list(df.columns) == COLS and df.seed.nunique() > 1
