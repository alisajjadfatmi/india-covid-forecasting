from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.forecast import build_model_table  # noqa: E402


dates = pd.date_range("2021-01-03", periods=7, freq="W-SUN")
panel = pd.DataFrame(
    {
        "state": "XX",
        "state_name": "Example",
        "date": dates,
        "cases": [10, 20, 30, 40, 50, 60, 70],
        "retail_mobility": [1, 2, 3, 4, 5, 6, 7],
        "workplace_mobility": [1, 2, 3, 4, 5, 6, 7],
        "residential_mobility": [1, 2, 3, 4, 5, 6, 7],
        "population_2011": 1_000_000,
    }
)

table = build_model_table(panel)
row = table.iloc[0]
assert row["date"] == dates[4]
assert np.isclose(row["log_cases_current"], np.log1p(50))
assert np.isclose(row["log_cases_lag_1"], np.log1p(40))
assert row["retail_mobility_lag_1"] == 4
assert row["target_cases"] == 60
assert row["target_week"] == dates[5]
print("Feature timing test passed: every predictor predates its target.")
