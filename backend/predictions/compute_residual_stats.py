"""
P3 step 1: calibrate the residual noise used to restore voter heterogeneity.

Computes the per-axis standard deviation of the model's residuals
(y_true - y_pred) on the training data and saves it next to the model as
residual_stats.json. The prediction service samples noise with these std's so
the simulated electorate keeps the spread the mean-model would otherwise lose.

Run:  python -m predictions.compute_residual_stats
"""
import json

import numpy as np
import pandas as pd

from predictions.load_model import load_model
from predictions.ml_config import RESIDUAL_STATS_PATH

TRAIN_PATH = (
    RESIDUAL_STATS_PATH.parent.parent / "data" / "data" / "non-linear-voters.csv"
)

# Target columns in the model's output order (= update_preferences indices).
Y_COLS = [
    "understand_government_institutions",
    "believe_government_institutions",
    "every_person_is_expert",
    "probability_take_part",
    "candidate_positive_importance",
    "candidate_negative_fair_importance",
    "like_easy_decision",
    "like_strong_leader_over_law",
    "person_or_government_importance",
]
DROP_NON_FEATURE = Y_COLS + ["voter_id", "snapshot_id", "base_voter_id", "source"]


def main():
    model = load_model()
    df = pd.read_csv(TRAIN_PATH)
    X = df.drop(columns=[c for c in DROP_NON_FEATURE if c in df.columns])
    y_true = df[Y_COLS].to_numpy(dtype=float)
    y_pred = np.asarray(model.predict(X), dtype=float)

    residual_std = (y_true - y_pred).std(0)
    stats = {col: float(s) for col, s in zip(Y_COLS, residual_std)}

    RESIDUAL_STATS_PATH.write_text(json.dumps(stats, indent=2))
    print(f"Saved residual std to {RESIDUAL_STATS_PATH}")
    for col, s in stats.items():
        print(f"  {col:<36} {s:.3f}")


if __name__ == "__main__":
    main()
