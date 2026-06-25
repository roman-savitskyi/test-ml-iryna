"""
A (finalize) step 1: calibration statistics for the real-calibrated electorate.

The demographics->preference signal in the real data is weak, so instead of
trusting per-voter predictions we calibrate the simulated electorate to match
the REAL preference distribution. This stores:
  - real_mean / real_std / real_corr : the real joint preference distribution
    (from the 74 dataset_real rows), used to shape the sampled electorate
  - synth_pred_mean / synth_pred_std : the model's prediction marginals on the
    synthetic data, used to standardize the weak demographic "tilt"

Run:  python -m predictions.compute_calibration_stats
"""
import json

import numpy as np
import pandas as pd

from predictions.load_model import load_model
from predictions.ml_config import ML_MODELS_DIR, MODEL_OUTPUT_COLS

CALIB_PATH = ML_MODELS_DIR / "calibration_stats.json"
DATA_DIR = ML_MODELS_DIR.parent / "data"
TRAIN_PATH = DATA_DIR / "data" / "non-linear-voters.csv"
REAL_PATH = DATA_DIR / "dataset_real.csv"
ID_COLS = ["voter_id", "snapshot_id", "base_voter_id", "source"]
CORR_SHRINK = 0.1  # shrink real corr toward identity (74 rows -> noisy covariance)


def main():
    real = pd.read_csv(REAL_PATH)
    yr = real[MODEL_OUTPUT_COLS].to_numpy(dtype=float)
    real_mean = yr.mean(0)
    real_std = yr.std(0)
    corr = np.corrcoef(yr, rowvar=False)
    corr = (1 - CORR_SHRINK) * corr + CORR_SHRINK * np.eye(len(MODEL_OUTPUT_COLS))

    model = load_model()
    synth = pd.read_csv(TRAIN_PATH)
    synth = synth[synth["source"] == "synth"] if "source" in synth.columns else synth
    Xs = synth.drop(columns=[c for c in MODEL_OUTPUT_COLS + ID_COLS if c in synth.columns])
    pred = np.asarray(model.predict(Xs), dtype=float)

    stats = {
        "columns": MODEL_OUTPUT_COLS,
        "real_mean": real_mean.tolist(),
        "real_std": real_std.tolist(),
        "real_corr": corr.tolist(),
        "synth_pred_mean": pred.mean(0).tolist(),
        "synth_pred_std": pred.std(0).tolist(),
    }
    CALIB_PATH.write_text(json.dumps(stats, indent=2))
    print(f"Saved calibration stats -> {CALIB_PATH.name}")
    print(f"{'target':<36}{'real μ':>9}{'real σ':>9}{'pred μ':>9}{'pred σ':>9}")
    for i, c in enumerate(MODEL_OUTPUT_COLS):
        print(f"{c:<36}{real_mean[i]:>9.2f}{real_std[i]:>9.2f}"
              f"{pred.mean(0)[i]:>9.2f}{pred.std(0)[i]:>9.2f}")


if __name__ == "__main__":
    main()
