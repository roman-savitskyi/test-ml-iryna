"""
A (finalize) step 3: verify the real-calibrated electorate.

Checks that the simulated electorate now matches the REAL preference
distribution (per-target mean/std and correlation structure), and that the
election shares on the real electorate stay plausible.

Run:  python -m predictions.verify_calibration
"""
import json

import numpy as np
import pandas as pd

from predictions.helpers import sample_calibrated_preference
from predictions.load_model import load_model
from predictions.ml_config import CALIBRATION_STATS_PATH, MODEL_OUTPUT_COLS
from predictions.service import (
    predict_ideal_voter_vectors_by_regions,
    predict_president_similarities,
)
from predictions.test_election_outcomes import (
    CAND_BY_ID,
    CANDIDATE_IDS,
    DATA_PATH,
    REGIONS,
    _last_tour,
    build_voters,
)
from voting_systems.voting_results import presidential_result

ID_COLS = ["voter_id", "snapshot_id", "base_voter_id", "source"]
TRAIN_PATH = DATA_PATH.parent / "data" / "non-linear-voters.csv"


def _corr_offdiag_mae(a, b):
    iu = np.triu_indices(a.shape[0], 1)
    return np.abs(a[iu] - b[iu]).mean()


def main():
    stats = json.loads(CALIBRATION_STATS_PATH.read_text())
    real_mean = np.array(stats["real_mean"]); real_std = np.array(stats["real_std"])
    real_corr = np.array(stats["real_corr"])

    # Large simulated electorate: model predictions -> calibrated draws.
    model = load_model()
    synth = pd.read_csv(TRAIN_PATH)
    synth = synth[synth["source"] == "synth"].sample(3000, random_state=0)
    X = synth.drop(columns=[c for c in MODEL_OUTPUT_COLS + ID_COLS if c in synth.columns])
    preds = np.asarray(model.predict(X), dtype=float)
    sim = np.array([sample_calibrated_preference(p, seed=i) for i, p in enumerate(preds)])
    sim = np.clip(sim, [0, 0, 1, 0, 0, 0, 0, 1, 0], [10, 10, 5, 100, 10, 10, 10, 5, 10])

    print(f"\nSimulated electorate (n={len(sim)}) vs REAL distribution:")
    print(f"{'target':<36}{'real μ':>8}{'sim μ':>8}{'real σ':>8}{'sim σ':>8}")
    for i, c in enumerate(MODEL_OUTPUT_COLS):
        print(f"{c:<36}{real_mean[i]:>8.2f}{sim[:, i].mean():>8.2f}"
              f"{real_std[i]:>8.2f}{sim[:, i].std():>8.2f}")
    print(f"\nmean |Δμ| = {np.abs(real_mean - sim.mean(0)).mean():.2f}   "
          f"mean |Δσ| = {np.abs(real_std - sim.std(0)).mean():.2f}   "
          f"corr off-diag MAE = {_corr_offdiag_mae(real_corr, np.corrcoef(sim, rowvar=False)):.2f}")

    # Election plausibility on the real electorate (calibration is ON in service).
    real = pd.read_csv(DATA_PATH).reset_index(drop=True)
    gt = build_voters(real, use_ground_truth=True)
    predict_president_similarities(gt, CAND_BY_ID)
    gt_out = {s: _last_tour(r) for s, r in presidential_result(gt, CANDIDATE_IDS, REGIONS)[0].items()}

    sim_v = build_voters(real, use_ground_truth=False)
    sim_v = predict_ideal_voter_vectors_by_regions(sim_v)
    predict_president_similarities(sim_v, CAND_BY_ID)
    sim_out = {s: _last_tour(r) for s, r in presidential_result(sim_v, CANDIDATE_IDS, REGIONS)[0].items()}

    print("\n[fptp] vote shares:")
    print(f"  GROUND-TRUTH        : {gt_out['fptp'][1]}")
    print(f"  CALIBRATED electorate: {sim_out['fptp'][1]}")
    print("\nwinners per system (GT vs calibrated):")
    for s in gt_out:
        print(f"  {s:<10} GT={gt_out[s][0]:<18} calibrated={sim_out[s][0]}")


if __name__ == "__main__":
    main()
