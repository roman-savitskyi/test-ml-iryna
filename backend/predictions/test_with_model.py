"""
Full-pipeline check WITH the real trained model, on the real test sample.

Runs the production path end to end:
    dataset_real features -> model.predict (ideal vectors)
    -> predict_president_similarities (NEW normalized cosine)
    -> REAL voting systems

and compares it against the ground-truth-preferences run, to see how much the
model's prediction error moves the election outcome (vs the clean cosine fix).

Requires the pinned runtime (sklearn/pandas) so the .pkl unpickles.

Run:  python -m predictions.test_with_model
"""
import numpy as np
import pandas as pd

from predictions import ml_config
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


def _ideal_matrix(voters_by_region):
    return np.array([v.get_ideal_vector() for vs in voters_by_region.values() for v in vs])


def _outcome(voters_by_region):
    voting_result, _, _ = presidential_result(
        voters_by_region, CANDIDATE_IDS, REGIONS
    )
    return {sys: _last_tour(res) for sys, res in voting_result.items()}


def _run_model(df, *, sampling):
    ml_config.ENABLE_VOTER_SAMPLING = sampling
    vbr = build_voters(df, use_ground_truth=False)
    vbr = predict_ideal_voter_vectors_by_regions(vbr)
    ideal = _ideal_matrix(vbr)
    predict_president_similarities(vbr, CAND_BY_ID)
    return ideal, _outcome(vbr)


def main():
    df = pd.read_csv(DATA_PATH).reset_index(drop=True)

    # Ground-truth reference (real preferences from the dataset).
    vbr_gt = build_voters(df, use_ground_truth=True)
    gt_ideal = _ideal_matrix(vbr_gt)
    predict_president_similarities(vbr_gt, CAND_BY_ID)
    gt_outcome = _outcome(vbr_gt)

    mean_ideal, mean_outcome = _run_model(df, sampling=False)
    samp_ideal, samp_outcome = _run_model(df, sampling=True)

    gt_std = gt_ideal.std(0).mean()
    print(f"\nReal test electorate: {len(df)} voters")
    print("Voter heterogeneity retained (mean per-axis std / ground-truth std):")
    print(f"  MODEL mean (no sampling): {mean_ideal.std(0).mean() / gt_std:.0%}")
    print(f"  MODEL sampled (P3)      : {samp_ideal.std(0).mean() / gt_std:.0%}")

    print(f"\n{'system':<11} {'GROUND-TRUTH':<18}{'MODEL mean':<18}{'MODEL sampled':<18}")
    print("-" * 65)
    for sys in gt_outcome:
        print(f"{sys:<11} {gt_outcome[sys][0]:<18}{mean_outcome[sys][0]:<18}"
              f"{samp_outcome[sys][0]:<18}")

    print("\nVote-share distribution (final tour):")
    for sys in gt_outcome:
        print(f"\n  [{sys}]")
        print(f"    GROUND-TRUTH : {gt_outcome[sys][1]}")
        print(f"    MODEL mean   : {mean_outcome[sys][1]}")
        print(f"    MODEL sampled: {samp_outcome[sys][1]}")


if __name__ == "__main__":
    main()
