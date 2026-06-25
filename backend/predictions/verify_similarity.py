"""
Verify the voter<->candidate similarity fix (Variant A: center + normalize axes).

Exercises the REAL changed code on the real distribution of voter preference
profiles taken straight from the dataset's target columns:
    update_preferences (clip) -> get_ideal_vector (6-x) -> normalize_axes + cosine

and compares the new normalized scoring against the old raw cosine, reporting
how much the candidates are now distinguishable for each voter.

(The trained .pkl is not loaded here: it was pickled with different pandas/
sklearn versions and only unpickles under the Docker-pinned runtime. The fix
under test is the similarity transform, which is independent of the model.)

Run:  python -m predictions.verify_similarity
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from domain.candidate_schemas.candidate_scores import CandidateScores
from domain.voter_schemas.calculation_voting_group import CalculationVotingGroup
from predictions.helpers import normalize_axes

DATA_PATH = Path(__file__).resolve().parent / "data" / "data" / "non-linear-voters.csv"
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

# Diverse candidate archetypes spanning the 8 axes.
CANDIDATES = {
    "populist_strongman": CandidateScores(
        media_positive=8, transparency=3, program_simplicity=9,
        leadership_strength=5, institutional_competence=3, anti_populism=1,
        social_focus=7, rule_of_law=3,
    ),
    "technocrat": CandidateScores(
        media_positive=5, transparency=8, program_simplicity=2,
        leadership_strength=2, institutional_competence=9, anti_populism=5,
        social_focus=5, rule_of_law=9,
    ),
    "social_democrat": CandidateScores(
        media_positive=7, transparency=7, program_simplicity=5,
        leadership_strength=3, institutional_competence=7, anti_populism=4,
        social_focus=9, rule_of_law=8,
    ),
    "free_market_liberal": CandidateScores(
        media_positive=5, transparency=6, program_simplicity=4,
        leadership_strength=2, institutional_competence=6, anti_populism=4,
        social_focus=2, rule_of_law=7,
    ),
}


class _Voter(SimpleNamespace):
    """Minimal carrier exposing the real preference/ideal-vector methods."""

    update_preferences = CalculationVotingGroup.update_preferences
    get_ideal_vector = CalculationVotingGroup.get_ideal_vector


def _new_cosine(voter, candidate):
    """Mirror of production _predict_candidate_voter_similarity (normalized)."""
    v1 = normalize_axes(voter.get_ideal_vector()).reshape(1, -1)
    v2 = normalize_axes(candidate.as_vector()).reshape(1, -1)
    return cosine_similarity(v1, v2)[0][0]


def _raw_cosine(voter, candidate):
    v1 = np.array(voter.get_ideal_vector()).reshape(1, -1)
    v2 = np.array(candidate.as_vector()).reshape(1, -1)
    return cosine_similarity(v1, v2)[0][0]


def main(n_voters: int = 400):
    df = pd.read_csv(DATA_PATH)
    # Real voter preference profiles, ordered to match the model's output layout.
    sample = df[Y_COLS].sample(n=n_voters, random_state=42)

    new_spreads, raw_spreads, flips = [], [], 0
    for row in sample.to_numpy():
        voter = _Voter(preferences=None)
        voter.update_preferences(row)

        new_scores = {
            name: _new_cosine(voter, c) for name, c in CANDIDATES.items()
        }
        raw_scores = {
            name: _raw_cosine(voter, c) for name, c in CANDIDATES.items()
        }
        new_spreads.append(max(new_scores.values()) - min(new_scores.values()))
        raw_spreads.append(max(raw_scores.values()) - min(raw_scores.values()))
        if max(new_scores, key=new_scores.get) != max(raw_scores, key=raw_scores.get):
            flips += 1

    new_spreads, raw_spreads = np.array(new_spreads), np.array(raw_spreads)
    print(f"\nVoters evaluated: {n_voters}   Candidates: {len(CANDIDATES)}\n")
    print("Per-voter score spread across candidates (higher = more distinguishable):")
    print(f"  OLD raw cosine : mean={raw_spreads.mean():.3f}  median={np.median(raw_spreads):.3f}  max={raw_spreads.max():.3f}")
    print(f"  NEW normalized : mean={new_spreads.mean():.3f}  median={np.median(new_spreads):.3f}  max={new_spreads.max():.3f}")
    print(f"  improvement factor (mean): {new_spreads.mean() / max(raw_spreads.mean(), 1e-9):.1f}x")
    print(f"\nWinner changed vs old scoring for {flips}/{n_voters} voters ({flips / n_voters:.0%}).")


if __name__ == "__main__":
    main()
