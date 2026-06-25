"""
Compare real election outcomes under OLD raw cosine vs NEW normalized cosine
(Variant A: center + normalize axes), on the REAL test sample.

Electorate: predictions/data/dataset_real.csv (74 real voters with ground-truth
preference profiles). The trained model is intentionally NOT used here so the
test isolates the cosine fix on the real test distribution; candidate vectors
are hand-built archetypes standing in for the LLM-generated metric vectors.

Pipeline per scoring mode:
    real preferences -> update_preferences (clip) -> get_ideal_vector (6-x)
    -> cosine (raw | normalized) -> add_priorities -> REAL voting systems

Run:  python -m predictions.test_election_outcomes
"""
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from domain.candidate_schemas.candidate_scores import CandidateScores
from domain.country_schemas.country_metrics import CountryMetrics
from domain.region_schemas.region import Region
from domain.voter_schemas.calculation_voting_group import CalculationVotingGroup
from domain.voter_schemas.voting_group_details import VotingGroupDetails
from predictions.helpers import add_priorities, normalize_axes
from voting_systems.voting_results import presidential_result

DATA_PATH = Path(__file__).resolve().parent / "data" / "dataset_real.csv"

# Preference columns in the model's output order (= update_preferences indices).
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
DETAIL_COLS = [
    "age", "sex", "nationality", "identity", "religion", "education",
    "economic_status", "finance_independent", "interest_econ", "interest_safety",
    "interest_social", "understanding_econ", "understanding_safety",
    "understanding_social", "political_interest", "media_positive_reaction",
    "media_negative_reaction", "rating_perception", "experience_importance",
]
COUNTRY_COLS = [
    "war_status", "economic_crisis", "corruption_level",
    "media_freedom", "political_stability",
]

# Diverse candidate archetypes spanning the 8 axes (stand-in for LLM vectors).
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
CAND_ID = {name: uuid.uuid4() for name in CANDIDATES}
NAME_BY_ID = {cid: name for name, cid in CAND_ID.items()}
CAND_BY_ID = {CAND_ID[name]: CANDIDATES[name] for name in CANDIDATES}
CANDIDATE_IDS = list(CAND_BY_ID.keys())

COUNTRY_ID = uuid.uuid4()
N_REGIONS = 4
REGIONS = [
    Region(
        id=uuid.uuid4(), countryId=COUNTRY_ID, regionKeyName=f"region_{i}",
        displayInTable=f"Region {i}", component_id=f"r{i}",
        safety_level=(i % 5) + 1, seats=10 + i,
    )
    for i in range(N_REGIONS)
]


def build_voters(df, *, use_ground_truth=True):
    """Build the electorate. With use_ground_truth, preferences come from the
    dataset's real target columns; otherwise they are left for the ML model."""
    voters_by_region = {r.id: [] for r in REGIONS}
    for i, row in df.iterrows():
        region = REGIONS[i % N_REGIONS]
        details = VotingGroupDetails(
            peopleCount=1, **{c: row[c] for c in DETAIL_COLS}
        )
        country = CountryMetrics(**{c: float(row[c]) for c in COUNTRY_COLS})
        voter = CalculationVotingGroup(
            id=uuid.uuid4(), countryId=COUNTRY_ID, regionId=region.id,
            componentId="test", name=f"voter_{i}", details_descr=details,
            stageFilled="ready", x=0.0, y=0.0,
            safety_region=region.safety_level, country_state=country,
        )
        if use_ground_truth:
            voter.update_preferences([row[c] for c in Y_COLS])
        voters_by_region[region.id].append(voter)
    return voters_by_region


def score(voter, *, normalized):
    ideal = voter.get_ideal_vector()
    result = {}
    for cid, cand in CAND_BY_ID.items():
        cv = cand.as_vector()
        if normalized:
            a, b = normalize_axes(ideal), normalize_axes(cv)
        else:
            a, b = np.asarray(ideal, dtype=float), np.asarray(cv, dtype=float)
        s = cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))[0][0]
        result[cid] = {"score": float(s)}
    return add_priorities(result)


def apply_scoring(voters_by_region, *, normalized):
    spreads = []
    for voters in voters_by_region.values():
        for voter in voters:
            ranks = score(voter, normalized=normalized)
            voter.set_president_candidates_rank(ranks)
            vals = [r.score for r in ranks.values()]
            spreads.append(max(vals) - min(vals))
    return float(np.mean(spreads))


def _condorcet_wins(pairwise):
    return sum(1 for o in pairwise.values() if o.get("result") == "win")


def _last_tour(system_result):
    """Winner name + {name: value} for the final tour of a system result."""
    last_key = list(system_result.keys())[-1]
    tour = system_result[last_key]
    if isinstance(next(iter(tour.values())), dict):
        # Condorcet: value is a pairwise-duel matrix; rank by duels won.
        dist = {NAME_BY_ID[cid]: _condorcet_wins(m) for cid, m in tour.items()}
        winner = NAME_BY_ID[
            max(tour.items(), key=lambda kv: _condorcet_wins(kv[1]))[0]
        ]
        return winner, dist
    dist = {NAME_BY_ID[cid]: round(v, 1) for cid, v in tour.items()}
    winner = NAME_BY_ID[max(tour.items(), key=lambda kv: kv[1])[0]]
    return winner, dist


def run_mode(df, *, normalized):
    voters_by_region = build_voters(df)
    mean_spread = apply_scoring(voters_by_region, normalized=normalized)
    voting_result, _, _ = presidential_result(
        voters_by_region, CANDIDATE_IDS, REGIONS
    )
    summary = {sys: _last_tour(res) for sys, res in voting_result.items()}
    return mean_spread, summary


def main():
    df = pd.read_csv(DATA_PATH).reset_index(drop=True)
    voted = int((df["probability_take_part"] >= 60).sum())
    print(f"\nReal test electorate: {len(df)} voters, {voted} pass turnout (>=60)")
    print(f"Candidates: {', '.join(CANDIDATES)}\n")

    old_spread, old = run_mode(df, normalized=False)
    new_spread, new = run_mode(df, normalized=True)

    print(f"Mean per-voter score spread:  OLD={old_spread:.3f}   "
          f"NEW={new_spread:.3f}   (x{new_spread / max(old_spread, 1e-9):.1f})\n")

    print(f"{'system':<11} {'OLD winner':<20} {'NEW winner':<20} changed")
    print("-" * 64)
    for sys in old:
        ow, nw = old[sys][0], new[sys][0]
        print(f"{sys:<11} {ow:<20} {nw:<20} {'YES' if ow != nw else ''}")

    print("\nVote-share distribution per system (final tour):")
    for sys in old:
        print(f"\n  [{sys}]")
        print(f"    OLD: {old[sys][1]}")
        print(f"    NEW: {new[sys][1]}")


if __name__ == "__main__":
    main()
