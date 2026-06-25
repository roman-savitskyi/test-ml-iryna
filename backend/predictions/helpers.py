import json
from collections import defaultdict
from uuid import UUID

import numpy as np

from domain.candidate_schemas.candidates_rank import CandidatesRank
from domain.country_schemas.country_metrics import CountryMetrics
from domain.region_schemas.region import Region
from domain.voter_schemas.calculation_voting_group import (
    CalculationVotingGroup,
)
from domain.voter_schemas.voting_group import VotingGroup
from helpers.sort_voters_by_regions import sort_voters_by_regions
from predictions.ml_config import (
    AXIS_RANGES,
    MODEL_OUTPUT_COLS,
    RESIDUAL_STATS_PATH,
)

_AXIS_LO = np.array([lo for lo, _ in AXIS_RANGES])
_AXIS_HI = np.array([hi for _, hi in AXIS_RANGES])


def _load_residual_std():
    if not RESIDUAL_STATS_PATH.exists():
        return None
    stats = json.loads(RESIDUAL_STATS_PATH.read_text())
    return np.array([stats[col] for col in MODEL_OUTPUT_COLS])


RESIDUAL_STD = _load_residual_std()


def sample_voter_prediction(mean_pred, seed: int) -> np.ndarray:
    """Draw a voter's preference vector as y ~ N(mean_pred, residual_std).

    Restores the residual spread the conditional-mean model loses, so a
    simulated electorate keeps realistic heterogeneity. Seeded (per voter) for
    reproducibility. Falls back to the mean if residual stats are unavailable.
    """
    mean = np.asarray(mean_pred, dtype=float)
    if RESIDUAL_STD is None:
        return mean
    rng = np.random.default_rng(seed)
    return mean + rng.normal(0.0, RESIDUAL_STD)


def normalize_axes(vector) -> np.ndarray:
    """Center+scale each axis to [-1, 1] using its canonical range.

    Maps the midpoint of every axis to 0 so cosine similarity can span the
    full [-1, 1] range, and puts all axes on a common scale so each weighs
    equally regardless of whether its raw range is 0-10 or 1-5.
    """
    arr = np.clip(np.asarray(vector, dtype=float), _AXIS_LO, _AXIS_HI)
    return 2.0 * (arr - _AXIS_LO) / (_AXIS_HI - _AXIS_LO) - 1.0


def create_voters_vectors(
    voters: list[VotingGroup], regions: list[Region], country_decr: CountryMetrics
)-> dict[UUID, list[CalculationVotingGroup]]:
    voters_by_region = sort_voters_by_regions(voters)

    voters_by_region_ml = defaultdict(list)
    for region in regions:
        region_voters = voters_by_region.get(region.id, [])

        for voter in region_voters:
            new_voter = CalculationVotingGroup(
                **voter.model_dump(),
                safety_region=region.safety_level,
                country_state=country_decr,
            )
            voters_by_region_ml[region.id].append(new_voter)
    
    return dict(voters_by_region_ml)


def add_priorities(scored:dict[UUID, dict])->dict[UUID, CandidatesRank]:
    items = [(cand_id, data["score"]) for cand_id, data in scored.items()]

    items = sorted(items, key=lambda x: x[1], reverse=True)

    return {
        cand_id: CandidatesRank.model_validate({
            "score": score,
            "priority": rank + 1
        })
        for rank, (cand_id, score) in enumerate(items)
    }
