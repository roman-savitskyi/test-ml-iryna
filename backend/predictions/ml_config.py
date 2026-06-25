from pathlib import Path

from llm.ml_config import COUNTRY_COLS

# Canonical model artifacts dir (this file lives in predictions/, models/ beside
# it). Resolved from the file location so it works in the repo and the Docker
# image alike; load_model and the residual stats both consume it.
ML_MODELS_DIR = Path(__file__).resolve().parent / "models"
RESIDUAL_STATS_PATH = ML_MODELS_DIR / "residual_stats.json"
CALIBRATION_STATS_PATH = ML_MODELS_DIR / "calibration_stats.json"

CAT_COLS = [
    "age",
    "sex",
    "nationality",
    "identity",
    "education",
    "economic_status",
    "finance_independent",
    "understanding_econ",
    "understanding_safety",
    "understanding_social",
]

VOTER_NUM_COLS = [
    "religion",
    "interest_econ",
    "interest_safety",
    "interest_social",
    "safety_region",
    "political_interest",
    "media_positive_reaction",
    "media_negative_reaction",
    "rating_perception",
    "experience_importance",
]
FEATURES = CAT_COLS + VOTER_NUM_COLS + COUNTRY_COLS

TARGET_COLS = [
    "probability_take_part",
    "candidate_positive_importance",
    "candidate_negative_fair_importance",
    "like_easy_decision",
    "like_strong_leader_over_law",
    "understand_government_institutions",
    "every_person_is_expert",
    "person_or_government_importance",
    "believe_government_institutions",
]
VOTER_AXES = TARGET_COLS[1:]

# Targets in the order the MODEL OUTPUTS them (= notebook y_cols and the
# update_preferences indices). This is the canonical order for anything that
# consumes raw model output (e.g. residual_stats.json).
MODEL_OUTPUT_COLS = [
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

# P3: model the voter as a draw y ~ N(model.predict, residual_std) instead of the
# conditional mean, restoring the population heterogeneity a mean-model loses.
ENABLE_VOTER_SAMPLING = True

# Real-calibrated electorate (finalize): the demographics->preference signal in
# real data is weak, so the simulated electorate is shaped to match the REAL
# preference distribution (mean/std/correlations from dataset_real) with only a
# weak demographic tilt. Supersedes plain P3 sampling when enabled.
ENABLE_REAL_CALIBRATION = True
# Weight of the demographic prior in the calibrated draw (~sqrt of the real
# demographics->preference R^2, which is low -> demographics nudge, not drive).
DEMOGRAPHIC_WEIGHT = 0.3

# Canonical (lo, hi) ranges for the 8 matched voter<->candidate axes.
# Order MUST match get_ideal_vector() and CandidateScores.as_vector().
# Used to center+normalize both vectors to [-1, 1] before cosine similarity,
# so every axis is centered at 0 and weighed equally regardless of its scale.
AXIS_RANGES = [
    (0.0, 10.0),  # candidate_positive_importance / media_positive
    (0.0, 10.0),  # candidate_negative_fair_importance / transparency
    (0.0, 10.0),  # (10 - like_easy_decision) / program_simplicity
    (1.0, 5.0),   # like_strong_leader_over_law / leadership_strength
    (0.0, 10.0),  # understand_government_institutions / institutional_competence
    (1.0, 5.0),   # (6 - every_person_is_expert) / anti_populism
    (0.0, 10.0),  # person_or_government_importance / social_focus
    (0.0, 10.0),  # believe_government_institutions / rule_of_law
]
