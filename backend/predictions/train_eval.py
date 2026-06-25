"""
A2 step 1: retraining + honest per-target evaluation harness.

Trains configurable models on the synthetic non-linear data (same preprocessing
as the training notebook) and reports per-target R^2 / MAE / spread-retention on
  - a grouped held-out synthetic split (no base_voter_id leakage) -> honest skill
  - the 74 real voters (dataset_real.csv)

CAVEAT: the 74 real rows are concatenated into the training CSV (source=="real"),
so the "REAL" columns are evaluated on rows that are in the model's training set
(leakage). They measure generator-faithfulness on those rows, NOT clean
generalization — memorizing models (kNN/deep RF) look inflated there. Trust the
held-out SYNTHETIC column for model-family comparison.

Nothing is saved or replaced; this only measures.

Run:  python -m predictions.train_eval
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multioutput import MultiOutputRegressor, RegressorChain
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from predictions.data.generation_data import (
    AGE_GROUPS,
    ECON_STATUS,
    EDUCATIONS,
    FIN_INDEPENDENT,
    UNDERSTANDING,
)
from predictions.ml_config import MODEL_OUTPUT_COLS as Y_COLS

DATA_DIR = __import__("pathlib").Path(__file__).resolve().parent / "data"
TRAIN_PATH = DATA_DIR / "data" / "non-linear-voters.csv"
REAL_PATH = DATA_DIR / "dataset_real.csv"

ID_COLS = ["voter_id", "snapshot_id", "base_voter_id", "source"]
ORDINAL_COLS = [
    "age", "education", "economic_status", "finance_independent",
    "understanding_econ", "understanding_safety", "understanding_social",
]
NOMINAL_COLS = ["sex", "nationality", "identity"]
ORDINAL_CATEGORIES = [
    AGE_GROUPS, EDUCATIONS, ECON_STATUS, FIN_INDEPENDENT,
    UNDERSTANDING, UNDERSTANDING, UNDERSTANDING,
]


def make_preprocessor(num_cols):
    return ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("ord", OrdinalEncoder(
            categories=ORDINAL_CATEGORIES,
            handle_unknown="use_encoded_value", unknown_value=-1,
        ), ORDINAL_COLS),
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         NOMINAL_COLS),
    ])


def make_base(kind):
    if kind == "hgb":
        return HistGradientBoostingRegressor(
            random_state=42, max_iter=100, learning_rate=0.05, max_depth=5
        )
    return RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)


def build_model(num_cols, *, base="hgb", chain=False, scale_targets=False):
    wrapper = (RegressorChain(make_base(base)) if chain
               else MultiOutputRegressor(make_base(base)))
    pipe = Pipeline([("pre", make_preprocessor(num_cols)), ("m", wrapper)])
    if scale_targets:
        return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())
    return pipe


def per_target(y_true, y_pred):
    r2 = r2_score(y_true, y_pred, multioutput="raw_values")
    mae = np.array([mean_absolute_error(y_true[:, i], y_pred[:, i])
                    for i in range(y_true.shape[1])])
    kept = y_pred.std(0) / np.maximum(y_true.std(0), 1e-9)
    return r2, mae, kept


def main():
    df = pd.read_csv(TRAIN_PATH)
    real = pd.read_csv(REAL_PATH)
    X = df.drop(columns=[c for c in Y_COLS + ID_COLS if c in df.columns])
    y = df[Y_COLS].to_numpy(dtype=float)
    groups = df["base_voter_id"]
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    tr_idx, te_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups)
    )
    X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]
    Xr = real.drop(columns=[c for c in Y_COLS + ID_COLS if c in real.columns])
    yr = real[Y_COLS].to_numpy(dtype=float)

    configs = {
        "chain-hgb (baseline)": dict(base="hgb", chain=True, scale_targets=False),
        "multi-hgb": dict(base="hgb", chain=False, scale_targets=False),
        "chain-hgb +scaled": dict(base="hgb", chain=True, scale_targets=True),
        "multi-rf": dict(base="rf", chain=False, scale_targets=False),
    }

    rows = []
    detail = {}
    for name, cfg in configs.items():
        model = build_model(num_cols, **cfg)
        model.fit(X_tr, y_tr)
        r2_h, mae_h, kept_h = per_target(y_te, np.asarray(model.predict(X_te), float))
        r2_r, mae_r, kept_r = per_target(yr, np.asarray(model.predict(Xr), float))
        rows.append((name, r2_h.mean(), kept_h.mean(), r2_r.mean(),
                     mae_r.mean(), kept_r.mean()))
        detail[name] = r2_r

    print(f"\n{'config':<22}{'held R2':>9}{'held kept':>11}"
          f"{'REAL R2':>9}{'REAL MAE':>10}{'REAL kept':>11}")
    print("-" * 72)
    for name, r2h, kh, r2r, maer, kr in rows:
        print(f"{name:<22}{r2h:>9.2f}{kh:>10.0%}{r2r:>9.2f}{maer:>10.2f}{kr:>10.0%}")

    print("\nPer-target REAL R^2 (weak axes are the lever):")
    print(f"{'axis':<36}" + "".join(f"{n.split()[0]:>14}" for n in configs))
    for i, ax in enumerate(Y_COLS):
        print(f"{ax:<36}" + "".join(f"{detail[n][i]:>14.2f}" for n in configs))


if __name__ == "__main__":
    main()
