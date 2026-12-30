"""Leakage-free credit risk modeling, calibration on calibration split, and threshold selection on validation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from source.creditmorrow.config import CreditMorrowConfig

NUMERIC_FEATURES = [
    "limit_bal_ntd",
    "age",
    "pay_status_sep",
    "pay_status_aug",
    "pay_status_jul",
    "pay_status_jun",
    "pay_status_may",
    "pay_status_apr",
    "bill_amt_sep",
    "bill_amt_aug",
    "bill_amt_jul",
    "bill_amt_jun",
    "bill_amt_may",
    "bill_amt_apr",
    "pay_amt_sep",
    "pay_amt_aug",
    "pay_amt_jul",
    "pay_amt_jun",
    "pay_amt_may",
    "pay_amt_apr",
    "max_delinquency_months",
    "delinquent_months_count",
    "avg_bill_amt",
    "bill_trend_sep_minus_apr",
    "total_pay_amt_6m",
    "utilization_sep",
    "payment_to_bill_ratio",
]

CATEGORICAL_FEATURES = ["sex_code", "education_clean", "marriage_clean"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_mart_splits(duckdb_path: str | Path) -> dict[str, pd.DataFrame]:
    """Load disjoint train/calibration/validation/test dataframes from DuckDB mart."""
    con = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        df = con.execute(
            """
            SELECT
                f.*,
                d.sex_code, d.sex_label, d.education_clean, d.education_label,
                d.marriage_clean, d.marriage_label, d.age, d.age_band, d.limit_tier
            FROM fact_credit_exposure f
            JOIN dim_borrower d USING (borrower_id)
            ORDER BY f.borrower_id
            """
        ).df()
    finally:
        con.close()

    splits = {}
    for s in ("train", "calibration", "validation", "test"):
        splits[s] = df[df["split"] == s].reset_index(drop=True)
    return splits


def build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def compute_simulated_net_utility(
    y_true: np.ndarray,
    probs: np.ndarray,
    limit_bal: np.ndarray,
    ead_proxy: np.ndarray,
    threshold: float,
    lgd_base: float,
    net_yield_rate: float,
) -> dict[str, float]:
    """Simulated approval net utility at decision threshold (approve if pd < threshold)."""
    approve = probs < threshold
    n_total = len(y_true)
    n_approved = int(np.sum(approve))
    approved_performing = approve & (y_true == 0)
    approved_defaults = approve & (y_true == 1)

    gross_yield_ntd = float(np.sum(limit_bal[approved_performing] * net_yield_rate))
    simulated_credit_loss_ntd = float(np.sum(ead_proxy[approved_defaults] * lgd_base))
    net_utility_ntd = gross_yield_ntd - simulated_credit_loss_ntd
    return {
        "threshold": round(float(threshold), 3),
        "approval_rate": round(n_approved / max(n_total, 1), 4),
        "approved_count": n_approved,
        "approved_default_rate": round(float(np.sum(approved_defaults)) / max(n_approved, 1), 4),
        "gross_yield_proxy_ntd": round(gross_yield_ntd, 2),
        "simulated_loss_proxy_ntd": round(simulated_credit_loss_ntd, 2),
        "net_utility_proxy_ntd": round(net_utility_ntd, 2),
    }


def select_validation_threshold(
    y_val: np.ndarray,
    p_val: np.ndarray,
    limit_val: np.ndarray,
    ead_val: np.ndarray,
    config: CreditMorrowConfig,
) -> tuple[float, list[dict[str, float]]]:
    """Sweep thresholds strictly on validation split and freeze utility-maximizing cutoff."""
    grid = np.round(np.linspace(0.10, 0.70, 25), 3)
    curve = []
    best_thr = float(config.proxies.review_pd_threshold_default)
    best_util = -float("inf")
    for thr in grid:
        res = compute_simulated_net_utility(
            y_val,
            p_val,
            limit_val,
            ead_val,
            threshold=float(thr),
            lgd_base=config.proxies.lgd_base,
            net_yield_rate=config.proxies.net_yield_on_performing_limit,
        )
        curve.append(res)
        if res["net_utility_proxy_ntd"] > best_util and res["approval_rate"] >= 0.15:
            best_util = res["net_utility_proxy_ntd"]
            best_thr = float(thr)
    return best_thr, curve


class CreditRiskBundle:
    """Persisted bundle of calibrated risk models, thresholds, and metadata."""

    def __init__(
        self,
        models: dict[str, Any],
        thresholds: dict[str, float],
        metadata: dict[str, Any],
    ) -> None:
        self.models = models
        self.thresholds = thresholds
        self.metadata = metadata

    def predict_pd(self, model_name: str, df: pd.DataFrame) -> np.ndarray:
        if model_name not in self.models:
            raise ValueError(f"Unknown model_name: {model_name}")
        return np.asarray(self.models[model_name].predict_proba(df[MODEL_FEATURES])[:, 1], dtype=np.float64)

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump({"models": self.models, "thresholds": self.thresholds, "metadata": self.metadata}, out / "credit_bundle.joblib")
        (out / "metadata.json").write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, out_dir: str | Path) -> CreditRiskBundle:
        payload = joblib.load(Path(out_dir) / "credit_bundle.joblib")
        return cls(models=payload["models"], thresholds=payload["thresholds"], metadata=payload["metadata"])


def train_and_calibrate_bundle(
    splits: dict[str, pd.DataFrame],
    config: CreditMorrowConfig,
) -> tuple[CreditRiskBundle, dict[str, list[dict[str, float]]]]:
    """Train on train split, calibrate on calibration split, and freeze thresholds on validation split."""
    train_df = splits["train"]
    cal_df = splits["calibration"]
    val_df = splits["validation"]

    X_tr, y_tr = train_df[MODEL_FEATURES], train_df["default_target"].astype(int).to_numpy()
    X_ca, y_ca = cal_df[MODEL_FEATURES], cal_df["default_target"].astype(int).to_numpy()
    X_va, y_va = val_df[MODEL_FEATURES], val_df["default_target"].astype(int).to_numpy()

    seed = config.seed
    raw_specs = {
        "constant_baseline": DummyClassifier(strategy="prior"),
        "logistic": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=220,
                        max_depth=12,
                        min_samples_leaf=10,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=260,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        eval_metric="logloss",
                        random_state=seed,
                        n_jobs=4,
                    ),
                ),
            ]
        ),
    }

    calibrated_models: dict[str, Any] = {}
    thresholds: dict[str, float] = {}
    val_curves: dict[str, list[dict[str, float]]] = {}
    train_timings: dict[str, float] = {}

    for name, base_est in raw_specs.items():
        t0 = time.perf_counter()
        base_est.fit(X_tr, y_tr)
        if name == "constant_baseline":
            cal_est = base_est
        else:
            cal_est = CalibratedClassifierCV(FrozenEstimator(base_est), method="sigmoid")
            cal_est.fit(X_ca, y_ca)
        train_timings[name] = round(time.perf_counter() - t0, 3)

        calibrated_models[name] = cal_est
        p_val = cal_est.predict_proba(X_va)[:, 1]
        best_thr, curve = select_validation_threshold(
            y_val=y_va,
            p_val=p_val,
            limit_val=val_df["limit_bal_ntd"].to_numpy(),
            ead_val=val_df["ead_proxy_ntd"].to_numpy(),
            config=config,
        )
        thresholds[name] = best_thr
        val_curves[name] = curve

    metadata = {
        "seed": seed,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "train_timings_sec": train_timings,
        "frozen_thresholds": thresholds,
        "calibration_method": "FrozenEstimator + Sigmoid (Platt) on disjoint calibration split",
        "feature_count": len(MODEL_FEATURES),
    }
    return CreditRiskBundle(calibrated_models, thresholds, metadata), val_curves
