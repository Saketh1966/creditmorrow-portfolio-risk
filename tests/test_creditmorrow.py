"""Unit, reconciliation, leakage, calibration, queue idempotency, and API tests for CreditMorrow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from source.creditmorrow.api import create_app
from source.creditmorrow.config import load_config
from source.creditmorrow.mart import RAW_FEATURE_COLUMNS, TARGET_COL, build_duckdb_mart
from source.creditmorrow.modeling import load_mart_splits, train_and_calibrate_bundle


def _make_sample_credit_csv(path: Path, n: int = 240) -> Path:
    rng = np.random.default_rng(42)
    rows = []
    for i in range(1, n + 1):
        is_def = 1 if i % 4 == 0 else 0
        pay0 = int(rng.choice([1, 2, 3])) if is_def else int(rng.choice([-1, 0]))
        limit = float(rng.choice([50000, 120000, 250000]))
        bill1 = float(limit * (0.8 if is_def else 0.25))
        rows.append(
            {
                "ID": i,
                "LIMIT_BAL": limit,
                "SEX": int(rng.choice([1, 2])),
                "EDUCATION": int(rng.choice([0, 1, 2, 3, 5])),
                "MARRIAGE": int(rng.choice([0, 1, 2])),
                "AGE": int(rng.integers(22, 65)),
                "PAY_0": pay0,
                "PAY_2": pay0,
                "PAY_3": 0,
                "PAY_4": 0,
                "PAY_5": 0,
                "PAY_6": 0,
                "BILL_AMT1": bill1 if i > 5 else -500.0,
                "BILL_AMT2": bill1 * 0.9,
                "BILL_AMT3": bill1 * 0.85,
                "BILL_AMT4": bill1 * 0.8,
                "BILL_AMT5": bill1 * 0.75,
                "BILL_AMT6": bill1 * 0.7,
                "PAY_AMT1": 500.0 if is_def else 5000.0,
                "PAY_AMT2": 1000.0,
                "PAY_AMT3": 1000.0,
                "PAY_AMT4": 1000.0,
                "PAY_AMT5": 1000.0,
                "PAY_AMT6": 1000.0,
                TARGET_COL: is_def,
            }
        )
    df = pd.DataFrame(rows, columns=["ID", *RAW_FEATURE_COLUMNS, TARGET_COL])
    df.to_csv(path, index=False)
    return path


def test_mart_rejects_missing_columns(tmp_path: Path) -> None:
    cfg = load_config()
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"ID": [1], "LIMIT_BAL": [10000]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        build_duckdb_mart(bad, tmp_path / "m.duckdb", tmp_path / "exp", cfg)


def test_mart_reconciliation_dedup_and_disjoint_splits(tmp_path: Path) -> None:
    cfg = load_config()
    csv_path = _make_sample_credit_csv(tmp_path / "credit.csv", n=200)
    df = pd.read_csv(csv_path)
    # Append duplicate ID to test deduplication
    pd.concat([df, df.iloc[[0]]], ignore_index=True).to_csv(csv_path, index=False)

    duck_path = tmp_path / "mart.duckdb"
    recon = build_duckdb_mart(csv_path, duck_path, tmp_path / "exports", cfg)
    assert recon["duplicate_ids_removed"] == 1
    assert recon["raw_row_count"] == 200
    assert recon["fact_row_count"] == 200
    assert recon["limit_reconciliation_diff"] == 0.0
    assert recon["bill_reconciliation_diff"] == 0.0

    splits = load_mart_splits(duck_path)
    seen_ids: set[int] = set()
    for name, s_df in splits.items():
        ids = set(s_df["borrower_id"].tolist())
        assert seen_ids.isdisjoint(ids), f"Overlap detected in split {name}"
        seen_ids |= ids
    assert len(seen_ids) == 200


def test_train_only_preprocessing_and_end_to_end_api(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.bootstrap.n_resamples = 20
    csv_path = _make_sample_credit_csv(tmp_path / "credit_e2e.csv", n=300)
    duck_path = tmp_path / "mart.duckdb"
    state_db = tmp_path / "state.db"
    ckpt_dir = tmp_path / "ckpt"
    reports_dir = tmp_path / "reports"
    exports_dir = tmp_path / "exports"

    build_duckdb_mart(csv_path, duck_path, exports_dir, cfg)
    splits = load_mart_splits(duck_path)
    bundle, val_curves = train_and_calibrate_bundle(splits, cfg)
    bundle.save(ckpt_dir)

    from source.creditmorrow.evaluate import run_portfolio_benchmark
    from source.creditmorrow.exports import export_portfolio_excel

    summary = run_portfolio_benchmark(bundle, splits, val_curves, cfg, reports_dir)
    test_df = splits["test"].copy()
    test_df["calibrated_pd_xgboost"] = bundle.predict_pd("xgboost", test_df)
    test_df["expected_loss_proxy_ntd"] = test_df["calibrated_pd_xgboost"] * test_df["ead_proxy_ntd"] * cfg.proxies.lgd_base
    xlsx = export_portfolio_excel(duck_path, summary, test_df, exports_dir / "CreditMorrow_Portfolio_Pack.xlsx")
    assert xlsx.exists()

    app = create_app(
        duckdb_path=duck_path,
        state_db_path=state_db,
        checkpoint_dir=ckpt_dir,
        reports_dir=reports_dir,
        exports_dir=exports_dir,
        config=cfg,
    )
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    score = client.post(
        "/api/score",
        json={
            "LIMIT_BAL": 100000,
            "SEX": 2,
            "EDUCATION": 2,
            "MARRIAGE": 1,
            "AGE": 32,
            "PAY_0": 2,
            "PAY_2": 1,
            "PAY_3": 0,
            "PAY_4": 0,
            "PAY_5": 0,
            "PAY_6": 0,
            "BILL_AMT1": 85000,
            "BILL_AMT2": 80000,
            "BILL_AMT3": 75000,
            "BILL_AMT4": 70000,
            "BILL_AMT5": 65000,
            "BILL_AMT6": 60000,
            "PAY_AMT1": 1000,
            "PAY_AMT2": 1000,
            "PAY_AMT3": 1000,
            "PAY_AMT4": 1000,
            "PAY_AMT5": 1000,
            "PAY_AMT6": 1000,
            "model_name": "xgboost",
        },
    )
    assert score.status_code == 200
    assert 0.0 <= score.json()["calibrated_pd"] <= 1.0

    # Bad input validation rejected cleanly with 422
    bad_score = client.post("/api/score", json={"LIMIT_BAL": -100})
    assert bad_score.status_code == 422

    # Stress endpoint
    stress = client.post("/api/stress", json={"pd_odds_multiplier": 1.5, "lgd": 0.75, "ead_utilization_shock": 0.1})
    assert stress.status_code == 200
    assert stress.json()["delta_el_ntd"] > 0

    # Queue review + idempotency
    q = client.get("/api/queue").json()["cases"]
    assert len(q) > 0
    bid = q[0]["borrower_id"]
    rev1 = client.post(
        f"/api/queue/{bid}/review",
        json={"decision": "declined_sim", "reviewer": "qa", "note": "High delinquency", "idempotency_key": "rev-idem-1"},
    ).json()
    rev2 = client.post(
        f"/api/queue/{bid}/review",
        json={"decision": "approved_sim", "reviewer": "qa", "note": "Should not overwrite", "idempotency_key": "rev-idem-1"},
    ).json()
    assert rev1["recorded"] is True
    assert rev2["recorded"] is False
    assert rev2["case"]["decision"] == "declined_sim"

    # Excel download endpoint
    dl = client.get("/api/export/excel")
    assert dl.status_code == 200
    assert len(dl.content) > 1000
