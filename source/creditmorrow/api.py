"""FastAPI risk scoring API, DuckDB analytics, stress calculator, and Excel export for CreditMorrow."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from source.creditmorrow.config import CreditMorrowConfig, StressScenarioSpec, get_project_root, load_config
from source.creditmorrow.evaluate import apply_stress_scenario
from source.creditmorrow.mart import engineer_domain_features_and_proxies
from source.creditmorrow.modeling import CreditRiskBundle, load_mart_splits
from source.creditmorrow.schemas import BorrowerInput, CaseReviewRequest, ScoreResponse, StressRequest
from source.creditmorrow.storage import QueueStorage


def create_app(
    duckdb_path: str | Path | None = None,
    state_db_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    reports_dir: str | Path | None = None,
    exports_dir: str | Path | None = None,
    config: CreditMorrowConfig | None = None,
) -> FastAPI:
    root = get_project_root()
    cfg = config or load_config()
    resolved_duck = Path(duckdb_path or os.getenv("CREDITMORROW_MART_DB") or (root / "data" / "creditmorrow.duckdb"))
    resolved_state = Path(state_db_path or os.getenv("CREDITMORROW_APP_DB") or (root / "data" / "creditmorrow_state.db"))
    resolved_ckpt = Path(checkpoint_dir or (root / "artifacts" / "checkpoints"))
    resolved_reports = Path(reports_dir or (root / "reports"))
    resolved_exports = Path(exports_dir or (root / "data" / "exports"))

    storage = QueueStorage(resolved_state)

    @lru_cache(maxsize=1)
    def get_bundle() -> CreditRiskBundle:
        if not (resolved_ckpt / "credit_bundle.joblib").exists():
            raise HTTPException(status_code=503, detail="Credit bundle not found. Run scripts/train.py first.")
        return CreditRiskBundle.load(resolved_ckpt)

    def _ensure_queue_seeded() -> None:
        if not resolved_duck.exists() or not (resolved_ckpt / "credit_bundle.joblib").exists():
            return
        if storage.list_cases(limit=1):
            return
        splits = load_mart_splits(resolved_duck)
        test_df = splits["test"].copy()
        bundle = get_bundle()
        p_xgb = bundle.predict_pd("xgboost", test_df)
        test_df["calibrated_pd"] = p_xgb
        test_df["expected_loss_proxy_ntd"] = p_xgb * test_df["ead_proxy_ntd"] * cfg.proxies.lgd_base
        top_cases = test_df.sort_values("expected_loss_proxy_ntd", ascending=False).head(40)
        storage.seed_queue_if_empty(top_cases.to_dict(orient="records"))

    app = FastAPI(
        title="CreditMorrow — Credit Portfolio Decision Platform",
        description="Advisory credit portfolio data mart, calibrated PD scoring, stress simulation, and case queue.",
        version="0.1.0",
    )
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/assets/plotly.min.js")
    def plotly_js() -> FileResponse:
        import plotly

        js_path = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
        if not js_path.exists():
            raise HTTPException(status_code=404, detail="plotly.min.js not found")
        return FileResponse(str(js_path), media_type="application/javascript")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "duckdb_ready": resolved_duck.exists(),
            "model_bundle_ready": (resolved_ckpt / "credit_bundle.joblib").exists(),
            "advisory_only": True,
        }

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        recon = {}
        if (resolved_reports / "reconciliation.json").exists():
            recon = json.loads((resolved_reports / "reconciliation.json").read_text(encoding="utf-8"))
        _ensure_queue_seeded()
        cases = storage.list_cases(limit=200)
        return {
            "advisory_disclaimer": "SIMULATED ANALYTICAL PLATFORM ONLY - NO REAL UNDERWRITING OR TRANSACTIONS. Cross-sectional 2005 Taiwan snapshot.",
            "reconciliation": recon,
            "queue_counts": {
                "total": len(cases),
                "flagged": sum(1 for c in cases if c["decision"] == "flagged"),
                "reviewed": sum(1 for c in cases if c["decision"] != "flagged"),
            },
        }

    @app.get("/api/segments")
    def segments() -> list[dict[str, Any]]:
        if not resolved_duck.exists():
            raise HTTPException(status_code=503, detail="DuckDB mart not found")
        con = duckdb.connect(str(resolved_duck), read_only=True)
        try:
            df = con.execute("SELECT * FROM mart_portfolio_segments LIMIT 40").df()
        finally:
            con.close()
        return df.to_dict(orient="records")

    @app.post("/api/score", response_model=ScoreResponse)
    def score_borrower(payload: BorrowerInput) -> ScoreResponse:
        bundle = get_bundle()
        if payload.model_name not in bundle.models:
            raise HTTPException(status_code=400, detail=f"Invalid model_name: {payload.model_name}")

        raw_row = payload.model_dump(exclude={"model_name"})
        raw_row["ID"] = 0
        raw_row["default payment next month"] = 0
        raw_df = pd.DataFrame([raw_row])
        feat_df = engineer_domain_features_and_proxies(raw_df, cfg).rename(
            columns={
                "LIMIT_BAL": "limit_bal_ntd",
                "SEX": "sex_code",
                "AGE": "age",
                "PAY_0": "pay_status_sep",
                "PAY_2": "pay_status_aug",
                "PAY_3": "pay_status_jul",
                "PAY_4": "pay_status_jun",
                "PAY_5": "pay_status_may",
                "PAY_6": "pay_status_apr",
                "BILL_AMT1": "bill_amt_sep",
                "BILL_AMT2": "bill_amt_aug",
                "BILL_AMT3": "bill_amt_jul",
                "BILL_AMT4": "bill_amt_jun",
                "BILL_AMT5": "bill_amt_may",
                "BILL_AMT6": "bill_amt_apr",
                "PAY_AMT1": "pay_amt_sep",
                "PAY_AMT2": "pay_amt_aug",
                "PAY_AMT3": "pay_amt_jul",
                "PAY_AMT4": "pay_amt_jun",
                "PAY_AMT5": "pay_amt_may",
                "PAY_AMT6": "pay_amt_apr",
            }
        )
        pd_est = float(bundle.predict_pd(payload.model_name, feat_df)[0])
        thr = float(bundle.thresholds[payload.model_name])
        ead = float(feat_df["ead_proxy_ntd"].iloc[0])
        lgd = float(cfg.proxies.lgd_base)
        el = round(pd_est * ead * lgd, 2)
        util = float(feat_df["utilization_sep"].iloc[0])
        max_del = int(feat_df["max_delinquency_months"].iloc[0])

        if pd_est < thr * 0.75:
            decision = "APPROVE_SIM"
        elif pd_est < thr:
            decision = "REVIEW_SIM"
        else:
            decision = "DECLINE_SIM"

        drivers = []
        if max_del >= 2:
            drivers.append(f"Recent delinquency ({max_del} months past due)")
        elif max_del == 1:
            drivers.append("1-month payment delay observed")
        if util > 0.75:
            drivers.append(f"Elevated credit utilization ({util*100:.0f}%)")
        if float(feat_df["payment_to_bill_ratio"].iloc[0]) < 0.15:
            drivers.append("Low 6-month repayment-to-bill ratio")
        if not drivers:
            drivers.append("Within nominal repayment & utilization profile")

        return ScoreResponse(
            model_name=payload.model_name,
            calibrated_pd=round(pd_est, 4),
            threshold=round(thr, 4),
            simulated_decision=decision,
            ead_proxy_ntd=ead,
            lgd_proxy=lgd,
            expected_loss_proxy_ntd=el,
            utilization_ratio=round(util, 4),
            max_delinquency_months=max_del,
            top_risk_factors=drivers,
        )

    @app.post("/api/stress")
    def stress_calc(payload: StressRequest) -> dict[str, Any]:
        if not resolved_duck.exists():
            raise HTTPException(status_code=503, detail="DuckDB mart not found")
        bundle = get_bundle()
        if payload.model_name not in bundle.models:
            raise HTTPException(status_code=400, detail=f"Invalid model_name: {payload.model_name}")
        test_df = load_mart_splits(resolved_duck)["test"]
        base_pd = bundle.predict_pd(payload.model_name, test_df)
        spec = StressScenarioSpec(
            scenario_id="custom_stress",
            label="Interactive Custom Stress Scenario",
            pd_odds_multiplier=payload.pd_odds_multiplier,
            lgd=payload.lgd,
            ead_utilization_shock=payload.ead_utilization_shock,
        )
        base_spec = StressScenarioSpec(
            scenario_id="baseline",
            label="Baseline Proxy",
            pd_odds_multiplier=1.0,
            lgd=cfg.proxies.lgd_base,
            ead_utilization_shock=0.0,
        )
        stressed = apply_stress_scenario(test_df, base_pd, spec, cfg.proxies.ccf_undrawn)
        baseline = apply_stress_scenario(test_df, base_pd, base_spec, cfg.proxies.ccf_undrawn)
        return {
            "baseline": baseline,
            "stressed": stressed,
            "delta_el_ntd": round(stressed["simulated_expected_loss_ntd"] - baseline["simulated_expected_loss_ntd"], 2),
            "advisory_notice": "SIMULATED PROXY STRESS TEST ONLY - NOT ACTUAL BANK CAPITAL OR LOSS",
        }

    @app.get("/api/queue")
    def list_queue(limit: int = 40) -> dict[str, Any]:
        _ensure_queue_seeded()
        return {
            "cases": storage.list_cases(limit=min(max(limit, 1), 100)),
            "audit_log": storage.list_audit_log(limit=30),
        }

    @app.post("/api/queue/{borrower_id}/review")
    def review_case(borrower_id: int, payload: CaseReviewRequest) -> dict[str, Any]:
        _ensure_queue_seeded()
        case, recorded = storage.record_decision(
            borrower_id=borrower_id,
            decision=payload.decision,
            reviewer=payload.reviewer,
            note=payload.note,
            idempotency_key=payload.idempotency_key,
        )
        if not case:
            raise HTTPException(status_code=404, detail=f"Borrower {borrower_id} not found in queue")
        return {"case": case, "recorded": recorded, "idempotent_replay": not recorded}

    @app.get("/api/benchmark")
    def benchmark() -> dict[str, Any]:
        bpath = resolved_reports / "benchmark.json"
        if not bpath.exists():
            return {"available": False, "models": {}}
        return {"available": True, **json.loads(bpath.read_text(encoding="utf-8"))}

    @app.get("/api/export/excel")
    def download_excel() -> FileResponse:
        xlsx_path = resolved_exports / "CreditMorrow_Portfolio_Pack.xlsx"
        if not xlsx_path.exists():
            raise HTTPException(status_code=404, detail="Excel export not generated yet. Run scripts/benchmark.py.")
        return FileResponse(
            str(xlsx_path),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            filename="CreditMorrow_Portfolio_Pack.xlsx",
        )

    frontend_dir = root / "frontend"
    if frontend_dir.exists():
        static_dir = frontend_dir / "static"
        if static_dir.exists():
            app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

        @app.get("/")
        def index() -> FileResponse:
            return FileResponse(str(frontend_dir / "index.html"))

    return app


app = create_app()
