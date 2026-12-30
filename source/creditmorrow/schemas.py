"""Pydantic request and response schemas for CreditMorrow API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class BorrowerInput(BaseModel):
    LIMIT_BAL: float = Field(gt=0, le=5_000_000)
    SEX: int = Field(ge=1, le=2)
    EDUCATION: int = Field(ge=0, le=6)
    MARRIAGE: int = Field(ge=0, le=3)
    AGE: int = Field(ge=18, le=100)
    PAY_0: int = Field(ge=-2, le=9)
    PAY_2: int = Field(ge=-2, le=9)
    PAY_3: int = Field(ge=-2, le=9)
    PAY_4: int = Field(ge=-2, le=9)
    PAY_5: int = Field(ge=-2, le=9)
    PAY_6: int = Field(ge=-2, le=9)
    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float = Field(ge=0)
    PAY_AMT2: float = Field(ge=0)
    PAY_AMT3: float = Field(ge=0)
    PAY_AMT4: float = Field(ge=0)
    PAY_AMT5: float = Field(ge=0)
    PAY_AMT6: float = Field(ge=0)
    model_name: str = Field(default="xgboost")


class ScoreResponse(BaseModel):
    model_name: str
    calibrated_pd: float
    threshold: float
    simulated_decision: Literal["APPROVE_SIM", "REVIEW_SIM", "DECLINE_SIM"]
    ead_proxy_ntd: float
    lgd_proxy: float
    expected_loss_proxy_ntd: float
    utilization_ratio: float
    max_delinquency_months: int
    top_risk_factors: list[str]
    advisory_notice: str = "SIMULATED PROXY RISK SCORE ONLY - NO REAL UNDERWRITING"


class StressRequest(BaseModel):
    pd_odds_multiplier: float = Field(default=1.35, ge=0.5, le=5.0)
    lgd: float = Field(default=0.72, ge=0.1, le=1.0)
    ead_utilization_shock: float = Field(default=0.10, ge=-0.2, le=0.5)
    model_name: str = Field(default="xgboost")


class CaseReviewRequest(BaseModel):
    decision: Literal["under_review", "approved_sim", "declined_sim", "escalated"]
    reviewer: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=500)
    idempotency_key: str | None = Field(default=None, max_length=128)
