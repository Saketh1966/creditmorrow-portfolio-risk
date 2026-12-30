"""Configuration models for CreditMorrow."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel


class DatasetConfig(BaseModel):
    name: str
    url: str
    download_url: str
    doi: str
    license: str
    currency: str = "NT$"


class SplitsConfig(BaseModel):
    train_frac: float = 0.55
    calibration_frac: float = 0.15
    validation_frac: float = 0.15
    test_frac: float = 0.15


class ProxiesConfig(BaseModel):
    lgd_base: float = 0.65
    ccf_undrawn: float = 0.50
    net_yield_on_performing_limit: float = 0.045
    review_pd_threshold_default: float = 0.30


class StressScenarioSpec(BaseModel):
    scenario_id: str
    label: str
    pd_odds_multiplier: float
    lgd: float
    ead_utilization_shock: float


class BootstrapConfig(BaseModel):
    n_resamples: int = 500
    confidence_level: float = 0.95


class CreditMorrowConfig(BaseModel):
    seed: int = 42
    dataset: DatasetConfig
    splits: SplitsConfig
    proxies: ProxiesConfig
    stress_scenarios: list[StressScenarioSpec]
    bootstrap: BootstrapConfig


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> CreditMorrowConfig:
    root = get_project_root()
    path = Path(config_path or os.getenv("CREDITMORROW_CONFIG_PATH") or (root / "config" / "default.yaml"))
    if not path.is_absolute():
        path = root / path
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return CreditMorrowConfig.model_validate(raw)
