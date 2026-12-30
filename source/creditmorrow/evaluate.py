"""Evaluation metrics, reliability curves, bootstrap CIs, subgroup fairness, and stress scenarios."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from source.creditmorrow.config import CreditMorrowConfig, StressScenarioSpec
from source.creditmorrow.modeling import CreditRiskBundle, compute_simulated_net_utility


def compute_ece_and_reliability(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Compute 10-bin Expected Calibration Error and reliability curve coordinates."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    curve = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_p = float(np.mean(probs[mask]))
        frac_pos = float(np.mean(y_true[mask]))
        ece += (cnt / max(n, 1)) * abs(frac_pos - mean_p)
        curve.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": cnt,
                "mean_pred_pd": round(mean_p, 4),
                "observed_default_rate": round(frac_pos, 4),
            }
        )
    return round(float(ece), 5), curve


def bootstrap_metrics_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_resamples: int,
    seed: int,
) -> dict[str, list[float]]:
    """Compute 95% percentile bootstrap confidence intervals for PR-AUC, ROC-AUC, and Brier."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    prs, rocs, briers = [], [], []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if np.min(yb) == np.max(yb):
            continue
        pb = probs[idx]
        prs.append(average_precision_score(yb, pb))
        rocs.append(roc_auc_score(yb, pb))
        briers.append(brier_score_loss(yb, pb))

    def _ci(vals: list[float]) -> list[float]:
        if not vals:
            return [0.0, 0.0]
        return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    return {"pr_auc_ci95": _ci(prs), "roc_auc_ci95": _ci(rocs), "brier_ci95": _ci(briers)}


def evaluate_subgroup_errors(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
) -> dict[str, list[dict[str, Any]]]:
    """Compute PR-AUC, ROC-AUC, Brier, FPR, and FNR across demographic and limit subgroups."""
    y = df["default_target"].astype(int).to_numpy()
    pred = (probs >= threshold).astype(int)
    results: dict[str, list[dict[str, Any]]] = {}

    for group_col in ("sex_label", "age_band", "education_label", "limit_tier"):
        rows = []
        for grp_val, grp_df in df.groupby(group_col, sort=True):
            idx = grp_df.index.to_numpy()
            yg = y[idx]
            pg = probs[idx]
            pred_g = pred[idx]
            pos = int(np.sum(yg == 1))
            neg = int(np.sum(yg == 0))
            fp = int(np.sum((pred_g == 1) & (yg == 0)))
            fn = int(np.sum((pred_g == 0) & (yg == 1)))
            has_both = pos > 0 and neg > 0
            rows.append(
                {
                    "group": str(grp_val),
                    "n": len(idx),
                    "positives": pos,
                    "prevalence": round(pos / max(len(idx), 1), 4),
                    "pr_auc": round(float(average_precision_score(yg, pg)), 4) if pos > 0 else None,
                    "roc_auc": round(float(roc_auc_score(yg, pg)), 4) if has_both else None,
                    "brier": round(float(brier_score_loss(yg, pg)), 4),
                    "fpr": round(fp / max(neg, 1), 4),
                    "fnr": round(fn / max(pos, 1), 4),
                }
            )
        results[group_col] = rows
    return results


def apply_stress_scenario(
    df: pd.DataFrame,
    base_pd: np.ndarray,
    scenario: StressScenarioSpec,
    ccf_undrawn: float,
) -> dict[str, Any]:
    """Apply explicit odds-ratio PD shock, LGD assumption, and undrawn utilization shock."""
    eps = 1e-6
    p = np.clip(base_pd, eps, 1.0 - eps)
    odds = p / (1.0 - p)
    stressed_odds = odds * scenario.pd_odds_multiplier
    stressed_pd = stressed_odds / (1.0 + stressed_odds)

    drawn = df["bill_amt_sep"].clip(lower=0.0).to_numpy()
    limits = df["limit_bal_ntd"].to_numpy()
    undrawn = np.maximum(limits - drawn, 0.0)
    eff_ccf = np.clip(ccf_undrawn + scenario.ead_utilization_shock, 0.0, 1.0)
    stressed_ead = drawn + eff_ccf * undrawn
    el_per_borrower = stressed_pd * stressed_ead * scenario.lgd

    return {
        "scenario_id": scenario.scenario_id,
        "label": scenario.label,
        "pd_odds_multiplier": scenario.pd_odds_multiplier,
        "lgd_proxy": scenario.lgd,
        "effective_ccf": round(float(eff_ccf), 3),
        "avg_stressed_pd": round(float(np.mean(stressed_pd)), 4),
        "total_stressed_ead_ntd": round(float(np.sum(stressed_ead)), 2),
        "simulated_expected_loss_ntd": round(float(np.sum(el_per_borrower)), 2),
        "el_rate_of_ead_pct": round(100.0 * float(np.sum(el_per_borrower)) / max(float(np.sum(stressed_ead)), 1.0), 3),
    }


def run_portfolio_benchmark(
    bundle: CreditRiskBundle,
    splits: dict[str, pd.DataFrame],
    val_curves: dict[str, list[dict[str, float]]],
    config: CreditMorrowConfig,
    reports_dir: str | Path,
) -> dict[str, Any]:
    """Evaluate all models on validation & untouched test, compute CIs, subgroups, and stress scenarios."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_df = splits["validation"]
    test_df = splits["test"]
    y_val = val_df["default_target"].astype(int).to_numpy()
    y_test = test_df["default_target"].astype(int).to_numpy()

    model_reports: dict[str, Any] = {}
    for name in ("constant_baseline", "logistic", "random_forest", "xgboost"):
        thr = float(bundle.thresholds[name])
        p_val = bundle.predict_pd(name, val_df)
        p_test = bundle.predict_pd(name, test_df)

        ece_test, rel_curve = compute_ece_and_reliability(y_test, p_test, n_bins=10)
        cis = bootstrap_metrics_ci(y_test, p_test, n_resamples=config.bootstrap.n_resamples, seed=config.seed)
        test_utility = compute_simulated_net_utility(
            y_true=y_test,
            probs=p_test,
            limit_bal=test_df["limit_bal_ntd"].to_numpy(),
            ead_proxy=test_df["ead_proxy_ntd"].to_numpy(),
            threshold=thr,
            lgd_base=config.proxies.lgd_base,
            net_yield_rate=config.proxies.net_yield_on_performing_limit,
        )
        subgroups = evaluate_subgroup_errors(test_df, p_test, thr)

        # Compare default 0.50 cutoff vs validation-chosen cutoff
        default_50_util = compute_simulated_net_utility(
            y_true=y_test,
            probs=p_test,
            limit_bal=test_df["limit_bal_ntd"].to_numpy(),
            ead_proxy=test_df["ead_proxy_ntd"].to_numpy(),
            threshold=0.50,
            lgd_base=config.proxies.lgd_base,
            net_yield_rate=config.proxies.net_yield_on_performing_limit,
        )

        model_reports[name] = {
            "model_name": name,
            "frozen_threshold": thr,
            "validation": {
                "n": len(y_val),
                "prevalence": round(float(np.mean(y_val)), 4),
                "pr_auc": round(float(average_precision_score(y_val, p_val)), 4),
                "roc_auc": round(float(roc_auc_score(y_val, p_val)), 4),
                "brier": round(float(brier_score_loss(y_val, p_val)), 4),
            },
            "test": {
                "n": len(y_test),
                "positives": int(np.sum(y_test)),
                "prevalence": round(float(np.mean(y_test)), 4),
                "pr_auc": round(float(average_precision_score(y_test, p_test)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, p_test)), 4),
                "brier": round(float(brier_score_loss(y_test, p_test)), 4),
                "ece_10_bins": ece_test,
                **cis,
            },
            "reliability_curve": rel_curve,
            "test_utility_at_frozen_threshold": test_utility,
            "test_utility_at_0_50": default_50_util,
            "validation_tradeoff_curve": val_curves.get(name, []),
            "subgroups": subgroups,
        }

    # Stress scenarios on untouched test portfolio using best calibrated tree model (xgboost)
    p_test_xgb = bundle.predict_pd("xgboost", test_df)
    stress_results = [
        apply_stress_scenario(test_df, p_test_xgb, sc, config.proxies.ccf_undrawn)
        for sc in config.stress_scenarios
    ]

    summary = {
        "project": "CreditMorrow",
        "dataset": config.dataset.name,
        "cross_sectional_note": "Disjoint stratified cross-sectional splits; no chronological claim.",
        "proxy_disclaimer": "All EAD, LGD, net yield, and expected loss numbers are simulated proxy calculations, not actual loan losses or underwriting savings.",
        "training_metadata": bundle.metadata,
        "models": model_reports,
        "test_stress_scenarios_xgboost": stress_results,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Markdown report
    m_rows = []
    for name in ("constant_baseline", "logistic", "random_forest", "xgboost"):
        m = model_reports[name]
        t = m["test"]
        u = m["test_utility_at_frozen_threshold"]
        m_rows.append(
            f"| `{name}` | {t['pr_auc']:.4f} [{t['pr_auc_ci95'][0]:.4f}, {t['pr_auc_ci95'][1]:.4f}] | "
            f"{t['roc_auc']:.4f} [{t['roc_auc_ci95'][0]:.4f}, {t['roc_auc_ci95'][1]:.4f}] | "
            f"{t['brier']:.4f} | {t['ece_10_bins']:.4f} | {m['frozen_threshold']:.3f} | "
            f"{u['approval_rate']*100:.1f}% | {u['net_utility_proxy_ntd']:,.0f} |"
        )
    s_rows = [
        f"| `{s['scenario_id']}` | {s['label']} | {s['pd_odds_multiplier']:.2f}x | {s['lgd_proxy']:.2f} | "
        f"{s['avg_stressed_pd']*100:.2f}% | {s['simulated_expected_loss_ntd']:,.0f} NT$ | {s['el_rate_of_ead_pct']:.2f}% |"
        for s in stress_results
    ]
    sg_rows = [
        f"| `{g['group']}` | {g['n']:,} | {g['prevalence']*100:.1f}% | {g['pr_auc'] if g['pr_auc'] is not None else 'N/A'} | "
        f"{g['roc_auc'] if g['roc_auc'] is not None else 'N/A'} | {g['brier']:.4f} | {g['fpr']:.3f} | {g['fnr']:.3f} |"
        for g in model_reports["xgboost"]["subgroups"]["limit_tier"]
    ]

    md = f"""# CreditMorrow Benchmark & Calibration Report

- **Dataset**: {config.dataset.name} (`30,000` cross-sectional Taiwan borrowers, `22.12%` observed default rate)
- **Untouched Test Holdout**: `N = {len(y_test):,}` borrowers (`{int(np.sum(y_test)):,}` defaults, `{np.mean(y_test)*100:.2f}%` prevalence)
- **Split Hygiene**: Preprocessing fit strictly on `train` (`16,500`), sigmoid Platt calibration fit strictly on `calibration` (`4,500`), utility threshold frozen strictly on `validation` (`4,500`), evaluated once on `test` (`4,500`).

> [!NOTE]
> All `EAD`, `LGD`, approval rates, and `PD × EAD × LGD` figures are **simulated proxy calculations** under documented assumptions (`LGD={config.proxies.lgd_base}`, `CCF={config.proxies.ccf_undrawn}`, `yield={config.proxies.net_yield_on_performing_limit*100:.1f}%` on performing limit). They do not represent actual underwriting profit/loss.

## Untouched Holdout Test Comparison (95% Bootstrap CI, B={config.bootstrap.n_resamples})
| Model | PR-AUC [95% CI] | ROC-AUC [95% CI] | Brier | ECE (10 bins) | Frozen Cutoff | Sim Approval Rate | Sim Net Utility (NT$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(m_rows)}

## Simulated Portfolio Stress Scenarios (XGBoost Calibrated PD on Test N={len(y_test):,})
| Scenario | Description | PD Odds Shock | LGD Proxy | Avg Stressed PD | Simulated EL (NT$) | EL % of EAD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(s_rows)}

## XGBoost Subgroup Error Audit by Credit Limit Tier (Test Holdout)
| Limit Tier | N | Prevalence | PR-AUC | ROC-AUC | Brier | FPR | FNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(sg_rows)}
"""
    (out_dir / "benchmark.md").write_text(md, encoding="utf-8")
    return summary
