"""Multi-sheet Excel portfolio workbook exporter for CreditMorrow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


def export_portfolio_excel(
    duckdb_path: str | Path,
    benchmark_summary: dict[str, Any],
    scored_test_df: pd.DataFrame,
    out_xlsx: str | Path,
) -> Path:
    """Create formatted multi-sheet Excel report ready for credit analysts & Power BI."""
    out = Path(out_xlsx)
    out.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        segments_df = con.execute("SELECT * FROM mart_portfolio_segments").df()
    finally:
        con.close()

    model_rows = []
    for name, m in benchmark_summary["models"].items():
        t = m["test"]
        u = m["test_utility_at_frozen_threshold"]
        model_rows.append(
            {
                "Model": name,
                "Test_N": t["n"],
                "Prevalence": t["prevalence"],
                "PR_AUC": t["pr_auc"],
                "PR_AUC_CI95_Lo": t["pr_auc_ci95"][0],
                "PR_AUC_CI95_Hi": t["pr_auc_ci95"][1],
                "ROC_AUC": t["roc_auc"],
                "Brier": t["brier"],
                "ECE_10Bins": t["ece_10_bins"],
                "Frozen_Cutoff": m["frozen_threshold"],
                "Sim_Approval_Rate": u["approval_rate"],
                "Sim_Net_Utility_NTD": u["net_utility_proxy_ntd"],
            }
        )
    models_df = pd.DataFrame(model_rows)
    stress_df = pd.DataFrame(benchmark_summary["test_stress_scenarios_xgboost"])
    sample_df = scored_test_df.sort_values("expected_loss_proxy_ntd", ascending=False).head(250)

    overview_df = pd.DataFrame(
        [
            {"Metric": "Dataset", "Value": benchmark_summary["dataset"]},
            {"Metric": "Scope", "Value": benchmark_summary["cross_sectional_note"]},
            {"Metric": "Disclaimer", "Value": benchmark_summary["proxy_disclaimer"]},
            {"Metric": "Total_Borrowers", "Value": sum(benchmark_summary["training_metadata"]["split_sizes"].values())},
            {"Metric": "Untouched_Test_N", "Value": benchmark_summary["training_metadata"]["split_sizes"]["test"]},
        ]
    )

    with pd.ExcelWriter(out, engine="xlsxwriter") as writer:
        overview_df.to_excel(writer, sheet_name="Executive_Summary", index=False)
        models_df.to_excel(writer, sheet_name="Model_Benchmarks", index=False)
        stress_df.to_excel(writer, sheet_name="Stress_Scenarios", index=False)
        segments_df.to_excel(writer, sheet_name="Portfolio_Segments", index=False)
        sample_df.to_excel(writer, sheet_name="Top_Risk_Test_Sample", index=False)

    return out
