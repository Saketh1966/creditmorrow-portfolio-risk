"""Evaluate CreditMorrow models on untouched test split, run stress scenarios, and export Excel pack."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.creditmorrow.config import load_config
from source.creditmorrow.evaluate import run_portfolio_benchmark
from source.creditmorrow.exports import export_portfolio_excel
from source.creditmorrow.modeling import CreditRiskBundle, load_mart_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CreditMorrow models and export Excel workbook")
    parser.add_argument("--duckdb", default=str(ROOT / "data" / "creditmorrow.duckdb"))
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "artifacts" / "checkpoints"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    parser.add_argument("--exports-dir", default=str(ROOT / "data" / "exports"))
    args = parser.parse_args()

    cfg = load_config()
    splits = load_mart_splits(args.duckdb)
    bundle = CreditRiskBundle.load(args.checkpoint_dir)
    val_curves = json.loads((Path(args.checkpoint_dir) / "val_curves.json").read_text(encoding="utf-8"))

    summary = run_portfolio_benchmark(bundle, splits, val_curves, cfg, args.reports_dir)

    test_df = splits["test"].copy()
    p_xgb = bundle.predict_pd("xgboost", test_df)
    test_df["calibrated_pd_xgboost"] = p_xgb.round(5)
    test_df["expected_loss_proxy_ntd"] = (p_xgb * test_df["ead_proxy_ntd"] * cfg.proxies.lgd_base).round(2)

    xlsx_path = export_portfolio_excel(
        args.duckdb,
        summary,
        test_df,
        Path(args.exports_dir) / "CreditMorrow_Portfolio_Pack.xlsx",
    )
    print(f"Benchmark & Excel pack written -> {xlsx_path}")
    for k, m in summary["models"].items():
        print(f"  {k:18s} PR-AUC={m['test']['pr_auc']:.4f} ROC-AUC={m['test']['roc_auc']:.4f} Brier={m['test']['brier']:.4f} ECE={m['test']['ece_10_bins']:.4f}")


if __name__ == "__main__":
    main()
