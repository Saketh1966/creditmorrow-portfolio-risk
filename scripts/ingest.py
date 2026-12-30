"""Ingest UCI Default of Credit Card Clients XLS, build DuckDB mart, reconcile totals, and write data_card.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.creditmorrow.config import load_config
from source.creditmorrow.mart import build_duckdb_mart, write_data_card


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CreditMorrow DuckDB data mart and reconciliation report")
    parser.add_argument("--source", default=str(ROOT / "data" / "raw" / "default of credit card clients.xls"))
    parser.add_argument("--zip", default=str(ROOT / "data" / "raw" / "default_credit_card.zip"))
    parser.add_argument("--duckdb", default=str(ROOT / "data" / "creditmorrow.duckdb"))
    parser.add_argument("--exports-dir", default=str(ROOT / "data" / "exports"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    args = parser.parse_args()

    cfg = load_config()
    recon = build_duckdb_mart(
        source_path=args.source,
        duckdb_path=args.duckdb,
        exports_dir=args.exports_dir,
        config=cfg,
        zip_path=args.zip,
    )
    rep_dir = Path(args.reports_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "reconciliation.json").write_text(json.dumps(recon, indent=2), encoding="utf-8")
    card_path = write_data_card(recon, cfg, rep_dir / "data_card.md")
    print(f"DuckDB mart built: {recon['fact_row_count']:,} borrowers, limit diff={recon['limit_reconciliation_diff']:.4f}")
    print(f"Data card written: {card_path}")


if __name__ == "__main__":
    main()
