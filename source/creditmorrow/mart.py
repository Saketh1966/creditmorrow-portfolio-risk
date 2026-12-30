"""Borrower and portfolio DuckDB data mart, validation, reconciliation, and data card generator."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from source.creditmorrow.config import CreditMorrowConfig

RAW_FEATURE_COLUMNS = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

TARGET_COL = "default payment next month"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_raw_credit_df(source_path: str | Path) -> pd.DataFrame:
    """Load official UCI XLS (two-row header) or normalized CSV cleanly."""
    p = Path(source_path)
    if not p.exists():
        raise FileNotFoundError(f"Credit dataset file not found: {p}")

    if p.suffix.lower() in (".xls", ".xlsx"):
        df = pd.read_excel(p, header=1)
    else:
        df = pd.read_csv(p)

    required = ["ID", *RAW_FEATURE_COLUMNS, TARGET_COL]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    return df[required].copy()


def engineer_domain_features_and_proxies(df: pd.DataFrame, config: CreditMorrowConfig) -> pd.DataFrame:
    """Compute documented borrower ratios and EAD/LGD proxies (row-wise only, zero target/cross-row leakage)."""
    out = df.copy()
    out["education_clean"] = out["EDUCATION"].where(out["EDUCATION"].isin([1, 2, 3, 4]), 4)
    out["marriage_clean"] = out["MARRIAGE"].where(out["MARRIAGE"].isin([1, 2, 3]), 3)

    pay_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    bill_cols = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
    pay_amt_cols = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]

    out["max_delinquency_months"] = out[pay_cols].max(axis=1).clip(lower=0)
    out["delinquent_months_count"] = (out[pay_cols] > 0).sum(axis=1)
    out["avg_bill_amt"] = out[bill_cols].mean(axis=1)
    out["bill_trend_sep_minus_apr"] = out["BILL_AMT1"] - out["BILL_AMT6"]
    out["total_pay_amt_6m"] = out[pay_amt_cols].sum(axis=1)
    out["total_bill_pos_6m"] = out[bill_cols].clip(lower=0).sum(axis=1)
    out["utilization_sep"] = (out["BILL_AMT1"].clip(lower=0) / out["LIMIT_BAL"].clip(lower=1.0)).clip(upper=2.5)
    out["payment_to_bill_ratio"] = (
        out["total_pay_amt_6m"] / out["total_bill_pos_6m"].clip(lower=1.0)
    ).clip(upper=3.0)

    # Documented proxy EAD: current positive balance + CCF * undrawn credit limit
    drawn = out["BILL_AMT1"].clip(lower=0.0)
    undrawn = (out["LIMIT_BAL"] - drawn).clip(lower=0.0)
    out["ead_proxy_ntd"] = (drawn + config.proxies.ccf_undrawn * undrawn).round(2)
    out["lgd_proxy"] = float(config.proxies.lgd_base)

    # Segmentation labels for portfolio reporting & subgroup fairness audit
    out["limit_tier"] = pd.cut(
        out["LIMIT_BAL"],
        bins=[0, 50_000, 150_000, 300_000, 10_000_000],
        labels=["<=50k", "50k-150k", "150k-300k", ">300k"],
    ).astype(str)
    out["age_band"] = pd.cut(
        out["AGE"],
        bins=[0, 29, 39, 49, 120],
        labels=["<30", "30-39", "40-49", "50+"],
    ).astype(str)
    return out


def assign_stratified_splits(df: pd.DataFrame, config: CreditMorrowConfig) -> pd.Series:
    """Assign stratified disjoint train / calibration / validation / test labels."""
    y = df[TARGET_COL].astype(int).to_numpy()
    idx = np.arange(len(df))
    seed = config.seed

    train_f = config.splits.train_frac
    rem_f = 1.0 - train_f
    idx_train, idx_rem, _, y_rem = train_test_split(
        idx, y, train_size=train_f, stratify=y, random_state=seed
    )

    cal_rel = config.splits.calibration_frac / rem_f
    idx_cal, idx_valtest, _, y_valtest = train_test_split(
        idx_rem, y_rem, train_size=cal_rel, stratify=y_rem, random_state=seed + 1
    )

    val_rel = config.splits.validation_frac / (config.splits.validation_frac + config.splits.test_frac)
    idx_val, idx_test = train_test_split(
        idx_valtest, train_size=val_rel, stratify=y_valtest, random_state=seed + 2
    )

    split_arr = np.empty(len(df), dtype=object)
    split_arr[idx_train] = "train"
    split_arr[idx_cal] = "calibration"
    split_arr[idx_val] = "validation"
    split_arr[idx_test] = "test"
    return pd.Series(split_arr, index=df.index, name="split")


def build_duckdb_mart(
    source_path: str | Path,
    duckdb_path: str | Path,
    exports_dir: str | Path,
    config: CreditMorrowConfig,
    zip_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate UCI Credit Card data, build DuckDB star schema, reconcile totals, and export Power BI CSVs."""
    src = Path(source_path)
    raw_df = load_raw_credit_df(src)

    # Validation audit
    null_counts = {c: int(raw_df[c].isna().sum()) for c in raw_df.columns}
    dup_ids = int(raw_df["ID"].duplicated().sum())
    if dup_ids > 0:
        raw_df = raw_df.drop_duplicates(subset=["ID"], keep="first").reset_index(drop=True)

    undoc_edu = int((~raw_df["EDUCATION"].isin([1, 2, 3, 4])).sum())
    undoc_mar = int((~raw_df["MARRIAGE"].isin([1, 2, 3])).sum())
    neg_bill1 = int((raw_df["BILL_AMT1"] < 0).sum())

    enriched = engineer_domain_features_and_proxies(raw_df, config)
    enriched["split"] = assign_stratified_splits(enriched, config)
    enriched = enriched.rename(columns={TARGET_COL: "default_target"})

    db_file = Path(duckdb_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    if db_file.exists():
        db_file.unlink()

    con = duckdb.connect(str(db_file))
    try:
        con.register("enriched_df", enriched)
        con.execute("CREATE TABLE raw_borrowers AS SELECT * FROM enriched_df")
        con.execute(
            """
            CREATE TABLE dim_borrower AS
            SELECT
                ID AS borrower_id,
                SEX AS sex_code,
                CASE SEX WHEN 1 THEN 'Male' WHEN 2 THEN 'Female' ELSE 'Unknown' END AS sex_label,
                EDUCATION AS education_raw_code,
                education_clean,
                CASE education_clean
                    WHEN 1 THEN 'Graduate School'
                    WHEN 2 THEN 'University'
                    WHEN 3 THEN 'High School'
                    ELSE 'Others'
                END AS education_label,
                MARRIAGE AS marriage_raw_code,
                marriage_clean,
                CASE marriage_clean
                    WHEN 1 THEN 'Married'
                    WHEN 2 THEN 'Single'
                    ELSE 'Others'
                END AS marriage_label,
                AGE AS age,
                age_band,
                limit_tier
            FROM raw_borrowers
            """
        )
        con.execute(
            """
            CREATE TABLE fact_credit_exposure AS
            SELECT
                ID AS borrower_id,
                split,
                LIMIT_BAL AS limit_bal_ntd,
                PAY_0 AS pay_status_sep,
                PAY_2 AS pay_status_aug,
                PAY_3 AS pay_status_jul,
                PAY_4 AS pay_status_jun,
                PAY_5 AS pay_status_may,
                PAY_6 AS pay_status_apr,
                BILL_AMT1 AS bill_amt_sep,
                BILL_AMT2 AS bill_amt_aug,
                BILL_AMT3 AS bill_amt_jul,
                BILL_AMT4 AS bill_amt_jun,
                BILL_AMT5 AS bill_amt_may,
                BILL_AMT6 AS bill_amt_apr,
                PAY_AMT1 AS pay_amt_sep,
                PAY_AMT2 AS pay_amt_aug,
                PAY_AMT3 AS pay_amt_jul,
                PAY_AMT4 AS pay_amt_jun,
                PAY_AMT5 AS pay_amt_may,
                PAY_AMT6 AS pay_amt_apr,
                max_delinquency_months,
                delinquent_months_count,
                avg_bill_amt,
                bill_trend_sep_minus_apr,
                total_pay_amt_6m,
                utilization_sep,
                payment_to_bill_ratio,
                ead_proxy_ntd,
                lgd_proxy,
                default_target
            FROM raw_borrowers
            """
        )
        con.execute(
            """
            CREATE VIEW mart_portfolio_segments AS
            SELECT
                d.limit_tier,
                d.age_band,
                d.education_label,
                COUNT(*) AS borrower_count,
                SUM(f.default_target) AS default_count,
                ROUND(AVG(f.default_target), 4) AS observed_default_rate,
                ROUND(SUM(f.limit_bal_ntd), 2) AS total_credit_limit_ntd,
                ROUND(SUM(f.ead_proxy_ntd), 2) AS total_ead_proxy_ntd,
                ROUND(AVG(f.utilization_sep), 4) AS avg_utilization_sep
            FROM dim_borrower d
            JOIN fact_credit_exposure f USING (borrower_id)
            GROUP BY 1, 2, 3
            ORDER BY borrower_count DESC
            """
        )

        # SQL Reconciliation Audit
        recon_row = con.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM raw_borrowers) AS raw_cnt,
                (SELECT COUNT(*) FROM dim_borrower) AS dim_cnt,
                (SELECT COUNT(*) FROM fact_credit_exposure) AS fact_cnt,
                (SELECT SUM(LIMIT_BAL) FROM raw_borrowers) AS raw_limit_sum,
                (SELECT SUM(limit_bal_ntd) FROM fact_credit_exposure) AS fact_limit_sum,
                (SELECT SUM(BILL_AMT1) FROM raw_borrowers) AS raw_bill1_sum,
                (SELECT SUM(bill_amt_sep) FROM fact_credit_exposure) AS fact_bill1_sum,
                (SELECT SUM(default_target) FROM fact_credit_exposure) AS total_defaults
            """
        ).fetchone()

        split_rows = con.execute(
            """
            SELECT split, COUNT(*) AS n, SUM(default_target) AS pos, ROUND(AVG(default_target), 6) AS prev
            FROM fact_credit_exposure
            GROUP BY split
            ORDER BY split
            """
        ).fetchall()

        exp = Path(exports_dir)
        exp.mkdir(parents=True, exist_ok=True)
        con.execute("SELECT * FROM dim_borrower").df().to_csv(exp / "powerbi_dim_borrower.csv", index=False)
        con.execute("SELECT * FROM fact_credit_exposure").df().to_csv(exp / "powerbi_fact_credit_exposure.csv", index=False)
        con.execute("SELECT * FROM mart_portfolio_segments").df().to_csv(exp / "powerbi_mart_segments.csv", index=False)
    finally:
        con.close()

    reconciliation = {
        "source_file": src.name,
        "source_size_bytes": src.stat().st_size,
        "source_sha256": compute_sha256(src),
        "zip_sha256": compute_sha256(Path(zip_path)) if zip_path and Path(zip_path).exists() else None,
        "ingested_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "raw_row_count": int(recon_row[0]),
        "dim_row_count": int(recon_row[1]),
        "fact_row_count": int(recon_row[2]),
        "duplicate_ids_removed": dup_ids,
        "total_null_cells": sum(null_counts.values()),
        "undocumented_education_codes": undoc_edu,
        "undocumented_marriage_codes": undoc_mar,
        "negative_bill_sep_count": neg_bill1,
        "raw_limit_sum_ntd": float(recon_row[3]),
        "fact_limit_sum_ntd": float(recon_row[4]),
        "limit_reconciliation_diff": float(abs(recon_row[3] - recon_row[4])),
        "raw_bill_sep_sum_ntd": float(recon_row[5]),
        "fact_bill_sep_sum_ntd": float(recon_row[6]),
        "bill_reconciliation_diff": float(abs(recon_row[5] - recon_row[6])),
        "total_defaults": int(recon_row[7]),
        "overall_default_prevalence": round(float(recon_row[7]) / float(recon_row[0]), 6),
        "split_manifest": {
            r[0]: {"n": int(r[1]), "positives": int(r[2]), "prevalence": float(r[3])} for r in split_rows
        },
    }
    return reconciliation


def write_data_card(recon: dict[str, Any], config: CreditMorrowConfig, out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    split_lines = "\n".join(
        f"| `{name}` | {info['n']:,} | {info['positives']:,} | {info['prevalence']*100:.2f}% |"
        for name, info in sorted(recon["split_manifest"].items())
    )
    md = f"""# CreditMorrow Data Card — UCI Default of Credit Card Clients

## Source & License
- **Dataset**: {config.dataset.name}
- **Repository URL**: {config.dataset.url}
- **Direct Download**: {config.dataset.download_url}
- **DOI**: `{config.dataset.doi}`
- **License**: `{config.dataset.license}` (Creative Commons Attribution 4.0 International)
- **Ingestion Timestamp (UTC)**: `{recon['ingested_at_utc']}`
- **Source File**: `{recon['source_file']}` ({recon['source_size_bytes']:,} bytes)
- **XLS SHA-256**: `{recon['source_sha256']}`
- **ZIP SHA-256**: `{recon.get('zip_sha256') or 'N/A'}`

## Measured Dimensions, Schema & Reconciliation Audit
- **Raw / Dim / Fact Row Counts**: `{recon['raw_row_count']:,}` / `{recon['dim_row_count']:,}` / `{recon['fact_row_count']:,}` (exact match)
- **Observed Default Prevalence**: `{recon['total_defaults']:,}` / `{recon['raw_row_count']:,}` (`{recon['overall_default_prevalence']*100:.2f}%`)
- **Total Credit Limit Reconciliation (`raw` vs `fact`)**: `{recon['raw_limit_sum_ntd']:,.2f}` vs `{recon['fact_limit_sum_ntd']:,.2f}` NT$ (diff = `{recon['limit_reconciliation_diff']:.4f}`)
- **September Bill Reconciliation (`raw` vs `fact`)**: `{recon['raw_bill_sep_sum_ntd']:,.2f}` vs `{recon['fact_bill_sep_sum_ntd']:,.2f}` NT$ (diff = `{recon['bill_reconciliation_diff']:.4f}`)
- **Duplicate IDs Removed**: {recon['duplicate_ids_removed']}
- **Missing Cells**: {recon['total_null_cells']}
- **Undocumented Category Codes Normalized to `Others`**: `EDUCATION in {{0,5,6}}` = {recon['undocumented_education_codes']:,} rows; `MARRIAGE == 0` = {recon['undocumented_marriage_codes']:,} rows
- **Negative Sep Bill Statements (`BILL_AMT1 < 0` overpayments)**: {recon['negative_bill_sep_count']:,} rows (preserved in raw table; floored at 0 for `EAD_proxy`)

## Disjoint Stratified Split Manifest (Cross-Sectional, Seed={config.seed})
| Split | Borrowers | Observed Defaults | Prevalence |
| --- | ---: | ---: | ---: |
{split_lines}

## Documented Proxy & Scope Notes
- **Cross-Sectional Dataset**: All 30,000 borrowers come from a 2005 Taiwan credit-card snapshot; **no chronological split or forward time claim** is made.
- **EAD / LGD Proxies**: `EAD_proxy = max(BILL_AMT1, 0) + {config.proxies.ccf_undrawn} * max(LIMIT_BAL - max(BILL_AMT1, 0), 0)`; `LGD_base = {config.proxies.lgd_base}`. These are analytical stress proxies, **not actual bank recovery terms or underwriting decisions**.
"""
    out.write_text(md, encoding="utf-8")
    return out
