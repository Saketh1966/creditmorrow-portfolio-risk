# CreditMorrow — Credit Portfolio Decision Platform

> [!IMPORTANT]
> **Simulated Analytical Risk Terminal Only:** All `EAD`, `LGD`, expected loss (`PD × EAD × LGD`), stress shocks, and approval/decline queues are **documented proxy simulations** on a cross-sectional 2005 Taiwan dataset. CreditMorrow performs **no real underwriting, credit bureau pulls, or financial transactions**.

## Overview
CreditMorrow builds an auditable DuckDB borrower & credit-exposure star schema from the public **UCI Default of Credit Card Clients** dataset (`30,000` borrowers, `23` source variables, `22.12%` observed default rate, CC BY 4.0), verifies SQL row & NT$ limit/bill reconciliation, fits train-only preprocessing (`16,500` rows), calibrates predicted probabilities via sigmoid Platt scaling on a disjoint calibration split (`4,500` rows), selects utility-maximizing approval thresholds on a disjoint validation split (`4,500` rows), and evaluates once on an untouched stratified holdout (`4,500` rows) with `B=500` bootstrap confidence intervals and demographic/limit subgroup audits.

## Architecture & Dataflow
```mermaid
flowchart LR
    XLS["UCI Credit XLS<br/>(30,000 rows, 23 features)"] --> MART["DuckDB Star Schema<br/>(dim_borrower, fact_credit_exposure)"]
    MART --> RECON["SQL Reconciliation & Power BI CSVs<br/>(0.0000 NT$ limit/bill diff)"]
    MART --> SPLIT["Stratified Disjoint Splits<br/>(55% train / 15% cal / 15% val / 15% test)"]
    SPLIT --> MODELS["Logistic, Random Forest, XGBoost<br/>(Train-only imputation/OHE/scaling)"]
    MODELS --> CAL["Calibration Split: Sigmoid Platt<br/>Validation Split: Utility Cutoff"]
    CAL --> EVAL["Holdout Benchmark + 500x Bootstrap CI<br/>& Subgroup / Stress Simulator"]
    EVAL --> API["FastAPI + SQLite Queue + Excel Pack<br/>(Interactive Risk UI & .xlsx export)"]
```

## Quickstart & Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

1. **Place raw XLS** at `data/raw/default of credit card clients.xls` from [UCI Dataset #350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (`DOI: 10.24432/C55S3H`).
2. **Build DuckDB mart, reconciliation & Power BI CSVs**:
   ```bash
   python scripts/ingest.py
   ```
3. **Train models, fit calibration & freeze validation thresholds**:
   ```bash
   python scripts/train.py
   ```
4. **Run holdout evaluation, stress tests & Excel workbook export**:
   ```bash
   python scripts/benchmark.py
   ```
5. **Launch Risk Console & Scoring API**:
   ```bash
   uvicorn source.creditmorrow.api:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000/` to score borrowers, run interactive PD/LGD/utilization stress scenarios, review flagged queue cases, and download `CreditMorrow_Portfolio_Pack.xlsx`.

## Modeling, Calibration & Proxy Assumptions
- **Cross-Sectional Disjoint Splits (`seed=42`)**: Train (`16,500`, `22.12%` pos), Calibration (`4,500`, `22.11%` pos), Validation (`4,500`, `22.11%` pos), Untouched Test (`4,500`, `22.13%` pos). No chronological split is claimed.
- **Documented Proxies**:
  - `EAD_proxy = max(BILL_AMT1, 0) + 0.50 * max(LIMIT_BAL - max(BILL_AMT1, 0), 0)`
  - `LGD_base = 0.65`, simulated performing credit-line yield = `12.0%` (`0.12 * LIMIT_BAL` for non-defaults vs `EAD_proxy * LGD_base` loss on defaults).

## Benchmark Results (Untouched Test Holdout N=4,500, 95% Bootstrap CI)
| Model | PR-AUC [95% CI] | ROC-AUC [95% CI] | Brier | ECE (10 bins) | Frozen Cutoff | Sim Approval Rate | Sim Net Utility (NT$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `constant_baseline` | 0.2213 [0.2087, 0.2332] | 0.5000 [0.5000, 0.5000] | 0.1723 | 0.0001 | 0.225 | 100.0% | 14,910,115 |
| `logistic` | 0.4953 [0.4627, 0.5298] | 0.7512 [0.7341, 0.7693] | 0.1430 | 0.0102 | 0.325 | 76.5% | 35,228,223 |
| `random_forest` | 0.5413 [0.5112, 0.5761] | 0.7739 [0.7574, 0.7905] | 0.1366 | 0.0110 | 0.275 | 74.0% | 37,301,095 |
| `xgboost` | 0.5514 [0.5181, 0.5867] | 0.7781 [0.7622, 0.7952] | 0.1356 | 0.0100 | 0.275 | 74.8% | 37,194,718 |

## Dashboard Preview
![CreditMorrow Dashboard](reports/ui_dashboard.png)

## Artifacts & Limitations
- Reports: [data_card.md](reports/data_card.md), [reconciliation.json](reports/reconciliation.json), [benchmark.md](reports/benchmark.md), [benchmark.json](reports/benchmark.json), [test_results.txt](reports/test_results.txt), [CV_EVIDENCE.md](reports/CV_EVIDENCE.md)
- **Limitations**: Cross-sectional 2005 Taiwan snapshot only (no macro drift or out-of-time evaluation); EAD/LGD/yield figures are analytical proxies; subgroup FPR varies notably by limit tier (`0.313` for `<=50k` vs `0.067` for `>300k` under uniform PD cutoff).
