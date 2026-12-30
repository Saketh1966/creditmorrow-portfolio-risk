# CV Evidence Report — CreditMorrow

- **Project Title**: CreditMorrow — Credit Portfolio Decision Platform
- **Status**: `COMPLETE`
- **Repository URL**: `https://github.com/Saketh1966/creditmorrow-portfolio-risk` (Private)
- **Implementation Commit Hash**: `dfadc0cfa34a8c7ea2d1fd6c19a6d27ae0e2aa31`
- **Date**: `2026-12-30`

## 1. Title & One-Line Overview (For CV)
- **Title**: CreditMorrow — Calibrated Credit Portfolio Risk & Stress Decision Platform
- **Overview**: End-to-end DuckDB credit data mart, leakage-free PD calibration, validation-frozen approval cutoffs, bootstrap fairness/error auditing, stress scenario simulator, and multi-sheet Excel exporter on 30,000 UCI borrower records.

## 2. Candidate One-Line CV Bullets (<= 115 chars each)
1. `Built CreditMorrow DuckDB risk mart (30K rows, 0 NT$ diff) and calibrated XGBoost achieving 0.551 PR-AUC & 0.010 ECE.` *(114 chars)*
2. `Enforced 4-way disjoint train/cal/val/test splits with 500x bootstrap CIs, subgroup error audits, and stress shocks.` *(114 chars)*
3. `Shipped FastAPI scorer, SQLite case queue, Plotly terminal, and Excel pack; 3/3 pytest & Playwright E2E checks pass.` *(115 chars)*

## 3. Dataset Provenance, License & Sample Counts
- **Dataset**: UCI Default of Credit Card Clients (`https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients`, DOI `10.24432/C55S3H`)
- **License**: `CC BY 4.0` (Creative Commons Attribution 4.0 International)
- **File & Hash**: `default of credit card clients.xls` (`5,539,328` bytes, SHA-256 `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`; ZIP SHA-256 `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602`)
- **Actual Sample Counts**: `30,000` Taiwan credit card borrowers (`23` source features, `6,636` observed defaults = `22.12%` prevalence), `0` missing cells, `0` duplicate IDs, `345` undocumented `EDUCATION` codes (`0,5,6` -> `Others`), `54` undocumented `MARRIAGE=0` codes, `590` negative September bills (`BILL_AMT1 < 0`).
- **SQL Mart Reconciliation** (`reports/reconciliation.json`): `raw = dim = fact = 30,000`; total credit limit = `5,024,529,680.00 NT$` (diff `0.0`); total Sep bill = `1,536,699,927.00 NT$` (diff `0.0`).
- **Observed vs Synthetic Distinction**: All DuckDB marts, calibration, validation threshold tuning, holdout metrics, stress scenarios, Excel exports, and Playwright UI E2E checks ran on the **30,000 real UCI records**. Unit tests in `tests/test_creditmorrow.py` use seeded synthetic CSV fixtures for edge-case testing.

## 4. Human Contribution vs AI-Assisted Development
- **Development Mode**: AI-assisted implementation and verification via Antigravity under user specification (`Saketh1966` build contract). All pipeline scripts (`scripts/ingest.py`, `scripts/train.py`, `scripts/benchmark.py`, `scripts/smoke_e2e.py`) and tests (`tests/test_creditmorrow.py`) are locally reproducible.

## 5. Split Sizes & Leakage Controls
- **Cross-Sectional Disjoint Stratified Splits (`seed=42`)** (`source/creditmorrow/mart.py#L118-L143`):
  - `train`: `16,500` (`3,650` defaults, `22.12%`) — median imputation, OHE, `StandardScaler`, and base classifiers fit ONLY here.
  - `calibration`: `4,500` (`995` defaults, `22.11%`) — `CalibratedClassifierCV(FrozenEstimator(est), method="sigmoid")` fit ONLY here.
  - `validation`: `4,500` (`995` defaults, `22.11%`) — simulated utility threshold swept & frozen ONLY here.
  - `test`: `4,500` (`996` defaults, `22.13%`) — untouched final holdout evaluated once.

## 6. Model Architecture, Training & Hardware
- **Hardware**: 16 logical CPUs, 16.42 GB RAM, Python `3.12.1`, scikit-learn `1.10.0`, xgboost `3.5.0`, duckdb `2.0.1`, `seed=42`.
- **Models & Timings** (`source/creditmorrow/modeling.py#L186-L270`):
  - `constant_baseline` (`DummyClassifier(strategy="prior")`, `0.065s`)
  - `logistic` (`LogisticRegression(max_iter=1000)` + sigmoid calibration, `0.128s`, threshold `0.325`)
  - `random_forest` (`n_estimators=220, max_depth=12, min_samples_leaf=10` + sigmoid calibration, `1.072s`, threshold `0.275`)
  - `xgboost` (`n_estimators=260, max_depth=4, lr=0.05, subsample=0.85, colsample_bytree=0.85` + sigmoid calibration, `1.343s`, threshold `0.275`)

## 7. Measured Holdout Metrics (`reports/benchmark.json`, Test N=4,500, 95% Bootstrap CI B=500)
| Model | PR-AUC [95% CI] | ROC-AUC [95% CI] | Brier | ECE (10 bins) | Sim Approval | Sim Net Utility (NT$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `constant_baseline` | 0.2213 [0.2087, 0.2332] | 0.5000 [0.5000, 0.5000] | 0.1723 | 0.0001 | 100.0% | 14,910,115 |
| `logistic` | 0.4953 [0.4627, 0.5298] | 0.7512 [0.7341, 0.7693] | 0.1430 | 0.0102 | 76.5% | 35,228,223 |
| `random_forest` | 0.5413 [0.5112, 0.5761] | 0.7739 [0.7574, 0.7905] | 0.1366 | 0.0110 | 74.0% | 37,301,095 |
| `xgboost` | 0.5514 [0.5181, 0.5867] | 0.7781 [0.7622, 0.7952] | 0.1356 | 0.0100 | 74.8% | 37,194,718 |

- **Simulated Stress Scenarios (Test N=4,500, XGBoost PD × EAD_proxy × LGD_proxy)**:
  - `baseline` (1.0x PD odds, LGD 0.65): avg PD `22.60%`, simulated EL `59,739,139 NT$` (`12.27%` of EAD)
  - `mild_recession` (1.35x, LGD 0.72, +10% draw): avg PD `27.00%`, simulated EL `87,391,742 NT$` (`16.20%` of EAD)
  - `severe_stagflation` (1.85x, LGD 0.80, +20% draw): avg PD `32.15%`, simulated EL `127,469,724 NT$` (`21.53%` of EAD)
  - `utilization_squeeze` (1.55x, LGD 0.75, +25% draw): avg PD `29.19%`, simulated EL `111,925,012 NT$` (`18.10%` of EAD)
- **Subgroup Audit (`limit_tier` on Test XGBoost)**: `<=50k` (`n=1,174`, `31.1%` default, PR-AUC `0.6079`, FPR `0.313`, FNR `0.290`) vs `>300k` (`n=669`, `14.8%` default, PR-AUC `0.4464`, FPR `0.067`, FNR `0.586`).

## 8. Tests & Verification Evidence (`reports/test_results.txt`)
- `.\.venv\Scripts\ruff.exe check source tests scripts` -> exit `0`
- `.\.venv\Scripts\pytest.exe -v` -> exit `0`, **3/3 passed** in `6.12s`
- `.\.venv\Scripts\python.exe scripts\smoke_e2e.py` -> exit `0` (`12s`), verified live API + Playwright UI (`0` console/page errors, `9` Plotly SVGs, `reports/ui_dashboard.png`)

## 9. Key Decisions, Failures & Mitigations
- **Yield Proxy & Threshold Calibration**: Initial `4.5%` yield proxy against `65%` LGD produced `0.100` corner cutoffs and negative constant-baseline net utility (`-31.16M NT$`). Adjusting the documented revolving-card yield assumption to `12.0%` in `config/default.yaml` BEFORE test re-evaluation placed validation cutoffs realistically (`0.275`–`0.325`) with `~74%`–`77%` approval rates.
- **Template Consistency Fix**: Updated hardcoded `4.5%` markdown label in `source/creditmorrow/evaluate.py#L267` to read `config.proxies.net_yield_on_performing_limit` dynamically and re-ran benchmark/tests.
- **CI Placement**: Stored CI template at `ci/github-actions-ci.yml` because OAuth token lacks `workflow` scope.

## 10. Traceable References
- DuckDB Mart & Splits: `source/creditmorrow/mart.py` (`build_duckdb_mart`, `assign_stratified_splits`)
- Modeling & Calibration: `source/creditmorrow/modeling.py` (`train_and_calibrate_bundle`, `select_validation_threshold`)
- Evaluation, Bootstrap CI & Stress: `source/creditmorrow/evaluate.py` (`compute_ece_and_reliability`, `bootstrap_metrics_ci`, `evaluate_subgroup_errors`, `apply_stress_scenario`)
- Queue, Excel & API: `source/creditmorrow/storage.py`, `source/creditmorrow/exports.py`, `source/creditmorrow/api.py`
- Evidence files: `reports/data_card.md`, `reports/reconciliation.json`, `reports/benchmark.md`, `reports/benchmark.json`, `reports/test_results.txt`, `reports/ui_dashboard.png`

## 11. Limitations & Remaining Tasks
- **Cross-Sectional Snapshot**: 2005 Taiwan credit-card data supports no forward macroeconomic or chronological drift claims.
- **Proxy Economics**: `EAD`, `LGD`, yield, and stress scenarios are simulated assumptions, not contractual credit terms or realized financial savings.
- **Fairness Disparity**: Uniform PD cutoff creates unequal FPR across credit-limit tiers (`0.313` for `<=50k` vs `0.067` for `>300k`), requiring policy review before any real decisioning.
