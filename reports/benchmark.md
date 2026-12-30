# CreditMorrow Benchmark & Calibration Report

- **Dataset**: UCI Default of Credit Card Clients (`30,000` cross-sectional Taiwan borrowers, `22.12%` observed default rate)
- **Untouched Test Holdout**: `N = 4,500` borrowers (`996` defaults, `22.13%` prevalence)
- **Split Hygiene**: Preprocessing fit strictly on `train` (`16,500`), sigmoid Platt calibration fit strictly on `calibration` (`4,500`), utility threshold frozen strictly on `validation` (`4,500`), evaluated once on `test` (`4,500`).

> [!NOTE]
> All `EAD`, `LGD`, approval rates, and `PD × EAD × LGD` figures are **simulated proxy calculations** under documented assumptions (`LGD=0.65`, `CCF=0.5`, `yield=12.0%` on performing limit). They do not represent actual underwriting profit/loss.

## Untouched Holdout Test Comparison (95% Bootstrap CI, B=500)
| Model | PR-AUC [95% CI] | ROC-AUC [95% CI] | Brier | ECE (10 bins) | Frozen Cutoff | Sim Approval Rate | Sim Net Utility (NT$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `constant_baseline` | 0.2213 [0.2087, 0.2332] | 0.5000 [0.5000, 0.5000] | 0.1723 | 0.0001 | 0.225 | 100.0% | 14,910,115 |
| `logistic` | 0.4953 [0.4627, 0.5298] | 0.7512 [0.7341, 0.7693] | 0.1430 | 0.0102 | 0.325 | 76.5% | 35,228,223 |
| `random_forest` | 0.5413 [0.5112, 0.5761] | 0.7739 [0.7574, 0.7905] | 0.1366 | 0.0110 | 0.275 | 74.0% | 37,301,095 |
| `xgboost` | 0.5514 [0.5181, 0.5867] | 0.7781 [0.7622, 0.7952] | 0.1356 | 0.0100 | 0.275 | 74.8% | 37,194,718 |

## Simulated Portfolio Stress Scenarios (XGBoost Calibrated PD on Test N=4,500)
| Scenario | Description | PD Odds Shock | LGD Proxy | Avg Stressed PD | Simulated EL (NT$) | EL % of EAD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | Baseline Proxy | 1.00x | 0.65 | 22.60% | 59,739,139 NT$ | 12.27% |
| `mild_recession` | Mild Recession (+35% PD Odds) | 1.35x | 0.72 | 27.00% | 87,391,742 NT$ | 16.20% |
| `severe_stagflation` | Severe Stagflation (+85% PD Odds) | 1.85x | 0.80 | 32.15% | 127,469,724 NT$ | 21.53% |
| `utilization_squeeze` | Liquidity Squeeze (+55% PD Odds, +25% Undrawn Draw) | 1.55x | 0.75 | 29.19% | 111,925,012 NT$ | 18.10% |

## XGBoost Subgroup Error Audit by Credit Limit Tier (Test Holdout)
| Limit Tier | N | Prevalence | PR-AUC | ROC-AUC | Brier | FPR | FNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `150k-300k` | 1,359 | 16.8% | 0.4676 | 0.7591 | 0.1154 | 0.099 | 0.575 |
| `50k-150k` | 1,298 | 23.4% | 0.5706 | 0.7723 | 0.1400 | 0.158 | 0.411 |
| `<=50k` | 1,174 | 31.1% | 0.6079 | 0.7551 | 0.1725 | 0.313 | 0.290 |
| `>300k` | 669 | 14.8% | 0.4464 | 0.7646 | 0.1032 | 0.067 | 0.586 |
