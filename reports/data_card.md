# CreditMorrow Data Card — UCI Default of Credit Card Clients

## Source & License
- **Dataset**: UCI Default of Credit Card Clients
- **Repository URL**: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- **Direct Download**: https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip
- **DOI**: `10.24432/C55S3H`
- **License**: `CC BY 4.0` (Creative Commons Attribution 4.0 International)
- **Ingestion Timestamp (UTC)**: `2026-12-30T10:01:44+00:00`
- **Source File**: `default of credit card clients.xls` (5,539,328 bytes)
- **XLS SHA-256**: `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`
- **ZIP SHA-256**: `56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602`

## Measured Dimensions, Schema & Reconciliation Audit
- **Raw / Dim / Fact Row Counts**: `30,000` / `30,000` / `30,000` (exact match)
- **Observed Default Prevalence**: `6,636` / `30,000` (`22.12%`)
- **Total Credit Limit Reconciliation (`raw` vs `fact`)**: `5,024,529,680.00` vs `5,024,529,680.00` NT$ (diff = `0.0000`)
- **September Bill Reconciliation (`raw` vs `fact`)**: `1,536,699,927.00` vs `1,536,699,927.00` NT$ (diff = `0.0000`)
- **Duplicate IDs Removed**: 0
- **Missing Cells**: 0
- **Undocumented Category Codes Normalized to `Others`**: `EDUCATION in {0,5,6}` = 345 rows; `MARRIAGE == 0` = 54 rows
- **Negative Sep Bill Statements (`BILL_AMT1 < 0` overpayments)**: 590 rows (preserved in raw table; floored at 0 for `EAD_proxy`)

## Disjoint Stratified Split Manifest (Cross-Sectional, Seed=42)
| Split | Borrowers | Observed Defaults | Prevalence |
| --- | ---: | ---: | ---: |
| `calibration` | 4,500 | 995 | 22.11% |
| `test` | 4,500 | 996 | 22.13% |
| `train` | 16,500 | 3,650 | 22.12% |
| `validation` | 4,500 | 995 | 22.11% |

## Documented Proxy & Scope Notes
- **Cross-Sectional Dataset**: All 30,000 borrowers come from a 2005 Taiwan credit-card snapshot; **no chronological split or forward time claim** is made.
- **EAD / LGD Proxies**: `EAD_proxy = max(BILL_AMT1, 0) + 0.5 * max(LIMIT_BAL - max(BILL_AMT1, 0), 0)`; `LGD_base = 0.65`. These are analytical stress proxies, **not actual bank recovery terms or underwriting decisions**.
