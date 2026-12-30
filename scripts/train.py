"""Train Logistic Regression, Random Forest, and XGBoost on train split, calibrate, and freeze thresholds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.creditmorrow.config import load_config
from source.creditmorrow.modeling import load_mart_splits, train_and_calibrate_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and calibrate CreditMorrow credit risk models")
    parser.add_argument("--duckdb", default=str(ROOT / "data" / "creditmorrow.duckdb"))
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "artifacts" / "checkpoints"))
    args = parser.parse_args()

    cfg = load_config()
    splits = load_mart_splits(args.duckdb)
    bundle, val_curves = train_and_calibrate_bundle(splits, cfg)
    out = bundle.save(args.checkpoint_dir)
    (Path(out) / "val_curves.json").write_text(json.dumps(val_curves, indent=2), encoding="utf-8")
    print(f"Saved calibrated credit bundle to {out}")
    print(json.dumps(bundle.metadata, indent=2))


if __name__ == "__main__":
    main()
