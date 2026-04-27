"""
scripts/train.py — Train the NoShowIQ model from the command line.

Usage
-----
    python scripts/train.py
    python scripts/train.py --data data/KaggleV2-May-2016.csv
    python scripts/train.py --data data/KaggleV2-May-2016.csv --out models/noshow_model.joblib
"""

import argparse
import sys
import os

# Make sure the package root is on the path when running as a script
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from noshow_iq.model import train  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Train the NoShowIQ Random Forest model")
    parser.add_argument(
        "--data",
        default="data/KaggleV2-May-2016.csv",
        help="Path to the raw Kaggle CSV (default: data/KaggleV2-May-2016.csv)",
    )
    parser.add_argument(
        "--out",
        default="models/noshow_model.joblib",
        help="Where to save the trained model (default: models/noshow_model.joblib)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"[train] ERROR: data file not found → {args.data}")
        print("  Download it from: https://www.kaggle.com/datasets/joniarroba/noshowappointments")
        sys.exit(1)

    report = train(data_path=args.data, model_save_path=args.out)
    f1 = report.get("1", {}).get("f1-score", 0)
    print(f"\n[train] Done. No-show class F1-score: {f1:.3f}")


if __name__ == "__main__":
    main()
