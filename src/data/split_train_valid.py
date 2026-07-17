import argparse
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    _HAS_ITERSTRAT = True
except ImportError:
    _HAS_ITERSTRAT = False

FILENAME_COL = "Filename"
NON_LABEL_COLS = {"Filename", "WaterLevel", "ND", "Defect"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="Path to the filtered train CSV")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory (default: same directory as --csv)")
    parser.add_argument("--val_size", type=float, default=0.15, help="Validation proportion (default 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="Seed for reproducibility")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"CSV not found: {args.csv}")

    out_dir = args.out_dir or os.path.dirname(args.csv)
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    print(f"CSV loaded: {args.csv}")
    print(f"Number of rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    filename_col = FILENAME_COL
    excluded = [c for c in NON_LABEL_COLS if c in df.columns]
    label_cols = [c for c in df.columns if c not in excluded]
    print(f"Filename column: '{filename_col}'")
    print(f"Columns excluded from stratification: {excluded}")
    print(f"Label columns used for stratification ({len(label_cols)}): {label_cols}")

    if _HAS_ITERSTRAT and len(label_cols) > 1:
        print("Multi-label stratified split (iterative-stratification)...")
        X = df[[filename_col]].to_numpy()
        y = df[label_cols].to_numpy()

        msss = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=args.val_size, random_state=args.seed
        )
        train_idx, val_idx = next(msss.split(X, y))

        train_df = df.iloc[train_idx].reset_index(drop=True)
        valid_df = df.iloc[val_idx].reset_index(drop=True)
    else:
        if not _HAS_ITERSTRAT:
            print("Package 'iterative-stratification' not found -> using simple random split.")
            print("(install with: pip install iterative-stratification)")
        train_df, valid_df = train_test_split(
            df, test_size=args.val_size, random_state=args.seed, shuffle=True
        )

    train_path = os.path.join(out_dir, "train_split.csv")
    valid_path = os.path.join(out_dir, "valid_split.csv")

    train_df.to_csv(train_path, index=False)
    valid_df.to_csv(valid_path, index=False)

    print("\n--- Result ---")
    print(f"Train: {len(train_df)} rows ({100 * (1 - args.val_size):.0f}%) -> {train_path}")
    print(f"Valid: {len(valid_df)} rows ({100 * args.val_size:.0f}%) -> {valid_path}")


if __name__ == "__main__":
    main()