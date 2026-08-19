import argparse
import pandas as pd
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Filter train/valid CSVs to keep only defect images (for Stage 2 training).")
    parser.add_argument("--train_csv", type=str, default="data/filter/full/train_split.csv")
    parser.add_argument("--valid_csv", type=str, default="data/filter/full/valid_split.csv")
    args = parser.parse_args()

    train_path = Path(args.train_csv)
    valid_path = Path(args.valid_csv)

    df_train = pd.read_csv(train_path)
    df_train_defect = df_train[df_train["Defect"] == 1].reset_index(drop=True)
    train_out = train_path.parent / f"{train_path.stem}_defect_only.csv"
    df_train_defect.to_csv(train_out, index=False)

    df_valid = pd.read_csv(valid_path)
    df_valid_defect = df_valid[df_valid["Defect"] == 1].reset_index(drop=True)
    valid_out = valid_path.parent / f"{valid_path.stem}_defect_only.csv"
    df_valid_defect.to_csv(valid_out, index=False)

    print(f"Train defect-only: {len(df_train_defect)} lignes (sur {len(df_train)}) -> {train_out}")
    print(f"Valid defect-only: {len(df_valid_defect)} lignes (sur {len(df_valid)}) -> {valid_out}")

if __name__ == "__main__":
    main()

