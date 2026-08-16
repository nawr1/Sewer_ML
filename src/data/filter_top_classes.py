import argparse
import pandas as pd
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description = "Filter the dataset to keep only the Top N classes.")
    parser.add_argument("--csv", type = str, required = True, help = "Path to the filtered train CSV")
    parser.add_argument("--top", type = int, default = 10, help = "Number of top classes to keep (default: 10)")
    args = parser.parse_args()

    input_path = Path(args.csv)
    output_path = input_path.parent / f"SewerML_Top{args.top}.csv"

    if not input_path.exists():
        print(f"Error: File {input_path} not found.")
        return

    df = pd.read_csv(input_path)
    print(f"CSV loaded: {len(df)} rows.")
    excluded = {"Filename", "WaterLevel", "ND", "Defect"}
    label_candidates = [c for c in df.columns if c not in excluded]
    class_counts = df[label_candidates].sum().sort_values(ascending=False)
    
    top_defects = class_counts.head(args.top - 1).index.tolist()
    
    keep_cols = ["Filename", "ND"] + top_defects

    df_reduced = df[keep_cols].copy()

    label_cols = [c for c in keep_cols if c != "Filename"]
    mask = df_reduced[label_cols].sum(axis=1) > 0
    df_final = df_reduced[mask].reset_index(drop=True)
    df_final.to_csv(output_path, index=False)

    print("\nFiltering completed")
    print(f"Target: Top {args.top} classes")
    print(f"Kept classes: {label_cols}")
    print(f"Remaining rows: {len(df_final)} (out of {len(df)})")
    print(f"File saved to: {output_path}")

if __name__ == "__main__":
    main()