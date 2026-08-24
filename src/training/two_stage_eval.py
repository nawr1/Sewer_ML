import sys
import json
import argparse
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))
from data.image_treating import SewerDataset
from models.models import build_model, MODEL_NAMES
from metrics.metrics import evaluate_predictions

CLASS_NAMES = ['VA', 'RB', 'OB', 'PF', 'DE', 'FS', 'IS', 'RO', 'IN', 'AF', 'BE', 'FO', 'GR', 'PH', 'PB', 'OS', 'OP', 'OK']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1_model", type=str, default="resnet101", choices=MODEL_NAMES, help="Architecture used for Stage 1")  
    parser.add_argument("--stage2_model", type=str, default="resnet101", choices=MODEL_NAMES, help="Architecture used for Stage 2")  
    parser.add_argument("--stage1_path", type=str, default=None, help="Path to Stage 1 .pt (default: models/{stage1_model}_binary_best.pt)")
    parser.add_argument("--stage2_path", type=str, default=None, help="Path to Stage 2 .pt (default: models/{stage2_model}_best.pt)")
    parser.add_argument("--valid_csv", type=str, default="data/filter/full/valid_split.csv")
    parser.add_argument("--img_dir", type=str, default="data/images")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=str, default="models/two_stage_results.json")
    parser.add_argument("--run_name", type=str, default=None, help="Optional label for this run (e.g. 'resnet_baseline', 'yolo_v1')")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage1_path = args.stage1_path or f"models/{args.stage1_model}_binary_best.pt"
    stage2_path = args.stage2_path or f"models/{args.stage2_model}_best.pt"

    print(f"Loading Stage 1 ({args.stage1_model}) from {stage1_path}")
    stage1 = build_model(args.stage1_model, num_classes=1, pretrained=False) 
    stage1.load_state_dict(torch.load(stage1_path, map_location=device))
    stage1.to(device).eval()

    print(f"Loading Stage 2 ({args.stage2_model}) from {stage2_path}")
    stage2 = build_model(args.stage2_model, num_classes=18, pretrained=False)  
    stage2.load_state_dict(torch.load(stage2_path, map_location=device))
    stage2.to(device).eval()

    test_dataset = SewerDataset(args.valid_csv, args.img_dir, train=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    all_true, all_scores = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)

            stage1_out = stage1(images)
            if isinstance(stage1_out, (tuple, list)): 
                stage1_out = stage1_out[0]
            is_defect = torch.sigmoid(stage1_out).cpu().numpy().flatten() >= args.threshold

            stage2_out = stage2(images)
            if isinstance(stage2_out, (tuple, list)):  
                stage2_out = stage2_out[0]
            stage2_scores = torch.sigmoid(stage2_out).cpu().numpy()

            combined = stage2_scores.copy()
            combined[~is_defect] = 0.0
            all_scores.append(combined)
            all_true.append(labels.numpy())

    y_scores = np.concatenate(all_scores, axis=0)
    y_true = np.concatenate(all_true, axis=0)
    metrics = evaluate_predictions(y_true, y_pred=None, class_names=CLASS_NAMES, threshold=args.threshold, y_scores=y_scores)

    print(f"F2_CIW (two-stage): {metrics['F2_CIW']:.4f}")
    print(f"F1_Normal (two-stage): {metrics['F1_Normal']:.4f}")

    result_entry = {
        "timestamp": datetime.now().isoformat(),
        "run_name": args.run_name or f"{args.stage1_model}+{args.stage2_model}",  
        "stage1_model": args.stage1_model,
        "stage2_model": args.stage2_model,
        "stage1_path": stage1_path,
        "stage2_path": stage2_path,
        "F2_CIW": metrics["F2_CIW"],
        "F1_Normal": metrics["F1_Normal"],
        "threshold": args.threshold,
    }

    output_path = Path(args.output)
    if output_path.exists():
        with open(output_path, "r") as f:
            all_results = json.load(f)
    else:
        all_results = []

    all_results.append(result_entry)

    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nResult added to: {output_path}")
    print(f"Total of runs saved: {len(all_results)}")


if __name__ == "__main__":
    main()