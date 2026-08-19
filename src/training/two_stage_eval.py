import sys
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))
from data.image_treating import SewerDataset
from models.models import build_model
from metrics.metrics import evaluate_predictions

CLASS_NAMES = ['VA', 'RB', 'OB', 'PF', 'DE', 'FS', 'IS', 'RO', 'IN', 'AF', 'BE', 'FO', 'GR', 'PH', 'PB', 'OS', 'OP', 'OK']
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

stage1 = build_model("resnet101", num_classes=1, pretrained=False)
stage1.load_state_dict(torch.load("models/resnet101_binary_best.pt", map_location=device))
stage1.to(device).eval()

stage2 = build_model("resnet101", num_classes=18, pretrained=False)
stage2.load_state_dict(torch.load("models/resnet101_best.pt", map_location=device))
stage2.to(device).eval()

test_dataset = SewerDataset("data/filter/full/valid_split.csv", "data/images", train=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

all_true, all_scores = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        is_defect = torch.sigmoid(stage1(images)).cpu().numpy().flatten() >= 0.5
        stage2_out = torch.sigmoid(stage2(images)).cpu().numpy()
        combined = stage2_out.copy()
        combined[~is_defect] = 0.0
        all_scores.append(combined)
        all_true.append(labels.numpy())

y_scores = np.concatenate(all_scores, axis=0)
y_true = np.concatenate(all_true, axis=0)
metrics = evaluate_predictions(y_true, y_pred=None, class_names=CLASS_NAMES, threshold=0.5, y_scores=y_scores)

print(f"F2_CIW (two-stage): {metrics['F2_CIW']:.4f}")
print(f"F1_Normal (two-stage): {metrics['F1_Normal']:.4f}")