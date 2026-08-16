# import sys
# from pathlib import Path
# SRC_DIR = Path(__file__).resolve().parent.parent
# sys.path.append(str(SRC_DIR))
# from models.models import build_model

# model = build_model("yolov8_cls", num_classes=18, pretrained=True)

# trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
# total = sum(p.numel() for p in model.parameters())
# print(f"Trainable: {trainable:,} / Total: {total:,} ({100*trainable/total:.1f}%)")

# for i, layer in enumerate(model.model):
#     layer_trainable = sum(p.numel() for p in layer.parameters() if p.requires_grad)
#     layer_total = sum(p.numel() for p in layer.parameters())
#     status = "trainable" if layer_trainable == layer_total else " partially/fully frozen"
#     print(f"Layer {i} ({type(layer).__name__}): {layer_trainable:,}/{layer_total:,} — {status}")

import pandas as pd

df = pd.read_csv("data/filter/train_split.csv")
print("Colonnes:", df.columns.tolist())
print("Nombre de lignes:", len(df))