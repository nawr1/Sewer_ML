import torch
import torch.nn as nn
from torchvision import models

try:
    import timm
    _HAS_TIMM = True
except ImportError:
    _HAS_TIMM = False

try:
    from ultralytics import YOLO
    _HAS_ULTRALYTICS = True
except ImportError:
    _HAS_ULTRALYTICS = False

        
def build_model(name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.5) -> nn.Module:
    name = name.lower()
    if name == "resnet101":
        weights = models.ResNet101_Weights.DEFAULT if pretrained else None
        model = models.resnet101(weights = weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )
        return model
    
    if name == "tresnet":
        if not _HAS_TIMM:
            raise ImportError("To use TresNet, install 'timm")
        model = timm.create_model("tresnet_m", pretrained = pretrained, num_classes = num_classes, drop_rate=dropout)
        return model

    if name == "yolov8_cls":
        if not _HAS_ULTRALYTICS:
            raise ImportError("To use YOLO, install 'ultralytics'")
        yolo_wrapper = YOLO("yolov8n-cls.pt" if pretrained else "yolov8n-cls.yaml") 
        yolo_model = yolo_wrapper.model
        last_block = yolo_model.model[-1]
        in_features = last_block.linear.in_features
        last_block.linear = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )
        return yolo_model
    raise ValueError(f"Unknown model : {name}. Choices are : resnet101, tresnet, yolov8_cls")

MODEL_NAMES = ["resnet101", "tresnet", "yolov8_cls"]
