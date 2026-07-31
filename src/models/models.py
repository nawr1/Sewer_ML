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

class MultiLabelClassifyHead(nn.Module):
    def __init__(self, orig_classify, num_classes, dropout):
        super().__init__()
        in_channels = orig_classify.conv.conv.in_channels
        self.extra_conv1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(in_channels),
            nn.SiLU()
        )

        self.extra_conv2 = nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, kernel_size = 3, padding = 1),
                    nn.BatchNorm2d(in_channels),
                    nn.SiLU()
                )
        self.conv = orig_classify.conv
        self.pool = orig_classify.pool
        self.drop = nn.Dropout(p = dropout)
        in_features = orig_classify.linear.in_features
        self.linear = nn.Sequential(              
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        if isinstance(x, list):
            x = torch.cat(x, 1)
        x = self.extra_conv1(x)
        x = self.extra_conv2(x)
        x = self.conv(x)
        x = self.pool(x)
        x= x.flatten(1)
        x = self.drop(x)
        x = self.linear(x)
        return x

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
        model = timm.create_model("tresnet_m", pretrained = pretrained, num_classes = num_classes, drop_rate = dropout)
        return model

    if name == "yolov8_cls":
        if not _HAS_ULTRALYTICS:
            raise ImportError("To use YOLO, install 'ultralytics'")
        yolo_wrapper = YOLO("yolov8l-cls.pt" if pretrained else "yolov8l-cls.yaml") 
        yolo_model = yolo_wrapper.model
        last_block = yolo_model.model[-1]
        new_head = MultiLabelClassifyHead(last_block, num_classes, dropout)
        new_head.f = last_block.f       
        new_head.i = last_block.i       
        new_head.type = "MultiLabelClassifyHead"  
        yolo_model.model[-1] = new_head
        for param in yolo_model.parameters():
            param.requires_grad = True
        return yolo_model
    raise ValueError(f"Unknown model : {name}. Choices are : resnet101, tresnet, yolov8_cls")

MODEL_NAMES = ["resnet101", "tresnet", "yolov8_cls"]
