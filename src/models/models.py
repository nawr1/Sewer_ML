import torch
import torch.nn as nn
from torchvision import models

try:
    import timm
    _HAS_TIMM = True
except ImportError:
    _HAS_TIMM = False

class SmallCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,  32, kernel_size = 5, stride = 2, padding = 2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace = True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size = 3, stride = 1, padding = 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace = True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size = 3, stride = 1, padding = 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace = True),
            nn.AdaptiveAvgPool2d(1),   
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
        
def build_model(name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.4) -> nn.Module:
    name = name.lower()
    if name == "small_cnn":
        return SmallCNN(num_classes)
    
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
    raise ValueError(f"Unknown model : {name}. Choices are : small_cnn, resnet101, tresnet")
    
MODEL_NAMES = ["small_cnn", "resnet101", "tresnet"]