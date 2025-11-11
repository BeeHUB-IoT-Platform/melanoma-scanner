
from __future__ import annotations
import torch, torch.nn as nn
from timm import create_model

class MelanomaClassifier(nn.Module):
    def __init__(self, backbone:str="tf_efficientnet_b3_ns", pretrained:bool=True, n_classes:int=1):
        super().__init__()
        self.backbone = create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="avg")
        in_ch = self.backbone.num_features
        self.head = nn.Linear(in_ch, n_classes)

    def forward(self, x):
        f = self.backbone(x)
        logits = self.head(f).squeeze(1)
        return logits
