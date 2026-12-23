from __future__ import annotations

import torch
from monai.networks.nets import resnet18
from torch import nn

CONFIGS = {
    "resnet18_pretrained": dict(pretrained=True, attention=False),      # MedicalNet weights, average pooling
    "resnet18_pretrained_att": dict(pretrained=True, attention=True),   # MedicalNet weights, attention pooling
    "resnet18_scratch": dict(pretrained=False, attention=False),        # random init, average pooling
    "resnet18_scratch_att": dict(pretrained=False, attention=True),     # random init, attention pooling
}


class Classifier(nn.Module):
    """3D ResNet-18 backbone + pooling (average or attention) + linear head (1 logit, P(spina bifida))."""

    def __init__(self, pretrained: bool, attention: bool) -> None:
        super().__init__()
        # shortcut_type="A" and bias_downsample=True match the MedicalNet ResNet-18 weights;
        # the same architecture is used for random init so both differ only in initialisation.
        # Stride-2 first conv (as in MedicalNet) without max-pool: 8^3 final feature map at lower memory cost.
        self.backbone = resnet18(
            pretrained=pretrained, spatial_dims=3, n_input_channels=1,
            feed_forward=False, shortcut_type="A", bias_downsample=True,
            conv1_t_stride=2, no_max_pool=True,
        )
        self.attention = nn.Conv3d(512, 1, kernel_size=1) if attention else None
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(512, 1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Last convolutional feature map, (B, 512, 8, 8, 8) for 128^3 input. Grad-CAM target."""
        b = self.backbone
        x = b.act(b.bn1(b.conv1(x)))
        if not b.no_max_pool:
            x = b.maxpool(x)
        return b.layer4(b.layer3(b.layer2(b.layer1(x))))

    def head(self, f: torch.Tensor):
        """Feature map -> (logit, attention map or None)."""
        if self.attention is None:
            pooled, att = f.mean(dim=(2, 3, 4)), None
        else:
            att = torch.softmax(self.attention(f).flatten(2), dim=-1)  # (B, 1, N), sums to 1 over space
            pooled = (f.flatten(2) * att).sum(dim=-1)
            att = att.view(f.shape[0], 1, *f.shape[2:])
        return self.fc(self.dropout(pooled)).squeeze(1), att

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        logit, att = self.head(self.features(x))
        return (logit, att) if return_attention else logit
