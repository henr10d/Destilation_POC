"""
Small CNN classifier for OCR character recognition.
Returns both logits and penultimate feature vector.
"""

import torch
import torch.nn as nn

from . import config


class ConvBlock(nn.Module):
    """Conv -> BatchNorm -> ReLU -> MaxPool."""

    def __init__(self, in_ch, out_ch, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=kernel_size // 2)
        self.bn = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = torch.relu(x)
        x = self.pool(x)
        return x


class OCRClassifier(nn.Module):
    """
    Small CNN for 36-class character classification.
    Input: (B, 1, H, W) grayscale
    Output: logits (B, 36), features (B, feat_dim)
    """

    def __init__(self, num_classes=None, in_channels=1):
        super().__init__()
        num_classes = num_classes or config.NUM_CLASSES
        channels = config.MODEL_CHANNELS
        fc_hidden = config.MODEL_FC_HIDDEN

        layers = []
        prev_ch = in_channels
        for ch in channels:
            layers.append(ConvBlock(prev_ch, ch))
            prev_ch = ch
        self.conv_layers = nn.Sequential(*layers)

        # Compute feature size after conv (48 -> 24 -> 12 -> 6 -> 3 for 4 blocks)
        # 48 / 2^4 = 3
        self.feat_h = 3
        self.feat_w = 3
        self.feat_dim = channels[-1] * self.feat_h * self.feat_w

        self.fc = nn.Sequential(
            nn.Linear(self.feat_dim, fc_hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fc_hidden, num_classes),
        )

    def forward(self, x):
        features = self.conv_layers(x)
        features_flat = features.view(features.size(0), -1)
        logits = self.fc(features_flat)
        return logits, features_flat
