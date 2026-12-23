"""RF Intelligence Platform - Hybrid CNN V2.1.

Two-branch modulation classifier:
- Raw I/Q branch: 1D convolutional feature extractor.
- Statistical branch: scaled handcrafted features.
- Fusion head: four modulation logits.

This is a new architecture. It does not replace RFModulationCNN in cnn_model.py.
"""

from __future__ import annotations

import torch
from torch import nn


class RFHybridModulationCNN(nn.Module):
    """Hybrid raw-I/Q and statistical-feature modulation classifier."""

    def __init__(self, num_features: int = 21, num_classes: int = 4) -> None:
        super().__init__()

        if num_features < 1:
            raise ValueError("num_features must be positive.")
        if num_classes <= 1:
            raise ValueError("num_classes must be at least two.")

        # Keep the original V2 convolutional feature extractor structure.
        self.iq_features = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

        # Statistical feature branch.
        self.statistical_features = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.20),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
        )

        # 128 dimensions from I/Q + 32 from statistical features.
        self.fusion_classifier = nn.Sequential(
            nn.Linear(160, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.30),
            nn.Linear(96, num_classes),
        )

    def forward(self, iq: torch.Tensor, statistical: torch.Tensor) -> torch.Tensor:
        if iq.ndim != 3 or iq.shape[1] != 2:
            raise ValueError("iq must have shape (batch, 2, samples).")
        if statistical.ndim != 2:
            raise ValueError("statistical must have shape (batch, features).")
        if iq.shape[0] != statistical.shape[0]:
            raise ValueError("I/Q and statistical batch sizes must match.")
        if statistical.shape[1] != self.statistical_features[0].in_features:
            raise ValueError(
                "Unexpected statistical feature count: "
                f"expected {self.statistical_features[0].in_features}, "
                f"received {statistical.shape[1]}."
            )

        iq_embedding = self.iq_features(iq)
        statistical_embedding = self.statistical_features(statistical)
        fused = torch.cat((iq_embedding, statistical_embedding), dim=1)
        return self.fusion_classifier(fused)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
