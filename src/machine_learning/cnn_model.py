
"""
RF Intelligence Platform
1D Convolutional Neural Network

Input:
    Two channels (I and Q)
    256 samples per signal

Output:
    Four modulation classes
"""

import torch
from torch import nn


class RFModulationCNN(nn.Module):

    def __init__(self, num_classes=4):

        super().__init__()

        if num_classes <= 1:
            raise ValueError("At least two classes are required.")

        # -----------------------------------------
        # FEATURE EXTRACTION LAYERS
        # -----------------------------------------

        self.features = nn.Sequential(

            # First convolution block
            nn.Conv1d(
                in_channels=2,
                out_channels=32,
                kernel_size=7,
                padding=3,
            ),

            nn.BatchNorm1d(32),

            nn.ReLU(),

            nn.MaxPool1d(kernel_size=2),

            # Second convolution block
            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                padding=2,
            ),

            nn.BatchNorm1d(64),

            nn.ReLU(),

            nn.MaxPool1d(kernel_size=2),

            # Third convolution block
            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1,
            ),

            nn.BatchNorm1d(128),

            nn.ReLU(),
        )

        # -----------------------------------------
        # CLASSIFICATION LAYERS
        # -----------------------------------------

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(p=0.25),

            nn.Linear(
                in_features=128,
                out_features=num_classes,
            )
        )

    def forward(self, x):

        if x.ndim != 3:
            raise ValueError(
                "Input must have shape (batch, 2, samples)."
            )

        if x.shape[1] != 2:
            raise ValueError(
                "Input must contain I and Q channels."
            )

        x = self.features(x)

        x = self.pool(x)

        x = self.classifier(x)

        # Return raw class scores (logits).
        # CrossEntropyLoss handles softmax internally.
        return x


def count_parameters(model):
    """
    Return the number of trainable parameters.
    """

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
