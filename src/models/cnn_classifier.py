"""1D-CNN for spatial traffic pattern recognition."""
import torch
import torch.nn as nn


class CNNClassifier(nn.Module):
    """
    Applies three Conv1D layers over a flat feature vector (treated as 1 channel).
    Input:  (batch, input_dim)   → unsqueezed to (batch, 1, input_dim)
    Output: (batch, num_filters)
    """
    def __init__(self, input_channels: int = 1, num_filters: int = 128,
                 dropout: float = 0.3):
        super().__init__()
        self.conv_stack = nn.Sequential(
            nn.Conv1d(input_channels, num_filters, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_filters), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(num_filters, num_filters * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_filters * 2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(num_filters * 2, num_filters, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_filters), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)                  # (batch, 1, features)
        return self.dropout(self.conv_stack(x).squeeze(-1))
