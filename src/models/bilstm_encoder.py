"""Bidirectional LSTM encoder for sequential log analysis."""
import torch
import torch.nn as nn


class BiLSTMEncoder(nn.Module):
    """
    Encodes a time-window of network flow features using a bidirectional LSTM.
    Input:  (batch, seq_len, input_dim)
    Output: (batch, hidden_dim * 2)
    """
    def __init__(self, input_dim: int = 78, hidden_dim: int = 256,
                 num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)               # (batch, seq, hidden*2)
        out = out[:, -1, :]                 # take last timestep
        return self.dropout(self.layer_norm(out))
