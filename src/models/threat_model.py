"""Full ensemble: BiLSTM + CNN → Threat classification head."""
import torch
import torch.nn as nn
from .bilstm_encoder import BiLSTMEncoder
from .cnn_classifier import CNNClassifier


class ThreatDetectionModel(nn.Module):
    """
    Ensemble model combining BiLSTM (sequential patterns) and
    CNN (spatial features) for multi-class threat classification.

    Args:
        num_classes: number of threat classes (default 15 for CICIDS2017)
    """
    def __init__(self, input_dim: int = 78, lstm_hidden: int = 256,
                 cnn_filters: int = 128, fc_hidden: int = 512,
                 num_classes: int = 15, dropout: float = 0.3):
        super().__init__()
        self.lstm_enc = BiLSTMEncoder(input_dim, lstm_hidden, dropout=dropout)
        self.cnn_cls  = CNNClassifier(num_filters=cnn_filters, dropout=dropout)

        fusion_in = lstm_hidden * 2 + cnn_filters
        self.fusion = nn.Linear(fusion_in, fc_hidden)
        self.head = nn.Sequential(
            nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(fc_hidden, 256), nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x_seq: torch.Tensor, x_feat: torch.Tensor):
        lstm_out = self.lstm_enc(x_seq)         # (B, lstm_hidden*2)
        cnn_out  = self.cnn_cls(x_feat)         # (B, cnn_filters)
        fused    = self.fusion(torch.cat([lstm_out, cnn_out], dim=-1))
        return self.head(fused)                 # (B, num_classes) logits

    def predict_proba(self, x_seq, x_feat):
        """Return softmax probabilities + argmax class."""
        with torch.no_grad():
            logits = self.forward(x_seq, x_feat)
            probs  = torch.softmax(logits, dim=-1)
            return probs, probs.argmax(dim=-1)
