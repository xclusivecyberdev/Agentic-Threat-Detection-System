"""Unit tests for ThreatDetectionModel."""
import pytest, torch
from src.models import ThreatDetectionModel, FocalLoss


@pytest.fixture
def model():
    return ThreatDetectionModel(input_dim=78, lstm_hidden=64,
                                 cnn_filters=32, fc_hidden=128, num_classes=15)


def test_forward_shape(model):
    x_seq  = torch.randn(4, 50, 78)
    x_feat = torch.randn(4, 78)
    out = model(x_seq, x_feat)
    assert out.shape == (4, 15), f"Expected (4,15), got {out.shape}"


def test_focal_loss():
    loss_fn = FocalLoss(gamma=2.0)
    logits = torch.randn(8, 15)
    labels = torch.randint(0, 15, (8,))
    loss = loss_fn(logits, labels)
    assert loss.item() > 0
    assert not torch.isnan(loss)


def test_predict_proba(model):
    x_seq  = torch.randn(2, 50, 78)
    x_feat = torch.randn(2, 78)
    probs, preds = model.predict_proba(x_seq, x_feat)
    assert probs.shape == (2, 15)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5)
