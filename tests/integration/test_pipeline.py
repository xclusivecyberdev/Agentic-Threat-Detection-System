"""Integration test: preprocessing → model → agent decision."""
import os, numpy as np, torch
os.environ["AGENT_MODE"] = "simulate"

from src.preprocessing.windowing import create_windows
from src.preprocessing.dataset import ThreatDataset
from src.models import ThreatDetectionModel
from agent.policy import PolicyEngine


def test_full_pipeline():
    # Fake data
    X = np.random.randn(100, 78).astype(np.float32)
    y = np.random.randint(0, 15, 100).astype(np.int64)
    Xw, yw = create_windows(X, y, window_size=10)

    ds = ThreatDataset(Xw, Xw[:, -1, :], yw)
    assert len(ds) == 90

    model = ThreatDetectionModel(input_dim=78, lstm_hidden=32,
                                  cnn_filters=16, fc_hidden=64, num_classes=15)
    x_seq, x_feat, label = ds[0]
    probs, pred = model.predict_proba(x_seq.unsqueeze(0), x_feat.unsqueeze(0))
    assert probs.shape == (1, 15)

    policy = PolicyEngine({
        "thresholds": {"auto_block": 0.95, "auto_alert": 0.80, "escalate_human": 0.60},
        "policy": {"whitelist_ips": []}
    })
    decision = policy.decide("DDoS", 0.97, "1.2.3.4")
    assert decision.action == "auto_block"
