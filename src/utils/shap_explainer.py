"""SHAP explainability wrapper for the ThreatDetectionModel."""
import shap
import torch
import numpy as np


class ThreatExplainer:
    def __init__(self, model, background_data: np.ndarray, device="cpu"):
        self.model = model.to(device).eval()
        self.device = device

        def predict_fn(x_flat):
            x = torch.tensor(x_flat, dtype=torch.float32).to(device)
            seq = x.unsqueeze(1).expand(-1, 50, -1)  # fake window
            with torch.no_grad():
                logits = model(seq, x)
            return torch.softmax(logits, dim=-1).cpu().numpy()

        self.explainer = shap.KernelExplainer(predict_fn, background_data[:100])

    def explain(self, X: np.ndarray):
        return self.explainer.shap_values(X, nsamples=100)
