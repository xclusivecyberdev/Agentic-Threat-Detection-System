"""
evaluate.py — Load a checkpoint and run full evaluation + SHAP.
Usage: python evaluate.py --config configs/train_config.yaml \
                          --checkpoint models/checkpoints/best_model.pt
"""
import argparse, pickle, torch
from torch.utils.data import DataLoader
from src.models import ThreatDetectionModel
from src.preprocessing import ThreatDataset
from src.utils import get_logger, load_config
from src.utils.metrics import compute_metrics
from src.utils.visualization import plot_confusion_matrix

logger = get_logger("evaluate")


def main(cfg_path, ckpt_path):
    cfg = load_config(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(f"{cfg['data']['processed_dir']}/test.pkl", "rb") as f:
        test_data = pickle.load(f)
    test_dl = DataLoader(ThreatDataset(*test_data),
                         batch_size=cfg["training"]["batch_size"],
                         shuffle=False, num_workers=4)

    m = cfg["model"]
    model = ThreatDetectionModel(
        input_dim=m["input_dim"], lstm_hidden=m["lstm_hidden"],
        cnn_filters=m["cnn_filters"], fc_hidden=m["fc_hidden"],
        num_classes=cfg["data"]["num_classes"]
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    preds, trues = [], []
    with torch.no_grad():
        for x_seq, x_feat, y in test_dl:
            logits = model(x_seq.to(device), x_feat.to(device))
            preds.extend(logits.argmax(1).cpu().tolist())
            trues.extend(y.tolist())

    class_names = list(load_config("configs/model_config.yaml")["classes"].values())
    metrics = compute_metrics(trues, preds, class_names=class_names)
    logger.info(f"Test Accuracy : {metrics['accuracy']:.4f}")
    logger.info(f"Macro F1      : {metrics['f1_macro']:.4f}")
    logger.info(f"\n{metrics['report']}")
    plot_confusion_matrix(metrics["confusion_matrix"], class_names)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/train_config.yaml")
    p.add_argument("--checkpoint", default="models/checkpoints/best_model.pt")
    args = p.parse_args()
    main(args.config, args.checkpoint)
