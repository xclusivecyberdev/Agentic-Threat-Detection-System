"""
train.py — Entry point for training the ThreatDetectionModel.
Usage: python train.py --config configs/train_config.yaml
"""
import argparse
import pickle
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
from tqdm import tqdm

from src.models import ThreatDetectionModel, FocalLoss
from src.preprocessing import ThreatDataset
from src.utils import get_logger, load_config, set_seed
from src.utils.metrics import compute_metrics
from src.utils.visualization import plot_training_curves, plot_confusion_matrix

logger = get_logger("train")


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for x_seq, x_feat, y in tqdm(loader, desc="Train", leave=False):
        x_seq, x_feat, y = x_seq.to(device), x_feat.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x_seq, x_feat)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, preds, trues = 0, [], []
    for x_seq, x_feat, y in tqdm(loader, desc="Eval", leave=False):
        x_seq, x_feat, y = x_seq.to(device), x_feat.to(device), y.to(device)
        logits = model(x_seq, x_feat)
        total_loss += criterion(logits, y).item() * y.size(0)
        preds.extend(logits.argmax(1).cpu().tolist())
        trues.extend(y.cpu().tolist())
    n = sum(p == t for p, t in zip(preds, trues))
    return total_loss / len(trues), n / len(trues), preds, trues


def main(cfg_path: str):
    cfg = load_config(cfg_path)
    set_seed(cfg["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Load processed data
    proc = cfg["data"]["processed_dir"]
    with open(f"{proc}/train.pkl", "rb") as f: train_data = pickle.load(f)
    with open(f"{proc}/val.pkl",   "rb") as f: val_data   = pickle.load(f)
    with open(f"{proc}/test.pkl",  "rb") as f: test_data  = pickle.load(f)

    train_ds = ThreatDataset(*train_data)
    val_ds   = ThreatDataset(*val_data)
    test_ds  = ThreatDataset(*test_data)

    bs = cfg["training"]["batch_size"]
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True,  num_workers=4)
    val_dl   = DataLoader(val_ds,   batch_size=bs, shuffle=False, num_workers=4)
    test_dl  = DataLoader(test_ds,  batch_size=bs, shuffle=False, num_workers=4)

    # Model, loss, optimizer
    m = cfg["model"]
    model = ThreatDetectionModel(
        input_dim=m["input_dim"], lstm_hidden=m["lstm_hidden"],
        cnn_filters=m["cnn_filters"], fc_hidden=m["fc_hidden"],
        num_classes=cfg["data"]["num_classes"], dropout=m["dropout"]
    ).to(device)
    logger.info(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    criterion = FocalLoss(gamma=2.0)
    optimizer = AdamW(model.parameters(), lr=cfg["training"]["learning_rate"],
                      weight_decay=cfg["training"]["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])

    ckpt_dir = Path(cfg["logging"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc, patience_counter = 0, 0
    patience = cfg["training"]["early_stopping_patience"]

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        tr_loss, tr_acc = train_epoch(model, train_dl, optimizer, criterion, device)
        vl_loss, vl_acc, _, _ = eval_epoch(model, val_dl, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss); history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc);   history["val_acc"].append(vl_acc)
        logger.info(f"Epoch {epoch:02d} | tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} "
                    f"| vl_loss={vl_loss:.4f} vl_acc={vl_acc:.4f}")

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_dir / "best_model.pt")
            logger.info(f"  ✓ Best model saved (val_acc={vl_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    # Final evaluation
    model.load_state_dict(torch.load(ckpt_dir / "best_model.pt"))
    _, test_acc, preds, trues = eval_epoch(model, test_dl, criterion, device)
    logger.info(f"\nTest Accuracy: {test_acc:.4f}")

    class_names = list(load_config("configs/model_config.yaml")["classes"].values())
    metrics = compute_metrics(trues, preds, class_names=class_names)
    logger.info(f"\n{metrics['report']}")

    plot_training_curves(history)
    plot_confusion_matrix(metrics["confusion_matrix"], class_names)
    logger.info("Training complete. Figures saved to results/figures/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_config.yaml")
    args = parser.parse_args()
    main(args.config)
