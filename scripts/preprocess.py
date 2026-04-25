"""
scripts/preprocess.py — Run full preprocessing pipeline.
Usage: python scripts/preprocess.py --input data/raw/ --output data/processed/
"""
import argparse, pickle
import numpy as np
from pathlib import Path
from src.preprocessing.preprocessor import Preprocessor
from src.preprocessing.feature_engineering import engineer_features
from src.preprocessing.windowing import create_windows
from src.utils import get_logger, load_config

logger = get_logger("preprocess")


def main(raw_dir, out_dir):
    cfg = load_config("configs/train_config.yaml")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    prep = Preprocessor(cfg)

    df = prep.load_raw(raw_dir)
    df = prep.clean(df)
    df = engineer_features(df)

    (X_tr, y_tr), (X_v, y_v), (X_te, y_te) = prep.split(df)

    X_tr = prep.normalize(X_tr, fit=True)
    X_v  = prep.normalize(X_v,  fit=False)
    X_te = prep.normalize(X_te, fit=False)

    ws = cfg["data"]["window_size"]
    X_tr_w, y_tr_w = create_windows(X_tr, y_tr, ws)
    X_v_w,  y_v_w  = create_windows(X_v,  y_v,  ws)
    X_te_w, y_te_w = create_windows(X_te, y_te, ws)

    # X_seq = windowed, X_feat = last frame features
    for name, (Xw, Xf, y) in [
        ("train", (X_tr_w, X_tr_w[:, -1, :], y_tr_w)),
        ("val",   (X_v_w,  X_v_w[:, -1, :],  y_v_w)),
        ("test",  (X_te_w, X_te_w[:, -1, :], y_te_w)),
    ]:
        with open(f"{out_dir}/{name}.pkl", "wb") as f:
            pickle.dump((Xw.astype(np.float32), Xf.astype(np.float32), y), f)
        logger.info(f"Saved {name}.pkl — {len(y):,} samples")

    logger.info("Preprocessing complete.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input",  default="data/raw/")
    p.add_argument("--output", default="data/processed/")
    args = p.parse_args()
    main(args.input, args.output)
