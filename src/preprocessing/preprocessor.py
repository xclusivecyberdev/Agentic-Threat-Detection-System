"""Raw CSV → cleaned, normalized DataFrame."""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from loguru import logger


LABEL_MAP = {
    "BENIGN": 0, "DoS Hulk": 1, "DoS GoldenEye": 2, "DoS Slowloris": 3,
    "DoS Slowhttptest": 4, "Heartbleed": 5, "FTP-Patator": 6,
    "SSH-Patator": 7, "Web Attack  Brute Force": 8, "Web Attack  XSS": 9,
    "Web Attack  Sql Injection": 10, "Infiltration": 11, "Bot": 12,
    "PortScan": 13, "DDoS": 14,
}


class Preprocessor:
    def __init__(self, config: dict):
        self.cfg = config
        self.scaler = MinMaxScaler()

    def load_raw(self, raw_dir: str) -> pd.DataFrame:
        files = list(Path(raw_dir).glob("*.csv"))
        logger.info(f"Loading {len(files)} CSV files from {raw_dir}")
        dfs = [pd.read_csv(f, low_memory=False) for f in files]
        df = pd.concat(dfs, ignore_index=True)
        logger.info(f"Total records: {len(df):,}")
        return df

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df.columns = df.columns.str.strip()
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)
        df = df[df[" Label"].isin(LABEL_MAP.keys())]
        df[" Label"] = df[" Label"].map(LABEL_MAP)
        logger.info(f"After cleaning: {len(df):,} records")
        return df

    def normalize(self, X: np.ndarray, fit: bool = True) -> np.ndarray:
        if fit:
            return self.scaler.fit_transform(X)
        return self.scaler.transform(X)

    def balance(self, X: np.ndarray, y: np.ndarray):
        logger.info("Applying SMOTE oversampling...")
        sm = SMOTE(random_state=42, k_neighbors=3)
        return sm.fit_resample(X, y)

    def split(self, df, train=0.7, val=0.15):
        from sklearn.model_selection import train_test_split
        X = df.drop(columns=[" Label"]).values.astype(np.float32)
        y = df[" Label"].values.astype(np.int64)
        X_train, X_tmp, y_train, y_tmp = train_test_split(
            X, y, train_size=train, stratify=y, random_state=42)
        val_ratio = val / (1 - train)
        X_val, X_test, y_val, y_test = train_test_split(
            X_tmp, y_tmp, train_size=val_ratio, stratify=y_tmp, random_state=42)
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
