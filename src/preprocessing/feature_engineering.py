"""Feature engineering utilities."""
import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features to improve model signal."""
    df = df.copy()
    # Packet rate
    eps = 1e-9
    df["packet_rate"] = df[" Total Fwd Packets"] / (df["Flow Duration"] + eps)
    df["byte_rate"] = df["Total Length of Fwd Packets"] / (df["Flow Duration"] + eps)
    # Flag density
    flag_cols = [c for c in df.columns if "Flag" in c]
    df["flag_density"] = df[flag_cols].sum(axis=1) / (len(flag_cols) + eps)
    return df
