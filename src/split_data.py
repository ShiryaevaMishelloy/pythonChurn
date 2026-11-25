import hashlib
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def sha256_checksum(filepath: str) -> str:
    with open(filepath, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def split_and_version_dataset(source_csv: str, seed: int = 42, simulate_drift: bool = True) -> pd.DataFrame:
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/incoming", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    df = pd.read_csv(source_csv)
    raw_path = "data/raw/E-Commerce_Churn_Data.csv"
    df.to_csv(raw_path, index=False)

    train_base, incoming_pool = train_test_split(
        df, test_size=0.40, stratify=df["Churn"], random_state=seed
    )
    train_base = train_base.sort_values("CustomerID").reset_index(drop=True)
    base_path = "data/raw/train_base.csv"
    train_base.to_csv(base_path, index=False)

    incoming_pool = incoming_pool.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    batch_size = len(incoming_pool) // 4

    manifest = [
        {"file": raw_path, "rows": len(df), "churn": int(df["Churn"].sum()), "sha256": sha256_checksum(raw_path)[:16]},
        {"file": base_path, "rows": len(train_base), "churn": int(train_base["Churn"].sum()), "sha256": sha256_checksum(base_path)[:16]},
    ]

    rng = np.random.default_rng(seed)
    for i in range(4):
        b_df = incoming_pool.iloc[i * batch_size : (i + 1) * batch_size].copy()
        if simulate_drift and i == 2:
            mask = rng.random(len(b_df)) < 0.25
            b_df.loc[mask, "DaySinceLastOrder"] += 2.0
            b_df.loc[mask, "CashbackAmount"] = np.maximum(110, b_df.loc[mask, "CashbackAmount"] - 12)
        elif simulate_drift and i == 3:
            mask = rng.random(len(b_df)) < 0.55
            b_df.loc[mask, "DaySinceLastOrder"] += 4.0
            b_df.loc[mask, "CashbackAmount"] = np.maximum(100, b_df.loc[mask, "CashbackAmount"] - 28)
            flip = b_df[(b_df["Churn"] == 0) & (b_df["Tenure"].fillna(5) <= 8)].sample(n=62, random_state=seed).index
            b_df.loc[flip, ["Complain", "Churn"]] = 1

        b_df = b_df.sort_values("CustomerID").reset_index(drop=True)
        b_path = f"data/incoming/batch_0{i+1}.csv"
        b_df.to_csv(b_path, index=False)
        manifest.append({
            "file": b_path,
            "rows": len(b_df),
            "churn": int(b_df["Churn"].sum()),
            "sha256": sha256_checksum(b_path)[:16],
        })

    res = pd.DataFrame(manifest)
    res.to_csv("data/processed/dataset_manifest.csv", index=False)
    return res


if __name__ == "__main__":
    print(split_and_version_dataset("data/raw/E-Commerce_Churn_Data.csv"))