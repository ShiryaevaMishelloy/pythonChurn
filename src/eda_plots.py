import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageOps


def save_bordered(fig, filepath: str) -> None:
    fig.savefig(filepath, dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    ImageOps.expand(Image.open(filepath), border=3, fill="black").save(filepath)


def generate_eda_figures(train_csv: str = "data/raw/train_base.csv") -> None:
    df = pd.read_csv(train_csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    cnt = df["Churn"].value_counts().sort_index()
    ax1.bar(["Лояльные (0)", "Отток (1)"], cnt.values, color=["#4A7BB7", "#D95F43"], edgecolor="black", width=0.5)
    miss = df.isnull().sum()[df.isnull().sum() > 0].sort_values()
    ax2.barh(miss.index, miss.values, color="#6C8EAD", edgecolor="black")
    save_bordered(fig, "figures/fig_2_1_eda_target_missing.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.45, 1.0]})
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != "CustomerID"]
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax1)
    out_cols = [
        "Tenure", "WarehouseToHome", "DaySinceLastOrder", "NumberOfAddress",
        "OrderAmountHikeFromlastYear", "OrderCount", "CouponUsed"
    ]
    ax2.boxplot([df[c].dropna().values for c in out_cols], vert=False, labels=out_cols)
    save_bordered(fig, "figures/fig_2_3_eda_corr_outliers.png")


if __name__ == "__main__":
    generate_eda_figures()