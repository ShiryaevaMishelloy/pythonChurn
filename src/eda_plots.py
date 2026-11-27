from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageOps


def save_bordered(fig, filepath: str) -> None:
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    ImageOps.expand(Image.open(filepath), border=3, fill="black").save(filepath)


def generate_eda_figures(train_csv: str = "data/raw/train_base.csv") -> None:
    df = pd.read_csv(train_csv)

    # Рисунок 2.1 — Баланс целевой переменной и структура пропусков
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    cnt = df["Churn"].value_counts().sort_index()
    bars1 = ax1.bar(["Лояльные (0)", "Отток (1)"], cnt.values, color=["#4A7BB7", "#D95F43"], edgecolor="black", width=0.5)
    ax1.set_title("а) Баланс целевой переменной (N = 3378)", fontweight="bold")
    ax1.set_ylabel("Количество клиентов, чел.")
    ax1.set_ylim(0, max(cnt.values) * 1.15)
    for b, v in zip(bars1, cnt.values):
        ax1.text(b.get_x() + b.get_width() / 2, v + 40, f"{v} ({v / len(df) * 100:.1f}%)", ha="center", fontweight="bold", fontsize=9.5)

    miss = df.isnull().sum()[df.isnull().sum() > 0].sort_values()
    bars2 = ax2.barh(miss.index, miss.values, color="#6C8EAD", edgecolor="black")
    ax2.set_title("б) Пропуски по признакам в исходной выборке", fontweight="bold")
    ax2.set_xlabel("Количество пропусков, строк")
    ax2.set_xlim(0, max(miss.values) * 1.25)
    for b, v in zip(bars2, miss.values):
        ax2.text(v + 3, b.get_y() + b.get_height() / 2, f"{v} ({v / len(df) * 100:.2f}%)", va="center", fontsize=9)
    save_bordered(fig, "figures/fig_2_1_eda_target_missing.png")

    # Рисунок 2.2 — Зависимость доли оттока от стажа, наличия жалоб и семейного положения
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.3))

    t_grp = pd.cut(df["Tenure"], bins=[-1, 1, 6, 15, 100], labels=["0-1 мес.", "2-6 мес.", "7-15 мес.", ">15 мес."])
    r1 = df.groupby(t_grp, observed=False)["Churn"].mean() * 100
    b1 = ax1.bar(r1.index.astype(str), r1.values, color="#D95F43", edgecolor="black", width=0.55)
    ax1.set_title("а) Отток по группам стажа (Tenure)", fontweight="bold")
    ax1.set_xlabel("Группа стажа")
    ax1.set_ylabel("Доля оттока, %")
    ax1.set_ylim(0, max(r1.values) * 1.18)
    for b, v in zip(b1, r1.values):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9.5)

    r2 = df.groupby("Complain")["Churn"].mean() * 100
    b2 = ax2.bar(["Без жалоб (0)", "Была жалоба (1)"], r2.values, color="#4A7BB7", edgecolor="black", width=0.5)
    ax2.set_title("б) Отток по наличию жалоб (Complain)", fontweight="bold")
    ax2.set_ylim(0, max(r2.values) * 1.22)
    for b, v in zip(b2, r2.values):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.2f}%", ha="center", fontweight="bold", fontsize=9.5)

    r3 = df.groupby("MaritalStatus")["Churn"].mean() * 100
    b3 = ax3.bar(r3.index.astype(str), r3.values, color="#6C8EAD", edgecolor="black", width=0.5)
    ax3.set_title("в) Отток по семейному положению", fontweight="bold")
    ax3.set_xlabel("Семейное положение")
    ax3.set_ylim(0, max(r3.values) * 1.22)
    for b, v in zip(b3, r3.values):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}%", ha="center", fontweight="bold", fontsize=9.5)

    plt.tight_layout()
    save_bordered(fig, "figures/fig_2_2_eda_hypotheses.png")

    # Рисунок 2.3 — Матрица корреляций и диаграммы размаха
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.45, 1.0]})
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != "CustomerID"]
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax1)
    ax1.set_title("а) Матрица корреляций всех числовых признаков (14 признаков)", fontweight="bold")
    out_cols = [
        "Tenure", "WarehouseToHome", "DaySinceLastOrder", "NumberOfAddress",
        "OrderAmountHikeFromlastYear", "OrderCount", "CouponUsed"
    ]
    ax2.boxplot([df[c].dropna().values for c in out_cols], vert=False, labels=out_cols)
    ax2.set_title("б) Диаграммы размаха и выбросы числовых признаков", fontweight="bold")
    ax2.set_xlabel("Значение признака")
    save_bordered(fig, "figures/fig_2_3_eda_corr_outliers.png")


if __name__ == "__main__":
    generate_eda_figures()