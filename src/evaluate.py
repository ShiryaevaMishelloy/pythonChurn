from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split


def save_section4_figures(model, X_test: pd.DataFrame, y_test: pd.Series, probs: np.ndarray, perm) -> None:
    Path("figures").mkdir(parents=True, exist_ok=True)
    y_true = y_test.values

    # Рисунок 4.1 — ROC, PR и ожидаемые потери от порога
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.4))

    fpr, tpr, _ = roc_curve(y_true, probs)
    ax1.plot(fpr, tpr, color="#4A7BB7", lw=2.2, label=f"HistGB (AUC = {roc_auc_score(y_true, probs):.3f})")
    ax1.plot([0, 1], [0, 1], color="gray", ls="--", lw=1.2, label="Случайное угадывание")
    ax1.set_title("а) ROC-кривая")
    ax1.set_xlabel("Доля ложных срабатываний (FPR)")
    ax1.set_ylabel("Полнота (TPR)")
    ax1.grid(True, ls="--", alpha=0.5)
    ax1.legend(loc="lower right")

    prec, rec, _ = precision_recall_curve(y_true, probs)
    ax2.plot(rec, prec, color="#4A7BB7", lw=2.2, label=f"HistGB (PR-AUC = {average_precision_score(y_true, probs):.3f})")
    ax2.axhline(float(y_true.mean()), color="gray", ls="--", lw=1.2, label=f"Базовый уровень ({y_true.mean():.2f})")
    ax2.set_title("б) Кривая «точность — полнота»")
    ax2.set_xlabel("Полнота (Recall)")
    ax2.set_ylabel("Точность (Precision)")
    ax2.grid(True, ls="--", alpha=0.5)
    ax2.legend(loc="lower left")

    thresholds = np.linspace(0.05, 0.90, 86)
    losses = []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        fn = int(((y_true == 1) & (preds == 0)).sum())
        fp = int(((y_true == 0) & (preds == 1)).sum())
        losses.append((fn * 1600 + fp * 400) / 1000.0)

    ax3.plot(thresholds, losses, color="#D95F43", lw=2.2)
    ax3.axvline(0.20, color="#4A7BB7", ls="--", lw=1.8, label="Оптимальный порог (0,20)")
    ax3.axvline(0.50, color="gray", ls=":", lw=1.5, label="Стандартный порог (0,50)")
    ax3.set_title("в) Ожидаемые потери бизнеса от порога")
    ax3.set_xlabel("Порог классификации (t)")
    ax3.set_ylabel("Ожидаемые потери, тыс. у.е.")
    ax3.grid(True, ls="--", alpha=0.5)
    ax3.legend(loc="upper left")

    fig.savefig("figures/fig_4_1_roc_pr_loss.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Рисунок 4.2 — Матрицы ошибок при t = 0.50 и t = 0.20
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, t_val, title in zip(
        axes,
        [0.50, 0.20],
        ["а) Стандартный порог t = 0,50", "б) Оптимальный порог t = 0,20"],
    ):
        cm = confusion_matrix(y_true, (probs >= t_val).astype(int))
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(int(cm.max()), 1))
        ax.set_title(title, fontsize=11)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Остался (0)", "Ушел (1)"])
        ax.set_yticklabels(["Остался (0)", "Ушел (1)"], rotation=90, va="center")
        ax.set_xlabel("Предсказание модели")
        ax.set_ylabel("Фактический класс")
        for i in range(2):
            for j in range(2):
                txt_color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=txt_color, fontsize=11)

    plt.tight_layout()
    fig.savefig("figures/fig_4_2_confusion_matrices.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Рисунок 4.3 — Перестановочная важность признаков (Топ-10)
    idx_sorted = np.argsort(perm.importances_mean)[-10:]
    top_names = X_test.columns[idx_sorted]
    top_means = perm.importances_mean[idx_sorted]
    top_stds = perm.importances_std[idx_sorted]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    colors = ["#4A7BB7"] * (len(top_names) - 1) + ["#D95F43"]
    bars = ax.barh(top_names, top_means, xerr=top_stds, color=colors, edgecolor="black", capsize=3)
    ax.set_title("Перестановочная важность признаков на тестовой выборке (Топ-10)")
    ax.set_xlabel("Снижение ROC-AUC при перемешивании признака")
    ax.grid(True, axis="x", ls="--", alpha=0.5)
    for bar, val in zip(bars, top_means):
        ax.text(float(val) + 0.006, bar.get_y() + bar.get_height() / 2, f"{float(val):.4f}", va="center", fontsize=9)
    fig.savefig("figures/fig_4_3_permutation_importance.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Рисунок 4.4 — Графики частичной зависимости (PDP)
    pdp_features = [c for c in ["Tenure", "SatisfactionScore", "CashbackAmount"] if c in X_test.columns]
    if pdp_features:
        fig, axes = plt.subplots(1, len(pdp_features), figsize=(15.5, 4.4), sharey=False)
        if len(pdp_features) == 1:
            axes = [axes]
        PartialDependenceDisplay.from_estimator(
            model,
            X_test,
            features=pdp_features,
            ax=axes,
            line_kw={"color": "#4A7BB7", "lw": 2.3},
        )
        x_labels = [
            "Срок обслуживания, мес.",
            "Оценка удовлетворенности, баллы",
            "Сумма кешбэка, у.е.",
        ]
        subtitles = [
            "а) Зависимость от стажа (Tenure)",
            "б) Зависимость от оценки (SatisfactionScore)",
            "в) Зависимость от кешбэка (CashbackAmount)",
        ]
        for idx_ax, (ax, stitle, xlabel) in enumerate(zip(axes, subtitles, x_labels)):
            ax.set_title(stitle, fontsize=10.5, fontweight="bold", pad=10)
            ax.set_xlabel(xlabel, fontsize=9.5)
            ax.set_ylabel("Средняя вероятность оттока" if idx_ax == 0 else "", fontsize=9.5)
            ax.grid(True, ls="--", alpha=0.5)
            lines = ax.get_lines()
            if lines:
                y_vals = np.concatenate([ln.get_ydata() for ln in lines if len(ln.get_ydata()) > 0])
                if len(y_vals) > 0:
                    y_min, y_max = float(np.min(y_vals)), float(np.max(y_vals))
                    pad = max((y_max - y_min) * 0.15, 0.01)
                    ax.set_ylim(max(0.0, y_min - pad), y_max + pad)

        fig.subplots_adjust(wspace=0.28)
        fig.savefig("figures/fig_4_4_pdp.png", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def evaluate_and_interpret(X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    model = joblib.load("models/model_v1.joblib")
    probs = model.predict_proba(X_test)[:, 1]
    rng = np.random.default_rng(42)
    bs_roc = [
        roc_auc_score(y_test.values[idx], probs[idx])
        for idx in (rng.integers(0, len(y_test), len(y_test)) for _ in range(1000))
        if len(np.unique(y_test.values[idx])) == 2
    ]
    perm = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=15, random_state=42)
    X_noisy = X_test.copy()
    X_noisy["CashbackAmount"] = X_noisy["CashbackAmount"] * rng.normal(1.0, 0.10, len(X_noisy))
    roc_noisy = roc_auc_score(y_test, model.predict_proba(X_noisy)[:, 1])

    save_section4_figures(model, X_test, y_test, probs, perm)
    return {
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "ci_95": (float(np.percentile(bs_roc, 2.5)), float(np.percentile(bs_roc, 97.5))),
        "pr_auc": float(average_precision_score(y_test, probs)),
        "roc_noisy": float(roc_noisy),
        "top_feature": X_test.columns[int(np.argmax(perm.importances_mean))],
    }


if __name__ == "__main__":
    df = pd.read_csv("data/raw/train_base.csv")
    _, X_test, _, y_test = train_test_split(
        df.drop(columns=["Churn"]), df["Churn"], test_size=0.20, stratify=df["Churn"], random_state=42
    )
    print(evaluate_and_interpret(X_test, y_test))