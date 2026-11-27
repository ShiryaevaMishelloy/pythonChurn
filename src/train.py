import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from src.features import make_pipeline


def save_section3_figures(X_train: pd.DataFrame, y_train: pd.Series, cv, exp_df: pd.DataFrame) -> None:
    Path("figures").mkdir(parents=True, exist_ok=True)

    # Рисунок 3.1 — Влияние параметра C (L1 и L2)
    # Рисунок 3.1 — Регуляризация L1 и L2
    cs = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    auc_l2, auc_l1, nnz_l1 = [], [], []
    n_total_features = None

    for c in cs:
        m_l2 = make_pipeline(LogisticRegression(C=c, max_iter=2000, random_state=42))
        auc_l2.append(float(cross_val_score(m_l2, X_train, y_train, cv=cv, scoring="roc_auc").mean()))

        m_l1 = make_pipeline(
            LogisticRegression(C=c, penalty="l1", solver="liblinear", max_iter=2000, random_state=42)
        )
        auc_l1.append(float(cross_val_score(m_l1, X_train, y_train, cv=cv, scoring="roc_auc").mean()))
        m_l1.fit(X_train, y_train)
        coef = m_l1.named_steps["model"].coef_.ravel()
        if n_total_features is None:
            n_total_features = int(coef.size)
        nnz_l1.append(int(np.sum(np.abs(coef) > 1e-5)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.4))
    ax1.plot(cs, auc_l1, marker="o", color="#D95F43", lw=2.0, label="L1 (Lasso)")
    ax1.plot(cs, auc_l2, marker="s", color="#4A7BB7", lw=2.0, label="L2 (Ridge)")
    ax1.set_xscale("log")
    ax1.set_title("а) Зависимость ROC-AUC от параметра C")
    ax1.set_xlabel("Параметр C (обратная сила регуляризации)")
    ax1.set_ylabel("ROC-AUC (5-блочная кросс-валидация)")
    ax1.grid(True, ls="--", alpha=0.5)
    ax1.legend()

    ax2.plot(cs, nnz_l1, marker="o", color="#D95F43", lw=2.0, label="L1 (Lasso)")
    if n_total_features is not None:
        ax2.axhline(n_total_features, color="#4A7BB7", ls="--", lw=1.8,
                    label=f"L2 (Ridge, все {n_total_features} призн.)")
    ax2.set_xscale("log")
    ax2.set_title("б) Отбор признаков при регуляризации")
    ax2.set_xlabel("Параметр C (обратная сила регуляризации)")
    ax2.set_ylabel("Число ненулевых коэффициентов, шт.")
    ax2.grid(True, ls="--", alpha=0.5)
    ax2.legend()
    fig.savefig("figures/fig_3_1_logreg_reg.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Рисунок 3.2 — Глубина дерева решений
    depths = list(range(1, 16))
    tr_scores, val_scores = [], []
    for d in depths:
        pipe = make_pipeline(DecisionTreeClassifier(max_depth=d, random_state=42))
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring="roc_auc", return_train_score=True)
        tr_scores.append(float(res["train_score"].mean()))
        val_scores.append(float(res["test_score"].mean()))

    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    ax.plot(depths, tr_scores, marker="o", color="#4A7BB7", lw=2.0, label="Обучающие блоки (Train)")
    ax.plot(depths, val_scores, marker="s", color="#D95F43", lw=2.0, label="Проверочные блоки (Validation)")
    ax.axvline(4, color="gray", ls="--", lw=1.5, label="Оптимальная глубина (d = 4)")
    ax.set_title("Зависимость качества дерева решений от глубины")
    ax.set_xlabel("Максимальная глубина дерева решений (max_depth)")
    ax.set_ylabel("ROC-AUC (кросс-валидация)")
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend()
    fig.savefig("figures/fig_3_2_tree_depth.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Рисунок 3.3 — Сравнение моделей по ROC-AUC
    s_df = exp_df.sort_values("roc_auc", ascending=True)
    colors = ["#4A7BB7"] * (len(s_df) - 1) + ["#D95F43"]
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    bars = ax.barh(s_df["model"], s_df["roc_auc"], color=colors, edgecolor="black")
    ax.set_title("Сравнение моделей машинного обучения по метрике ROC-AUC")
    ax.set_xlabel("ROC-AUC (среднее по 5 блокам кросс-валидации)")
    ax.set_xlim(left=0.65, right=1.02)
    ax.grid(True, axis="x", ls="--", alpha=0.5)
    for b, v in zip(bars, s_df["roc_auc"]):
        ax.text(float(v) + 0.004, b.get_y() + b.get_height() / 2, f"{float(v):.3f}", va="center", fontsize=9)
    fig.savefig("figures/fig_3_3_models_comparison.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def train_and_select(train_csv: str = "data/raw/train_base.csv") -> None:
    df = pd.read_csv(train_csv)
    X_train, _, y_train, _ = train_test_split(
        df.drop(columns=["Churn"]), df["Churn"], test_size=0.20, stratify=df["Churn"], random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = {
        "LogReg_L2": LogisticRegression(C=1.0, max_iter=2000, random_state=42),
        "LogReg_L1": LogisticRegression(C=0.1, penalty="l1", solver="liblinear", max_iter=2000, random_state=42),
        "KNN_15": KNeighborsClassifier(n_neighbors=15),
        "Tree_d5": DecisionTreeClassifier(max_depth=5, random_state=42),
        "RF_300": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "HistGB_default": HistGradientBoostingClassifier(random_state=42),
    }
    rows = []
    for name, est in candidates.items():
        res = cross_validate(
            make_pipeline(est), X_train, y_train,
            cv=cv, scoring=["roc_auc", "average_precision", "f1", "recall"]
        )
        rows.append({
            "model": name,
            "roc_auc": res["test_roc_auc"].mean(),
            "pr_auc": res["test_average_precision"].mean()
        })

    gs = GridSearchCV(
        make_pipeline(HistGradientBoostingClassifier(random_state=42)),
        {
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [4, 6, 8],
            "model__max_iter": [150, 300],
            "model__min_samples_leaf": [10, 20],
        },
        cv=cv, scoring="roc_auc", n_jobs=-1
    )
    gs.fit(X_train, y_train)

    Path("models").mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(parents=True, exist_ok=True)

    joblib.dump(gs.best_estimator_, "models/model_v1.joblib")
    with open("models/model_v1.json", "w", encoding="utf-8") as f:
        json.dump({"version": "v1", "threshold": 0.20, "cv_roc_auc": round(float(gs.best_score_), 4)}, f, indent=2)
    with open("models/current.json", "w", encoding="utf-8") as f:
        json.dump({"version": "v1", "previous": None}, f, indent=2)

    exp_df = pd.DataFrame(rows)
    exp_df.to_csv("reports/experiments.csv", index=False)

    plot_df = pd.concat(
        [exp_df, pd.DataFrame([{"model": "HistGB_tuned", "roc_auc": float(gs.best_score_), "pr_auc": rows[-1]["pr_auc"]}])],
        ignore_index=True,
    )
    save_section3_figures(X_train, y_train, cv, plot_df)


if __name__ == "__main__":
    train_and_select()