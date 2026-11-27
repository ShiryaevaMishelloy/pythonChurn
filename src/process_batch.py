import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score

from src.features import clip_extremes, compute_psi
from src.quality_storage import check_quality, connect_db, load_previous_batch_df


def load_active_model():
    with open("models/current.json", encoding="utf-8") as f:
        cur = json.load(f)
    ver = cur["version"]
    with open(f"models/model_{ver}.json", encoding="utf-8") as f:
        meta = json.load(f)
    return joblib.load(f"models/model_{ver}.joblib"), meta


def evaluate_status(
    psi_base_max: float,
    psi_prev_max: float,
    recall_val: Optional[float],
    roc_auc_val: Optional[float],
    calibration_gap: Optional[float],
) -> Tuple[str, float]:
    """
    Возвращает (status_label, retrain_flag):
      retrain_flag = 1.0 — требуется переобучение (сильный сдвиг + просадка качества/калибровки)
      retrain_flag = 0.0 — переобучение не требуется (или только предупреждение)
    """
    rec = 1.0 if recall_val is None or np.isnan(recall_val) else float(recall_val)
    auc = 1.0 if roc_auc_val is None or np.isnan(roc_auc_val) else float(roc_auc_val)
    cal = 0.0 if calibration_gap is None or np.isnan(calibration_gap) else float(calibration_gap)

    severe_shift = (psi_base_max > 0.25) or (psi_prev_max > 0.25)
    moderate_shift = (psi_base_max > 0.10) or (psi_prev_max > 0.10)
    quality_issue = (rec < 0.75) or (auc < 0.80) or (cal > 0.08)

    if severe_shift and quality_issue:
        return "RETRAIN_REQUIRED", 1.0
    if severe_shift or moderate_shift or quality_issue:
        return "WARNING", 0.0
    return "OK", 0.0


def save_fig_4_5(con) -> None:
    raw_hist = pd.read_sql("SELECT * FROM metrics_history", con)
    if raw_hist.empty:
        return

    hist = (
        raw_hist.pivot(index="batch", columns="metric", values="value")
        .reset_index()
        .sort_values("batch")
        .reset_index(drop=True)
    )
    Path("figures").mkdir(parents=True, exist_ok=True)
    labels = [f"{b}\n(Месяц {i + 1})" for i, b in enumerate(hist["batch"])]
    x = np.arange(len(hist))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.4))

    if "roc_auc" in hist.columns:
        ax1.plot(x, hist["roc_auc"], marker="o", color="#3B69B1", lw=2.0, label="ROC-AUC")
    if "pr_auc" in hist.columns:
        ax1.plot(x, hist["pr_auc"], marker="s", color="#D95F43", lw=2.0, label="PR-AUC")
    if "recall" in hist.columns:
        ax1.plot(x, hist["recall"], marker="^", color="#1E8449", lw=2.0, label="Полнота (порог 0,20)")
    ax1.axhline(0.80, color="red", ls=":", lw=1.4, label="Порог приемки (0,80)")
    ax1.set_title("а) Качество модели v1 на новых порциях данных")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Значение метрики")
    ax1.set_ylim(0.55, 1.03)
    ax1.grid(True, ls="--", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=8.5)

    w = 0.36
    if "psi_cashback" in hist.columns:
        ax2.bar(x - w / 2, hist["psi_cashback"], width=w, color="#4A7BB7", edgecolor="black", label="PSI: CashbackAmount")
    if "psi_last_order" in hist.columns:
        ax2.bar(x + w / 2, hist["psi_last_order"], width=w, color="#D95F43", edgecolor="black", label="PSI: DaySinceLastOrder")
    ax2.axhline(0.10, color="gray", ls=":", lw=1.3, label="Умеренный сдвиг (0,10)")
    ax2.axhline(0.25, color="red", ls="--", lw=1.6, label="Критический сдвиг (0,25)")
    ax2.set_title("б) Дрейф ключевых признаков по порциям")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Индекс стабильности (PSI)")
    ax2.grid(True, ls="--", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    fig.savefig("figures/fig_4_5_batches_drift.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def process_batch(csv_path: str) -> dict:
    con = connect_db()
    batch_path = Path(csv_path)
    batch = batch_path.stem
    raw = pd.read_csv(csv_path)

    rep = check_quality(raw)
    if not rep["ok"]:
        con.execute(
            "INSERT INTO runs(batch,status,rows,message) VALUES (?,?,?,?)",
            (batch, "rejected", len(raw), rep["failed_rules"]),
        )
        con.commit()
        return {"batch": batch, "status": "rejected", "reason": rep["failed_rules"]}

    model, info = load_active_model()
    raw_clean = clip_extremes(raw)
    proba = model.predict_proba(raw_clean.drop(columns=["Churn"], errors="ignore"))[:, 1]
    t = float(info["threshold"])

    base = clip_extremes(pd.read_csv("data/raw/train_base.csv"))
    prev_df = load_previous_batch_df(str(batch_path.parent), batch)

    psi_cashback = compute_psi(base["CashbackAmount"], raw_clean["CashbackAmount"])
    psi_last_order = compute_psi(base["DaySinceLastOrder"], raw_clean["DaySinceLastOrder"])
    psi_base_max = max(psi_cashback, psi_last_order)

    if prev_df is not None:
        prev_clean = clip_extremes(prev_df)
        psi_prev_cb = compute_psi(prev_clean["CashbackAmount"], raw_clean["CashbackAmount"])
        psi_prev_lo = compute_psi(prev_clean["DaySinceLastOrder"], raw_clean["DaySinceLastOrder"])
        psi_prev_max = max(psi_prev_cb, psi_prev_lo)
    else:
        psi_prev_max = 0.0

    expected_rate = float(proba.mean())
    metrics: Dict[str, float] = {
        "risk_share": float((proba >= t).mean()),
        "expected_churn": float(proba.sum()),
        "revenue_risk": float(np.sum(proba * raw_clean["CashbackAmount"].fillna(163.0) * 10.0)),
        "psi_cashback": psi_cashback,
        "psi_last_order": psi_last_order,
        "psi_prev_max": float(psi_prev_max),
    }

    actual_churn_val: Optional[float] = None
    roc_auc_val: Optional[float] = None
    recall_val: Optional[float] = None
    calibration_gap: Optional[float] = None

    if "Churn" in raw.columns:
        actual_churn_val = float(raw["Churn"].mean())
        roc_auc_val = float(roc_auc_score(raw["Churn"], proba))
        recall_val = float(recall_score(raw["Churn"], (proba >= t).astype(int)))
        calibration_gap = float(abs(expected_rate - actual_churn_val))

        metrics["actual_churn"] = actual_churn_val
        metrics["roc_auc"] = roc_auc_val
        metrics["pr_auc"] = float(average_precision_score(raw["Churn"], proba))
        metrics["recall"] = recall_val
        metrics["calibration_gap"] = calibration_gap

    status_label, retrain_flag = evaluate_status(
        psi_base_max=psi_base_max,
        psi_prev_max=psi_prev_max,
        recall_val=recall_val,
        roc_auc_val=roc_auc_val,
        calibration_gap=calibration_gap,
    )
    metrics["retrain_needed"] = retrain_flag

    for cid, p_val in zip(raw["CustomerID"], proba):
        con.execute(
            "INSERT OR REPLACE INTO predictions VALUES (?,?,?,?,?)",
            (batch, int(cid), float(p_val), int(p_val >= t), info["version"]),
        )
    for k, v in metrics.items():
        con.execute("INSERT OR REPLACE INTO metrics_history VALUES (?,?,?)", (batch, k, float(v)))

    run_msg = f"status={status_label}; model={info['version']}"
    con.execute("INSERT INTO runs(batch,status,rows,message) VALUES (?,?,?,?)", (batch, "ok", len(raw), run_msg))
    con.commit()
    save_fig_4_5(con)
    return {"batch": batch, "status": "ok", "drift_status": status_label, **metrics}


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "data/incoming/batch_01.csv"
    print(json.dumps(process_batch(target), ensure_ascii=False, indent=2))