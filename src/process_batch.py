import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score, roc_auc_score
from src.quality_storage import check_quality, connect_db


def calc_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    e_c, a_c = expected.dropna(), actual.dropna()
    bp = np.unique(np.percentile(e_c, np.linspace(0, 100, bins + 1)))
    exp_p = np.clip(np.histogram(e_c, bp)[0] / len(e_c), 1e-4, 1.0)
    act_p = np.clip(np.histogram(a_c, bp)[0] / len(a_c), 1e-4, 1.0)
    return float(np.sum((exp_p - act_p) * np.log(exp_p / act_p)))


def load_active_model():
    with open("models/current.json", encoding="utf-8") as f:
        cur = json.load(f)
    ver = cur["version"]
    with open(f"models/model_{ver}.json", encoding="utf-8") as f:
        meta = json.load(f)
    return joblib.load(f"models/model_{ver}.joblib"), meta


def process_batch(csv_path: str) -> dict:
    con = connect_db()
    batch = Path(csv_path).stem
    raw = pd.read_csv(csv_path)
    rep = check_quality(raw)
    if not rep["ok"]:
        con.execute(
            "INSERT INTO runs(batch,status,rows,message) VALUES (?,?,?,?)",
            (batch, "rejected", len(raw), rep["failed_rules"])
        )
        con.commit()
        return {"batch": batch, "status": "rejected", "reason": rep["failed_rules"]}

    model, info = load_active_model()
    proba = model.predict_proba(raw.drop(columns=["Churn"], errors="ignore"))[:, 1]
    t = info["threshold"]
    base = pd.read_csv("data/raw/train_base.csv")

    metrics = {
        "risk_share": float((proba >= t).mean()),
        "expected_churn": float(proba.sum()),
        "revenue_risk": float(np.sum(proba * raw["CashbackAmount"].fillna(163.0) * 10.0)),
        "psi_cashback": calc_psi(base["CashbackAmount"], raw["CashbackAmount"]),
        "psi_last_order": calc_psi(base["DaySinceLastOrder"], raw["DaySinceLastOrder"]),
    }
    if "Churn" in raw.columns:
        metrics["actual_churn"] = float(raw["Churn"].mean())
        metrics["roc_auc"] = float(roc_auc_score(raw["Churn"], proba))
        metrics["recall"] = float(recall_score(raw["Churn"], (proba >= t).astype(int)))

    for cid, p_val in zip(raw["CustomerID"], proba):
        con.execute(
            "INSERT OR REPLACE INTO predictions VALUES (?,?,?,?,?)",
            (batch, int(cid), float(p_val), int(p_val >= t), info["version"])
        )
    for k, v in metrics.items():
        con.execute("INSERT OR REPLACE INTO metrics_history VALUES (?,?,?)", (batch, k, v))
    con.execute("INSERT INTO runs(batch,status,rows,message) VALUES (?,?,?,?)", (batch, "ok", len(raw), ""))
    con.commit()
    return {"batch": batch, "status": "ok", **metrics}


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "data/incoming/batch_01.csv"
    print(json.dumps(process_batch(target), ensure_ascii=False, indent=2))