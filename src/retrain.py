import json
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from src.features import make_pipeline


def retrain_challenger():
    dfs = [pd.read_csv("data/raw/train_base.csv")] + [
        pd.read_csv(f"data/incoming/batch_0{i}.csv") for i in range(1, 4)
    ]
    b4 = pd.read_csv("data/incoming/batch_04.csv")
    b4_tr, b4_val = train_test_split(b4, test_size=0.30, stratify=b4["Churn"], random_state=42)
    full_tr = pd.concat(dfs + [b4_tr], ignore_index=True)

    v2 = make_pipeline(
        HistGradientBoostingClassifier(
            learning_rate=0.1, max_depth=8, max_iter=300, min_samples_leaf=10, random_state=42
        )
    )
    v2.fit(full_tr.drop(columns=["Churn"]), full_tr["Churn"])

    v1 = joblib.load("models/model_v1.joblib")
    p1 = v1.predict_proba(b4_val.drop(columns=["Churn"]))[:, 1]
    p2 = v2.predict_proba(b4_val.drop(columns=["Churn"]))[:, 1]

    auc_v1 = float(roc_auc_score(b4_val["Churn"], p1))
    auc_v2 = float(roc_auc_score(b4_val["Churn"], p2))

    if auc_v2 >= auc_v1 - 0.01:
        joblib.dump(v2, "models/model_v2.joblib")
        with open("models/model_v2.json", "w", encoding="utf-8") as f:
            json.dump({"version": "v2", "threshold": 0.20, "val_roc_auc": round(auc_v2, 4)}, f, indent=2)
        with open("models/current.json", "w", encoding="utf-8") as f:
            json.dump({"version": "v2", "previous": "v1"}, f, indent=2)
        print(f"Модель обновлена на v2 (ROC-AUC: {auc_v2:.3f} против {auc_v1:.3f} у v1)")
    else:
        print(f"Замена отменена (ROC-AUC v2: {auc_v2:.3f} против v1: {auc_v1:.3f})")


if __name__ == "__main__":
    retrain_challenger()