import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split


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