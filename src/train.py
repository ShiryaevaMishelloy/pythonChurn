import json
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from src.features import make_pipeline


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

    joblib.dump(gs.best_estimator_, "models/model_v1.joblib")
    with open("models/model_v1.json", "w", encoding="utf-8") as f:
        json.dump({"version": "v1", "threshold": 0.20, "cv_roc_auc": round(float(gs.best_score_), 4)}, f, indent=2)
    with open("models/current.json", "w", encoding="utf-8") as f:
        json.dump({"version": "v1", "previous": None}, f, indent=2)

    pd.DataFrame(rows).to_csv("reports/experiments.csv", index=False)


if __name__ == "__main__":
    train_and_select()