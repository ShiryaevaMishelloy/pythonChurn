from pathlib import Path
import sqlite3
from typing import Optional
import pandas as pd

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS raw_data (
    batch TEXT, CustomerID INTEGER, Tenure REAL, Complain INTEGER,
    CashbackAmount REAL, DaySinceLastOrder REAL, Churn INTEGER,
    PRIMARY KEY (batch, CustomerID)
);
CREATE TABLE IF NOT EXISTS predictions (
    batch TEXT, CustomerID INTEGER, probability REAL, at_risk INTEGER,
    model_version TEXT, PRIMARY KEY (batch, CustomerID)
);
CREATE TABLE IF NOT EXISTS metrics_history (
    batch TEXT, metric TEXT, value REAL, PRIMARY KEY (batch, metric)
);
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT, batch TEXT,
    status TEXT, rows INTEGER, message TEXT
);
"""


def connect_db(db_path: str = "data/churn_system.db") -> sqlite3.Connection:
    path_obj = Path(db_path)
    if path_obj.parent != Path("."):
        path_obj.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path_obj))
    con.executescript(SCHEMA_SQL)
    return con


def load_previous_batch_df(incoming_dir: str, current_batch: str) -> Optional[pd.DataFrame]:
    """Возвращает DataFrame предыдущего батча (если он существует в incoming_dir)."""
    files = sorted(Path(incoming_dir).glob("batch_*.csv"))
    prev_path = None
    for f in files:
        if f.stem == current_batch:
            break
        prev_path = f
    if prev_path is None or not prev_path.exists():
        return None
    return pd.read_csv(prev_path)


def check_quality(df: pd.DataFrame) -> dict:
    checks = {
        "DQ-01 CustomerID unique & non-null": (int(df["CustomerID"].isna().sum() + df["CustomerID"].duplicated().sum()), True),
        "DQ-02 Missing rate <= 15%": (int((df.isna().mean() > 0.15).sum()), True),
        "DQ-03 Tenure in [0, 60]": (int((~df["Tenure"].dropna().between(0, 60)).sum()), False),
        "DQ-04 WarehouseToHome in [5, 50]": (int((~df["WarehouseToHome"].dropna().between(5, 50)).sum()), False),
        "DQ-05 HourSpendOnApp in [0, 5]": (int((~df["HourSpendOnApp"].dropna().between(0, 5)).sum()), False),
    }
    failed = [k for k, (v, blk) in checks.items() if v > 0 and blk]
    return {"ok": len(failed) == 0, "failed_rules": "; ".join(failed), "checks": checks}