import json
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "churn_system.db"
MODELS_DIR = BASE_DIR / "models"


def connect_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    return sqlite3.connect(str(db_path))


def get_model_meta():
    cur_path = MODELS_DIR / "current.json"
    if not cur_path.exists():
        return "v1", 0.20
    cur = json.loads(cur_path.read_text(encoding="utf-8"))
    ver = str(cur.get("version", cur.get("active", "v1")))
    meta_path = MODELS_DIR / f"model_{ver}.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return ver, float(meta.get("threshold", 0.20))
    return ver, 0.20


def render_dashboard() -> None:
    st.set_page_config(page_title="Анализ оттока клиентов", layout="wide")
    st.title("Система анализа оттока клиентов интернет-магазина (Streamlit Dashboard)")

    ver, threshold = get_model_meta()

    con = connect_db()
    try:
        raw_hist = pd.read_sql("SELECT * FROM metrics_history", con)
        runs_df = pd.read_sql("SELECT * FROM runs ORDER BY run_id DESC LIMIT 1", con)
    finally:
        con.close()

    if raw_hist.empty:
        st.warning("В базе нет данных. Запустите обработку порций через src/process_batch.py.")
        return

    # Разворачиваем таблицу (batch, metric, value) в сводную по батчам
    hist = (
        raw_hist.pivot(index="batch", columns="metric", values="value")
        .reset_index()
        .sort_values("batch")
        .reset_index(drop=True)
    )

    cur = hist.iloc[-1]
    prev = hist.iloc[-2] if len(hist) > 1 else cur

    last_batch = str(cur["batch"])
    last_rows = int(runs_df.iloc[0]["rows"]) if not runs_df.empty else 0
    last_status = str(runs_df.iloc[0]["status"]) if not runs_df.empty else "ok"

    st.caption(
        f"Последнее обновление: {last_batch} | Записей: {last_rows} | "
        f"Статус: {last_status} | Действующая модель: {ver} (порог {threshold:.2f})"
    )

    # 4 карточки KPI как на макете
    c1, c2, c3, c4 = st.columns(4)

    prev_rows = last_rows
    c1.metric("Клиентов в порции", f"{last_rows}", f"{last_rows - prev_rows:+d} чел.")

    risk_cur = float(cur.get("risk_share", 0.0)) * 100
    risk_prev = float(prev.get("risk_share", 0.0)) * 100
    c2.metric(
        "Доля в зоне риска",
        f"{risk_cur:.1f}%".replace(".", ","),
        f"{risk_cur - risk_prev:+.1f} п.п.".replace(".", ","),
        delta_color="inverse",
    )

    exp_cur = int(round(float(cur.get("expected_churn", 0.0))))
    exp_prev = int(round(float(prev.get("expected_churn", 0.0))))
    c3.metric(
        "Ожидаемый отток",
        f"{exp_cur} чел.",
        f"{exp_cur - exp_prev:+d} чел.",
        delta_color="inverse",
    )

    rev_cur = float(cur.get("revenue_risk", 0.0)) / 1000.0
    rev_prev = float(prev.get("revenue_risk", 0.0)) / 1000.0
    c4.metric(
        "Выручка под риском",
        f"{rev_cur:.1f} тыс. у.е.".replace(".", ","),
        f"{rev_cur - rev_prev:+.1f} тыс.".replace(".", ","),
        delta_color="inverse",
    )

    # Статусный баннер (без ложного требования переобучения после обновления модели)
    psi_cb = float(cur.get("psi_cashback", 0.0))
    psi_lo = float(cur.get("psi_last_order", 0.0))
    retrain_needed = int(round(float(cur.get("retrain_needed", 0.0)))) if "retrain_needed" in hist.columns else 0

    if retrain_needed == 1:
        st.error(
            f"Сработало правило переобучения модели (Data Drift): "
            f"PSI_Cashback = {psi_cb:.3f} > 0,25 и PSI_DaySinceLastOrder = {psi_lo:.3f} > 0,25. "
            f"Запустите src/retrain.py"
        )
    elif max(psi_cb, psi_lo) > 0.25:
        st.success(
            f"Сдвиг данных учтён (PSI_Cashback = {psi_cb:.3f}, PSI_DaySinceLastOrder = {psi_lo:.3f}): "
            f"активна обновлённая модель {ver}, качество прогнозов восстановлено."
        )
    else:
        st.info("Распределения признаков и метрики модели в норме.")

    # Два графика рядом как на втором скриншоте
    col_left, col_right = st.columns(2)
    with col_left:
        fig1, ax1 = plt.subplots(figsize=(6, 3.2))
        if "risk_share" in hist.columns:
            ax1.plot(hist["batch"], hist["risk_share"] * 100, marker="o", color="#6A1B9A", lw=2.2,
                     label="Доля в зоне риска, %")
        if "actual_churn" in hist.columns:
            ax1.plot(hist["batch"], hist["actual_churn"] * 100, marker="s", color="#EC407A", lw=2.2,
                     label="Фактический отток, %")
        ax1.set_title("Динамика оттока и доли риска по порциям", color="#4A148C")
        ax1.set_ylabel("Доля клиентов, %")
        ax1.grid(True, ls="--", alpha=0.35, color="#CE93D8")
        ax1.legend()
        st.pyplot(fig1)

    with col_right:
        fig2, ax2 = plt.subplots(figsize=(6, 3.2))
        if "psi_cashback" in hist.columns:
            ax2.plot(hist["batch"], hist["psi_cashback"], marker="o", color="#7B1FA2", lw=2.2,
                     label="PSI: CashbackAmount")
        if "psi_last_order" in hist.columns:
            ax2.plot(hist["batch"], hist["psi_last_order"], marker="s", color="#F06292", lw=2.2,
                     label="PSI: DaySinceLastOrder")
        ax2.axhline(0.25, color="#AD1457", linestyle="--", lw=1.6, label="Порог переобучения (0,25)")
        ax2.set_title("Мониторинг стабильности данных (PSI)", color="#4A148C")
        ax2.set_ylabel("Значение PSI")
        ax2.grid(True, ls="--", alpha=0.35, color="#CE93D8")
        ax2.legend()
        st.pyplot(fig2)

    # Компактная сводная таблица по порциям
    st.subheader("Сводка метрик по порциям")
    st.dataframe(hist, width="stretch")


if __name__ == "__main__":
    render_dashboard()