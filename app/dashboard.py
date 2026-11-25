import pandas as pd
import streamlit as st
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.quality_storage import connect_db


def render_dashboard():
    st.set_page_config(page_title="Анализ оттока клиентов", layout="wide")
    st.title("Система анализа оттока клиентов интернет-магазина")
    con = connect_db()
    df_raw = pd.read_sql("SELECT * FROM metrics_history", con)
    if df_raw.empty:
        st.warning("В базе пока нет обработанных порций. Сначала запустите src/process_batch.py.")
        return

    hist = df_raw.pivot(index="batch", columns="metric", values="value")
    cur = hist.iloc[-1]
    cols = st.columns(4)
    cols[0].metric("Доля в зоне риска", f"{cur['risk_share'] * 100:.1f}%")
    cols[1].metric("Ожидаемый отток", f"{cur['expected_churn']:.0f} чел.")
    cols[2].metric("Выручка под риском", f"{cur['revenue_risk'] / 1000:.1f} тыс. у.е.")
    cols[3].metric("PSI (LastOrder)", f"{cur['psi_last_order']:.3f}")

    if cur.get("psi_cashback", 0) > 0.25 or cur.get("psi_last_order", 0) > 0.25:
        st.error("Сработало правило переобучения модели (Data Drift): запустите src/retrain.py")

    st.dataframe(hist, use_container_width=True)


if __name__ == "__main__":
    render_dashboard()