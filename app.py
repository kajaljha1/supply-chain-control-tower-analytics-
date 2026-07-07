
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"

st.set_page_config(page_title="Supply Chain Control Tower", layout="wide")
st.title("Supply Chain Control Tower & Order Fulfilment Analytics")
st.caption("Portfolio project using synthetic modular-kitchen supply chain data")

@st.cache_data
def load_outputs():
    orders = pd.read_csv(OUTPUT / "Analytical_Order_Table.csv")
    kpis = pd.read_csv(OUTPUT / "SCM_KPI_Summary.csv")
    alerts = pd.read_csv(OUTPUT / "High_Risk_Order_Alerts.csv")
    models = pd.read_csv(OUTPUT / "Model_Comparison.csv")
    return orders, kpis, alerts, models

orders, kpis, alerts, models = load_outputs()

plant = st.sidebar.multiselect("Plant", sorted(orders["PlantName"].dropna().unique()))
category = st.sidebar.multiselect("Product Category", sorted(orders["Category"].dropna().unique()))
status = st.sidebar.multiselect("Order Status", sorted(orders["OrderStatus"].dropna().unique()))

filtered = orders.copy()
if plant:
    filtered = filtered[filtered["PlantName"].isin(plant)]
if category:
    filtered = filtered[filtered["Category"].isin(category)]
if status:
    filtered = filtered[filtered["OrderStatus"].isin(status)]

delivered = filtered[filtered["OrderStatus"].eq("Delivered")].copy()
total_orders = len(filtered)
order_value = filtered["OrderValue"].sum()
delay_pct = 100 * delivered["IsLate"].astype(str).str.lower().eq("true").mean() if len(delivered) else 0
partial = delivered["IsPartialShipment"].astype(str).str.lower().eq("true")
late = delivered["IsLate"].astype(str).str.lower().eq("true")
otif = 100 * ((~late) & (~partial)).mean() if len(delivered) else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Orders", f"{total_orders:,}")
c2.metric("Order Value", f"₹{order_value/1e7:,.1f} Cr")
c3.metric("Delay %", f"{delay_pct:.1f}%")
c4.metric("OTIF %", f"{otif:.1f}%")

st.subheader("Monthly Order Trend")
monthly = filtered.groupby("OrderYearMonth").size().rename("Orders")
st.line_chart(monthly)

st.subheader("Plant Delay Performance")
if len(delivered):
    plant_delay = delivered.assign(
        LateFlag=delivered["IsLate"].astype(str).str.lower().eq("true").astype(int)
    ).groupby("PlantName")["LateFlag"].mean().mul(100).sort_values(ascending=False)
    st.bar_chart(plant_delay)

st.subheader("Delay Root Causes")
late_delivered = delivered[delivered["IsLate"].astype(str).str.lower().eq("true")]
st.bar_chart(late_delivered["DelayReasonCode"].value_counts())

st.subheader("Machine Learning Model Comparison")
st.dataframe(models, use_container_width=True)

st.subheader("Top High-Risk Order Alerts")
st.dataframe(
    alerts[alerts["Delay_Risk_Category"].isin(["Critical Risk", "High Risk"])].head(100),
    use_container_width=True
)
