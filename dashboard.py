import streamlit as st
import pandas as pd
import os
from streamlit_autorefresh import st_autorefresh

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="EyeGuard AI",
    page_icon="👁️",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, "eyeguard_data.csv")

st_autorefresh(interval=5000, key="refresh")

# ---------------- HEADER ----------------

st.title("👁️ EyeGuard AI Dashboard")
st.caption("Real-Time Eye Monitoring & Blink Rate Analysis")

st.divider()

# ---------------- LOAD DATA ----------------

if not os.path.exists(CSV_FILE):
    st.warning("Monitoring data not found. Please start webcam monitoring first.")
    st.stop()

try:
    df = pd.read_csv(CSV_FILE)
except Exception as error:
    st.error(f"Unable to read monitoring data: {error}")
    st.stop()

if df.empty:
    st.info("Waiting for monitoring data...")
    st.stop()

# Clean column names
df.columns = df.columns.str.strip().str.lower()

required_columns = [
    "time",
    "blink count",
    "blink rate",
    "eye status",
    "risk level",
    "left ai",
    "right ai"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error("CSV is missing required columns: " + ", ".join(missing_columns))
    st.info("Restart webcam_ai.py and check that it generates the updated CSV.")
    st.stop()

# Convert data types
df["time"] = pd.to_datetime(df["time"], errors="coerce")
df["blink count"] = pd.to_numeric(df["blink count"], errors="coerce")
df["blink rate"] = pd.to_numeric(df["blink rate"], errors="coerce")

df = df.dropna(subset=["time", "blink count", "blink rate"])

if df.empty:
    st.warning("No valid monitoring records available yet.")
    st.stop()

latest = df.iloc[-1]

# ---------------- CURRENT STATUS ----------------

st.subheader("📊 Current Monitoring Status")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Blinks",
    int(df["blink count"].max())
)

col2.metric(
    "Latest Blink Rate",
    f"{latest['blink rate']:.0f}/min"
)

col3.metric(
    "Eye Status",
    str(latest["eye status"]).upper()
)

col4, col5, col6 = st.columns(3)

col4.metric(
    "Risk Level",
    str(latest["risk level"]).upper()
)

col5.metric(
    "Left Eye AI",
    str(latest["left ai"]).upper()
)

col6.metric(
    "Right Eye AI",
    str(latest["right ai"]).upper()
)

st.divider()

# ---------------- CHARTS ----------------

st.subheader("📈 Blink Rate History")

blink_rate_data = df.set_index("time")[["blink rate"]]
st.line_chart(blink_rate_data)

st.subheader("📉 Blink Count History")

blink_count_data = df.set_index("time")[["blink count"]]
st.line_chart(blink_count_data)

st.divider()

# ---------------- DATA TABLE ----------------

st.subheader("📋 Monitoring Records")

st.dataframe(
    df.sort_values("time", ascending=False),
    use_container_width=True,
    hide_index=True
)

# ---------------- DOWNLOAD REPORT ----------------

st.divider()

st.subheader("📥 Download Report")

report = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download EyeGuard AI Report",
    data=report,
    file_name="eyeguard_report.csv",
    mime="text/csv"
)

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "EyeGuard AI is an experimental AI monitoring prototype. "
    "It is not a medical diagnostic tool."
)