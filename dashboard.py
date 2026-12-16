"""Optional Streamlit viewer for exported EvalLab JSON reports.

Run with: pip install -e '.[dashboard]' && streamlit run dashboard.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(page_title="EvalLab Results", page_icon="🧪", layout="wide")
st.title("EvalLab — Evaluation Results")
st.caption("Inspect an exported evaluation run. Upload a JSON report created by the EvalLab CLI.")

uploaded = st.file_uploader("Evaluation report", type=("json",))
if uploaded is not None:
    report = json.load(uploaded)
elif Path("eval-results.json").exists():
    report = json.loads(Path("eval-results.json").read_text(encoding="utf-8"))
    st.info("Showing local eval-results.json. Upload another report to compare a different run.")
else:
    st.warning("Run the CLI first or upload an eval-results.json report.")
    st.stop()

first, second, third, fourth = st.columns(4)
first.metric("Cases", report.get("total_cases", 0))
second.metric("Successful", report.get("successful_cases", 0))
third.metric("Failed", report.get("failed_cases", 0))
fourth.metric("Avg latency", f"{report.get('average_latency_ms', 0):.1f} ms")

st.subheader("Evaluation metrics")
metrics = report.get("metrics", {})
if metrics:
    st.bar_chart(pd.DataFrame({"score": metrics}))
else:
    st.info("No reference-based metrics were produced for this run.")

st.subheader("Case-level results")
results = report.get("results", [])
if results:
    st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
    failures = [item for item in results if item.get("error")]
    if failures:
        st.subheader("Failures")
        st.dataframe(pd.DataFrame(failures), use_container_width=True, hide_index=True)
else:
    st.info("This report contains no case-level results.")
