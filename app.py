"""Streamlit UI for short-term energy forecasts and high-use indicators."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.inference import InputValidationError, load_bundle, predict_batch, predict_manual

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "energy_forecaster.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
EXAMPLE_PATH = ROOT / "data" / "processed" / "batch_example.csv"

st.set_page_config(page_title="WattWise | Energy Forecast Advisor", page_icon="⚡", layout="wide")
st.markdown(
    """
    <style>
    .stApp {background: linear-gradient(180deg, #f4f8f6 0%, #ffffff 30%);}
    [data-testid="stHeader"] {background: rgba(0,0,0,0);}
    .hero {padding: 1.4rem 1.7rem; border-radius: 18px; color: white;
      background: linear-gradient(120deg, #103f46, #16766f); margin-bottom: 1rem;
      box-shadow: 0 10px 30px rgba(16,63,70,.16)}
    .hero h1 {font-size: 2rem; margin: 0 0 .35rem 0;}
    .hero p {margin: 0; color: #d8f3ec; max-width: 760px;}
    .note {border-left: 4px solid #e49b42; padding: .7rem .9rem; background:#fff8eb;
      border-radius: 4px 10px 10px 4px; color:#5c462d;}
    div[data-testid="stMetric"] {background: white; border: 1px solid #dceae5;
      padding: .9rem 1rem; border-radius: 14px; box-shadow: 0 3px 12px rgba(20,70,65,.05);}
    </style>
    <div class="hero">
      <h1>⚡ WattWise</h1>
      <p>Forecast appliance energy for the next 10-minute interval, estimate tariff cost, and surface unusually high observations for review.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def model_bundle() -> dict:
    return load_bundle(MODEL_PATH)


@st.cache_data
def metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def forecast_chart(result: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[result["prediction_wh"]], y=["Next interval"], orientation="h",
        marker_color="#16766f", name="Forecast",
        error_x=dict(
            type="data", symmetric=False,
            array=[result["upper_wh"] - result["prediction_wh"]],
            arrayminus=[result["prediction_wh"] - result["lower_wh"]], color="#e49b42", thickness=2,
        ),
        hovertemplate="%{x:.1f} Wh<extra></extra>",
    ))
    fig.update_layout(
        height=190, margin=dict(l=10, r=20, t=35, b=15), title="Forecast and empirical 90% interval",
        xaxis_title="Energy (Wh)", showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


try:
    bundle = model_bundle()
    meta = metadata()
except (FileNotFoundError, OSError, ValueError) as error:
    st.error(f"The forecasting artifacts could not be loaded: {error}")
    st.stop()

manual_tab, batch_tab, model_tab = st.tabs(["Single forecast", "CSV sequence", "Model facts"])

with manual_tab:
    st.subheader("Forecast one interval")
    st.caption("Reduced validated feature set · no history buffer required · values should use the source sensor units")
    with st.form("manual_forecast"):
        left, middle, right = st.columns(3)
        with left:
            date_value = st.date_input("Reading date", value=datetime.now().date())
            time_value = st.time_input("Reading time", value=datetime.now().replace(second=0, microsecond=0).time())
            appliances = st.number_input("Current appliance use (Wh)", min_value=0.0, value=60.0, step=10.0)
        with middle:
            t1 = st.number_input("Kitchen temperature T1 (°C)", value=21.7, step=0.1)
            rh1 = st.number_input("Kitchen humidity RH_1 (%)", min_value=0.0, max_value=100.0, value=40.0, step=0.1)
            t2 = st.number_input("Living-room temperature T2 (°C)", value=20.3, step=0.1)
            rh2 = st.number_input("Living-room humidity RH_2 (%)", min_value=0.0, max_value=100.0, value=40.0, step=0.1)
        with right:
            tout = st.number_input("Outdoor temperature (°C)", value=10.0, step=0.1)
            rhout = st.number_input("Outdoor humidity (%)", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
            tariff = st.number_input("Electricity tariff (currency/kWh)", min_value=0.0, value=0.30, step=0.01, help="The cost uses your currency; no currency conversion is applied.")
            compare_observed = st.checkbox("I have the next observed reading")
            observed = st.number_input("Next observed appliance use (Wh)", min_value=0.0, value=60.0, step=10.0, disabled=not compare_observed)
        submitted = st.form_submit_button("Forecast next 10 minutes", type="primary", width="stretch")

    if submitted:
        try:
            values = {
                "date": datetime.combine(date_value, time_value), "Appliances": appliances,
                "T1": t1, "RH_1": rh1, "T2": t2, "RH_2": rh2, "T_out": tout, "RH_out": rhout,
            }
            result = predict_manual(values, tariff, observed if compare_observed else None, bundle)
            st.markdown("#### Next-interval outlook")
            a, b, c = st.columns(3)
            a.metric("Forecast", f"{result['prediction_wh']:.1f} Wh")
            b.metric("Estimated interval cost", f"{result['estimated_cost']:.4f}")
            c.metric("90% empirical range", f"{result['lower_wh']:.0f}–{result['upper_wh']:.0f} Wh")
            st.plotly_chart(forecast_chart(result), width="stretch", config={"displayModeBar": False})
            if result["high_use_indicator"] is True:
                st.warning("High-use indicator: the observed next reading is unusually high relative to validation residuals. Review context and sensors; this is not proof of an appliance fault.")
            elif result["high_use_indicator"] is False:
                st.success("The observed next reading is within the model's residual-based high-use threshold.")
            else:
                st.info(f"If the next observed reading exceeds {result['anomaly_threshold_wh']:.0f} Wh, the app would mark it as an unusually high operational indicator.")
        except InputValidationError as error:
            st.error(str(error))

with batch_tab:
    st.subheader("Score a sensor sequence")
    st.caption("Upload canonical sensor rows. At least 145 consecutive ten-minute rows is recommended for complete daily-history features.")
    if EXAMPLE_PATH.exists():
        st.download_button(
            "Download example CSV", EXAMPLE_PATH.read_bytes(), "energy_batch_example.csv", "text/csv",
        )
    uploaded = st.file_uploader("Upload CSV", type="csv", help="The app validates timestamps, duplicates, numeric values, and every required sensor column.")
    batch_tariff = st.number_input("Batch tariff (currency/kWh)", min_value=0.0, value=0.30, step=0.01, key="batch_tariff")
    if uploaded is not None:
        try:
            upload_frame = pd.read_csv(uploaded)
            if len(upload_frame) > 100_000:
                st.error("CSV has more than 100,000 rows. Split it into smaller files for responsive scoring.")
            else:
                results = predict_batch(upload_frame, batch_tariff, bundle)
                valid_flags = results["high_use_indicator"].dropna().astype(bool)
                m1, m2, m3 = st.columns(3)
                m1.metric("Forecast rows", f"{len(results):,}")
                m2.metric("Forecast energy", f"{results['prediction_wh'].sum() / 1000:.2f} kWh")
                m3.metric("High-use indicators", f"{int(valid_flags.sum()):,}", help="Residual-based indicators, not confirmed faults")
                chart = go.Figure()
                chart.add_trace(go.Scatter(x=results["forecast_for"], y=results["prediction_wh"], name="Forecast", line=dict(color="#16766f", width=2)))
                chart.add_trace(go.Scatter(x=results["forecast_for"], y=results["observed_next_wh"], name="Observed", line=dict(color="#263238", width=1), opacity=.65))
                chart.add_trace(go.Scatter(x=results["forecast_for"], y=results["upper_90_wh"], name="90% upper", line=dict(width=0), showlegend=False, hoverinfo="skip"))
                chart.add_trace(go.Scatter(x=results["forecast_for"], y=results["lower_90_wh"], name="90% range", line=dict(width=0), fill="tonexty", fillcolor="rgba(228,155,66,.16)", hoverinfo="skip"))
                chart.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=10), title="Next-interval forecast sequence", yaxis_title="Wh", hovermode="x unified", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})
                st.dataframe(results.tail(500), width="stretch", hide_index=True)
                st.download_button("Download scored CSV", results.to_csv(index=False).encode("utf-8"), "energy_forecasts.csv", "text/csv", type="primary")
                st.markdown('<div class="note">High-use indicators mean an observation exceeded a validation-derived residual threshold. They do not diagnose a faulty appliance.</div>', unsafe_allow_html=True)
        except (InputValidationError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Could not score this CSV: {error}")

with model_tab:
    st.subheader("Evidence and scope")
    full_metrics = meta["metrics"]["hist_gradient_boosting_full"]
    baseline = meta["metrics"]["last_observed"]
    improvement = (1 - full_metrics["mae_wh"] / baseline["mae_wh"]) * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Held-out MAE", f"{full_metrics['mae_wh']:.2f} Wh")
    c2.metric("Held-out RMSE", f"{full_metrics['rmse_wh']:.2f} Wh")
    c3.metric("MAE vs last-value", f"{improvement:.1f}% better")
    c4.metric("Test interval coverage", f"{meta['prediction_interval']['test_coverage'] * 100:.1f}%")
    st.markdown(
        f"""
        **Evaluation window:** {meta['split_dates']['test_start']} through {meta['split_dates']['test_end']}  
        **Forecast horizon:** {meta['forecast_horizon']}  
        **Source:** UCI Appliances Energy Prediction, ID 374 · [DOI](https://doi.org/{meta['source']['doi']})  
        **Model version:** {meta['model_version']}
        """
    )
    st.markdown("#### Important limitations")
    for limitation in meta["limitations"]:
        st.markdown(f"- {limitation}")
    with st.expander("Methodology"):
        st.write(meta["feature_timing"])
        st.write("Chronological 70%/15%/15% train/validation/test periods. Hyperparameters, residual intervals, and anomaly thresholds were selected from training/validation only. The deployed app does not retrain.")

st.caption("Prototype for sensor-equipped buildings similar to the source house · Forecasts are estimates, not billing measurements or equipment diagnoses.")
