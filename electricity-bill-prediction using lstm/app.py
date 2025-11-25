import streamlit as st
import pandas as pd
import numpy as np
from keras.models import load_model


import io
from datetime import datetime, timedelta

# --------------------
# CONFIG
# --------------------
MODEL_PATH = r"C:\Users\Saloni\Downloads\Data Science\vs code\Electricity_project\electricity_lstm_model.h5"

DEFAULT_TEST_PATH = r"C:\Users\Saloni\Downloads\Data Science\vs code\Electricity_project\24-hours testset - Copy.csv"
TIMESTEPS = 24
HOURS_TO_PREDICT = 24 * 30  # 30 days = 720 hours

st.set_page_config(page_title="Electricity Bill Predictor — 30 days", layout="centered")
st.title("⚡ Electricity Bill Predictor — Next 30 Days")

st.markdown("""
Upload your test CSV (must contain a column named `load`) or let the app use the default test file.
The model expects hourly `load` values (same units you trained on).
""")

# --------------------
# Load model (with error handling)
# --------------------
@st.cache_resource
def load_lstm_model(path):
    try:
        m = load_model(path)
        return m
    except Exception as e:
        st.error(f"Failed to load model from `{path}`: {e}")
        return None

model = load_lstm_model(MODEL_PATH)
if model is None:
    st.stop()

# --------------------
# File uploader / load test data
# --------------------
uploaded_file = st.file_uploader("Upload test CSV (optional)", type=["csv"])
use_default = st.checkbox("Use default test file (if available)", value=True)

if uploaded_file is None and not use_default:
    st.info("Upload a CSV or enable 'Use default test file' to continue.")
    st.stop()

if uploaded_file is not None:
    test_df = pd.read_csv(uploaded_file)
    source_name = uploaded_file.name
else:
    try:
        test_df = pd.read_csv(DEFAULT_TEST_PATH)
        source_name = DEFAULT_TEST_PATH.split("\\")[-1]
    except Exception as e:
        st.error(f"Could not read default test file at `{DEFAULT_TEST_PATH}`: {e}")
        st.stop()

st.write("Columns found in file:", list(test_df.columns))

if 'load' not in test_df.columns:
    st.error("The uploaded CSV does not contain a column named `load`. Please provide a file with `load` column.")
    st.stop()

values = test_df['load'].values.astype(float)
if len(values) < TIMESTEPS:
    st.error(f"Need at least {TIMESTEPS} hourly rows in `load`. Found {len(values)}.")
    st.stop()

# --------------------
# Parameters
# --------------------
st.sidebar.header("Prediction settings")
start_time_input = st.sidebar.text_input("Start time for predictions (YYYY-MM-DD HH:MM)", value="")
rate_per_unit = st.sidebar.number_input("Rate per unit (₹)", min_value=0.0, value=8.0, step=0.5)

# determine start timestamp for predictions
if start_time_input.strip() == "":
    # default: last timestamp in test file + 1 hour if timestamp column exists
    if 'timestamp' in test_df.columns:
        try:
            last_ts = pd.to_datetime(test_df['timestamp'].iloc[-1])
            pred_start = last_ts + pd.Timedelta(hours=1)
        except Exception:
            pred_start = datetime.now()
    else:
        pred_start = datetime.now()
else:
    try:
        pred_start = datetime.strptime(start_time_input.strip(), "%Y-%m-%d %H:%M")
    except Exception:
        st.error("Start time parse failed. Use format: YYYY-MM-DD HH:MM")
        st.stop()

# --------------------
# Forecasting
# --------------------
predict_button = st.button("Predict Next 30 Days (720 hours)")
if predict_button:
    st.info(f"Using source: `{source_name}` — starting predictions at {pred_start}")
    # prepare initial sequence (last 24 values)
    seq = values[-TIMESTEPS:].astype(float).reshape(1, TIMESTEPS, 1)

    hourly_preds = []
    progress = st.progress(0)
    for i in range(HOURS_TO_PREDICT):
        pred = model.predict(seq, verbose=0)[0][0]
        hourly_preds.append(float(pred))

        # slide window: remove oldest and append pred
        seq = np.append(seq[:, 1:, :], [[[pred]]], axis=1)

        if (i + 1) % 10 == 0 or i == HOURS_TO_PREDICT - 1:
            progress.progress((i + 1) / HOURS_TO_PREDICT)

    # Build hourly DataFrame with timestamps
    timestamps = [pred_start + timedelta(hours=i) for i in range(HOURS_TO_PREDICT)]
    hourly_df = pd.DataFrame({
        'timestamp': timestamps,
        'predicted_load': hourly_preds
    })

    # daily aggregation
    hourly_df['date'] = hourly_df['timestamp'].dt.date
    daily_df = hourly_df.groupby('date', as_index=False)['predicted_load'].sum()
    daily_df.rename(columns={'predicted_load': 'predicted_daily_units'}, inplace=True)

    total_units = daily_df['predicted_daily_units'].sum()
    estimated_bill = total_units * rate_per_unit

    # --------------------
    # Display results
    # --------------------
    st.subheader("Hourly Predictions (first 48 rows)")
    st.dataframe(hourly_df.head(48))

    st.subheader("Daily Predicted Consumption (30 days)")
    st.line_chart(daily_df.set_index('date')['predicted_daily_units'])

    st.metric("Total Predicted Units (30 days)", f"{total_units:.2f} units")
    st.metric("Estimated Monthly Bill", f"₹ {estimated_bill:.2f}")

    st.subheader("Daily Prediction Table")
    st.dataframe(daily_df)

    # Download buttons
    csv_hourly = hourly_df.to_csv(index=False).encode('utf-8')
    csv_daily = daily_df.to_csv(index=False).encode('utf-8')

    st.download_button("Download hourly predictions (CSV)", data=csv_hourly, file_name="hourly_predictions_30days.csv", mime="text/csv")
    st.download_button("Download daily predictions (CSV)", data=csv_daily, file_name="daily_predictions_30days.csv", mime="text/csv")

    st.success("Prediction finished ✅")
