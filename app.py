import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------- Load model ----------
@st.cache_resource(show_spinner=False)
def load_model(path: str):
    return joblib.load(path)

MODEL_PATH = os.getenv("MODEL_PATH", "price_model.joblib")
model = load_model(MODEL_PATH)

st.set_page_config(page_title="Flight Price Predictor", layout="wide")
st.title("Flight Price Predictor")

st.markdown(
    "Predict flight ticket prices using Airline, route, time, and stop details. "
    "Use the sidebar to enter a single flight, or upload a CSV for batch predictions."
)

# ---------- Helpers (mirror training transforms) ----------
def parse_duration_to_minutes(s: str) -> float:
    if not isinstance(s, str):
        return np.nan
    h = re.search(r'(\d+)\s*h', s)
    m = re.search(r'(\d+)\s*m', s)
    hours = int(h.group(1)) if h else 0
    mins  = int(m.group(1)) if m else 0
    return hours*60 + mins

def stops_to_int(s: str) -> int:
    if not isinstance(s, str):
        return 0
    if 'non-stop' in s.lower():
        return 0
    d = re.search(r'(\d+)', s)
    return int(d.group(1)) if d else 0

def to_24h_minutes(t: str) -> float:
    if not isinstance(t, str):
        return np.nan
    m = re.search(r'(\d{1,2}:\d{2})', t)
    if not m:
        return np.nan
    hh, mm = m.group(1).split(':')
    return int(hh)*60 + int(mm)

def parse_date(d: str):
    try:
        return pd.to_datetime(d, format='%d/%m/%Y', errors='coerce')
    except:
        return pd.to_datetime(d, errors='coerce')

def transform_like_training(df: pd.DataFrame) -> pd.DataFrame:
    # Make a working copy with required columns (create if missing to allow flexible input)
    need_cols = ['Airline','Source','Destination','Total_Stops','Additional_Info',
                 'Date_of_Journey','Dep_Time','Arrival_Time','Duration']
    for c in need_cols:
        if c not in df.columns:
            df[c] = np.nan

    out = df.copy()

    # Date parts
    out['JourneyDate']  = out['Date_of_Journey'].apply(parse_date)
    out['JourneyDay']   = out['JourneyDate'].dt.day
    out['JourneyMonth'] = out['JourneyDate'].dt.month
    out['JourneyDow']   = out['JourneyDate'].dt.dayofweek

    # Times and duration
    out['DepMinutes']   = out['Dep_Time'].apply(to_24h_minutes)
    out['ArrMinutes']   = out['Arrival_Time'].apply(to_24h_minutes)
    out['DurationMin']  = out['Duration'].apply(parse_duration_to_minutes)
    out['Stops']        = out['Total_Stops'].apply(stops_to_int)

    # Fill missing the same way as training (simple)
    num_cols = ['JourneyDay','JourneyMonth','JourneyDow','DepMinutes','ArrMinutes','DurationMin','Stops']
    cat_cols = ['Airline','Source','Destination','Total_Stops','Additional_Info']

    for c in num_cols:
        out[c] = pd.to_numeric(out[c], errors='coerce')
    out[num_cols] = out[num_cols].fillna(out[num_cols].median(numeric_only=True))
    for c in cat_cols:
        out[c] = out[c].fillna("Unknown")

    return out[cat_cols + num_cols]

# ---------- Sidebar: single prediction ----------
st.sidebar.header("Single Prediction")

airline = st.sidebar.text_input("Airline", value="IndiGo")
source  = st.sidebar.text_input("Source", value="Banglore")
dest    = st.sidebar.text_input("Destination", value="New Delhi")
stops   = st.sidebar.text_input("Total_Stops (e.g., 'non-stop' or '1 stop')", value="1 stop")
ainfo   = st.sidebar.text_input("Additional_Info", value="No info")

date_str = st.sidebar.text_input("Date_of_Journey (DD/MM/YYYY)", value="24/03/2019")
dep_time = st.sidebar.text_input("Dep_Time (HH:MM)", value="22:20")
arr_time = st.sidebar.text_input("Arrival_Time (HH:MM or similar)", value="01:10")
dur_str  = st.sidebar.text_input("Duration (e.g., '2h 50m')", value="2h 50m")

if st.sidebar.button("Predict Price"):
    row = pd.DataFrame([{
        'Airline': airline,
        'Source': source,
        'Destination': dest,
        'Total_Stops': stops,
        'Additional_Info': ainfo,
        'Date_of_Journey': date_str,
        'Dep_Time': dep_time,
        'Arrival_Time': arr_time,
        'Duration': dur_str
    }])
    X = transform_like_training(row)
    pred = float(model.predict(X)[0])
    st.success(f"Estimated Price: ₹ {pred:,.0f}")

# ---------- Batch CSV ----------
st.subheader("Batch Prediction (Upload CSV)")

st.write(
    "Expected columns (any order): Airline, Source, Destination, Total_Stops, Additional_Info, "
    "Date_of_Journey, Dep_Time, Arrival_Time, Duration. Extra columns are ignored."
)

up = st.file_uploader("Upload CSV", type=["csv"])
if up is not None:
    try:
        df_in = pd.read_csv(up)
        X = transform_like_training(df_in)
        preds = model.predict(X)
        df_out = df_in.copy()
        df_out['Predicted_Price'] = preds
        st.dataframe(df_out.head(20))
        csv = df_out.to_csv(index=False).encode('utf-8')
        st.download_button("Download predictions CSV", data=csv, file_name="flight_price_predictions.csv")
    except Exception as e:
        st.error(f"Could not process file: {e}")

# ---------- Quick insights if you keep the training CSV in repo ----------
st.subheader("Quick Visuals (optional)")
local_csv = os.path.join("data", "IndianFlightdata - Sheet1.csv")
if os.path.exists(local_csv):
    try:
        raw = pd.read_csv(local_csv)
        # simple price by airline
        grp = (raw[['Airline','Price']]
               .dropna()
               .groupby('Airline', as_index=False)['Price'].mean()
               .sort_values('Price'))
        st.write("Average Price by Airline (from training data)")
        st.bar_chart(grp.set_index('Airline'))
    except Exception:
        pass
