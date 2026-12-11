"""Ride Demand and Fare app (simulated city).
USE: (1) see how many rides to expect in each zone and hour, so drivers can be placed where they are needed,
     (2) get a fare estimate for a trip that includes busy-hour and rain surge,
     (3) check how accurate the models were on unseen weeks.
Run: streamlit run app.py"""
import math
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from common import VEHICLES, ZONES  # noqa: E402
from forecast import estimate_fare, forecast_demand, meter_fare  # noqa: E402

st.set_page_config(page_title="Ride Demand and Fare | Surya Prakash", page_icon="🛺", layout="wide")
st.markdown("""<style>
.block-container{padding-top:3.5rem;max-width:1250px}
.hero{background:linear-gradient(120deg,#7c2d12,#f97316);color:#fff;padding:18px 24px;border-radius:14px;margin-bottom:14px}
.hero h1{margin:0;font-size:1.7rem;color:#fff}.hero p{margin:4px 0 0;opacity:.92}
div[data-testid=stMetric]{background:#fff7ed;border:1px solid #fed7aa;border-radius:12px;padding:10px 14px}
div[data-testid=stMetric] *{color:#7c2d12!important}
button[data-baseweb=tab]{font-size:1rem;font-weight:600}
</style>
<div class="hero"><h1>🛺 Ride Demand and Fare</h1>
<p>Where and when riders will ask for a ride, and what a trip should cost. Trained on a simulated city.</p></div>""", unsafe_allow_html=True)

def run(script):
    """Run a script from src/ (creates the data or retrains the model when files are missing)."""
    subprocess.run([sys.executable, str(ROOT / "src" / script)], check=True, cwd=ROOT / "src")

@st.cache_resource
def load_all():
    if not (ROOT / "data" / "hourly_rides.csv").exists(): run("generate_data.py")
    try:                                   # a model saved by another scikit-learn version fails to load: retrain
        M = joblib.load(ROOT / "models" / "ride_models.joblib")
    except Exception:
        run("train.py"); M = joblib.load(ROOT / "models" / "ride_models.joblib")
    rides = pd.read_csv(ROOT / "data" / "hourly_rides.csv", parse_dates=["date"])
    cal = pd.read_csv(ROOT / "data" / "calendar.csv", parse_dates=["date"])
    return M, rides, cal

M, rides, cal = load_all()
last = rides.date.max()
st.sidebar.write(f"📅 Data until **{last:%d %b %Y}**. Forecasts start {last + pd.Timedelta(days=1):%d %b %Y}.")
zone = st.sidebar.selectbox("📍 Pickup zone", list(ZONES))
tab1, tab2, tab3 = st.tabs(["🚖 Driver planning", "💰 Fare estimate", "🎯 Model accuracy"])

# ---------- Tab 1: how many rides, and how many drivers are needed in each hour ----------
with tab1:
    c1, c2 = st.columns(2)
    days = c1.slider("Days to forecast", 1, 3, 1)
    per_driver = c2.number_input("Rides one driver can complete per hour", 1.0, 6.0, 2.5, 0.5)
    dates = pd.date_range(last + pd.Timedelta(days=1), periods=days)
    ed = st.data_editor(pd.DataFrame({"date": dates.strftime("%a %d %b"), "rain": False, "festival": False}), hide_index=True,
                        disabled=["date"], key=f"ed_{zone}_{days}")
    fc, _ = forecast_demand(M, rides, cal, zone, days, ed.rain.astype(int).values, ed.festival.astype(int).values)
    # Drivers needed = rides that hour / rides one driver can do per hour, rounded up.
    fc["drivers_needed"] = (fc.forecast_rides / per_driver).apply(math.ceil)
    for d, g in fc.groupby("date"):
        st.subheader(d.strftime("%A %d %b")); peak = g.loc[g.forecast_rides.idxmax()]
        k1, k2, k3 = st.columns(3)
        k1.metric("🚖 Rides in the day", f"{g.forecast_rides.sum():.0f}")
        k2.metric("⏰ Peak hour", f"{int(peak.hour):02d}:00", f"{peak.forecast_rides:.0f} rides", delta_color="off")
        k3.metric("🧑‍✈️ Drivers needed at peak", f"{int(peak.drivers_needed)}")
        st.bar_chart(g.set_index("hour").forecast_rides)
        with st.expander("Hour-by-hour table"):
            st.dataframe(g[["hour", "forecast_rides", "drivers_needed"]], hide_index=True)

# ---------- Tab 2: price of one trip ----------
with tab2:
    c1, c2, c3 = st.columns(3)
    veh = c1.selectbox("Vehicle", list(VEHICLES)); dist = c2.slider("Distance (km)", 1.0, 30.0, 6.0, 0.5)
    dur = c3.slider("Trip time (minutes)", 3, 90, int(round(6 * 3.5)))
    c4, c5, c6, c7 = st.columns(4)
    day = c4.selectbox("Day", range(3), format_func=lambda i: (last + pd.Timedelta(days=i + 1)).strftime("%a %d %b"))
    hour = c5.slider("Hour of the day", 0, 23, 19); rain = c6.checkbox("Raining"); fest = c7.checkbox("Festival day")
    fare, idx = estimate_fare(M, rides, cal, zone, veh, dist, dur, day, hour, rain, fest)
    meter = meter_fare(veh, dist, dur); surge = fare / meter
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("💰 Estimated fare", f"Rs {fare:.0f}"); k2.metric("🧾 Fare without surge", f"Rs {meter:.0f}")
    k3.metric("⚡ Surge level", f"{surge:.1f}x"); k4.metric("📈 Demand vs normal", f"{idx:.0%}")
    st.caption("Estimate is for a trip starting in the pickup zone chosen on the left. Busy hours and rain push the fare above the normal meter price.")
    allv = pd.DataFrame({v: [estimate_fare(M, rides, cal, zone, v, dist, dur, day, hour, rain, fest)[0]] for v in VEHICLES}, index=["Estimated fare Rs"]).T
    st.bar_chart(allv)

# ---------- Tab 3: test results ----------
with tab3:
    m = M["metrics"]
    st.write(f"Tested on the last {m['demand']['test_days']} days, which the models never saw during training. WAPE = total absolute error / total rides (lower is better).")
    a, b = st.columns(2)
    a.subheader("Hourly rides per zone")
    a.dataframe(pd.DataFrame({"WAPE": {"Gradient boosting model": m["demand"]["model_WAPE"], "Average of last 4 same weekday-hours": m["demand"]["avg_4_weeks_same_hour_WAPE"],
                                      "Same hour last week": m["demand"]["naive_last_week_WAPE"]}}).style.format("{:.1%}"))
    b.subheader("Fare per trip")
    f = m["fare"]
    b.dataframe(pd.DataFrame({"Average error (Rs)": {"Model": f["model_MAE_rs"], "Plain price meter (no surge)": f["meter_baseline_MAE_rs"]},
                              "Average error %": {"Model": f["model_MAPE"] * 100, "Plain price meter (no surge)": f["meter_baseline_MAPE"] * 100}}).style.format("{:.1f}"))
    img = ROOT / "reports" / "model_check.png"
    if img.exists(): st.image(str(img))
