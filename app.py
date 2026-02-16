import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("asteroid_xgb.pkl")

# ROC-optimized threshold from your training
THRESHOLD = 0.3668  

st.set_page_config(page_title="Asteroid Hazard Predictor", layout="centered")

st.title("☄️ NASA Asteroid Hazard Prediction System")
st.markdown("Enter asteroid parameters to check if it is **dangerous to Earth**.")

st.sidebar.header("🔭 Asteroid Inputs")

# User inputs
absolute_magnitude = st.sidebar.number_input("Absolute Magnitude", value=22.0)
relative_velocity = st.sidebar.number_input("Relative Velocity (km/h)", value=75000.0)
miss_distance = st.sidebar.number_input("Miss Distance (km)", value=5.0e7, format="%.2e")
diameter = st.sidebar.number_input("Estimated Diameter (km)", value=0.3)

size_category = st.sidebar.selectbox(
    "Size Category", 
    [0, 1, 2], 
    format_func=lambda x: ["Small", "Medium", "Large"][x]
)

velocity_category = st.sidebar.selectbox(
    "Velocity Category",
    [0, 1, 2],
    format_func=lambda x: ["Slow", "Moderate", "Fast"][x]
)

risk_score = st.sidebar.number_input("NASA Risk Score", value=0.001)

# Predict button
if st.sidebar.button("🚀 Predict Hazard"):

    new_asteroid = np.array([[ 
        9999999,
        absolute_magnitude,
        relative_velocity,
        miss_distance,
        diameter,
        size_category,
        velocity_category,
        risk_score
    ]])

    hazard_prob = model.predict_proba(new_asteroid)[0][1]

    st.subheader("🧠 AI Prediction")
    st.metric("Hazard Probability", f"{hazard_prob:.3f}")

    if hazard_prob >= THRESHOLD:
        st.error("🚨 HAZARDOUS ASTEROID — POTENTIAL THREAT TO EARTH")
    else:
        st.success("✅ SAFE ASTEROID — No immediate danger")

    st.markdown("---")
    st.write("**Decision Rule:**")
    st.write(f"Hazard if Probability ≥ **{THRESHOLD}** (ROC-Optimized)")

