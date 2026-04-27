import streamlit as st
import numpy as np
import pickle

# Load saved model & scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Title
st.title("🌱 Crop Recommendation System")

st.write("Enter the soil and environmental details:")

# Inputs
N = st.number_input("Nitrogen (N)", min_value=0.0)
P = st.number_input("Phosphorus (P)", min_value=0.0)
K = st.number_input("Potassium (K)", min_value=0.0)
temperature = st.number_input("Temperature (°C)", min_value=0.0)
humidity = st.number_input("Humidity (%)", min_value=0.0)
ph = st.number_input("pH Value", min_value=0.0)
rainfall = st.number_input("Rainfall (mm)", min_value=0.0)

# Prediction
if st.button("Predict Crop"):
    try:
        input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        input_data = scaler.transform(input_data)

        prediction = model.predict(input_data)

        st.success(f"🌾 Recommended Crop: {prediction[0]}")

    except Exception as e:
        st.error("⚠️ Error: Make sure model.pkl and scaler.pkl are in same folder")
        st.text(str(e))
        