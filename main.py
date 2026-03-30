import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("churn_model.pkl")

st.title("Customer Churn Prediction App")

st.write("Enter customer details:")

# Inputs
age = st.number_input("Age", min_value=18, max_value=100, value=30)
tenure = st.number_input("Tenure (months)", min_value=0, max_value=60, value=12)
gender = st.selectbox("Gender", ["Male", "Female"])

# Convert gender
sex = 1 if gender == "Male" else 0

# Prediction button
if st.button("Predict"):
    input_data = np.array([[age, tenure, sex]])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][prediction]

    if prediction == 1:
        st.error(f"Customer will CHURN\nProbability: {probability:.2f}")
    else:
        st.success(f"Customer will NOT churn\nProbability: {probability:.2f}")