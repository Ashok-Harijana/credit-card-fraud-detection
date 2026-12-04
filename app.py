
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("/content/fraud_detection_model.pkl")

st.title("Credit Card Fraud Detection")
st.write("Check whether a transaction is genuine or fraudulent.")

transaction = {}

transaction["Time"] = st.number_input("Transaction Time", min_value=0.0)
transaction["Amount"] = st.number_input("Transaction Amount", min_value=0.0)

st.subheader("Transaction Features")

for i in range(1, 29):
    transaction[f"V{i}"] = st.number_input(f"V{i}", value=0.0)

if st.button("Check Transaction"):
    input_data = pd.DataFrame([transaction])

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error("Fraudulent Transaction Detected!")
    else:
        st.success("Genuine Transaction")

    st.write(f"Fraud Probability: {probability * 100:.2f}%")
