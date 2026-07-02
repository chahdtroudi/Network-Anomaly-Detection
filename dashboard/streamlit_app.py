import streamlit as st
import joblib
import pandas as pd

model = joblib.load("../models/model.pkl")
scaler = joblib.load("../models/scaler.pkl")
cols = joblib.load("../models/columns.pkl")

st.title("🛡️ Network Intrusion Detection System")

dur = st.number_input("Duration")
rate = st.number_input("Rate")
sload = st.number_input("Sload")

if st.button("Predict Attack"):
    df = pd.DataFrame([[dur, rate, sload]], columns=["dur","rate","sload"])

    df = pd.get_dummies(df)
    df = df.reindex(columns=cols, fill_value=0)

    X = scaler.transform(df)

    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0][1]

    st.write("Prediction:", "ATTACK" if pred==1 else "NORMAL")
    st.write("Probability:", proba)