import joblib
import pandas as pd

model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")
cols = joblib.load("models/columns.pkl")

def predict(sample_df):
    sample_df = pd.get_dummies(sample_df)
    sample_df = sample_df.reindex(columns=cols, fill_value=0)

    X = scaler.transform(sample_df)
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]

    return pred, proba