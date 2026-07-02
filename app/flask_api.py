from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("../models/model.pkl")
scaler = joblib.load("../models/scaler.pkl")
cols = joblib.load("../models/columns.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    df = pd.DataFrame([data])

    df = pd.get_dummies(df)
    df = df.reindex(columns=cols, fill_value=0)

    X = scaler.transform(df)
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0][1]

    return jsonify({
        "prediction": int(pred),
        "probability": float(proba)
    })

if __name__ == "__main__":
    app.run(debug=True)