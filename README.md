# 🛡️ Network Intrusion Detection System (IDS)

Machine Learning project for detecting network anomalies using UNSW-NB15 dataset.

## 🚀 Features
- Data preprocessing
- Feature engineering
- XGBoost classification model
- Real-time prediction API (Flask)
- Dashboard (Streamlit)
- Model explainability (SHAP)

## 📊 Performance
- ROC-AUC: 0.99
- Accuracy: 95%

## ⚙️ Tech Stack
Python, Scikit-learn, XGBoost, Flask, Streamlit

## ▶️ Run

### Training
python src/train.py

### API
python app/flask_api.py

### Dashboard
streamlit run dashboard/streamlit_app.py