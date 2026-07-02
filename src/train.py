import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "UNSW_NB15_training-set.parquet")

df = pd.read_parquet(DATA_PATH)
df = df.drop(columns=["attack_cat"])

X = pd.get_dummies(df.drop(columns=["label"]))
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    eval_metric="logloss"
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]

print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))

os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)

joblib.dump(model, os.path.join(BASE_DIR, "models/model.pkl"))
joblib.dump(scaler, os.path.join(BASE_DIR, "models/scaler.pkl"))
joblib.dump(X.columns, os.path.join(BASE_DIR, "models/columns.pkl"))