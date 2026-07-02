import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# =========================
# 1. PATH CORRECT (IMPORTANT)
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "UNSW_NB15_training-set.parquet")

print("Loading data from:", DATA_PATH)

# =========================
# 2. LOAD DATA
# =========================
df = pd.read_parquet(DATA_PATH)

# =========================
# 3. CLEAN DATA
# =========================
df = df.drop(columns=["attack_cat"])

X = df.drop(columns=["label"])
y = df["label"]

X = pd.get_dummies(X, drop_first=True)

# =========================
# 4. SPLIT DATA
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 5. SCALING
# =========================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================
# 6. MODEL (OPTIMIZED)
# =========================
model = RandomForestClassifier(
    n_estimators=700,
    max_depth=25,
    min_samples_split=4,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# 7. PREDICTION
# =========================
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# =========================
# 8. EVALUATION
# =========================
print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))

print("\n=== CONFUSION MATRIX ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== ROC AUC ===")
print(roc_auc_score(y_test, y_proba))

# =========================
# 9. SAVE MODEL
# =========================
os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)

joblib.dump(model, os.path.join(BASE_DIR, "models", "model.pkl"))
joblib.dump(scaler, os.path.join(BASE_DIR, "models", "scaler.pkl"))
joblib.dump(X.columns, os.path.join(BASE_DIR, "models", "columns.pkl"))

print("\nMODEL SAVED SUCCESSFULLY ✔")