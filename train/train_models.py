import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# -----------------------------------
# Setup paths
# -----------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "healthify_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# -----------------------------------
# Load dataset
# -----------------------------------
print("📊 Loading dataset...")
df = pd.read_csv(DATA_PATH)

# ==================================================
# 1️⃣ Coach Recommendation Model
# ==================================================

print("🤖 Training Coach Model...")

coach_features = [
    "age",
    "weight",
    "workouts_per_week",
    "logins_per_week",
    "missed_days",
    "activity_score"
]

X_coach = df[coach_features]
y_coach = df["success"]

# ⭐ Save feature schema (VERY IMPORTANT)
joblib.dump(
    X_coach.columns,
    os.path.join(MODEL_DIR, "coach_columns.pkl")
)

X_train, X_test, y_train, y_test = train_test_split(
    X_coach, y_coach, test_size=0.2, random_state=42
)

coach_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

coach_model.fit(X_train, y_train)

joblib.dump(
    coach_model,
    os.path.join(MODEL_DIR, "coach_model.pkl")
)

print("✅ Coach model saved")

# ==================================================
# 2️⃣ Churn Prediction Model
# ==================================================

print("📉 Training Churn Model...")

X_churn = df.drop(["success", "churn"], axis=1)

# one-hot encoding
X_churn = pd.get_dummies(X_churn)

# ⭐ Save churn column schema
joblib.dump(
    X_churn.columns,
    os.path.join(MODEL_DIR, "churn_columns.pkl")
)

y_churn = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X_churn, y_churn, test_size=0.2, random_state=42
)

churn_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

churn_model.fit(X_train, y_train)

joblib.dump(
    churn_model,
    os.path.join(MODEL_DIR, "churn_model.pkl")
)

print("✅ Churn model saved")

print("\n🎉 ALL MODELS TRAINED SUCCESSFULLY")
print("📁 Models saved in:", MODEL_DIR)