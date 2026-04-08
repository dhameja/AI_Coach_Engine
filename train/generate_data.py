import pandas as pd
import numpy as np
import os

# -----------------------------------
# Setup paths
# -----------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "healthify_data.csv")

os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)

# -----------------------------------
# Generate synthetic Healthify dataset
# -----------------------------------
np.random.seed(42)
n = 500

data = pd.DataFrame({
    "age": np.random.randint(18, 55, n),
    "weight": np.random.randint(50, 100, n),
    "workouts_per_week": np.random.randint(0, 6, n),
    "logins_per_week": np.random.randint(0, 7, n),
    "missed_days": np.random.randint(0, 10, n),
    "goal": np.random.choice(
        ["fat_loss", "muscle_gain", "fitness"], n
    )
})

# -----------------------------------
# Feature Engineering
# -----------------------------------
data["activity_score"] = (
    data["workouts_per_week"] * 2 +
    data["logins_per_week"] -
    data["missed_days"]
)

# Coach success label
data["success"] = (data["activity_score"] > 5).astype(int)

# Churn label
data["churn"] = (
    (data["missed_days"] > 5) &
    (data["logins_per_week"] < 2)
).astype(int)

# -----------------------------------
# Save dataset
# -----------------------------------
data.to_csv(DATA_PATH, index=False)

print("✅ Dataset generated successfully")
print("📁 Saved at:", DATA_PATH)