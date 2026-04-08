import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import joblib
from utils.intervention import recommend_intervention

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR,"models")

coach_model = joblib.load(os.path.join(MODEL_PATH,"coach_model.pkl"))
churn_model = joblib.load(os.path.join(MODEL_PATH,"churn_model.pkl"))
churn_cols = joblib.load(os.path.join(MODEL_PATH,"churn_columns.pkl"))

st.title("🏋️ AI Fitness Engagement System")

age = st.slider("Age",18,60,25)
weight = st.slider("Weight",40,120,70)
workouts = st.slider("Workouts/week",0,6,3)
logins = st.slider("Logins/week",0,7,3)
missed = st.slider("Missed Days",0,10,2)
goal = st.selectbox("Goal",["fat_loss","muscle_gain","fitness"])

activity_score = workouts*2 + logins - missed

if st.button("Analyze User"):

    coach_df = pd.DataFrame([{
        "age":age,
        "weight":weight,
        "workouts_per_week":workouts,
        "logins_per_week":logins,
        "missed_days":missed,
        "activity_score":activity_score
    }])

    success_prob = coach_model.predict_proba(coach_df)[0][1]

    churn_df = coach_df.copy()
    churn_df["goal"] = goal

    churn_df = pd.get_dummies(churn_df)
    churn_df = churn_df.reindex(columns=churn_cols,fill_value=0)

    churn_prob = churn_model.predict_proba(churn_df)[0][1]

    st.subheader("Results")
    st.write(f"Coach Success Probability: {round(success_prob*100,2)}%")
    st.write(f"Churn Risk: {round(churn_prob*100,2)}%")

    action = recommend_intervention(churn_prob)
    st.success(action)