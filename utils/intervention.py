def recommend_intervention(churn_prob):

    if churn_prob > 0.7:
        return "High Risk: Assign motivational coach + reduce workout intensity"

    elif churn_prob > 0.4:
        return "Medium Risk: Send reminder notifications"

    else:
        return "Low Risk: Maintain current plan"