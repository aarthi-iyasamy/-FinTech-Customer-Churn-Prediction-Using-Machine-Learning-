def add_features(data):
    data = data.copy()
    data["spend_to_income"] = data["monthly_spend_inr"] / (data["annual_income_inr"] / 12 + 1)
    data["balance_to_income"] = data["average_balance_inr"] / (data["annual_income_inr"] + 1)
    data["savings_features_used"] = data["has_savings_goal"] + data["auto_save_enabled"]
    data["inactive_30d"] = (data["days_since_last_login"] > 30).astype(int)
    return data
