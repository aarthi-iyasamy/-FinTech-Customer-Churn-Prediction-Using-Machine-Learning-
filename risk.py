def risk_level(prob, threshold):
    if prob >= min(threshold + 0.20, 0.90):
        return "High"
    elif prob >= threshold:
        return "Medium"
    return "Low"

ACTIONS = {
    "High": "Call or message within a week, give a personalised offer and check past complaints or failed payments.",
    "Medium": "Send app reminders, suggest a savings goal and auto-save, give small rewards.",
    "Low": "Continue normal engagement and monthly savings tips."
}
