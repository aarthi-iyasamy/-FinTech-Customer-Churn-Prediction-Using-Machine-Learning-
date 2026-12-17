from pathlib import Path
import streamlit as st
import pandas as pd
import joblib
from features import add_features
from risk import risk_level, ACTIONS

BASE = Path(__file__).parent

st.set_page_config(page_title="Savings Churn Prediction", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(BASE / "models" / "churn_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "outputs" / "churn_risk_report.csv")


saved = load_model()
data = load_data()

page = st.sidebar.radio("Menu", ["Dashboard", "Predict Churn", "Insights"])

if page == "Dashboard":
    st.title("Customer Churn Prediction Dashboard Using Machine Learning")
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", f"{len(data):,}")
    c2.metric("Churn rate", f"{data['churn_90d'].mean() * 100:.2f}%")
    c3.metric("High risk", f"{(data['risk_level'] == 'High').sum():,}")

    col = st.selectbox("Churn % by", ["region", "employment_type", "app_plan", "risk_segment"])
    st.bar_chart(data.groupby(col)["churn_90d"].mean() * 100)

    st.subheader("Customers by risk level")
    st.bar_chart(data["risk_level"].value_counts())

    level = st.selectbox("Show customers with risk", ["High", "Medium", "Low"])
    st.dataframe(data[data["risk_level"] == level].head(100))

elif page == "Predict Churn":
    st.title("Predict Churn for a Customer")
    left, right = st.columns(2)

    with left:
        age = st.number_input("Age", 18, 100, 30)
        region = st.selectbox("Region", sorted(data["region"].unique()))
        employment = st.selectbox("Employment type", sorted(data["employment_type"].unique()))
        income = st.number_input("Annual income (INR)", min_value=0, value=600000)
        tenure = st.number_input("Account tenure (months)", min_value=0, value=12)
        plan = st.selectbox("App plan", sorted(data["app_plan"].unique()))
        segment = st.selectbox("Risk segment", sorted(data["risk_segment"].unique()))
        goal = st.checkbox("Has savings goal")

    with right:
        txns = st.number_input("Monthly transactions", min_value=0, value=20)
        spend = st.number_input("Monthly spend (INR)", min_value=0, value=15000)
        balance = st.number_input("Average balance (INR)", min_value=0, value=25000)
        failed = st.number_input("Failed payments (6 months)", min_value=0, value=0)
        tickets = st.number_input("Support tickets (6 months)", min_value=0, value=0)
        last_login = st.number_input("Days since last login", min_value=0, value=7)
        autosave = st.checkbox("Auto save enabled")

    if st.button("Predict"):
        row = pd.DataFrame([{
            "age": age, "region": region, "employment_type": employment,
            "annual_income_inr": income, "account_tenure_months": tenure,
            "app_plan": plan, "risk_segment": segment, "monthly_transactions": txns,
            "monthly_spend_inr": spend, "average_balance_inr": balance,
            "failed_payments_6m": failed, "support_tickets_6m": tickets,
            "days_since_last_login": last_login, "has_savings_goal": int(goal),
            "auto_save_enabled": int(autosave)
        }])
        prob = saved["model"].predict_proba(add_features(row))[0, 1]
        level = risk_level(prob, saved["threshold"])

        st.metric("Churn probability", f"{prob * 100:.1f}%")
        if level == "High":
            st.error("High Risk")
        elif level == "Medium":
            st.warning("Medium Risk")
        else:
            st.success("Low Risk")
        st.write(ACTIONS[level])

else:
    st.title("Insights")
    st.subheader("Model comparison (validation data)")
    st.dataframe(pd.read_csv(BASE / "outputs" / "model_comparison.csv"))

    st.subheader("Top factors used by the model")
    imp = pd.read_csv(BASE / "outputs" / "feature_importance.csv").head(10)
    st.bar_chart(imp.set_index("feature"))

    st.subheader("Retention actions")
    for level, action in ACTIONS.items():
        st.write(f"**{level} risk:** {action}")
