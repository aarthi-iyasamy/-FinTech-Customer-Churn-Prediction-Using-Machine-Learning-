# FinTech Savings Account Churn Prediction

To Predict whether a savings account customer is likely to churn within the next 90 days.

## Problem statement
Some customers slowly reduce their activity and then stop using the account. Finding them early helps the business retain them.

## Dataset
100,000 customer records with demographics, account, transaction and engagement details. Target: `churn_90d` (1 = churn, 0 = no churn).

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, MySQL, Streamlit

## Project structure
```
savings-churn-prediction/
├── data/          raw and cleaned data (not uploaded)
├── notebooks/     01 to 07
├── models/        saved model
├── outputs/       reports and model results
├── app.py         Streamlit dashboard
├── features.py    feature engineering
├── risk.py        risk levels and retention actions
├── requirements.txt
└── .env.example
```


## Method
- Cleaning: duplicates, text categories, invalid values, missing values, IQR outliers
- EDA: churn rate, customer groups, behaviour, correlation
- Features: ratios, savings feature usage, inactivity flag
- 80:20 stratified split, One-Hot Encoding, StandardScaler
- Models: Logistic Regression, Random Forest, Extra Trees
- Selection by validation PR-AUC, threshold chosen by assumed business cost
- Customers grouped into High, Medium and Low risk

## Results
The data is highly imbalanced: **5% churned** and 95% stayed.

### Model comparison (validation data)

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression (selected) | | | | | |
| Random Forest | | | | | |
| Extra Trees | | | | | |

### Test scores: Logistic Regression, threshold 0.85

| Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 0.14 | 0.34 | 0.20 | 0.74 | 0.18 |

### Confusion matrix (approximate)

| | Predicted stay | Predicted churn |
|---|---|---|
| **Actually stayed** | 18,728 | 272 |
| **Actually churned** | 860 | 140 |

### Key insights
- High risk segment customers churn far more (12.3%) than Low (3.5%).
- Churners average more failed payments (0.9 vs 0.4) and support tickets (1.0 vs 0.5).
- Churners have shorter tenure (27.4 vs 36.9 months).
- Auto-save users churn less (3.8% vs 5.7%).
- Region, employment type and app plan show very little difference.
- Risk levels: 843 High, 1,057 Medium, 98,100 Low.

### Recommendations
- Contact High risk customers first and resolve payment and support problems.
- Encourage auto-save and savings goals, especially for newer customers.
- Test retention offers on a small group before a wider rollout.

### Limitations
- The model currently finds only about 14% of churners.
- The patterns are associations, not proven causes.
- Churn scores use class weighting, so they are not true probabilities.

## Screenshots
<img width="1917" height="902" alt="image" src="https://github.com/user-attachments/assets/63025b73-e7ee-4dbf-a9db-117132fb299a" />
<img width="1885" height="876" alt="image" src="https://github.com/user-attachments/assets/b4991c35-c49a-4b96-9064-82153e866686" />
<img width="1915" height="870" alt="image" src="https://github.com/user-attachments/assets/d1a2bf10-e4c4-44ed-9747-1c90c48cb209" />



## Observations in DETAIL:
1) Churn rate is 5% ( 5.00% of customers churned and 95.00% stayed.)
Since Churn rate is <40 --> The classes are imbalanced, so accuracy alone is not enough to judge a model

2) Observations from Categorical columns: (Using Bar chart)
- region: highest churn is Rural (5.4%), lowest is Metro (4.9%), very little difference.
- employment_type: highest churn is Unemployed (5.3%), lowest is Salaried (4.9%), very little difference.
- app_plan: highest churn is Basic (5.2%), lowest is Premium (4.2%), very little difference.
- **risk_segment: highest churn is High (12.3%), lowest is Low (3.5%), a noticeable difference.**
- has_savings_goal: highest churn is 0 (5.4%), lowest is 1 (4.5%), very little difference.
- auto_save_enabled: highest churn is 0 (5.7%), lowest is 1 (3.8%), very little difference.

3) Observations from Numerical columns: (Using Boxplot)
- age is almost the same for both groups.
- annual_income_inr is almost the same for both groups.
- **Churned customers have 26% lower average account_tenure_months (27.4 vs 36.9).**
- **Churned customers have 7% lower average monthly_transactions (7.2 vs 7.8).**
- monthly_spend_inr is almost the same for both groups.
- average_balance_inr is almost the same for both groups.
- **Churned customers have 148% higher average failed_payments_6m (0.9 vs 0.4).**
- **Churned customers have 80% higher average support_tickets_6m (1.0 vs 0.5).**
- **Churned customers have 17% higher average days_since_last_login (12.9 vs 11.0).**

4) Correlation results: (by using heatmap)
- As failed_payments_6m goes up, churn increases (correlation 0.16).
- As support_tickets_6m goes up, churn increases (correlation 0.12).
- As account_tenure_months goes up, churn decreases (correlation -0.10).
- As auto_save_enabled goes up, churn decreases (correlation -0.04).
- As monthly_transactions goes up, churn decreases (correlation -0.04).
- All correlations with churn are weak, so no single feature can explain churn alone.

5) Conclusions from Model:
- Logistic Regression, Random Forest and Extra Trees were compared. Logistic Regression had the best validation PR-AUC.
- On test data: recall 0.14, precision 0.34, F1 0.20, ROC-AUC 0.74, PR-AUC 0.18.
- At threshold 0.85, the model finds about 14 of every 100 churners.
- The most important features are: account_tenure_months, failed_payments_6m, days_since_last_login, support_tickets_6m, risk_segment_High.

6) Business Insights & Recommendations:
- High risk: 843 customers (0.8%). Call or message within a week, give a personalised offer and check past complaints or failed payments.
- Medium risk: 1,057 customers (1.1%). Send app reminders, suggest a savings goal and auto-save, give small rewards.
- Low risk: 98,100 customers (98.1%). Continue normal engagement and monthly savings tips.
- Largest region group among high risk customers: Tier 2 (29%).
- Largest employment_type group among high risk customers: Salaried (47%).
- Largest app_plan group among high risk customers: Basic (62%).
- Average days_since_last_login: 38.5 for high risk, 11.1 overall.
- Average monthly_transactions: 5.8 for high risk, 7.8 overall.
- Average failed_payments_6m: 2.7 for high risk, 0.4 overall.
- Average support_tickets_6m: 2.4 for high risk, 0.6 overall.

7) Final Conclusions:
- The Logistic Regression model gives every customer a churn score and a risk level.
- The business can contact high risk customers first instead of sending offers to everyone.
- These are patterns in past data, not proven causes, so retention offers should be tested on a small group first.
- The model should be retrained regularly with new data.
