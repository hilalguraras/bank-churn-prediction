# Bank Customer Churn Prediction

Predicting which bank customers are likely to churn using machine learning, 
with interpretable insights (SHAP) to support data-driven retention strategies.

## Business Problem
Customer churn is a major cost driver for banks. This project builds a machine 
learning model that predicts the probability of a customer leaving the bank, 
enabling proactive retention actions before the customer actually churns.

## Dataset
- 10,000 bank customers with demographic, account, and activity data
- Target variable: `Exited` (1 = churned, 0 = retained)
- Source: [Kaggle - Churn Modelling Dataset](kaggle link)

## Project Workflow
1. Exploratory Data Analysis (EDA)
2. Data Preprocessing & Feature Engineering
3. Handling Class Imbalance with SMOTE
4. Model Building (Logistic Regression, Random Forest, XGBoost)
5. Model Evaluation (ROC-AUC, Precision/Recall, Confusion Matrix)
6. Model Interpretability with SHAP
7. Business Insights & Recommendations

## Results
| Model | ROC-AUC |
|---|---|
| Logistic Regression | 0.777 |
| Random Forest | 0.849 |
| XGBoost | 0.838 |

**Selected model:** Random Forest (best overall discriminative power)

## Key Insights
- Inactive members show significantly higher churn risk
- Customers with only 1 product are more likely to churn than those with 2+
- Churn risk increases notably in the 40-50 age group
- German customers show higher churn rates compared to France and Spain

## Business Recommendations
- Launch re-engagement campaigns for inactive customers
- Cross-sell additional products to single-product customers
- Design age-specific retention strategies for the 40-50 segment
- Investigate regional service quality in Germany

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, XGBoost, SHAP, imbalanced-learn (SMOTE), 
Matplotlib, Seaborn

## How to Run
\`\`\`bash
pip install -r requirements.txt
jupyter notebook notebooks/bank_churn_analysis.ipynb
\`\`\`

## Project Structure
\`\`\`
bank-churn-prediction/
├── data/
├── models/
├── notebooks/
├── requirements.txt
└── README.md
\`\`\`

## Model Performance

![ROC Curve Comparison](images/roc_curve.png)

Random Forest achieved the highest ROC-AUC score (0.849), outperforming both 
Logistic Regression (0.777) and XGBoost (0.838).

## Feature Importance (SHAP)

![SHAP Summary Plot](images/shap_summary.png)

The SHAP summary plot shows that Age, NumOfProducts, and IsActiveMember are the 
most influential features in predicting customer churn.