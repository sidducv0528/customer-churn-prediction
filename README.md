# Customer Churn Prediction

> Will this customer leave? Predict it, explain why, and save the ones worth saving.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![SQL Server](https://img.shields.io/badge/SQL_Server-T--SQL-red)
![Power BI](https://img.shields.io/badge/Power_BI-Dashboard-yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-Live_App-FF4B4B)
![XGBoost](https://img.shields.io/badge/XGBoost-Best_Model-green)
![Dataset](https://img.shields.io/badge/Customers-7%2C043-lightgrey)

A complete, end-to-end churn project: **SQL Server cleaning + Power BI dashboard, Python machine learning, and a live Streamlit app** that predicts churn for one customer and explains the top reasons.

**Author:** Siddu Varikuppala — [LinkedIn](https://www.linkedin.com/in/siddu-data) · [GitHub](https://github.com/sidducv0528) · [Portfolio](https://siddu-portfolio-eta.vercel.app) · [Kaggle](https://www.kaggle.com/sidduv0528)

---

## Live demo

**Streamlit app:** https://xhtxdtwjjew7mfqbjeg2bu.streamlit.app/

Live on Streamlit Community Cloud from this repo, main file `app.py`, deployed 29 Nov 2026 and verified working.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Try the built-in examples in the sidebar: a risky customer and a loyal customer.

![Dashboard](powerbi/Churn_Dashboard.png)
### Demo screenshots

![Main prediction view](assets/demo/01-main-prediction.png)

![Customer profile sidebar](assets/demo/02-sidebar-profile.png)

![Model insights](assets/demo/03-model-insights.png)

![Compare models](assets/demo/04-compare-models.png)

**Video walkthrough (37 seconds):** [assets/demo/demo-walkthrough.mp4](assets/demo/demo-walkthrough.mp4) — opens the live app, switches the "Risky one" preset (87% churn chance) and the "Loyal one" preset (4% churn chance), then scrolls through the Model insights tab. Recorded 5 Dec 2026 from the live Streamlit app.

---

## The problem

A telecom company loses customers every month. Finding churners *after* they leave is too late. This project finds them *before* they leave, ranks them by risk, and shows why, so the team can act first.

## The data

**Machine learning part — Telco Customer Churn (Kaggle, IBM sample)**

- **7,043 customers, 21 columns**
- Target `Churn`: **Yes 1,869 (26.5%) / No 5,174 (73.5%)**
- Columns: `customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges, Churn`
- Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- Known fix: `TotalCharges` loads as text with blank values. Converted with `pd.to_numeric(errors='coerce')` and handled before modelling. See the notebook for the exact count and choice.

**SQL + Power BI part — a different dataset, kept separate on purpose**

- `sql/` uses **Customer_Data (6,418 customers, 32 columns)**, with `Customer_Status` (Stayed / Churned / Joined), `State`, `Total_Revenue`, `Churn_Category` and `Churn_Reason`.
- That SQL does **not** run on the Telco CSV above. It is a second, real SQL + Power BI workflow in the same repo, clearly labelled in `sql/README.md`. Do not mix the two datasets.

---

## What I built

### 1. SQL Server — exploration, cleaning, views

Database `db_Churn`, staging `stg_Churn`, production `prod_Churn`.

- Profiled key columns as counts and percentages: gender, contract, customer status and revenue share, customers by state
- Counted nulls in every column
- Cleaned with sensible defaults (`ISNULL(Value_Deal, 'None')`, `ISNULL(Multiple_Lines, 'No')`, `ISNULL(Churn_Category, 'Others')`, and more) and loaded the clean data into `prod_Churn`
- Created two views for Power BI: `vw_ChurnData` (Churned + Stayed) and `vw_JoinData` (Joined)

Files: `sql/Customer_Churn_SQL_Queries.sql` (readable SQL) and `sql/Customer_Churn_SQL_Queries.pdf` (the original formatted PDF).

### 2. Power BI — churn dashboard

- Summary dashboard from the SQL views, with churn by contract, tenure, service and payment
- Screenshot: `powerbi/Churn_Dashboard.png`
- Note: no `.pbix` file was in the source folder, so the dashboard is shared here as a screenshot. The SQL views in `sql/` are the exact source for rebuilding it.

### 3. Python — EDA, features, 3 models

Notebook: `notebooks/churn_project.ipynb`

- Stratified 80/20 train-test split, `random_state=42`. Test set untouched until the end.
- Features engineered: `NumServices` (count of add-on services) and `AvgMonthlySpend` (`TotalCharges / tenure`)
- One-hot encoding for categoricals, no label encoding for nominal columns
- No SMOTE. Used class weights instead, so no fake in-between rows.
- A baseline that always predicts No is included, so accuracy is never read alone. Always predicting No already gives 73.5% accuracy.
- Each model tuned the same way: 20 tries, 5-fold cross-validation.

### 4. Streamlit app — predict one customer

File: `app.py`

- Sidebar form: gender, senior citizen, partner, dependents, tenure, contract, payment, paperless billing, monthly charges, phone and internet services
- Output: churn probability gauge, Low / Medium / High risk, Likely to stay / Likely to leave verdict, and top reasons from the XGBoost model
- If `models/churn_model.pkl` cannot be opened (different library version), the app refits XGBoost quickly from the CSV using the saved best parameters in `results/model_info.json`

---

## Results — test data, from `results/model_info.json`

Only numbers from the actual run are used here. No invented metrics.

| Model | CV ROC-AUC | Test ROC-AUC | Precision (churn) | Recall (churn) | F1 (churn) | Test accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.846 | 0.841 | 50.5% | 78.6% | 0.615 | 73.9% |
| Random Forest | 0.848 | 0.845 | 52.7% | 79.9% | 0.635 | 75.7% |
| **XGBoost (best)** | **0.850** | **0.848** | **51.1%** | **81.0%** | **0.627** | **74.4%** |

XGBoost wins on ROC-AUC and recall, the two things that matter most when you want to catch churners. Random Forest is a little better on accuracy and F1. The gap between the three models is small, because the dataset is simple and they all find the same patterns.

**XGBoost confusion matrix, test set (1,409 customers)**

|  | Predicted No | Predicted Yes |
|---|---:|---:|
| **Actual No** | 745 | 290 |
| **Actual Yes** | 71 | 303 |

That is 303 of 374 churners caught, and 71 missed.

![ROC curves](assets/roc_curves.png)
![Model comparison](assets/model_comparison.png)
![Confusion matrix](assets/confusion_matrix.png)
![Feature importance](assets/feature_importance.png)

### Gains and lift — does ranking by risk actually work?

Customers are ranked by predicted churn risk, highest first, then split into 10 equal groups on the test data (1,409 customers, 374 churners, base churn rate 26.5%). The top 10% riskiest customers churn at 76.4%, which is 2.88x the base rate, and hold 28.6% of all churners. Contacting the top 30% finds 66.3% of all churners, so a retention team can reach two-thirds of the people who will leave by talking to less than a third of the customers. Full decile table: `results/gains_lift_deciles.csv`.

![Gains and lift](assets/gains_lift.png)

### What drives churn

See `assets/feature_importance.png` and `assets/eda_contract.png` / `assets/eda_tenure.png` in the app. The clear patterns in EDA are month-to-month contracts and short tenure: new customers leave the most, and long contracts stay longer. The app shows the top reasons for each single customer, so the answer is never just a score.

---

## Project structure

```text
customer-churn-prediction/
├── README.md
├── app.py                          # Streamlit app, main file for deployment
├── requirements.txt
├── .streamlit/config.toml
├── data/
│   └── Telco-Customer-Churn.csv    # 7,043 customers, ML dataset
├── notebooks/
│   └── churn_project.ipynb         # EDA, cleaning, 3 models, comparison
├── sql/
│   ├── Customer_Churn_SQL_Queries.sql   # readable SQL, Customer_Data dataset
│   ├── Customer_Churn_SQL_Queries.pdf   # original formatted PDF
│   └── README.md                   # which dataset the SQL is for
├── powerbi/
│   ├── Churn_Dashboard.png         # dashboard screenshot
│   └── README.md
├── assets/                         # charts used by the notebook and app
│   ├── banner.png
│   ├── confusion_matrix.png
│   ├── eda_contract.png
│   ├── eda_tenure.png
│   ├── feature_importance.png
│   ├── hero_bg.jpg
│   ├── model_comparison.png
│   └── roc_curves.png
│   ├── demo/
│   │   ├── 01-main-prediction.png
│   │   ├── 02-sidebar-profile.png
│   │   ├── 03-model-insights.png
│   │   ├── 04-compare-models.png
│   │   └── demo-walkthrough.mp4
├── models/
│   └── churn_model.pkl             # trained XGBoost model
└── results/
    └── model_info.json             # single source of truth for all metrics above
```

---

## How to run

```bash
# 1. Clone
git clone https://github.com/sidducv0528/customer-churn-prediction.git
cd customer-churn-prediction

# 2. Install
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py

# 4. Or rerun the notebook
# Open notebooks/churn_project.ipynb
# It recreates churn_model.pkl and results/model_info.json
```

SQL Server steps are in `sql/Customer_Churn_SQL_Queries.sql`: create `db_Churn`, load the Customer_Data file into `stg_Churn`, run the cleaning query into `prod_Churn`, then create the two views.

## Tech used

Python, pandas, scikit-learn, XGBoost, Streamlit, Plotly, Matplotlib, SQL Server (T-SQL), Power BI

## Honest limits

- The data is a public sample dataset, not a real company's customers.
- ROC-AUC of about 0.85 is good, not magic. The model still misses some churners and flags some loyal customers.
- The churn probability is a model score, not a perfect probability. Use it to compare and rank customers, not as an exact chance.
- The SQL part and the ML part use different datasets, as labelled above. That is intentional and documented, not a mistake to hide.

---

*Built by Siddu Varikuppala, B.Sc. (Hons) Mathematics, Statistics and Data Science, Hyderabad. Graduating 2027. Target role: Data Analyst.*
