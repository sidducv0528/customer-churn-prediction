# SQL — Customer Churn Analysis

SQL Server (T-SQL) queries for exploration, cleaning, and Power BI views.

**Files**
- `Customer_Churn_SQL_Queries.sql` — the same queries as readable SQL, copy and run it
- `Customer_Churn_SQL_Queries.pdf` — the original formatted PDF

**Database:** `db_Churn` · Staging: `stg_Churn` · Production: `prod_Churn`

## Which dataset?

This SQL is for the **Customer_Data dataset: 6,418 customers, 32 columns**, with `Customer_Status` (Stayed / Churned / Joined), `State`, `Total_Revenue`, `Churn_Category` and `Churn_Reason`.

It does **not** run on the Telco dataset in `data/` (7,043 customers, 21 columns, `Churn` Yes/No). That Telco dataset is used for the Python ML part of this repo.

## What the SQL does

1. **Explore** — gender, contract, customer status and revenue share, customers by state, as counts and percentages
2. **Check nulls** — missing-value count for every column in `stg_Churn`
3. **Clean and load** — replace missing values with sensible defaults (`'None'`, `'No'`, `'Others'`) into `prod_Churn`
4. **Views for Power BI** — `vw_ChurnData` (Churned + Stayed) and `vw_JoinData` (Joined)
