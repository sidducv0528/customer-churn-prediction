"""
Customer Churn Predictor - streamlit app (one file)

Run it with:
    streamlit run app.py

It needs these files in the same folder (the notebook creates them):
    churn_model.pkl, model_info.json, Telco-Customer-Churn.csv, assets/
"""
import base64
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb
from xgboost import XGBClassifier

AUTHOR = "Siddu"
N_TRIES = 20
HERE = Path(__file__).parent
ASSETS_DIR = HERE / "assets"

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")

YES_NO_COLS = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
SERVICE_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]
MULTI_COLS = ["MultipleLines", "InternetService"] + SERVICE_COLS + ["Contract", "PaymentMethod"]


# ---------------------------------------------------------------- feature code (same as the notebook)
def build_features(data, columns=None):
    data = data.copy()
    for col in YES_NO_COLS:
        data[col] = (data[col] == "Yes").astype(int)
    data["gender"] = (data["gender"] == "Male").astype(int)
    data["NumServices"] = (data[SERVICE_COLS] == "Yes").sum(axis=1)
    data["AvgMonthlySpend"] = data["TotalCharges"] / data["tenure"].replace(0, 1)
    # drop_first only when training. For 1 customer it would delete the only category it sees
    data = pd.get_dummies(data, columns=MULTI_COLS, drop_first=(columns is None), dtype=int)
    if "Churn" in data.columns:
        data = data.drop(columns=["Churn"])
    if columns is not None:
        data = data.reindex(columns=columns, fill_value=0)
    return data


def refit_model(info):
    """Backup plan: if the .pkl can't be opened (different library version), re-fit XGBoost quickly."""
    df = pd.read_csv(HERE / "data" / "Telco-Customer-Churn.csv").drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    X = build_features(df, columns=info["feature_columns"])
    y = (df["Churn"] == "Yes").astype(int)
    ratio = (y == 0).sum() / (y == 1).sum()
    model = XGBClassifier(scale_pos_weight=ratio, eval_metric="logloss", random_state=42,
                          **info["best_params"]["XGBoost"])
    return model.fit(X, y)


def reason_label(base, c):
    """Readable label with the customer's real value, e.g. 'Contract: Month-to-month'"""
    nice = {"InternetService": "Internet", "PaymentMethod": "Payment", "MultipleLines": "Multiple lines",
            "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
            "DeviceProtection": "Device protection", "TechSupport": "Tech support",
            "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
            "PaperlessBilling": "Paperless billing", "PhoneService": "Phone service",
            "Partner": "Partner", "Dependents": "Dependents", "Contract": "Contract", "gender": "Gender"}
    if base == "tenure":
        return f"Tenure: {c['tenure']} months"
    if base == "MonthlyCharges":
        return f"Monthly charges: ${c['MonthlyCharges']:.0f}"
    if base == "TotalCharges":
        return f"Total charges: ${c['TotalCharges']:,.0f}"
    if base == "AvgMonthlySpend":
        return "Avg monthly spend"
    if base == "NumServices":
        return f"Add-on services: {sum(c[x] == 'Yes' for x in SERVICE_COLS)}"
    if base == "SeniorCitizen":
        return "Senior citizen: " + ("Yes" if c["SeniorCitizen"] else "No")
    return f"{nice.get(base, base)}: {c[base]}"


def predict_one(model, info, customer):
    """returns churn probability + a table with the top reasons (None if model is not xgboost)"""
    cols = info["feature_columns"]
    X = build_features(pd.DataFrame([customer]), columns=cols)
    prob = float(model.predict_proba(X)[0, 1])

    reasons = None
    if isinstance(model, XGBClassifier):
        contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0][:-1]
        # one-hot columns (Contract_One year, Contract_Two year) -> back to 'Contract'
        bases = [c.split("_")[0] if "_" in c else c for c in cols]
        pushes = pd.Series(contribs, index=bases).groupby(level=0).sum()
        reasons = pd.DataFrame({"feature": [reason_label(b, customer) for b in pushes.index],
                                "push": pushes.values})
        reasons = reasons.reindex(reasons["push"].abs().sort_values(ascending=False).index)
        reasons = reasons.head(6).iloc[::-1]
    return prob, reasons


# ---------------------------------------------------------------- loading stuff
@st.cache_resource
def get_model_and_info():
    with open(HERE / "results" / "model_info.json") as f:
        info = json.load(f)
    try:
        model = joblib.load(HERE / "models" / "churn_model.pkl")
    except Exception:
        model = refit_model(info)
    return model, info


@st.cache_resource
def hero_image_b64():
    with open(ASSETS_DIR / "hero_bg.jpg", "rb") as f:
        return base64.b64encode(f.read()).decode()


model, info = get_model_and_info()
results = {r["Model"]: r for r in info["results"]}
best = results[info["best_model"]]


# ---------------------------------------------------------------- styling
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; }}

/* less empty space at the top, hide streamlit menu + footer */
.block-container {{ padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1250px; }}
#MainMenu, footer {{ visibility: hidden; }}

/* hero */
.hero {{
    background: linear-gradient(90deg, rgba(11,15,26,.82) 0%, rgba(11,15,26,.35) 55%, rgba(11,15,26,0) 100%),
                url("data:image/jpeg;base64,{hero_image_b64()}");
    background-size: cover; background-position: center;
    border: 1px solid #26304A; border-radius: 22px;
    padding: 2.6rem 2.6rem 2.2rem 2.6rem; margin-bottom: 1.4rem;
}}
.hero .pill {{
    display: inline-block; background: rgba(124,92,255,.25); color: #CFC4FF;
    border: 1px solid rgba(124,92,255,.6); border-radius: 999px;
    padding: .25rem .85rem; font-size: .8rem; font-weight: 600; letter-spacing: .03em;
}}
.hero h1 {{ font-size: 2.7rem; font-weight: 800; margin: .7rem 0 .3rem 0; line-height: 1.1; color: #fff; }}
.hero h1 span {{ background: linear-gradient(90deg,#9C86FF,#FF5C7A); -webkit-background-clip: text;
                 -webkit-text-fill-color: transparent; }}
.hero p {{ color: #C9CFE0; font-size: 1.05rem; max-width: 560px; margin-bottom: 1.2rem; }}
.chips {{ display: flex; gap: .7rem; flex-wrap: wrap; }}
.chip {{
    background: rgba(19,26,43,.78); border: 1px solid #2B3656; border-radius: 14px;
    padding: .55rem 1rem; backdrop-filter: blur(6px);
}}
.chip b {{ display: block; font-size: 1.25rem; color: #fff; }}
.chip small {{ color: #9AA5BD; font-size: .75rem; }}

/* verdict card */
.verdict {{ text-align: center; padding: .6rem .4rem; }}
.verdict .big {{ font-size: 1.9rem; font-weight: 800; line-height: 1.15; margin: .5rem 0; }}
.verdict .stay {{ color: #2ED8A3; }}
.verdict .leave {{ color: #FF5C7A; }}
.risk {{ display: inline-block; padding: .3rem 1rem; border-radius: 999px; font-weight: 700; font-size: .85rem; }}
.risk.Low {{ background: rgba(46,216,163,.15); color: #2ED8A3; border: 1px solid #2ED8A3; }}
.risk.Medium {{ background: rgba(255,184,77,.15); color: #FFB84D; border: 1px solid #FFB84D; }}
.risk.High {{ background: rgba(255,92,122,.15); color: #FF5C7A; border: 1px solid #FF5C7A; }}
.advice {{ color: #B8C0D4; font-size: .95rem; margin-top: .9rem; }}
.card-title {{ font-weight: 700; font-size: 1.02rem; margin-bottom: .1rem; }}
.small-note {{ color: #7F8AA3; font-size: .78rem; }}

/* sidebar */
section[data-testid="stSidebar"] {{ border-right: 1px solid #1F2940; }}
section[data-testid="stSidebar"] h3 {{ font-size: 1rem; margin-top: .4rem; }}

/* tabs a bit bigger */
button[data-baseweb="tab"] {{ font-size: 1rem; font-weight: 600; }}

/* border containers look like cards */
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 18px; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- example customers
DEFAULTS = {
    "gender": "Female", "senior": "No", "partner": "No", "dependents": "No",
    "tenure": 12, "contract": "Month-to-month", "paperless": "Yes",
    "payment": "Electronic check", "monthly": 70.0,
    "phone": "Yes", "multiple_lines": "No", "internet": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
}

RISKY = {**DEFAULTS, "tenure": 3, "monthly": 89.0, "partner": "No", "dependents": "No"}
LOYAL = {
    **DEFAULTS, "partner": "Yes", "dependents": "Yes", "tenure": 60, "contract": "Two year",
    "paperless": "No", "payment": "Credit card (automatic)", "monthly": 58.0, "internet": "DSL",
    "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "TechSupport": "Yes", "DeviceProtection": "Yes",
}

for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def load_example(example):
    for key, value in example.items():
        st.session_state[key] = value


# ---------------------------------------------------------------- sidebar = customer form
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]
ADDON_LABELS = {"OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
                "DeviceProtection": "Device protection", "TechSupport": "Tech support",
                "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies"}

with st.sidebar:
    st.markdown("## 👤 Customer profile")
    st.caption("Change anything and the prediction updates by itself.")

    b1, b2 = st.columns(2)
    b1.button("⚠️ Risky one", on_click=load_example, args=(RISKY,), use_container_width=True)
    b2.button("💚 Loyal one", on_click=load_example, args=(LOYAL,), use_container_width=True)

    st.markdown("### About them")
    c1, c2 = st.columns(2)
    gender = c1.selectbox("Gender", ["Female", "Male"], key="gender")
    senior = c2.selectbox("Senior citizen", ["No", "Yes"], key="senior")
    c1, c2 = st.columns(2)
    partner = c1.selectbox("Partner", ["No", "Yes"], key="partner")
    dependents = c2.selectbox("Dependents", ["No", "Yes"], key="dependents")

    st.markdown("### Account")
    tenure = st.slider("Tenure (months)", 0, 72, key="tenure")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="contract")
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"],
                           key="payment")
    paperless = st.selectbox("Paperless billing", ["Yes", "No"], key="paperless")
    monthly = st.slider("Monthly charges ($)", 18.0, 120.0, step=0.5, key="monthly")

    st.markdown("### Services")
    phone = st.selectbox("Phone service", ["Yes", "No"], key="phone")
    if phone == "Yes":
        multiple_lines = st.selectbox("Multiple lines", ["No", "Yes"], key="multiple_lines")
    else:
        multiple_lines = "No phone service"

    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"], key="internet")
    addons = {}
    if internet == "No":
        st.caption("No internet -> no add-on services")
        for name in ADDONS:
            addons[name] = "No internet service"
    else:
        for name in ADDONS:
            addons[name] = st.selectbox(ADDON_LABELS[name], ["No", "Yes"], key=name)

    st.markdown("---")
    st.caption(f"Made by {AUTHOR}")


# ---------------------------------------------------------------- predict
customer = {
    "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0, "Partner": partner,
    "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
    "MultipleLines": multiple_lines, "InternetService": internet, **addons,
    "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
    "MonthlyCharges": monthly, "TotalCharges": round(monthly * tenure, 2),
}
prob, reasons = predict_one(model, info, customer)

if prob >= 0.60:
    risk = "High"
elif prob >= 0.35:
    risk = "Medium"
else:
    risk = "Low"
will_leave = prob >= 0.5

# ---------------------------------------------------------------- hero
st.markdown(f"""
<div class="hero">
    <span class="pill">⚡ LIVE DEMO · {info['best_model']}</span>
    <h1>Will this customer <span>leave?</span></h1>
    <p>Fill in a customer profile on the left. The model checks it against
       {info['n_customers']:,} sample telecom customers and tells you the churn chance.</p>
    <div class="chips">
        <div class="chip"><b>{best['ROC-AUC']:.2f}</b><small>ROC-AUC</small></div>
        <div class="chip"><b>{best['Recall (churn)']:.0%}</b><small>churners caught</small></div>
        <div class="chip"><b>{info['n_customers']:,}</b><small>customers</small></div>
        <div class="chip"><b>3</b><small>models compared</small></div>
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- result cards
col_gauge, col_verdict, col_why = st.columns([1.15, 1, 1.35], gap="medium")

risk_color = {"Low": "#2ED8A3", "Medium": "#FFB84D", "High": "#FF5C7A"}[risk]

with col_gauge:
    with st.container(border=True):
        st.markdown('<div class="card-title">Churn chance</div>', unsafe_allow_html=True)
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100,
            number={"suffix": "%", "font": {"size": 46, "color": "#FFFFFF"}, "valueformat": ".0f"},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#5B6580", "tickfont": {"color": "#8B95A9"}},
                "bar": {"color": risk_color, "thickness": 0.28},
                "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
                "steps": [{"range": [0, 35], "color": "rgba(46,216,163,.16)"},
                          {"range": [35, 60], "color": "rgba(255,184,77,.16)"},
                          {"range": [60, 100], "color": "rgba(255,92,122,.16)"}],
            }))
        fig.update_layout(height=250, margin=dict(l=25, r=25, t=25, b=5),
                          paper_bgcolor="rgba(0,0,0,0)", font={"color": "#E8ECF4"})
        st.plotly_chart(fig)

with col_verdict:
    with st.container(border=True):
        st.markdown('<div class="card-title">Verdict</div>', unsafe_allow_html=True)
        if will_leave:
            verdict = '<div class="big leave">Likely to leave 😟</div>'
            advice = ("Worth reaching out now. A discount, a longer-contract offer or free "
                      "tech support could keep this customer.")
        else:
            verdict = '<div class="big stay">Likely to stay 😊</div>'
            advice = ("Looks safe for now. Keep the service good and maybe offer a "
                      "small loyalty reward.")
        st.markdown(f"""
        <div class="verdict">
            {verdict}
            <span class="risk {risk}">{risk} risk</span>
            <div class="advice">{advice}</div>
        </div>
        """, unsafe_allow_html=True)

with col_why:
    with st.container(border=True):
        st.markdown('<div class="card-title">Why? (top reasons)</div>', unsafe_allow_html=True)
        if reasons is not None:
            colors = ["#FF5C7A" if v > 0 else "#2ED8A3" for v in reasons["push"]]
            fig2 = go.Figure(go.Bar(x=reasons["push"], y=reasons["feature"], orientation="h",
                                    marker_color=colors,
                                    hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
            fig2.update_layout(
                height=250, margin=dict(l=5, r=10, t=10, b=30),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font={"color": "#E8ECF4", "size": 12},
                xaxis={"title": "← keeps them  |  makes them leave →", "zeroline": True,
                       "zerolinecolor": "#5B6580", "gridcolor": "#1F2940", "showticklabels": False},
                yaxis={"gridcolor": "rgba(0,0,0,0)"})
            st.plotly_chart(fig2)
        else:
            st.caption("Reasons chart only works for the XGBoost model.")

st.markdown(
    f'<div class="small-note">Note: the model is set up to catch as many churners as possible, '
    f'so the % runs a bit higher than real life (about {info["churn_rate"]:.0%} of customers churn). '
    f'Use it to compare customers, not as an exact probability.</div>',
    unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------- tabs
tab_insights, tab_battle, tab_about = st.tabs(["Model insights", "Compare models", "About this project"])

with tab_insights:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ROC-AUC", f"{best['ROC-AUC']:.3f}")
    m2.metric("Recall (churners caught)", f"{best['Recall (churn)']:.1%}")
    m3.metric("Precision", f"{best['Precision (churn)']:.1%}")
    m4.metric("Accuracy", f"{best['Test Acc']:.1%}", help="Always guessing 'stays' already gives 73.5%, so accuracy alone is not very useful here.")

    left, right = st.columns(2)
    with left:
        st.markdown("##### What matters most")
        st.image(str(ASSETS_DIR / "feature_importance.png"))
    with right:
        st.markdown("##### Confusion matrix (test data)")
        st.image(str(ASSETS_DIR / "confusion_matrix.png"))

    left, right = st.columns(2)
    with left:
        st.markdown("##### Contract type vs churn")
        st.image(str(ASSETS_DIR / "eda_contract.png"))
    with right:
        st.markdown("##### New customers leave the most")
        st.image(str(ASSETS_DIR / "eda_tenure.png"))

    st.markdown("##### Gains and lift: does ranking by risk actually work?")
    st.markdown(
        "Customers are ranked by predicted churn risk, highest first, then split into 10 equal groups "
        "on the test data (1,409 customers, 374 churners, base churn rate 26.5%). "
        "The top 10% riskiest customers churn at 76.4%, which is 2.88x the base rate, and hold 28.6% of all churners. "
        "Contacting the top 30% finds 66.3% of all churners, so a retention team can reach two-thirds of the people "
        "who will leave by talking to less than a third of the customers.")
    st.image(str(ASSETS_DIR / "gains_lift.png"))
    gains_path = HERE / "results" / "gains_lift_deciles.csv"
    if gains_path.exists():
        gains = pd.read_csv(gains_path)
        st.dataframe(gains, height=380, use_container_width=True)
    st.caption("Gains and lift are computed on the held-out test set, same 80/20 split (random_state 42) as the other metrics.")

with tab_battle:
    st.markdown("I tuned **Logistic Regression, Random Forest and XGBoost** the same way "
                f"(same search, same {N_TRIES} tries each, 5-fold cross validation) "
                "and picked the winner using the training data only.")

    table = pd.DataFrame(info["results"]).set_index("Model")
    table["CV ROC-AUC"] = pd.Series(info["cv_roc_auc"])
    table = table[["CV ROC-AUC", "ROC-AUC", "Recall (churn)", "Precision (churn)", "F1 (churn)", "Test Acc", "Train Acc"]]
    st.dataframe(table.round(3).style.highlight_max(axis=0, color="#3B2F7A",
                                                    subset=table.columns), height=210)

    left, right = st.columns(2)
    with left:
        st.image(str(ASSETS_DIR / "model_comparison.png"))
    with right:
        st.image(str(ASSETS_DIR / "roc_curves.png"))

    st.info(
        f"**{info['best_model']} won** on ROC-AUC and recall (the two things that matter most when "
        "you want to catch churners). Random Forest is a tiny bit better on accuracy and F1. "
        "The gap between the 3 models is small, because this dataset is simple and "
        "they all find the same patterns.")

with tab_about:
    a, b = st.columns(2)
    with a:
        st.markdown(f"""
### Why I built this

I am Siddu, a final year student in Hyderabad, learning data science and looking for my first Data Analyst role. I wanted one project a recruiter can actually try, not just read in a notebook. Churn felt right for that, because it is a real business problem. A company loses money every time a customer leaves, so finding those customers early matters.

I used the Telco data from Kaggle, {info['n_customers']:,} customers and 21 columns. First I cleaned it in SQL Server, then built the dashboard in Power BI, and then trained the models in Python. The full steps are in the notebook in the GitHub repo.

### What I learned

Accuracy alone does not tell the truth here. If I just guess that no one leaves, I still get 73.5 percent right, because most customers stay. So I had to look at recall and ROC-AUC, and add a baseline that always says No, just to know what I was beating.

I also dropped SMOTE in the end. It was making fake rows in between real customers, and that did not feel right. Class weights worked better for me. TotalCharges was another small headache, it came in as text with some blanks, so I had to convert it before I could use it.
""")
    with b:
        st.markdown("""
### What is inside

SQL Server for cleaning, Power BI for the dashboard, and Python for the models. I tried Logistic Regression, Random Forest and XGBoost, tuned each one the same way, and XGBoost came out best on ROC-AUC and recall.

I built this app so you can change one customer and see the answer change. Try the Risky one and the Loyal one in the sidebar, that shows the difference fast.

### What I would do next

I want to add a proper retention list next, the top 100 customers to save first, ranked by risk and monthly charges. I would also like to try a SHAP chart so the reasons are clearer, and test the model on new data to see if it holds up.

One honest note. This is sample data from Kaggle, not a real company's customers. So treat the percent as a guide, not a guarantee. It will still miss some churners.
""")
        st.caption("Dataset: IBM Telco Customer Churn, Kaggle sample data. Built by Siddu Varikuppala, Hyderabad.")
