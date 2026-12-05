"""
Hospital Billing Amount Predictor
ECON 3916 Final Project — Streamlit Dashboard
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

st.set_page_config(
    page_title="Hospital Billing Predictor",
    page_icon="🏥",
    layout="wide",
)

@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    feature_cols = joblib.load("feature_cols.pkl")
    return model, feature_cols

model, feature_cols = load_model()

# Cross-validation RMSE from training (hardcoded from notebook output)
CV_RMSE_MEAN = 14231   
CV_RMSE_STD  = 63      
PI_MULTIPLIER = 1.96   # ~95% prediction interval

# Sidebar- user inputs
st.sidebar.header("🔧 Patient Admission Details")

age = st.sidebar.slider("Patient Age", min_value=13, max_value=89, value=45, step=1)
los = st.sidebar.slider("Length of Stay (days)", min_value=1, max_value=30, value=7, step=1)

condition = st.sidebar.selectbox(
    "Medical Condition",
    ["arthritis", "asthma", "cancer", "diabetes", "hypertension", "obesity"],
    index=2,
)
insurance = st.sidebar.selectbox(
    "Insurance Provider",
    ["aetna", "blue cross", "cigna", "medicare", "medicaid", "united healthcare"],
    index=3,
)
admission = st.sidebar.selectbox(
    "Admission Type",
    ["elective", "emergency", "urgent"],
    index=1,
)
gender = st.sidebar.selectbox("Gender", ["female", "male"], index=0)
blood_type = st.sidebar.selectbox(
    "Blood Type",
    ["a+", "a-", "ab+", "ab-", "b+", "b-", "o+", "o-"],
    index=0,
)
medication = st.sidebar.selectbox(
    "Primary Medication",
    ["aspirin", "ibuprofen", "lipitor", "paracetamol", "penicillin"],
    index=0,
)
test_results = st.sidebar.selectbox(
    "Test Results",
    ["abnormal", "inconclusive", "normal"],
    index=2,
)

# Build feature row
def build_input_df(age, los, gender, blood_type, condition, insurance,
                   admission, medication, test_results, feature_cols):
    row = {
        "Age": age,
        "Length of Stay": los,
        f"Gender_{gender}": 1,
        f"Blood Type_{blood_type}": 1,
        f"Medical Condition_{condition}": 1,
        f"Insurance Provider_{insurance}": 1,
        f"Admission Type_{admission}": 1,
        f"Medication_{medication}": 1,
        f"Test Results_{test_results}": 1,
    }
    return pd.DataFrame([row]).reindex(columns=feature_cols, fill_value=0)

input_df = build_input_df(
    age, los, gender, blood_type, condition, insurance,
    admission, medication, test_results, feature_cols
)

point_est = model.predict(input_df)[0]
pi_low  = max(0, point_est - PI_MULTIPLIER * CV_RMSE_MEAN)
pi_high = point_est + PI_MULTIPLIER * CV_RMSE_MEAN

# Main panel
st.title("🏥 Hospital Billing Amount Predictor")
st.markdown(
    """
    **ECON 3916 Final Project** | Random Forest regression trained on a 55,500-record
    synthetic healthcare dataset from Kaggle.
    Adjust the controls in the sidebar to simulate different patient admission scenarios.
    """
)
st.divider()

# KPI Metrics
col1, col2, col3 = st.columns(3)
col1.metric("💰 Predicted Billing Amount", f"${point_est:,.0f}")
col2.metric("📉 95% PI Lower Bound", f"${pi_low:,.0f}")
col3.metric("📈 95% PI Upper Bound", f"${pi_high:,.0f}")

st.caption(
    f"Prediction interval = point estimate ± 1.96 × CV-RMSE (${CV_RMSE_MEAN:,} ± ${CV_RMSE_STD:,}). "
    "**Important limitation:** This model was trained on synthetic data where billing was generated "
    "randomly — R² ≈ 0.001. The intervals are wide by design. Retrain on real claims data for "
    "actionable predictions."
)

st.divider()

# Billing visualization with prediction marked (interactive)
st.subheader("📊 Predicted Amount vs. Population Distribution")

@st.cache_data
def load_population():
    df = pd.read_csv("data/healthcare_dataset.csv")
    return df["Billing Amount"].values

pop = load_population()

fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(pop, bins=60, color="#4a90d9", alpha=0.7, edgecolor="white", linewidth=0.3)
ax.axvline(point_est, color="#e74c3c", linewidth=2.5, label=f"Prediction: ${point_est:,.0f}")
ax.axvspan(pi_low, pi_high, alpha=0.15, color="#e74c3c", label="95% Prediction Interval")
ax.set_xlabel("Billing Amount ($)", fontsize=11)
ax.set_ylabel("Count", fontsize=11)
ax.set_title("Population Billing Distribution with Your Prediction", fontsize=13)
ax.legend(fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${int(x):,}"))
st.pyplot(fig, use_container_width=True)
plt.close()

# Scenario comparison chart
st.subheader("🔀 Scenario Comparison — Admission Type")

scenarios = {}
for adm_type in ["elective", "emergency", "urgent"]:
    idf = build_input_df(age, los, gender, blood_type, condition, insurance,
                         adm_type, medication, test_results, feature_cols)
    scenarios[adm_type.capitalize()] = model.predict(idf)[0]

fig2, ax2 = plt.subplots(figsize=(7, 3.5))
colors = ["#2ecc71" if k != admission.capitalize() else "#e74c3c"
          for k in scenarios]
bars = ax2.barh(list(scenarios.keys()), list(scenarios.values()),
                color=colors, edgecolor="white")
ax2.set_xlabel("Predicted Billing Amount ($)")
ax2.set_title(f"Billing by Admission Type\n(all other inputs fixed — red = your selection)")
ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${int(x):,}"))
for bar, val in zip(bars, scenarios.values()):
    ax2.text(bar.get_width() + 200, bar.get_y() + bar.get_height() / 2,
             f"${val:,.0f}", va="center", fontsize=10)
st.pyplot(fig2, use_container_width=True)
plt.close()

# Feature importance
st.subheader("Top Feature Importances")

importances = pd.Series(model.feature_importances_, index=feature_cols)
top15 = importances.sort_values(ascending=True).tail(15)

fig3, ax3 = plt.subplots(figsize=(8, 5))
top15.plot(kind="barh", ax=ax3, color="#4a90d9")
ax3.set_xlabel("Gini Importance")
ax3.set_title("Top 15 Features — Random Forest\n(Predictive importance only — does not imply causation)")
ax3.text(0.98, 0.02,
         "Predictive importance only.\nDoes not imply causal effect.",
         transform=ax3.transAxes, fontsize=8, ha="right", va="bottom",
         style="italic", color="#c0392b",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="#fdedec", edgecolor="#e74c3c"))
st.pyplot(fig3, use_container_width=True)
plt.close()

# Model performance summary 
st.divider()
st.subheader("Model Performance Summary")

perf = pd.DataFrame({
    "Model": ["Linear Regression (baseline)", "Random Forest (selected)"],
    "Test RMSE ($)": ["14,111", "14,096"],
    "Test MAE ($)": ["12,244", "12,215"],
    "Test R²": ["-0.0010", "0.0011"],
    "CV RMSE ($)": ["14,163 ± 57", "14,231 ± 63"],
})
st.dataframe(perf, use_container_width=True, hide_index=True)

st.info(
    "**Interpretation:** Both models perform near the null baseline (predicting the mean), "
    "consistent with the synthetic dataset where billing amounts were generated independently "
    "of patient features. The Random Forest is retained as the deployed model because it "
    "would learn non-linear patterns in real claims data."
)

# Footer
st.divider()
st.caption(
    "Data: Healthcare Dataset (synthetic) — Kaggle / prasad22 | "
    "Model: scikit-learn RandomForestRegressor | "
    "ECON 3916 Final Project"
)
