from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier


st.set_page_config(page_title="Loan Approval Dashboard", page_icon=":bar_chart:", layout="wide")


DEFAULT_DATA_PATH = Path("data/data-file.csv")


@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if DEFAULT_DATA_PATH.exists():
        return pd.read_csv(DEFAULT_DATA_PATH)
    return pd.DataFrame()


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    clean = df.copy()
    if "Dependents" in clean.columns:
        clean["Dependents"] = clean["Dependents"].astype(str).str.replace("+", "", regex=False)
        clean["Dependents"] = pd.to_numeric(clean["Dependents"], errors="coerce")

    categorical_cols = ["Gender", "Married", "Self_Employed", "Education", "Property_Area"]
    for col in categorical_cols:
        if col in clean.columns:
            mode_value = clean[col].mode(dropna=True)
            if not mode_value.empty:
                clean[col] = clean[col].fillna(mode_value.iloc[0])

    numeric_fill = ["LoanAmount", "Loan_Amount_Term", "Credit_History", "Dependents"]
    for col in numeric_fill:
        if col in clean.columns:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")
            clean[col] = clean[col].fillna(clean[col].median())

    if "ApplicantIncome" in clean.columns and "CoapplicantIncome" in clean.columns:
        clean["Total_Income"] = clean["ApplicantIncome"] + clean["CoapplicantIncome"]
        clean["Total_Income_Log"] = np.log1p(clean["Total_Income"])

    if "LoanAmount" in clean.columns:
        clean["LoanAmount_Log"] = np.log1p(clean["LoanAmount"])

    return clean


def make_model(model_name: str):
    if model_name == "Logistic Regression":
        return LogisticRegression(max_iter=1200, random_state=42)
    return RandomForestClassifier(
        n_estimators=350,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
    )


def build_pipeline(df: pd.DataFrame, model_name: str):
    target_col = "Loan_Status"
    feature_df = df.drop(columns=[c for c in ["Loan_ID", target_col] if c in df.columns])
    target = df[target_col].map({"Y": 1, "N": 0})

    numeric_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in feature_df.columns if c not in numeric_cols]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )
    model = make_model(model_name)
    pipeline = Pipeline(steps=[("prep", preprocessor), ("model", model)])
    return pipeline, feature_df, target


st.title("Loan Approval Prediction Dashboard")
st.caption("Interactive analysis and prediction dashboard for your loan approval dataset")

uploaded = st.sidebar.file_uploader("Upload a CSV (optional)", type=["csv"])
raw_df = load_data(uploaded)

if raw_df.empty:
    st.error("No dataset found. Place `data-file.csv` at `data/data-file.csv` or upload a CSV from the sidebar.")
    st.stop()

df = preprocess_dataframe(raw_df)

st.sidebar.header("Filters")
status_options = sorted(df["Loan_Status"].dropna().unique().tolist()) if "Loan_Status" in df.columns else []
selected_status = st.sidebar.multiselect("Loan Status", options=status_options, default=status_options)
area_options = sorted(df["Property_Area"].dropna().unique().tolist()) if "Property_Area" in df.columns else []
selected_area = st.sidebar.multiselect("Property Area", options=area_options, default=area_options)

filtered_df = df.copy()
if selected_status and "Loan_Status" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["Loan_Status"].isin(selected_status)]
if selected_area and "Property_Area" in filtered_df.columns:
    filtered_df = filtered_df[filtered_df["Property_Area"].isin(selected_area)]

st.sidebar.markdown("---")
model_name = st.sidebar.selectbox("Model", ["Random Forest", "Logistic Regression"])
test_size = st.sidebar.slider("Test Set Size", min_value=0.15, max_value=0.40, value=0.20, step=0.05)

tab1, tab2, tab3 = st.tabs(["Dataset Overview", "EDA", "Model + Predictor"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(filtered_df):,}")
    c2.metric("Columns", f"{filtered_df.shape[1]:,}")
    approval_rate = (filtered_df["Loan_Status"].eq("Y").mean() * 100) if "Loan_Status" in filtered_df.columns else 0
    c3.metric("Approval Rate", f"{approval_rate:.1f}%")
    c4.metric("Missing Values", int(filtered_df.isna().sum().sum()))

    st.subheader("Data Preview")
    st.dataframe(filtered_df.head(20), use_container_width=True)
    st.download_button(
        "Download Filtered Data",
        filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_loan_data.csv",
        mime="text/csv",
    )

with tab2:
    left, right = st.columns(2)

    with left:
        if "Loan_Status" in filtered_df.columns:
            pie = px.pie(
                filtered_df,
                names="Loan_Status",
                title="Loan Approval Distribution",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            st.plotly_chart(pie, use_container_width=True)

        if "ApplicantIncome" in filtered_df.columns:
            hist = px.histogram(
                filtered_df,
                x="ApplicantIncome",
                nbins=30,
                title="Applicant Income Distribution",
                color_discrete_sequence=["#1f77b4"],
            )
            st.plotly_chart(hist, use_container_width=True)

    with right:
        if {"LoanAmount", "Loan_Status"}.issubset(filtered_df.columns):
            box = px.box(
                filtered_df,
                x="Loan_Status",
                y="LoanAmount",
                color="Loan_Status",
                title="Loan Amount by Approval Status",
                color_discrete_sequence=px.colors.qualitative.Safe,
            )
            st.plotly_chart(box, use_container_width=True)

        if {"Property_Area", "Loan_Status"}.issubset(filtered_df.columns):
            stacked = px.histogram(
                filtered_df,
                x="Property_Area",
                color="Loan_Status",
                barmode="group",
                title="Approval by Property Area",
                color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            st.plotly_chart(stacked, use_container_width=True)

    num_cols = filtered_df.select_dtypes(include=["number"]).columns.tolist()
    if len(num_cols) >= 2:
        corr = filtered_df[num_cols].corr(numeric_only=True)
        heat = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            title="Numeric Correlation Heatmap",
        )
        st.plotly_chart(heat, use_container_width=True)

with tab3:
    if "Loan_Status" not in df.columns:
        st.warning("`Loan_Status` column not found. Prediction training is disabled.")
    else:
        model_pipeline, X, y = build_pipeline(df, model_name)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        model_pipeline.fit(X_train, y_train)
        pred = model_pipeline.predict(X_test)

        metrics_col1, metrics_col2, metrics_col3, metrics_col4, metrics_col5 = st.columns(5)
        metrics_col1.metric("Accuracy", f"{accuracy_score(y_test, pred):.3f}")
        metrics_col2.metric("Precision", f"{precision_score(y_test, pred):.3f}")
        metrics_col3.metric("Recall", f"{recall_score(y_test, pred):.3f}")
        metrics_col4.metric("F1 Score", f"{f1_score(y_test, pred):.3f}")

        if hasattr(model_pipeline.named_steps["model"], "predict_proba"):
            prob = model_pipeline.predict_proba(X_test)[:, 1]
            metrics_col5.metric("ROC-AUC", f"{roc_auc_score(y_test, prob):.3f}")
        else:
            metrics_col5.metric("ROC-AUC", "N/A")

        cm = confusion_matrix(y_test, pred)
        cm_fig = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted No", "Predicted Yes"],
                y=["Actual No", "Actual Yes"],
                text=cm,
                texttemplate="%{text}",
                colorscale="Blues",
            )
        )
        cm_fig.update_layout(title="Confusion Matrix")
        st.plotly_chart(cm_fig, use_container_width=True)

        st.subheader("Try a New Prediction")
        with st.form("predict_form"):
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                gender = st.selectbox("Gender", sorted(df["Gender"].dropna().unique().tolist()))
                married = st.selectbox("Married", sorted(df["Married"].dropna().unique().tolist()))
                dependents = st.number_input("Dependents", min_value=0, max_value=5, value=0, step=1)
            with col_b:
                education = st.selectbox("Education", sorted(df["Education"].dropna().unique().tolist()))
                self_employed = st.selectbox(
                    "Self Employed", sorted(df["Self_Employed"].dropna().unique().tolist())
                )
                credit_history = st.selectbox("Credit History", [1.0, 0.0], index=0)
            with col_c:
                applicant_income = st.number_input("Applicant Income", min_value=0.0, value=5000.0, step=100.0)
                coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0, value=0.0, step=100.0)
                loan_amount = st.number_input("Loan Amount", min_value=1.0, value=130.0, step=1.0)
                loan_term = st.number_input("Loan Amount Term", min_value=12.0, value=360.0, step=12.0)
                property_area = st.selectbox(
                    "Property Area", sorted(df["Property_Area"].dropna().unique().tolist())
                )

            submitted = st.form_submit_button("Predict Loan Approval")

        if submitted:
            sample = pd.DataFrame(
                [
                    {
                        "Gender": gender,
                        "Married": married,
                        "Dependents": dependents,
                        "Education": education,
                        "Self_Employed": self_employed,
                        "ApplicantIncome": applicant_income,
                        "CoapplicantIncome": coapplicant_income,
                        "LoanAmount": loan_amount,
                        "Loan_Amount_Term": loan_term,
                        "Credit_History": credit_history,
                        "Property_Area": property_area,
                    }
                ]
            )
            sample["Total_Income"] = sample["ApplicantIncome"] + sample["CoapplicantIncome"]
            sample["Total_Income_Log"] = np.log1p(sample["Total_Income"])
            sample["LoanAmount_Log"] = np.log1p(sample["LoanAmount"])

            pred_value = model_pipeline.predict(sample)[0]
            pred_prob = (
                model_pipeline.predict_proba(sample)[0][1]
                if hasattr(model_pipeline.named_steps["model"], "predict_proba")
                else np.nan
            )

            status = "Approved" if int(pred_value) == 1 else "Rejected"
            st.success(f"Prediction: {status}")
            if not np.isnan(pred_prob):
                st.info(f"Approval Probability: {pred_prob:.2%}")
