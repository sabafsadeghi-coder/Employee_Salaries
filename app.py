"""Interactive dashboard for the Employee Salary Prediction project."""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Employee_Salaries.csv"
MODEL_PATH = ROOT / "linear_regression_model.joblib"
TARGET = "Base_Salary"
COLORS = {"navy": "#172b4d", "teal": "#438f83", "blue": "#6688b8", "sage": "#a6b9a8", "gold": "#c89a56"}
PLOT_TEMPLATE = "plotly_white"

st.set_page_config(page_title="People & Pay | Salary Intelligence", page_icon="P&P", layout="wide", initial_sidebar_state="expanded")


def apply_styles():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root { --ink:#172b4d; --muted:#738096; --line:#e8edf2; --canvas:#f5f7f8; --teal:#438f83; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
    .stApp { background:var(--canvas); }
    [data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
    [data-testid="stSidebar"] > div { padding-top:1.5rem; }
    .block-container { padding-top:2rem; padding-bottom:3rem; max-width:1440px; }
    h1,h2,h3 { font-family:'Manrope',sans-serif; color:var(--ink); letter-spacing:-.035em; }
    h1 { font-size:2rem!important; font-weight:800!important; margin-bottom:.3rem!important; }
    h2 { font-size:1.25rem!important; font-weight:700!important; }
    p, .stCaption { color:var(--muted); }
    [data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding:1.05rem 1.2rem; border-radius:16px; box-shadow:0 3px 12px rgba(23,43,77,.035); }
    [data-testid="stMetricLabel"] { color:#738096; font-size:.82rem; }
    [data-testid="stMetricValue"] { color:var(--ink); font-family:'Manrope',sans-serif; font-weight:700; }
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { background:#fff; border:1px solid var(--line); border-radius:16px; padding:.45rem; }
    .eyebrow { color:var(--teal); font-size:.73rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; margin-bottom:.45rem; }
    .subhead { font-size:1rem; color:#738096; margin:0 0 1.35rem; }
    .hero { background:linear-gradient(115deg,#fff 5%,#eef5f2 100%); border:1px solid #e3ece8; border-radius:22px; padding:2rem 2.2rem; margin:.4rem 0 1.4rem; }
    .hero p { max-width:780px; margin:.4rem 0 0; line-height:1.65; }
    .result-card { background:#eaf4f0; border:1px solid #d5e9e1; border-radius:18px; padding:1.35rem 1.5rem; margin-top:.5rem; }
    .result-label { color:#58796f; text-transform:uppercase; font-size:.75rem; letter-spacing:.1em; font-weight:700; }
    .result-value { color:#1f695b; font-family:'Manrope',sans-serif; font-size:2.2rem; font-weight:800; margin-top:.25rem; }
    hr { border-color:var(--line); }
    </style>
    """, unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading and preparing salary records...")
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH.name}")
    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Expected target column '{TARGET}' was not found.")
    if "Grade" in df.columns:
        df["Grade"] = df["Grade"].fillna(df["Grade"].mode().iloc[0] if not df["Grade"].mode().empty else "Unknown")
    df = df.drop_duplicates().copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    return df


@st.cache_resource(show_spinner="Preparing model evaluation...")
def prepare_models(data_fingerprint):
    # Reproduce the notebook's exact target, feature exclusions, split and preprocessing.
    df = load_data()
    feature_frame = df.drop(columns=[TARGET, "Department_Name"], errors="ignore")
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(feature_frame, y, test_size=.2, random_state=42)
    categorical = X_train.select_dtypes(include=["object", "str", "category"]).columns.tolist()
    train_encoded = pd.get_dummies(X_train, columns=categorical, drop_first=True)
    test_encoded = pd.get_dummies(X_test, columns=categorical, drop_first=True)
    train_encoded, test_encoded = train_encoded.align(test_encoded, join="left", axis=1, fill_value=0)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_encoded)
    test_scaled = scaler.transform(test_encoded)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH.name}")
    saved_linear = joblib.load(MODEL_PATH)
    if not hasattr(saved_linear, "predict") or getattr(saved_linear, "n_features_in_", len(train_encoded.columns)) != len(train_encoded.columns):
        raise ValueError("Saved Linear Regression model does not match the notebook feature matrix.")
    models = {
        "Linear Regression": saved_linear,
        "Ridge Regression": Ridge(alpha=1.0).fit(train_scaled, y_train),
        "Lasso Regression": Lasso(alpha=1.0, max_iter=10000).fit(train_scaled, y_train),
    }
    predictions = {name: estimator.predict(test_scaled) for name, estimator in models.items()}
    metrics = pd.DataFrame([
        {
            "Model": name,
            "R2 Score": r2_score(y_test, predictions[name]),
            "MAE": mean_absolute_error(y_test, predictions[name]),
            "Training Score": estimator.score(train_scaled, y_train),
            "Testing Score": estimator.score(test_scaled, y_test),
        }
        for name, estimator in models.items()
    ])
    return {"X_test": X_test, "y_test": y_test, "predictions": predictions, "models": models,
            "metrics": metrics, "scaler": scaler, "feature_columns": train_encoded.columns.tolist(),
            "categorical": categorical, "train_rows": len(X_train)}


def money(value, decimals=0):
    return f"${value:,.{decimals}f}"


def chart_layout(fig, height=390):
    fig.update_layout(template=PLOT_TEMPLATE, height=height, margin=dict(l=18, r=18, t=35, b=18),
                      paper_bgcolor="white", plot_bgcolor="white", font=dict(family="DM Sans", color="#536178"),
                      title_font=dict(family="Manrope", size=16, color="#172b4d"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    fig.update_xaxes(showgrid=False, linecolor="#e8edf2")
    fig.update_yaxes(gridcolor="#edf0f3", zeroline=False)
    return fig


def filter_controls(df):
    st.sidebar.markdown("### Explore records")
    active = df.copy()
    for column, label in [("Department", "Department"), ("Division", "Division"), ("Gender", "Gender"), ("Grade", "Grade")]:
        if column in df.columns:
            options = sorted(df[column].dropna().astype(str).unique().tolist())
            chosen = st.sidebar.multiselect(label, options, key=f"filter_{column}", placeholder="All values")
            if chosen:
                active = active[active[column].astype(str).isin(chosen)]
    st.sidebar.caption(f"{len(active):,} of {len(df):,} records selected")
    return active


def page_header(kicker, title, description):
    st.markdown(f'<div class="eyebrow">{kicker}</div><h1>{title}</h1><p class="subhead">{description}</p>', unsafe_allow_html=True)


def overview(df):
    st.markdown('<div class="hero"><div class="eyebrow">Workforce intelligence</div><h1>People &amp; Pay</h1><p>Explore public-sector compensation patterns and evaluate a salary prediction model using employee salary records. All figures and charts are calculated from the project dataset.</p></div>', unsafe_allow_html=True)
    st.markdown("#### Dataset snapshot")
    c = st.columns(5)
    c[0].metric("Employee records", f"{len(df):,}")
    c[1].metric("Input features", f"{len(df.drop(columns=[TARGET, 'Department_Name'], errors='ignore').columns):,}")
    c[2].metric("Average base salary", money(df[TARGET].mean()))
    c[3].metric("Median base salary", money(df[TARGET].median()))
    c[4].metric("Departments", f"{df['Department'].nunique():,}" if "Department" in df else "-")
    left, right = st.columns([1.35, 1])
    with left:
        fig = px.histogram(df, x=TARGET, nbins=42, color_discrete_sequence=[COLORS["teal"]], title="Base salary distribution")
        fig.update_traces(marker_line_width=0, opacity=.9)
        st.plotly_chart(chart_layout(fig, 370), width="stretch")
    with right:
        if "Department" in df:
            dept = df.groupby("Department", as_index=False)[TARGET].median().nlargest(12, TARGET).sort_values(TARGET)
            fig = px.bar(dept, x=TARGET, y="Department", orientation="h", title="12 highest median salaries by department", color_discrete_sequence=[COLORS["blue"]], hover_data={TARGET:":$,.0f"})
            st.plotly_chart(chart_layout(fig, 370), width="stretch")
    st.caption("Model inputs exclude Department_Name and Base_Salary, matching the original training notebook.")


def data_analysis(df):
    page_header("Dataset exploration", "Data analysis", "Compare compensation across the employee attributes present in the source data.")
    if df.empty:
        st.warning("No records match the selected filters.")
        return
    c = st.columns(3)
    c[0].metric("Filtered records", f"{len(df):,}")
    c[1].metric("Mean base salary", money(df[TARGET].mean()))
    c[2].metric("Median base salary", money(df[TARGET].median()))
    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(df, x=TARGET, nbins=40, color_discrete_sequence=[COLORS["teal"]], title="Salary distribution")
        st.plotly_chart(chart_layout(fig), width="stretch")
    with col2:
        if "Gender" in df:
            fig = px.box(df, x="Gender", y=TARGET, color="Gender", points=False, title="Base salary by gender", color_discrete_sequence=[COLORS["teal"], COLORS["gold"]])
            st.plotly_chart(chart_layout(fig), width="stretch")
    col1, col2 = st.columns(2)
    with col1:
        if "Grade" in df:
            grade = df.groupby("Grade", as_index=False).agg(Median=(TARGET, "median"), Employees=(TARGET, "size")).sort_values("Median", ascending=False).head(18).sort_values("Median")
            fig = px.bar(grade, x="Median", y="Grade", orientation="h", title="Highest median salaries by grade (top 18)", color_discrete_sequence=[COLORS["blue"]], hover_data=["Employees"])
            st.plotly_chart(chart_layout(fig, 440), width="stretch")
    with col2:
        group_col = "Division" if "Division" in df else "Department"
        groups = df.groupby(group_col, as_index=False).agg(Median=(TARGET, "median"), Employees=(TARGET, "size")).nlargest(15, "Employees").sort_values("Median")
        fig = px.bar(groups, x="Median", y=group_col, orientation="h", title=f"Salary by {group_col.lower()}  |  largest 15 groups", color_discrete_sequence=[COLORS["sage"]], hover_data=["Employees"])
        st.plotly_chart(chart_layout(fig, 440), width="stretch")
    numeric = df.select_dtypes(include=np.number)
    if numeric.shape[1] > 1:
        corr = numeric.corr()
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Numeric feature correlations")
        st.plotly_chart(chart_layout(fig, 430), width="stretch")
    with st.expander("Explore filtered records"):
        query = st.text_input("Search visible records", placeholder="Search department, division, grade...")
        view = df
        if query:
            mask = view.astype(str).apply(lambda col: col.str.contains(query, case=False, na=False)).any(axis=1)
            view = view[mask]
        st.dataframe(view, width="stretch", hide_index=True)


def model_performance(bundle):
    page_header("Evaluation", "Model performance", "Scores use the notebook's 80/20 split (random_state=42), dummy encoding and training-only standard scaling.")
    metrics = bundle["metrics"]
    st.dataframe(metrics.style.format({"R2 Score": "{:.4f}", "MAE": "${:,.0f}", "Training Score": "{:.4f}", "Testing Score": "{:.4f}"}), width="stretch", hide_index=True)
    left, right = st.columns(2)
    with left:
        fig = px.bar(metrics, x="Model", y="R2 Score", color="Model", title="Test-set R2 - higher is better", color_discrete_sequence=[COLORS["teal"], COLORS["blue"], COLORS["gold"]], text_auto=".3f")
        fig.update_yaxes(range=[min(0, metrics["R2 Score"].min()-.05), min(1, metrics["R2 Score"].max()+.08)])
        st.plotly_chart(chart_layout(fig, 370), width="stretch")
    with right:
        fig = px.bar(metrics, x="Model", y="MAE", color="Model", title="Test-set mean absolute error - lower is better", color_discrete_sequence=[COLORS["teal"], COLORS["blue"], COLORS["gold"]], text_auto="$,.0f")
        st.plotly_chart(chart_layout(fig, 370), width="stretch")
    with st.expander("How to read these metrics"):
        st.markdown("**R2** measures how much variation the model explains on the held-out records; values closer to 1 indicate a closer fit. **MAE** is the average absolute difference between predicted and actual base salary, in dollars. Training and testing scores are R2 scores on their respective split. Ridge and Lasso are fitted with the same estimators and alpha values shown in the original notebook; Linear Regression is loaded from the saved project artifact.")


def actual_vs_predicted(bundle):
    page_header("Model diagnostics", "Actual vs predicted", "Inspect held-out salary predictions against the perfect-prediction reference.")
    model_name = st.selectbox("Model", list(bundle["models"].keys()), index=0)
    actual = bundle["y_test"].to_numpy()
    pred = bundle["predictions"][model_name]
    err = pred - actual
    left, right, third = st.columns(3)
    left.metric("Test-set R2", f"{r2_score(actual, pred):.4f}")
    right.metric("Mean absolute error", money(mean_absolute_error(actual, pred)))
    third.metric("Median absolute error", money(np.median(np.abs(err))))
    plot = pd.DataFrame({"Actual salary": actual, "Predicted salary": pred, "Prediction error": err})
    fig = px.scatter(plot, x="Actual salary", y="Predicted salary", color="Prediction error", color_continuous_scale="RdBu_r", opacity=.62, title=f"{model_name}: held-out predictions", hover_data={"Prediction error":":$,.0f"})
    low, high = float(min(actual.min(), pred.min())), float(max(actual.max(), pred.max()))
    fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="Perfect prediction", line=dict(color="#172b4d", dash="dash", width=2)))
    st.plotly_chart(chart_layout(fig, 480), width="stretch")
    fig = px.histogram(plot, x="Prediction error", nbins=42, color_discrete_sequence=[COLORS["blue"]], title="Prediction error distribution (predicted - actual)")
    fig.add_vline(x=0, line_dash="dash", line_color="#172b4d")
    st.plotly_chart(chart_layout(fig, 330), width="stretch")


def salary_prediction(df, bundle):
    page_header("Interactive estimator", "Salary prediction", "Estimate base salary with the saved Linear Regression model and the original notebook preprocessing.")
    st.info("Inputs follow the trained feature set. Department_Name was excluded during training and is not used by this estimator.")
    features = [column for column in df.columns if column not in [TARGET, "Department_Name"]]
    with st.form("prediction_form"):
        values = {}
        cols = st.columns(2)
        for index, feature in enumerate(features):
            container = cols[index % 2]
            series = df[feature]
            if pd.api.types.is_numeric_dtype(series):
                low, high = float(series.min()), float(series.max())
                default = float(series.median())
                values[feature] = container.number_input(feature.replace("_", " "), min_value=low, max_value=high, value=default, step=max((high-low)/100, .01), format="%.2f")
            else:
                choices = sorted(series.dropna().astype(str).unique().tolist())
                values[feature] = container.selectbox(feature.replace("_", " "), choices, index=0)
        submitted = st.form_submit_button("Estimate base salary", type="primary", width="stretch")
    if submitted:
        try:
            raw = pd.DataFrame([{feature: values[feature] for feature in features}])
            encoded = pd.get_dummies(raw, columns=bundle["categorical"], drop_first=True)
            encoded = encoded.reindex(columns=bundle["feature_columns"], fill_value=0)
            scaled = bundle["scaler"].transform(encoded)
            result = float(bundle["models"]["Linear Regression"].predict(scaled)[0])
            st.markdown(f'<div class="result-card"><div class="result-label">Estimated base salary</div><div class="result-value">{money(result, 2)}</div><div style="color:#58796f;margin-top:.25rem">Linear Regression  |  saved project model</div></div>', unsafe_allow_html=True)
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"Could not calculate a prediction from these inputs: {exc}")


def main():
    apply_styles()
    try:
        df = load_data()
        bundle = prepare_models(str(DATA_PATH.stat().st_mtime_ns))
    except Exception as exc:
        st.error(f"The dashboard could not prepare its data or model: {exc}")
        st.stop()
    st.sidebar.markdown("<div style='font-family:Manrope;font-weight:800;font-size:1.2rem;color:#172b4d'>P&P &nbsp; PEOPLE <span style='color:#438f83'>/</span> PAY</div><div style='font-size:.8rem;color:#738096;margin:.35rem 0 1.4rem'>Salary intelligence</div>", unsafe_allow_html=True)
    page = st.sidebar.radio("Navigation", ["Overview", "Data analysis", "Model performance", "Actual vs predicted", "Salary prediction"], label_visibility="collapsed")
    filtered = filter_controls(df) if page in ["Overview", "Data analysis"] else df
    st.sidebar.markdown("---")
    st.sidebar.caption("Employee Salary Prediction  |  Montgomery County public workforce dataset")
    if page == "Overview":
        overview(filtered)
    elif page == "Data analysis":
        data_analysis(filtered)
    elif page == "Model performance":
        model_performance(bundle)
    elif page == "Actual vs predicted":
        actual_vs_predicted(bundle)
    else:
        salary_prediction(df, bundle)


if __name__ == "__main__":
    main()
