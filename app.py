"""Interactive Streamlit dashboard for an educational diabetes prediction demo."""

from html import escape
from pathlib import Path
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from model import ModelBundle, load_dataset, train_model


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "diabetes.csv"

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="💙",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
      :root { --navy:#12345b; --blue:#2878c7; --pale:#eef6ff; --line:#dce8f4; }
      html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
      .stApp { background:linear-gradient(180deg,#f7fbff 0%,#ffffff 48%); color:#26384d; }
      h1,h2,h3 { color:var(--navy); font-family:'Manrope',sans-serif; }
      [data-testid="stSidebar"] { background:#f0f7ff; border-right:1px solid var(--line); }
      [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2 { color:var(--navy); }
      div[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding:18px 20px; border-radius:16px; box-shadow:0 6px 22px rgba(27,79,128,.05); }
      div[data-testid="stMetricLabel"] { color:#526a83; }
      .hero { padding:30px 34px; border:1px solid #d6e8fb; border-radius:22px; background:linear-gradient(120deg,#eaf5ff,#f9fcff 70%); margin:8px 0 24px; }
      .hero h1 { margin:0 0 10px; font-size:2.25rem; }
      .hero p { color:#49637e; font-size:1.04rem; margin:0; max-width:860px; line-height:1.65; }
      .info-card,.result-card { padding:20px 22px; border:1px solid var(--line); border-radius:16px; background:#fff; box-shadow:0 5px 20px rgba(27,79,128,.045); height:100%; }
      .result-card { border-left:5px solid var(--blue); }
      .result-label { color:#58718b; font-size:.9rem; margin-bottom:5px; }
      .result-value { color:var(--navy); font-family:'Manrope',sans-serif; font-size:1.5rem; font-weight:800; }
      .medical-note { padding:14px 17px; background:#fff8e9; border:1px solid #f3dfb2; border-radius:12px; color:#674d16; line-height:1.55; }
      .stButton > button { border-radius:12px; font-weight:700; padding:.65rem 1.35rem; }
      .stButton > button[kind="primary"] { background:#1f6fb6; border-color:#1f6fb6; }
      .section-kicker { color:#2878c7; font-weight:700; letter-spacing:.08em; text-transform:uppercase; font-size:.77rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_dataset(path: str, modified_time: float) -> pd.DataFrame:
    del modified_time
    return load_dataset(path)


@st.cache_resource(show_spinner="Training Logistic Regression model...")
def get_model(path: str, modified_time: float) -> ModelBundle:
    del modified_time
    return train_model(load_dataset(path))


def show_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><div class="section-kicker">Diabetes Prediction · Classification</div>'
        f"<h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def format_class(value: object, target_column: str) -> str:
    if str(target_column).strip().lower() == "outcome":
        try:
            if float(value) == 1:
                return "Diabetes present in dataset"
            if float(value) == 0:
                return "Diabetes absent in dataset"
        except (TypeError, ValueError):
            pass
    return f"Predicted class: {value}"


def home_page(data: pd.DataFrame, model: ModelBundle) -> None:
    show_hero(
        "Diabetes Prediction System",
        "An educational machine-learning dashboard that demonstrates how patient measurements "
        "can be used to explore diabetes classification.",
    )
    st.markdown(
        "Diabetes is a chronic health condition that affects how the body regulates blood "
        "glucose. This project uses a Logistic Regression classifier trained on the provided "
        "dataset to illustrate a basic classification workflow."
    )
    st.markdown(
        '<div class="medical-note"><strong>Important:</strong> Predictions are educational '
        'estimates, not medical diagnoses. They must not be used to make health decisions. '
        'Consult a qualified healthcare professional for medical interpretation.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    cards = st.columns(3)
    cards[0].metric("Dataset records", f"{len(data):,}")
    cards[1].metric("Input features", len(model.feature_columns))
    cards[2].metric("Test accuracy", f"{model.accuracy:.1%}")
    st.subheader("About this dataset")
    st.write(
        f"The loaded CSV contains **{len(data):,} records** and **{len(model.feature_columns)} "
        f"usable input features**. The target column is **{model.target_column}**. "
        "Missing input values are imputed during training."
    )
    if model.dropped_empty_features:
        st.info(
            "These entirely empty columns were excluded from model training: "
            + ", ".join(model.dropped_empty_features)
        )
    with st.expander("Preview the first five records"):
        st.dataframe(data.head(), width="stretch", hide_index=True)


def prediction_page(data: pd.DataFrame, model: ModelBundle) -> None:
    show_hero(
        "Diabetes Prediction",
        "Enter the patient measurements below to receive an estimate from the trained model.",
    )
    st.markdown(
        '<div class="medical-note"><strong>Educational use only:</strong> This estimate is '
        'not a medical diagnosis or a substitute for professional care. Consult a qualified '
        'healthcare professional for interpretation.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    with st.form("prediction_form"):
        st.subheader("Patient information")
        input_values: dict[str, object] = {}
        columns = st.columns(2)
        for index, feature in enumerate(model.feature_columns):
            column_data = data[feature]
            with columns[index % 2]:
                if pd.api.types.is_numeric_dtype(column_data):
                    numeric_values = pd.to_numeric(column_data, errors="coerce").dropna()
                    default = float(numeric_values.median()) if not numeric_values.empty else 0.0
                    is_integer = pd.api.types.is_integer_dtype(column_data)
                    input_values[feature] = st.number_input(
                        feature.replace("_", " "),
                        value=default,
                        step=1.0 if is_integer else 0.1,
                        format="%.2f" if not is_integer else "%.0f",
                        key=f"input_{feature}",
                    )
                else:
                    options = (
                        column_data.dropna().astype(str).value_counts().index.tolist()
                    )
                    if not options:
                        st.error(f"No valid choices are available for {feature}.")
                        continue
                    input_values[feature] = st.selectbox(
                        feature.replace("_", " "),
                        options=options,
                        key=f"input_{feature}",
                    )
        submitted = st.form_submit_button("Predict", type="primary", width="stretch")

    if submitted:
        try:
            patient = pd.DataFrame(
                [{feature: input_values[feature] for feature in model.feature_columns}]
            )
            result = model.pipeline.predict(patient)[0]
            probabilities = model.pipeline.predict_proba(patient)[0]
            class_index = list(model.classes).index(result)
            positive_index = next(
                (
                    index for index, value in enumerate(model.classes)
                    if str(value) == "1"
                ),
                1,
            )
            result_label = escape(format_class(result, model.target_column))
            st.subheader("Prediction result")
            result_columns = st.columns(2)
            result_columns[0].markdown(
                f'<div class="result-card"><div class="result-label">Model estimate</div>'
                f'<div class="result-value">{result_label}</div></div>',
                unsafe_allow_html=True,
            )
            result_columns[1].markdown(
                f'<div class="result-card"><div class="result-label">Estimated probability '
                f'of predicted class</div><div class="result-value">{probabilities[class_index]:.1%}'
                f'</div></div>',
                unsafe_allow_html=True,
            )
            if str(model.target_column).strip().lower() == "outcome":
                st.caption(
                    f"Estimated probability for Outcome = 1: {probabilities[positive_index]:.1%}"
                )
            st.caption(
                "Probabilities reflect this model and dataset only; they are not a clinical "
                "risk assessment."
            )
            st.markdown(
                '<div class="medical-note">Please discuss health concerns and these results '
                'with a qualified healthcare professional.</div>',
                unsafe_allow_html=True,
            )
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"Could not generate a prediction from these inputs: {exc}")


def performance_page(model: ModelBundle) -> None:
    show_hero(
        "Model Performance",
        "Evaluation metrics from a held-out test set (30% of the dataset).",
    )
    summary = model.report.get("macro avg", {})
    metric_columns = st.columns(4)
    metric_columns[0].metric("Accuracy", f"{model.accuracy:.1%}")
    metric_columns[1].metric("Precision · macro", f"{summary.get('precision', 0):.1%}")
    metric_columns[2].metric("Recall · macro", f"{summary.get('recall', 0):.1%}")
    metric_columns[3].metric("F1-score · macro", f"{summary.get('f1-score', 0):.1%}")
    st.subheader("Classification report")
    report_frame = pd.DataFrame(model.report).T
    st.dataframe(report_frame.style.format("{:.3f}"), width="stretch")
    st.caption(
        "Per-class rows are labeled with the dataset's target values. Macro averages weight "
        "each class equally."
    )

    st.subheader("Confusion matrix")
    figure, axis = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        model.confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=[str(value) for value in model.classes],
        yticklabels=[str(value) for value in model.classes],
        ax=axis,
    )
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("Actual class")
    figure.tight_layout()
    st.pyplot(figure, width="content")
    plt.close(figure)


def analysis_page(data: pd.DataFrame, model: ModelBundle) -> None:
    show_hero(
        "Dataset Analysis",
        "Explore the data used to train and evaluate the diabetes classification model.",
    )
    metric_columns = st.columns(3)
    metric_columns[0].metric("Total records", f"{len(data):,}")
    metric_columns[1].metric("Total input features", len(model.feature_columns))
    metric_columns[2].metric("Target column", model.target_column)

    st.subheader("Dataset preview")
    st.dataframe(data.head(10), width="stretch", hide_index=True)
    st.subheader("Missing values")
    missing = data.isna().sum().rename("Missing values").to_frame()
    missing["Missing %"] = (missing["Missing values"] / max(len(data), 1) * 100).round(2)
    st.dataframe(missing, width="stretch")

    st.subheader("Target distribution")
    target_counts = data[model.target_column].value_counts(dropna=False).sort_index()
    chart_columns = st.columns([1, 1.4])
    with chart_columns[0]:
        st.dataframe(
            target_counts.rename_axis("Target value").rename("Records").to_frame(),
            width="stretch",
        )
    with chart_columns[1]:
        figure, axis = plt.subplots(figsize=(7, 4))
        sns.barplot(
            x=[str(value) for value in target_counts.index],
            y=target_counts.values,
            color="#4d97d8",
            ax=axis,
        )
        axis.set_xlabel(model.target_column)
        axis.set_ylabel("Number of records")
        axis.set_title("Outcome distribution")
        figure.tight_layout()
        st.pyplot(figure, width="stretch")
        plt.close(figure)

    numeric_features = data[model.feature_columns].select_dtypes(include=np.number)
    if not numeric_features.empty:
        st.subheader("Numeric feature distributions")
        feature = st.selectbox(
            "Choose a feature to inspect",
            numeric_features.columns.tolist(),
            key="analysis_feature",
        )
        figure, axis = plt.subplots(figsize=(9, 4))
        sns.histplot(data=numeric_features, x=feature, kde=True, color="#4d97d8", ax=axis)
        axis.set_title(f"Distribution of {feature}")
        figure.tight_layout()
        st.pyplot(figure, width="stretch")
        plt.close(figure)


try:
    dataset_modified_time = os.path.getmtime(DATASET_PATH)
    dataset = get_dataset(str(DATASET_PATH), dataset_modified_time)
    trained_model = get_model(str(DATASET_PATH), dataset_modified_time)
except (FileNotFoundError, pd.errors.ParserError, ValueError, OSError) as exc:
    st.title("Diabetes Prediction System")
    st.error(f"Unable to load or train the model: {exc}")
    st.info("Add a valid diabetes.csv file to the diabetes_prediction project folder.")
    st.stop()

with st.sidebar:
    st.markdown("## 💙 Diabetes Prediction")
    st.caption("Classification dashboard")
    page = st.radio(
        "Navigate",
        ["Home", "Diabetes Prediction", "Model Performance", "Dataset Analysis"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(f"Dataset: {DATASET_PATH.name}")
    st.caption(f"Model: Logistic Regression · 70/30 split")

if page == "Home":
    home_page(dataset, trained_model)
elif page == "Diabetes Prediction":
    prediction_page(dataset, trained_model)
elif page == "Model Performance":
    performance_page(trained_model)
else:
    analysis_page(dataset, trained_model)
