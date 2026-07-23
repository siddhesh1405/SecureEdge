import time
import pandas as pd
import streamlit as st

from utils.config import MODELS
from utils.predictor import predict_dataframe, validate_dataset
from utils.comparison_loader import load_all_metrics
from utils.chart_loader import get_chart_paths

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="SecureEdge",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_NAMES = list(MODELS.keys())

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
st.sidebar.title("SecureEdge")

page = st.sidebar.radio(
    "Navigation",
    ["Prediction", "Model Comparison"]
)

st.sidebar.divider()
st.sidebar.caption("Cloud-Based ML Framework for IoT Intrusion Detection")


# --------------------------------------------------
# Helper: run all four models sequentially
# --------------------------------------------------
def run_all_models(df):

    results = {}

    for model_name in MODEL_NAMES:

        missing, _ = validate_dataset(df, model_name)

        if missing:
            results[model_name] = {"error": missing}
            continue

        start_time = time.time()
        predictions = predict_dataframe(df, model_name)
        elapsed = time.time() - start_time

        result_df = df.copy()
        result_df["Predicted Attack"] = predictions

        results[model_name] = {
            "result_df": result_df,
            "pred_time": elapsed
        }

    return results


# --------------------------------------------------
# PAGE 1: Prediction
# --------------------------------------------------
if page == "Prediction":

    st.title("Prediction")

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        # Validate against the first model as a baseline check
        missing, _ = validate_dataset(df, MODEL_NAMES[0])

        if missing:
            st.error("Dataset is missing required columns")
            st.write(sorted(list(missing)))
            st.stop()

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", len(df))
        col2.metric("Columns", len(df.columns))
        col3.metric("Missing Values", int(df.isnull().sum().sum()))

        st.divider()

        if st.button("Predict Using All Models"):

            with st.spinner("Running predictions for all models..."):
                st.session_state["all_results"] = run_all_models(df)

            st.success("Prediction completed for all models!")

    st.divider()

    # ---------------------------------------------
    # Show results per model in tabs
    # ---------------------------------------------
    if "all_results" in st.session_state:

        st.subheader("Results")

        tabs = st.tabs(MODEL_NAMES)

        for tab, model_name in zip(tabs, MODEL_NAMES):

            with tab:

                res = st.session_state["all_results"].get(model_name)

                if res is None:
                    st.info("No results available.")
                    continue

                if "error" in res:
                    st.error("Dataset is missing required columns for this model")
                    st.write(sorted(list(res["error"])))
                    continue

                result_df = res["result_df"]
                pred_time = res["pred_time"]

                st.markdown("### Prediction Results")
                st.dataframe(result_df.head())

                st.markdown("### Attack Distribution")

                summary = (
                    result_df["Predicted Attack"]
                    .value_counts()
                    .reset_index()
                )
                summary.columns = ["Attack Type", "Count"]

                st.dataframe(summary)

                st.bar_chart(
                    summary.set_index("Attack Type")
                )

                st.metric("Prediction Time", f"{pred_time * 1000:.2f} ms")

                csv = result_df.to_csv(index=False)

                st.download_button(
                    f"Download {model_name} Predictions",
                    csv,
                    file_name=f"{model_name.replace(' ', '_').lower()}_predictions.csv",
                    mime="text/csv",
                    key=f"download_{model_name}"
                )


# --------------------------------------------------
# PAGE 2: Model Comparison
# --------------------------------------------------
elif page == "Model Comparison":

    st.title("Model Comparison")

    comparison = load_all_metrics()

    st.subheader("Performance Comparison")
    st.dataframe(comparison, use_container_width=True)

    st.divider()

    # Convert relevant columns to numeric for charting,
    # ignoring any models still marked "Waiting..."
    chart_df = comparison.copy()

    for col in ["Accuracy", "Training Time (s)", "Prediction Time (ms)"]:
        chart_df[col] = pd.to_numeric(chart_df[col], errors="coerce")

    st.subheader("Accuracy Comparison")
    st.bar_chart(chart_df.set_index("Model")["Accuracy"])

    st.subheader("Training Time Comparison")
    st.bar_chart(chart_df.set_index("Model")["Training Time (s)"])

    st.subheader("Prediction Time Comparison")
    st.bar_chart(chart_df.set_index("Model")["Prediction Time (ms)"])

    st.divider()

    st.subheader("Model Evaluation Charts")

    tabs = st.tabs(MODEL_NAMES)

    for tab, model_name in zip(tabs, MODEL_NAMES):

        with tab:

            charts = get_chart_paths(model_name)

            if "confusion_matrix" in charts:
                st.markdown("### Confusion Matrix")
                st.image(charts["confusion_matrix"], use_container_width=True)

            if "feature_importance" in charts:
                st.markdown("### Feature Importance")
                st.image(charts["feature_importance"], use_container_width=True)

            if "learning_curve" in charts:
                st.markdown("### Learning Curve")
                st.image(charts["learning_curve"], use_container_width=True)

            if not charts:
                st.info("No charts available for this model yet.")