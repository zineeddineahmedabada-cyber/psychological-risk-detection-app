
import sys
from pathlib import Path
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

APP_ROOT = Path(__file__).resolve().parents[1]

if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from utils.data_loader import (
    load_all_results,
    get_dashboard_summary,
    get_label_metrics,
    get_confusion_matrices
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Performance Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Performance Dashboard")
st.markdown(
    "Evaluation of the three experimental models "
    "on the held-out ANGST test dataset."
)

# --------------------------------------------------
# LOAD EXPERIMENTAL RESULTS
# --------------------------------------------------

@st.cache_data
def load_dashboard_data():
    results = load_all_results()
    summary = get_dashboard_summary(results)
    label_metrics = get_label_metrics(results)
    matrices = get_confusion_matrices(results)
    return summary, label_metrics, matrices

summary, label_metrics, matrices = load_dashboard_data()

# --------------------------------------------------
# OVERALL PERFORMANCE
# --------------------------------------------------

st.header("1. Overall Model Performance")

metric_columns = st.columns(3)

for column, (_, model) in zip(
    metric_columns,
    summary.iterrows()
):
    with column:
        st.subheader(model["Model"])
        st.metric("Macro-F1", f'{model["Macro-F1"]:.4f}')
        st.metric("Micro-F1", f'{model["Micro-F1"]:.4f}')
        st.metric(
            "Subset Accuracy",
            f'{model["Subset Accuracy"]:.4f}'
        )

st.caption("Test dataset: 2,872 posts per model.")

st.divider()

# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

st.header("2. Overall Performance Comparison")

comparison_metric = st.selectbox(
    "Select a metric",
    ["Macro-F1", "Micro-F1", "Subset Accuracy"]
)

chart_data = summary.set_index("Model")[[comparison_metric]]

st.bar_chart(chart_data)

st.dataframe(
    summary.round(4),
    use_container_width=True,
    hide_index=True
)

st.divider()

# --------------------------------------------------
# PER-LABEL PERFORMANCE
# --------------------------------------------------

st.header("3. Performance by Prediction Label")

selected_label = st.selectbox(
    "Select a label",
    ["depression_label", "anxiety_label"]
)

label_data = label_metrics[
    label_metrics["Label"] == selected_label
].set_index("Model")[["Precision", "Recall", "F1"]]

st.bar_chart(label_data)

st.dataframe(
    label_metrics[
        label_metrics["Label"] == selected_label
    ].round(4),
    use_container_width=True,
    hide_index=True
)

st.divider()

# --------------------------------------------------
# CONFUSION MATRICES
# --------------------------------------------------

st.header("4. Confusion Matrices")

selected_model = st.selectbox(
    "Select a model",
    list(matrices.keys())
)

selected_confusion_label = st.selectbox(
    "Select a label for the confusion matrix",
    ["depression_label", "anxiety_label"]
)

matrix = matrices[selected_model][selected_confusion_label]

fig, ax = plt.subplots(figsize=(6, 4))

sns.heatmap(
    matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative (0)", "Positive (1)"],
    yticklabels=["Negative (0)", "Positive (1)"],
    ax=ax
)

ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")
ax.set_title(
    f"{selected_model} — {selected_confusion_label}"
)

st.pyplot(fig)
plt.close(fig)

st.caption(
    "Rows represent actual labels; columns represent predicted labels."
)

st.divider()

# --------------------------------------------------
# INTERPRETATION
# --------------------------------------------------

st.header("5. Research Observations")

st.markdown("""
- **TF-IDF** achieved the highest overall Macro-F1 and Micro-F1.
- **DistilBERT** achieved the highest F1-score for depression.
- **TF-IDF** achieved the highest F1-score for anxiety.
- **LLaMA 3** obtained very high recall but substantially lower precision.

These observations describe the evaluated experimental setup and
should not be generalized beyond this test dataset.
""")

st.info(
    "Average Precision is not available for LLaMA 3 because "
    "the experiment used direct binary predictions rather than "
    "probability scores."
)
