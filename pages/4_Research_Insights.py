import sys
from pathlib import Path

import streamlit as st
import pandas as pd

# ==================================================
# PORTABLE PATH CONFIGURATION
# ==================================================

APP_ROOT = Path(__file__).resolve().parents[1]

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from utils.data_loader import load_qualitative_summary


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Research Insights",
    page_icon="🔬",
    layout="wide"
)

st.title("Research Insights")

st.write(
    "A qualitative examination of representative model "
    "classification errors, based on manual analysis of "
    "34 selected test-set examples."
)


# ==================================================
# LOAD AGGREGATE DATA
# ==================================================

@st.cache_data
def load_research_data():
    return load_qualitative_summary()


try:
    data = load_research_data()
except Exception as error:
    st.error(f"Could not load qualitative research data: {error}")
    st.stop()


total_examples = data["sample_size"]

error_counts = pd.Series(data["error_types"])
model_counts = pd.Series(data["models"])
category_counts = pd.Series(data["primary_error_categories"])
secondary_counts = pd.Series(data["secondary_error_categories"])
confidence_counts = pd.Series(data["analysis_confidence"])
ambiguity_counts = pd.Series(data["annotation_ambiguity"])

category_error_table = pd.DataFrame(
    data["primary_categories_by_error_type"]
).T

category_error_table = category_error_table.reindex(
    columns=["False Positive", "False Negative"],
    fill_value=0
).fillna(0).astype(int)


# ==================================================
# KEY METRICS
# ==================================================

st.header("Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Reviewed Examples", total_examples)
col2.metric(
    "False Positives",
    int(error_counts.get("False Positive", 0))
)
col3.metric(
    "False Negatives",
    int(error_counts.get("False Negative", 0))
)

st.divider()


# ==================================================
# ERROR TYPE DISTRIBUTION
# ==================================================

st.header("1. Error Type Distribution")

col1, col2 = st.columns(2)

with col1:
    st.subheader("False Positives vs. False Negatives")
    st.bar_chart(error_counts)

with col2:
    st.subheader("Distribution")

    error_distribution = pd.DataFrame({
        "Error Type": error_counts.index,
        "Count": error_counts.values,
        "Percentage": (
            error_counts.values / total_examples * 100
        ).round(1)
    })

    st.dataframe(
        error_distribution,
        use_container_width=True,
        hide_index=True
    )

st.divider()


# ==================================================
# PRIMARY ERROR CATEGORIES
# ==================================================

st.header("2. Primary Error Categories")

category_counts = category_counts.sort_values(ascending=False)

col1, col2 = st.columns([1.5, 1])

with col1:
    st.subheader("Category Distribution")
    st.bar_chart(category_counts)

with col2:
    st.subheader("Category Statistics")

    category_table = pd.DataFrame({
        "Category": category_counts.index,
        "Count": category_counts.values,
        "Percentage": (
            category_counts.values / total_examples * 100
        ).round(1)
    })

    st.dataframe(
        category_table,
        use_container_width=True,
        hide_index=True
    )

st.divider()


# ==================================================
# ERROR CATEGORIES BY ERROR TYPE
# ==================================================

st.header("3. Error Categories by Error Type")

st.dataframe(
    category_error_table,
    use_container_width=True
)

st.bar_chart(category_error_table)

st.markdown("""
**Key observations:**

- Dominant emotional theme was the most frequent primary
  category among false negatives.
- Contextual ambiguity was the most frequent primary
  category among false positives.
- Annotation boundary ambiguity was also more frequent
  among false positives in this sample.
""")

st.divider()


# ==================================================
# MODEL REPRESENTATION
# ==================================================

st.header("4. Model Representation")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Reviewed Examples by Model")
    st.bar_chart(model_counts)

with col2:
    model_table = pd.DataFrame({
        "Model": model_counts.index,
        "Reviewed Examples": model_counts.values
    })

    st.dataframe(
        model_table,
        use_container_width=True,
        hide_index=True
    )

st.caption(
    "These counts describe the distribution of selected "
    "error examples, not the overall error rates of the models."
)

st.divider()


# ==================================================
# ANNOTATION CONFIDENCE AND AMBIGUITY
# ==================================================

st.header("5. Annotation Confidence and Ambiguity")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Analysis Confidence")
    st.bar_chart(confidence_counts)

with col2:
    st.subheader("Annotation Ambiguity")
    st.bar_chart(ambiguity_counts)

st.divider()


# ==================================================
# SECONDARY ERROR CATEGORIES
# ==================================================

st.header("6. Secondary Error Categories")

st.bar_chart(
    secondary_counts.sort_values(ascending=False)
)

st.caption(
    "Secondary categories may overlap with primary categories. "
    "Their counts should not be interpreted as mutually exclusive."
)

st.divider()


# ==================================================
# QUALITATIVE RESEARCH OBSERVATIONS
# ==================================================

st.header("7. Qualitative Research Observations")

st.markdown("""
### Dominant Emotional Theme

Some posts contained several overlapping emotional experiences.
A dominant depressive narrative could overshadow anxiety-related
evidence, contributing to false negative predictions.

### Contextual Ambiguity

Certain expressions of discomfort, worry, or distress did not
necessarily provide sufficient evidence for the target label.
This may contribute to false positive predictions.

### Annotation Boundary Ambiguity

Some posts contained emotional language whose relationship
to the target category was not straightforward.

### Lexical Association

Explicit words associated with anxiety or depression could
be interpreted as indicators even when the broader context
did not support the corresponding annotation.

### Indirect Expression

Some relevant experiences were communicated indirectly,
making their identification more difficult.
""")

st.divider()


# ==================================================
# METHODOLOGICAL LIMITATIONS
# ==================================================

st.header("8. Methodological Limitations")

st.warning(
    "This qualitative analysis is based on 34 selected "
    "representative classification errors. It is exploratory "
    "and should not be considered statistically representative "
    "of all model predictions."
)

for limitation in data["limitations"]:
    st.markdown(f"- {limitation}")

st.markdown("""
- The analysis does not reveal the internal reasoning of the models.
- These observations should be interpreted alongside the
  quantitative evaluation results.
""")

st.divider()

st.caption(
    "Academic Research Project | Qualitative Error Analysis | 2026"
)
