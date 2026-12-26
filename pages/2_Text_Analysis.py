
import streamlit as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.model_inference import (
    predict_tfidf,
    predict_distilbert,
    predict_llama
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Text Analysis",
    page_icon="🔎",
    layout="wide"
)

st.title("Text Analysis")

st.write(
    "Analyze a text sample using one of the research models "
    "developed in this project."
)

st.info(
    "This application identifies textual patterns associated "
    "with depression and anxiety labels in the research dataset. "
    "It does not provide clinical diagnoses or determine "
    "a person's actual mental health status."
)


# ============================================================
# INPUT
# ============================================================

st.subheader("Text Input")

user_text = st.text_area(
    "Enter the text you want to analyze:",
    height=220,
    placeholder="Paste or type your text here..."
)

st.caption(
    "Your entered text is processed for this analysis and is "
    "not saved by this page."
)


# ============================================================
# MODEL SELECTION
# ============================================================

st.subheader("Model Selection")

model_choice = st.selectbox(
    "Choose a model:",
    [
        "TF-IDF + Logistic Regression",
        "DistilBERT",
        "LLaMA 3"
    ]
)

if model_choice == "LLaMA 3":
    st.warning(
        "LLaMA 3 runs on CPU in the current environment. "
        "Analysis may take several minutes."
    )


# ============================================================
# ANALYSIS
# ============================================================

if st.button("Analyze Text", type="primary", use_container_width=True):

    if not user_text.strip():
        st.warning("Please enter some text before starting the analysis.")

    else:
        try:
            with st.spinner(
                f"Analyzing text using {model_choice}..."
            ):

                if model_choice == "TF-IDF + Logistic Regression":
                    results = predict_tfidf(user_text)

                elif model_choice == "DistilBERT":
                    results = predict_distilbert(user_text)

                else:
                    results = predict_llama(user_text)

            st.success("Analysis completed successfully.")

            st.divider()
            st.subheader("Analysis Results")

            col1, col2 = st.columns(2)

            labels = [
                ("depression_label", "Depression Indicator"),
                ("anxiety_label", "Anxiety Indicator")
            ]

            for col, (label, title) in zip(
                [col1, col2], labels
            ):

                result = results[label]
                prediction = result["prediction"]

                with col:
                    st.markdown(f"### {title}")

                    if prediction == 1:
                        st.warning("Textual indicator detected")
                    else:
                        st.success("No indicator detected by this model")

                    if result["probability"] is not None:
                        st.metric(
                            "Model probability",
                            f"{result['probability']:.2%}"
                        )

                        st.caption(
                            f"Decision threshold: "
                            f"{result['threshold']:.2f}"
                        )
                    else:
                        st.caption(
                            "LLaMA 3 provides a direct binary classification, "
                            "not a probability score."
                        )

            if "_metadata" in results:
                st.caption(
                    "LLaMA JSON retry used: "
                    + str(results["_metadata"]["retry_used"])
                )

            st.divider()

            st.markdown("### Interpretation")

            st.write(
                "The two labels are evaluated independently. "
                "A positive result for one indicator does not "
                "automatically imply a positive result for the other."
            )

            st.caption(
                "A negative prediction does not establish the absence "
                "of depression or anxiety. A positive prediction is "
                "not a clinical diagnosis."
            )

        except Exception as e:
            st.error(
                f"An error occurred during inference: {str(e)}"
            )
