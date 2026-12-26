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

from utils.ai_assistant import generate_ai_response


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
        "LLaMA 3 runs through a remote Colab CPU service. "
        "It is available only while that service is running."
    )


# ============================================================
# AUTOMATIC AI EXPLANATION OPTION
# ============================================================

generate_explanation = st.checkbox(
    "Generate an automatic AI explanation after classification",
    value=False
)

if generate_explanation:
    st.warning(
        "If enabled, your entered text and classification results "
        "will be sent to Google Gemini to generate an explanation. "
        "Do not submit sensitive personal information."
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

                result = results["predictions"][label] if "predictions" in results else results[label]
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

            metadata = results.get("_metadata")
            if metadata:
                st.caption(
                    "LLaMA JSON retry used: "
                    + str(metadata.get("retry_used", False))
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

            # ====================================================
            # AUTOMATIC AI EXPLANATION
            # ====================================================

            if generate_explanation:

                st.divider()
                st.subheader("AI-Generated Explanation")

                explanation_prompt = f"""
Explain the following academic text-classification results.

Selected model: {model_choice}

Depression prediction:
{results.get("predictions", results)["depression_label"]["prediction"]}

Anxiety prediction:
{results.get("predictions", results)["anxiety_label"]["prediction"]}

Original text:
{user_text}

Explain cautiously which textual patterns may be relevant.
Do not make a clinical diagnosis.
Do not invent evidence that is absent from the text.
Distinguish model predictions from established facts.
Explain that the two labels are evaluated independently.
"""

                system_instruction = """
You are an academic research assistant specializing in
text classification and psychological risk detection.

Your task is to explain model outputs in clear, cautious language.

Important rules:
- Never diagnose a person.
- Never claim that a prediction confirms a mental disorder.
- Refer to textual indicators and patterns, not actual mental states.
- Do not invent evidence.
- Explain model limitations and uncertainty.
- Treat depression and anxiety as independent labels.
"""

                try:
                    with st.spinner(
                        "Generating an explanation with Gemini..."
                    ):
                        explanation = generate_ai_response(
                            prompt=explanation_prompt,
                            system_instruction=system_instruction,
                            max_output_tokens=500,
                            temperature=0.3
                        )

                    st.markdown(explanation)

                except Exception as explanation_error:
                    st.error(
                        "Classification succeeded, but the AI explanation "
                        f"could not be generated: {explanation_error}"
                    )

        except Exception as e:
            st.error(
                f"An error occurred during inference: {str(e)}"
            )

        except Exception as e:
            st.error(
                f"An error occurred during inference: {str(e)}"
            )
