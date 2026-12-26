
import streamlit as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.model_inference import predict_all_models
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
    "Analyze a text sample using the three research models "
    "developed in this project."
)

st.info(
    "This application identifies textual patterns associated "
    "with depression and anxiety labels in the research dataset. "
    "It does not provide clinical diagnoses or determine "
    "a person's actual mental health status."
)

st.warning(
    "Classification requires the Google Colab inference server "
    "and its Cloudflare tunnel to be running."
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

st.subheader("Results Display")

model_options = {
    "TF-IDF + Logistic Regression": "tfidf",
    "DistilBERT": "distilbert",
    "LLaMA 3": "llama3"
}

model_choice = st.selectbox(
    "Choose a model to inspect:",
    list(model_options.keys()) + ["Compare All Models"]
)

st.caption(
    "All three models are executed for each analysis request. "
    "This selection controls which results are displayed."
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
        "If enabled, your entered text and predictions from all "
        "three models will be sent to Google Gemini to generate "
        "an explanation. Do not submit sensitive personal information."
    )


# ============================================================
# RESULT DISPLAY HELPER
# ============================================================

def display_model_results(model_name, results):

    st.markdown(f"### {model_name}")

    col1, col2 = st.columns(2)

    labels = [
        ("depression_label", "Depression Indicator"),
        ("anxiety_label", "Anxiety Indicator")
    ]

    for col, (label, title) in zip([col1, col2], labels):

        result = results[label]
        prediction = result["prediction"]

        with col:

            st.markdown(f"#### {title}")

            if prediction == 1:
                st.warning("Textual indicator detected")
            else:
                st.success("No indicator detected by this model")

            probability = result.get("probability")

            if probability is not None:

                st.metric(
                    "Model probability",
                    f"{probability:.2%}"
                )

                st.caption(
                    f"Decision threshold: "
                    f"{result['threshold']:.2f}"
                )

            else:

                st.caption(
                    "Direct binary classification. "
                    "No probability score is provided by LLaMA 3."
                )


# ============================================================
# ANALYSIS
# ============================================================

if st.button(
    "Analyze Text",
    type="primary",
    use_container_width=True
):

    if not user_text.strip():

        st.warning(
            "Please enter some text before starting the analysis."
        )

    elif len(user_text) > 10000:

        st.warning(
            "Text exceeds the maximum allowed length of 10,000 characters."
        )

    else:

        try:

            with st.spinner(
                "Running TF-IDF, DistilBERT and LLaMA 3. "
                "This may take a few minutes..."
            ):

                all_results = predict_all_models(user_text)

            st.success(
                "All three models completed their classifications."
            )

            st.divider()
            st.subheader("Analysis Results")

            # ------------------------------------------------
            # DISPLAY SELECTED MODEL OR ALL MODELS
            # ------------------------------------------------

            if model_choice == "Compare All Models":

                for display_name, model_key in model_options.items():

                    display_model_results(
                        display_name,
                        all_results[model_key]
                    )

                    st.divider()

            else:

                selected_key = model_options[model_choice]

                display_model_results(
                    model_choice,
                    all_results[selected_key]
                )

            # ------------------------------------------------
            # INTERPRETATION
            # ------------------------------------------------

            st.divider()

            st.markdown("### Interpretation")

            st.write(
                "Depression and anxiety are evaluated as two "
                "independent binary labels. A positive result "
                "for one indicator does not automatically imply "
                "a positive result for the other."
            )

            st.caption(
                "A negative prediction does not establish the absence "
                "of depression or anxiety. A positive prediction is "
                "not a clinical diagnosis."
            )

            # ------------------------------------------------
            # AUTOMATIC AI EXPLANATION
            # ------------------------------------------------

            if generate_explanation:

                st.divider()
                st.subheader("AI-Generated Explanation")

                explanation_prompt = f"""
Explain the following academic text-classification results.

All three models analyzed the same text.

TF-IDF predictions:
{all_results["tfidf"]}

DistilBERT predictions:
{all_results["distilbert"]}

LLaMA 3 predictions:
{all_results["llama3"]}

Original text:
{user_text}

Explain cautiously which textual patterns may be relevant.
Compare the model outputs and identify agreements or disagreements.
Do not make a clinical diagnosis.
Do not invent evidence that is absent from the text.
Distinguish model predictions from established facts.
Explain that the two labels are evaluated independently.
Mention that LLaMA 3 does not provide probability scores.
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
- Do not interpret model probabilities as clinical probabilities.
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

