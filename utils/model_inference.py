
import os
import requests


# ============================================================
# UNIFIED REMOTE INFERENCE API
# ============================================================

MODEL_NAMES = ["tfidf", "distilbert", "llama3"]

LABELS = [
    "depression_label",
    "anxiety_label"
]


# ============================================================
# API CONFIGURATION
# ============================================================

def get_inference_api_config():
    """
    Retrieve the unified API URL and authentication token.

    Configuration priority:
    1. Environment variables
    2. Streamlit Cloud secrets
    """

    api_url = os.environ.get("INFERENCE_API_URL")
    api_token = os.environ.get("LLAMA_SERVICE_TOKEN")

    try:
        import streamlit as st

        if not api_url:
            api_url = st.secrets.get("INFERENCE_API_URL")

        if not api_token:
            api_token = st.secrets.get("LLAMA_SERVICE_TOKEN")

    except Exception:
        pass

    if not api_url or not api_token:
        raise RuntimeError(
            "Inference API configuration is missing. "
            "Please configure INFERENCE_API_URL and "
            "LLAMA_SERVICE_TOKEN in Streamlit Secrets."
        )

    return api_url.rstrip("/"), api_token


# ============================================================
# RESPONSE VALIDATION
# ============================================================

def validate_model_predictions(model_name, predictions):
    """
    Validate the prediction structure returned by the API.
    """

    if not isinstance(predictions, dict):
        raise RuntimeError(
            f"Invalid response for model: {model_name}"
        )

    for label in LABELS:

        if label not in predictions:
            raise RuntimeError(
                f"Missing {label} in {model_name} response."
            )

        result = predictions[label]

        if not isinstance(result, dict):
            raise RuntimeError(
                f"Invalid prediction structure for {model_name}."
            )

        prediction = result.get("prediction")

        if isinstance(prediction, bool) or prediction not in (0, 1):
            raise RuntimeError(
                f"Invalid prediction value for {model_name}: {label}"
            )

        probability = result.get("probability")
        threshold = result.get("threshold")

        if model_name == "llama3":
            if probability is not None or threshold is not None:
                raise RuntimeError(
                    "LLaMA 3 should not return probabilities "
                    "or classification thresholds."
                )

        else:
            if not isinstance(probability, (int, float)):
                raise RuntimeError(
                    f"Invalid probability for {model_name}: {label}"
                )

            if not 0 <= probability <= 1:
                raise RuntimeError(
                    f"Probability out of range for {model_name}: {label}"
                )

            if not isinstance(threshold, (int, float)):
                raise RuntimeError(
                    f"Invalid threshold for {model_name}: {label}"
                )

            if not 0 <= threshold <= 1:
                raise RuntimeError(
                    f"Threshold out of range for {model_name}: {label}"
                )


# ============================================================
# UNIFIED PREDICTION FUNCTION
# ============================================================

def predict_all_models(text):
    """
    Send one text to the unified FastAPI endpoint.

    TF-IDF, DistilBERT and LLaMA 3 are executed remotely
    by the Google Colab inference server.

    Returns:
        Dictionary containing predictions from all three models.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please provide non-empty text.")

    if len(text) > 10000:
        raise ValueError(
            "Text exceeds the maximum allowed length of 10,000 characters."
        )

    api_url, api_token = get_inference_api_config()

    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(
            f"{api_url}/predict",
            headers=headers,
            json={"text": text},
            timeout=(15, 360)
        )

        response.raise_for_status()

        data = response.json()

    except requests.Timeout as exc:
        raise RuntimeError(
            "Inference request timed out. "
            "The Colab server may be busy or unavailable."
        ) from exc

    except requests.ConnectionError as exc:
        raise RuntimeError(
            "Could not connect to the inference API. "
            "Check that the Colab runtime and Cloudflare tunnel "
            "are still active."
        ) from exc

    except requests.HTTPError as exc:
        status_code = (
            exc.response.status_code
            if exc.response is not None
            else "unknown"
        )

        if status_code == 401:
            raise RuntimeError(
                "Inference API authentication failed. "
                "Check the configured API token."
            ) from exc

        raise RuntimeError(
            f"Inference API returned HTTP {status_code}."
        ) from exc

    except requests.RequestException as exc:
        raise RuntimeError(
            "An unexpected network error occurred "
            "while contacting the inference API."
        ) from exc

    except ValueError as exc:
        raise RuntimeError(
            "The inference API returned an invalid JSON response."
        ) from exc

    # Validate the main API response
    if not isinstance(data, dict):
        raise RuntimeError("Invalid API response format.")

    if data.get("status") != "success":
        raise RuntimeError(
            "The inference API did not report a successful prediction."
        )

    all_predictions = data.get("predictions")

    if not isinstance(all_predictions, dict):
        raise RuntimeError(
            "The API response does not contain valid predictions."
        )

    # Validate all three model responses
    for model_name in MODEL_NAMES:

        if model_name not in all_predictions:
            raise RuntimeError(
                f"Missing predictions from {model_name}."
            )

        validate_model_predictions(
            model_name,
            all_predictions[model_name]
        )

    return all_predictions
