
import re
import html
import json
import os
import joblib
import torch
import numpy as np

from pathlib import Path
from functools import lru_cache
from scipy.special import expit
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from huggingface_hub import hf_hub_download


# ============================================================
# PORTABLE PROJECT PATH
# ============================================================

def find_project_root():
    """Find the project root in Colab or a deployed environment."""

    candidates = [
        Path(__file__).resolve().parents[1],
        Path(__file__).resolve().parents[2],
    ]

    for candidate in candidates:
        if (candidate / "models").exists():
            return candidate

    raise FileNotFoundError(
        "Project models directory could not be located."
    )


ROOT = find_project_root()

LABELS = ["depression_label", "anxiety_label"]


# ============================================================
# TEXT PREPROCESSING
# ============================================================

def clean_text(text):
    text = html.unescape(str(text))
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# TF-IDF + LOGISTIC REGRESSION
# ============================================================

@lru_cache(maxsize=1)
def load_tfidf():
    model_dir = ROOT / "models" / "baseline"

    vectorizer = joblib.load(
        model_dir / "tfidf_vectorizer.pkl"
    )

    classifier = joblib.load(
        model_dir / "logistic_regression_model.pkl"
    )

    with open(model_dir / "thresholds.json", "r") as f:
        thresholds = json.load(f)

    return vectorizer, classifier, thresholds


def predict_tfidf(text):
    vectorizer, classifier, thresholds = load_tfidf()

    processed_text = clean_text(text)
    features = vectorizer.transform([processed_text])

    probabilities = classifier.predict_proba(features)[0]

    predictions = {}

    for i, label in enumerate(LABELS):
        probability = float(probabilities[i])
        threshold = float(thresholds[label])

        predictions[label] = {
            "prediction": int(probability >= threshold),
            "probability": probability,
            "threshold": threshold
        }

    return predictions


# ============================================================
# DISTILBERT
# ============================================================


def get_huggingface_token():
    """Retrieve the private Hugging Face read token securely."""

    token = os.environ.get("HF_READ_TOKEN")

    if token:
        return token

    # Streamlit Community Cloud secrets
    try:
        import streamlit as st
        token = st.secrets.get("HF_READ_TOKEN")
        if token:
            return token
    except Exception:
        pass

    # Google Colab secrets
    try:
        from google.colab import userdata
        token = userdata.get("HF_READ_TOKEN")
        if token:
            return token
    except Exception:
        pass

    raise RuntimeError(
        "HF_READ_TOKEN is missing. Configure your private "
        "Hugging Face read token in application secrets."
    )


@lru_cache(maxsize=1)
def load_distilbert():

    repo_id = "zinou1/psychological-risk-distilbert"
    token = get_huggingface_token()

    tokenizer = AutoTokenizer.from_pretrained(
        repo_id,
        token=token
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        repo_id,
        token=token
    )

    model.to("cpu")
    model.eval()

    thresholds_path = hf_hub_download(
        repo_id=repo_id,
        filename="thresholds.json",
        token=token
    )

    with open(thresholds_path, "r", encoding="utf-8") as file:
        thresholds = json.load(file)

    return tokenizer, model, thresholds


def predict_distilbert(text):
    tokenizer, model, thresholds = load_distilbert()

    inputs = tokenizer(
        str(text),
        truncation=True,
        max_length=384,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.sigmoid(outputs.logits)[0].numpy()

    predictions = {}

    for i, label in enumerate(LABELS):
        probability = float(probabilities[i])
        threshold = float(thresholds[label])

        predictions[label] = {
            "prediction": int(probability >= threshold),
            "probability": probability,
            "threshold": threshold
        }

    return predictions


# ============================================================
# LLAMA 3 ZERO-SHOT CLASSIFICATION
# ============================================================


def get_llama_service_config():
    """Read the remote LLaMA service configuration securely."""

    import os

    service_url = os.environ.get("LLAMA_SERVICE_URL")
    service_token = os.environ.get("LLAMA_SERVICE_TOKEN")

    if not service_url or not service_token:
        try:
            import streamlit as st
            service_url = service_url or st.secrets.get("LLAMA_SERVICE_URL")
            service_token = service_token or st.secrets.get("LLAMA_SERVICE_TOKEN")
        except Exception:
            pass

    if not service_url or not service_token:
        raise RuntimeError(
            "LLaMA service configuration is missing. "
            "Configure LLAMA_SERVICE_URL and LLAMA_SERVICE_TOKEN."
        )

    return service_url.rstrip("/"), service_token


def parse_llama_response(raw_output):
    try:
        data = json.loads(raw_output)
    except json.JSONDecodeError:
        match = re.search(r"\{[^{}]*\}", raw_output)

        if not match:
            return None

        try:
            data = json.loads(match.group())
        except json.JSONDecodeError:
            return None

    if not isinstance(data, dict):
        return None

    if set(data.keys()) != set(LABELS):
        return None

    for label in LABELS:
        value = data[label]

        if isinstance(value, bool) or not isinstance(value, int):
            return None

        if value not in (0, 1):
            return None

    return data



def predict_llama(text):
    """Request predictions from the authenticated remote LLaMA API."""

    import requests

    service_url, service_token = get_llama_service_config()

    headers = {
        "Authorization": f"Bearer {service_token}",
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(
            f"{service_url}/predict",
            headers=headers,
            json={"text": str(text)},
            timeout=(15, 360)
        )

        response.raise_for_status()
        result = response.json()

    except requests.Timeout as exc:
        raise RuntimeError(
            "LLaMA inference timed out. The Colab service may be busy."
        ) from exc

    except requests.RequestException as exc:
        raise RuntimeError(
            "Could not reach the remote LLaMA service. "
            "Check that the Colab runtime and Cloudflare tunnel are active."
        ) from exc

    if not isinstance(result, dict) or "predictions" not in result:
        raise RuntimeError("The LLaMA service returned an invalid response.")

    predictions = result["predictions"]

    for label in ("depression_label", "anxiety_label"):
        if label not in predictions:
            raise RuntimeError(f"Missing prediction: {label}")

        value = predictions[label].get("prediction")

        if value not in (0, 1):
            raise RuntimeError(f"Invalid prediction value for {label}.")

    return result

