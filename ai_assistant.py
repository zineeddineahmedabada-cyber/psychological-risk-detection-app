
import os
from google import genai
from google.genai import types


MODEL_NAME = "gemini-3.5-flash-lite"


def get_gemini_client():
    """Create a Gemini client using deployment secrets."""

    api_key = os.environ.get("GEMINI_API_KEY")

    # Streamlit Community Cloud secrets
    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            api_key = None

    # Google Colab secrets (for testing)
    if not api_key:
        try:
            from google.colab import userdata
            api_key = userdata.get("GEMINI_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        raise RuntimeError(
            "Gemini API key not found. Configure GEMINI_API_KEY "
            "in the application secrets."
        )

    return genai.Client(api_key=api_key)


def generate_ai_response(
    prompt,
    system_instruction,
    conversation_history=None,
    max_output_tokens=700,
    temperature=0.3
):
    """Generate a response using the Gemini API."""

    client = get_gemini_client()

    history_text = ""

    if conversation_history:
        history_text = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in conversation_history
        )

    contents = (
        f"{history_text}\n\nUser: {prompt}"
        if history_text
        else prompt
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens
        )
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text
