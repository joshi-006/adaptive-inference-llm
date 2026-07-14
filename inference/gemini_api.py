import time
import google.generativeai as genai
from config.settings import GEMINI_API_KEY, GEMINI_MODEL_NAME


def generate_gemini(user_input, api_key=None, model_name=None):
    """
    Generate response using Google's Gemini API
    """
    active_key = api_key if api_key else GEMINI_API_KEY
    active_model = model_name if model_name else GEMINI_MODEL_NAME

    if not active_key:
        return "Error: Gemini API Key is not configured. Please set it in settings or the sidebar.", 0

    start_time = time.time()
    try:
        # Configure Gemini API
        genai.configure(api_key=active_key)
        model = genai.GenerativeModel(active_model)

        # Call API
        response = model.generate_content(user_input)
        answer = response.text.strip()
    except Exception as e:
        answer = f"Error during Gemini API generation: {str(e)}"

    latency = (time.time() - start_time) * 1000
    return answer, latency
