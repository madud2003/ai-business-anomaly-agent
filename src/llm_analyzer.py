
import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from .env")

client = genai.Client(api_key=API_KEY)


def generate_ai_analysis(metrics, findings):

    prompt = f"""
    You are an experienced business analytics assistant.

    Analyze the following business anomaly information.

    METRIC DATA:
    {metrics}

    RULE-BASED FINDINGS:
    {findings}

    Provide the analysis using these sections:

    1. Executive Summary
    2. Key Anomalies
    3. Cross-Metric Analysis
    4. Possible Explanations
    5. Recommended Investigations
    6. Priority Level

    RULES:

    - Use only the provided evidence.
    - Do not invent missing data.
    - Do not claim correlation proves causation.
    - Distinguish observed facts from hypotheses.
    - Clearly state when evidence is insufficient.
    - Provide actionable recommendations.
    - Keep the response professional and concise.
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text
