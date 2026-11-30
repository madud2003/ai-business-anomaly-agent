import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError
from google.genai import types

from src.agent_logger import logger
from src.agent_tools import execute_tool
from src.gemini_tools import anomaly_history_tool

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.6-flash"
)


def generate_with_retry(
    contents,
    config,
    max_retries=3
):

    if max_retries < 1:
        raise ValueError("max_retries must be at least 1.")

    for attempt in range(max_retries):

        try:

            return client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=config
            )

        except APIError as error:

            if error.code not in (429, 503):
                raise

            if attempt == max_retries - 1:
                logger.exception(
                    "Gemini request failed after %s attempts.",
                    max_retries
                )
                raise

            wait_seconds = 2 ** (attempt + 1)

            logger.warning(
                "Gemini temporarily unavailable. "
                "Retry %s/%s in %s seconds.",
                attempt + 1,
                max_retries,
                wait_seconds
            )

            time.sleep(wait_seconds)


def run_business_agent(user_question):

    logger.info("Agent request received")

    agent_start = time.perf_counter()
    
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part(text=user_question)
            ]
        )
    ]

    config = types.GenerateContentConfig(
        tools=[anomaly_history_tool],
        system_instruction=(
            "You are a business anomaly investigation agent. "
            "Use available tools when historical data is "
            "needed. Base conclusions on retrieved evidence. "
            "Distinguish facts from hypotheses. "
            "Never claim causality without evidence."
        )
    )

    for _ in range(5):

        response = generate_with_retry(
            contents=contents,
            config=config
        )

        if not response.candidates:
            logger.warning("Gemini response contained no candidates.")
            return "The model returned no candidates."

        candidate = response.candidates[0]

        if candidate.content is None:
            logger.warning("Gemini response contained no candidate content.")
            return "The model returned no candidate content."

        contents.append(candidate.content)

        function_calls = [
            part.function_call
            for part in candidate.content.parts or []
            if part.function_call
        ]

        if not function_calls:

            answer = response.text or "No text response returned."

            elapsed = time.perf_counter() - agent_start

            logger.info(
                "Agent completed successfully | %.3f seconds",
                elapsed
            )

            return answer

        function_responses = []

        for function_call in function_calls:

            result = execute_tool(
                function_name=function_call.name,
                arguments=function_call.args or {}
            )

            function_responses.append(
                types.Part.from_function_response(
                    name=function_call.name,
                    response={"result": result}
                )
            )

        contents.append(
            types.Content(
                role="user",
                parts=function_responses
            )
        )

    logger.warning(
        "Agent reached maximum tool-call iterations."
    )

    return (
        "The agent reached its maximum "
        "tool-call iteration limit."
    )