import os
import time
from collections.abc import Mapping

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.providers.base_provider import BaseLLMProvider
from src.providers.errors import (
    ErrorCategory,
    ProviderError,
    classify_provider_error,
)
from src.providers.gemini_tool_converter import convert_to_gemini_tools
from src.providers.response import LLMResponse, ToolCall

load_dotenv()


def _convert_messages(messages):
    contents = []
    system_instructions = []

    for message in messages:
        if not isinstance(message, Mapping):
            contents.append(message)
            continue

        role = message.get("role")
        content = message.get("content")

        if role == "system":
            if content:
                system_instructions.append(str(content))
            continue

        if role == "tool":
            name = message.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("Gemini tool result is missing its tool name.")

            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(
                            name=name,
                            response={"result": content}
                        )
                    ]
                )
            )
            continue

        if "parts" in message:
            contents.append(types.Content.model_validate(message))
            continue

        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported Gemini conversation role: {role!r}.")

        parts = []
        if content is not None:
            parts.append(types.Part(text=str(content)))

        for tool_call in message.get("tool_calls", []):
            if not isinstance(tool_call, Mapping):
                raise TypeError("Gemini tool calls must be mappings.")

            name = tool_call.get("name")
            arguments = tool_call.get("arguments", {})
            if not isinstance(name, str) or not name:
                raise ValueError("Gemini function call is missing its name.")
            if not isinstance(arguments, Mapping):
                raise TypeError("Gemini function call arguments must be a mapping.")

            parts.append(
                types.Part(
                    function_call=types.FunctionCall(
                        name=name,
                        args=dict(arguments)
                    )
                )
            )

        if parts:
            contents.append(
                types.Content(
                    role="model" if role == "assistant" else "user",
                    parts=parts
                )
            )

    return contents, "\n".join(system_instructions) or None


class GeminiProvider(BaseLLMProvider):

    def __init__(self, model_name=None, timeout_seconds=30.0):
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")

        model_name = model_name or os.getenv(
            "GEMINI_MODEL",
            "gemini-3.6-flash"
        )

        super().__init__(model_name)

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing.")

        http_options = types.HttpOptions(
            timeout=int(timeout_seconds * 1000),
            retry_options=types.HttpRetryOptions(attempts=1)
        )
        self.client = genai.Client(
            api_key=api_key,
            http_options=http_options,
        )

    @property
    def provider_name(self):
        return "gemini"

    def is_available(self):
        return True

    def generate(self, messages, tools=None):

        start_time = time.perf_counter()
        contents, system_instruction = _convert_messages(messages)

        gemini_tools = (
            convert_to_gemini_tools(tools)
            if tools
            else None
        )

        config = {}
        if gemini_tools:
            config["tools"] = gemini_tools
        if system_instruction:
            config["system_instruction"] = system_instruction

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=config or None
            )
        except Exception as error:
            raise classify_provider_error(
                error,
                self.provider_name,
            ) from None

        elapsed = time.perf_counter() - start_time

        try:
            extracted_tool_calls = []
            if response.function_calls:
                for index, function_call in enumerate(response.function_calls):
                    extracted_tool_calls.append(
                        ToolCall(
                            id=f"gemini_call_{index}",
                            name=function_call.name,
                            arguments=dict(function_call.args or {})
                        )
                    )

            return LLMResponse(
                content=response.text,
                tool_calls=extracted_tool_calls,
                provider=self.provider_name,
                model=self.model_name,
                latency=elapsed
            )
        except Exception:
            raise ProviderError(
                ErrorCategory.INVALID_RESPONSE,
                self.provider_name,
            ) from None