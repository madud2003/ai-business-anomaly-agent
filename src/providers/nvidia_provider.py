import os
import json
import time
from collections.abc import Mapping

from dotenv import load_dotenv
from openai import OpenAI

from src.providers.base_provider import BaseLLMProvider
from src.config import positive_float_setting, positive_float_value
from src.providers.errors import (
    ErrorCategory,
    ProviderError,
    classify_provider_error,
)
from src.providers.nvidia_tool_converter import convert_to_nvidia_tools
from src.providers.response import LLMResponse, ToolCall

load_dotenv()


def _convert_messages(messages):
    converted = []

    for message in messages:
        if not isinstance(message, Mapping):
            raise TypeError("NVIDIA conversation messages must be mappings.")

        role = message.get("role")

        if role == "assistant" and message.get("tool_calls"):
            tool_calls = []
            for tool_call in message["tool_calls"]:
                if not isinstance(tool_call, Mapping):
                    raise TypeError("NVIDIA tool calls must be mappings.")

                name = tool_call.get("name")
                arguments = tool_call.get("arguments", {})
                if not isinstance(name, str) or not name:
                    raise ValueError("NVIDIA function call is missing its name.")
                if not isinstance(arguments, Mapping):
                    raise TypeError(
                        "NVIDIA function call arguments must be a mapping."
                    )

                tool_calls.append({
                    "id": tool_call.get("id"),
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(
                            dict(arguments),
                            ensure_ascii=False,
                            separators=(",", ":")
                        ),
                    },
                })

            converted.append({
                "role": "assistant",
                "content": message.get("content"),
                "tool_calls": tool_calls,
            })
            continue

        if role == "tool":
            content = message.get("content")
            if not isinstance(content, str):
                content = json.dumps(
                    content,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    default=str
                )

            converted.append({
                "role": "tool",
                "tool_call_id": message.get("tool_call_id"),
                "content": content,
            })
            continue

        converted.append(dict(message))

    return converted


class NVIDIAProvider(BaseLLMProvider):

    def __init__(self, model_name=None, timeout_seconds=None):
        timeout_seconds = (
            positive_float_setting(
                "PROVIDER_TIMEOUT_SECONDS",
                30.0,
                maximum=120.0,
            )
            if timeout_seconds is None
            else positive_float_value(
                "timeout_seconds",
                timeout_seconds,
                maximum=120.0,
            )
        )

        model_name = model_name or os.getenv(
            "NVIDIA_MODEL"
        )

        if not model_name:
            raise ValueError(
                "NVIDIA_MODEL is missing from .env"
            )

        super().__init__(model_name)

        api_key = os.getenv("NVIDIA_API_KEY")

        if not api_key:
            raise ValueError(
                "NVIDIA_API_KEY is missing."
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://integrate.api.nvidia.com/v1",
            timeout=timeout_seconds,
            max_retries=0,
        )

    @property
    def provider_name(self):
        return "nvidia"

    def is_available(self):
        return True

    def generate(self, messages, tools=None):

        start_time = time.perf_counter()

        nvidia_tools = (
            convert_to_nvidia_tools(tools)
            if tools
            else None
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=_convert_messages(messages),
                tools=nvidia_tools
            )
        except Exception as error:
            raise classify_provider_error(
                error,
                self.provider_name,
            ) from None

        elapsed = time.perf_counter() - start_time

        try:
            message = response.choices[0].message
            extracted_tool_calls = []

            if message.tool_calls:
                for function_call in message.tool_calls:
                    arguments = json.loads(
                        function_call.function.arguments
                    )
                    if not isinstance(arguments, dict):
                        raise ValueError("Function arguments must be an object.")
                    extracted_tool_calls.append(
                        ToolCall(
                            id=function_call.id,
                            name=function_call.function.name,
                            arguments=arguments
                        )
                    )

            return LLMResponse(
                content=message.content,
                tool_calls=extracted_tool_calls,
                provider=self.provider_name,
                model=self.model_name,
                latency=elapsed,
                metadata={
                    "finish_reason": response.choices[0].finish_reason
                }
            )
        except Exception:
            raise ProviderError(
                ErrorCategory.INVALID_RESPONSE,
                self.provider_name,
            ) from None