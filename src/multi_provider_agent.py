from collections.abc import Mapping, Sequence
from copy import deepcopy
from time import perf_counter
from typing import Any, Callable

from jsonschema import Draft202012Validator

from src.agent_logger import logger
from src.agent_tools import validate_metric
from src.config import (
    non_negative_int_setting,
    positive_int_setting,
)
from src.deterministic_fallback import (
    FALLBACK_RESPONSE,
    DeterministicFallback,
)
from src.providers.errors import classify_provider_error
from src.providers.provider_router import ProviderRouter
from src.providers.response import AgentResult, LLMResponse, ToolCall
from src.providers.unified_tools import (
    UNIFIED_TOOL_DEFINITIONS,
    validate_tool_definitions,
)


class MultiProviderAgent:

    def __init__(
        self,
        router: ProviderRouter,
        tool_dispatcher: Callable[[str, dict[str, Any]], Any],
        tool_definitions: Sequence[Mapping[str, Any]] = UNIFIED_TOOL_DEFINITIONS,
        max_iterations: int | None = None,
        max_history_messages: int | None = None,
        deterministic_fallback: DeterministicFallback | None = None,
        max_query_chars: int | None = None,
        max_context_chars: int | None = None,
        max_tool_calls_per_iteration: int | None = None,
    ):
        if not callable(tool_dispatcher):
            raise TypeError("tool_dispatcher must be callable.")

        max_iterations = (
            positive_int_setting(
                "AGENT_MAX_ITERATIONS",
                5,
                maximum=10,
            )
            if max_iterations is None
            else max_iterations
        )
        max_history_messages = (
            non_negative_int_setting(
                "AGENT_MAX_HISTORY_MESSAGES",
                20,
                maximum=100,
            )
            if max_history_messages is None
            else max_history_messages
        )
        max_query_chars = (
            positive_int_setting(
                "AGENT_MAX_QUERY_CHARS",
                8000,
                maximum=32000,
            )
            if max_query_chars is None
            else max_query_chars
        )
        max_context_chars = (
            positive_int_setting(
                "AGENT_MAX_CONTEXT_CHARS",
                32000,
                maximum=128000,
            )
            if max_context_chars is None
            else max_context_chars
        )
        max_tool_calls_per_iteration = (
            positive_int_setting(
                "AGENT_MAX_TOOL_CALLS_PER_ITERATION",
                10,
                maximum=32,
            )
            if max_tool_calls_per_iteration is None
            else max_tool_calls_per_iteration
        )

        if type(max_iterations) is not int or not 1 <= max_iterations <= 10:
            raise ValueError("max_iterations must be between 1 and 10.")
        if (
            type(max_history_messages) is not int
            or not 0 <= max_history_messages <= 100
        ):
            raise ValueError(
                "max_history_messages must be between 0 and 100."
            )
        if type(max_query_chars) is not int or not 1 <= max_query_chars <= 32000:
            raise ValueError("max_query_chars must be between 1 and 32000.")
        if (
            type(max_context_chars) is not int
            or not max_query_chars <= max_context_chars <= 128000
        ):
            raise ValueError(
                "max_context_chars must be at least max_query_chars and "
                "no more than 128000."
            )
        if (
            type(max_tool_calls_per_iteration) is not int
            or not 1 <= max_tool_calls_per_iteration <= 32
        ):
            raise ValueError(
                "max_tool_calls_per_iteration must be between 1 and 32."
            )

        validate_tool_definitions(tool_definitions)

        self.router = router
        self.tool_dispatcher = tool_dispatcher
        self.tool_definitions = deepcopy(list(tool_definitions))
        self.max_iterations = max_iterations
        self.max_history_messages = max_history_messages
        self.max_query_chars = max_query_chars
        self.max_context_chars = max_context_chars
        self.max_tool_calls_per_iteration = max_tool_calls_per_iteration
        self.deterministic_fallback = (
            deterministic_fallback
            or DeterministicFallback(tool_dispatcher)
        )
        self._definitions_by_name = {
            tool["name"]: tool
            for tool in self.tool_definitions
        }
        self._validators = {}

        for name, definition in self._definitions_by_name.items():
            schema = definition["parameters"]
            Draft202012Validator.check_schema(schema)
            self._validators[name] = Draft202012Validator(schema)

    def run(
        self,
        user_query: str,
        conversation: Sequence[Mapping[str, Any]] | None = None,
        system_context: str | None = None,
    ) -> str:
        return self.run_result(
            user_query,
            conversation,
            system_context=system_context,
        ).content

    def run_result(
        self,
        user_query: str,
        conversation: Sequence[Mapping[str, Any]] | None = None,
        system_context: str | None = None,
    ) -> AgentResult:
        messages = self._build_messages(
            user_query,
            conversation,
            system_context,
        )
        tool_errors = False
        provider_name = None

        for iteration in range(1, self.max_iterations + 1):
            logger.info(
                "Agent loop iteration %s/%s",
                iteration,
                self.max_iterations
            )

            response = self._request(messages)

            if not isinstance(response, LLMResponse):
                return self._fallback_result(user_query, response)

            if response.tool_calls is not None and not isinstance(
                response.tool_calls, list
            ):
                logger.warning("Provider returned malformed tool calls.")
                return AgentResult(
                    content="The provider returned an invalid tool request.",
                    source="llm_generated",
                    status="partial",
                    provider=response.provider or provider_name,
                    error_category="TOOL_ERROR",
                )

            if response.content is not None and not isinstance(
                response.content,
                str,
            ):
                logger.warning("Provider returned malformed response content.")
                return AgentResult(
                    content="The provider returned an invalid response.",
                    source="llm_generated",
                    status="partial",
                    provider=response.provider or provider_name,
                    error_category="INVALID_RESPONSE",
                )
            if (
                isinstance(response.content, str)
                and len(response.content) > self.max_context_chars
            ):
                logger.warning("Provider response exceeded the size limit.")
                return AgentResult(
                    content="The provider response exceeded the size limit.",
                    source="llm_generated",
                    status="partial",
                    provider=response.provider or provider_name,
                    error_category="INVALID_RESPONSE",
                )

            tool_calls = response.tool_calls or []

            if not tool_calls:
                if response.content:
                    return AgentResult(
                        content=response.content,
                        source="llm_generated",
                        status="partial" if tool_errors else "complete",
                        provider=response.provider or provider_name,
                        error_category=(
                            "TOOL_ERROR" if tool_errors else None
                        ),
                    )
                logger.warning("Provider returned no text or tool calls.")
                return AgentResult(
                    content="The agent did not return a response.",
                    source="llm_generated",
                    status="partial",
                    provider=response.provider or provider_name,
                )

            if len(tool_calls) > self.max_tool_calls_per_iteration:
                logger.warning(
                    "Provider exceeded the tool-call limit | count=%s | limit=%s",
                    len(tool_calls),
                    self.max_tool_calls_per_iteration,
                )
                return AgentResult(
                    content=(
                        "The provider requested too many tools in one step. "
                        "Please refine the request and try again."
                    ),
                    source="llm_generated",
                    status="partial",
                    provider=response.provider or provider_name,
                    error_category="TOOL_ERROR",
                )

            provider_name = response.provider or provider_name

            if any(
                not isinstance(call, ToolCall)
                or not isinstance(call.name, str)
                or not call.name
                for call in tool_calls
            ):
                logger.warning("Provider returned an invalid tool call.")
                return AgentResult(
                    content="The provider returned an invalid tool request.",
                    source="llm_generated",
                    status="partial",
                    provider=provider_name,
                    error_category="TOOL_ERROR",
                )

            if iteration == self.max_iterations:
                logger.warning(
                    "Agent loop limit reached; remaining tool calls were not executed."
                )
                return AgentResult(
                    content=(
                        "The agent reached its maximum processing limit. "
                        "Please refine the request and try again."
                    ),
                    source="llm_generated",
                    status="partial",
                    provider=provider_name,
                )

            normalized_calls = [
                self._normalize_tool_call(call, iteration, index)
                for index, call in enumerate(tool_calls, start=1)
            ]
            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": response.content,
                "tool_calls": normalized_calls,
            }
            messages.append(assistant_message)

            for call in normalized_calls:
                result = self._execute_tool_call(call)
                if isinstance(result, Mapping) and "error" in result:
                    tool_errors = True
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": call["name"],
                    "content": result,
                })

        return AgentResult(
            content=FALLBACK_RESPONSE,
            source="deterministic_fallback",
            status="provider_unavailable",
        )

    def _build_messages(
        self,
        user_query: str,
        conversation: Sequence[Mapping[str, Any]] | None,
        system_context: str | None = None,
    ) -> list[dict[str, Any]]:
        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("user_query must be a non-empty string.")
        if len(user_query) > self.max_query_chars:
            raise ValueError(
                f"user_query must not exceed {self.max_query_chars} characters."
            )
        if system_context is not None and not isinstance(system_context, str):
            raise TypeError("system_context must be a string.")
        if system_context is not None and not system_context.strip():
            system_context = None
        system_context_chars = len(system_context) if system_context else 0
        if len(user_query) + system_context_chars > self.max_context_chars:
            raise ValueError(
                "user_query and system_context exceed max_context_chars."
            )

        if conversation is None:
            history = []
        else:
            if isinstance(conversation, (str, bytes)) or not isinstance(
                conversation, Sequence
            ):
                raise TypeError("conversation must be a sequence of messages.")

            recent_conversation = (
                conversation[-self.max_history_messages:]
                if self.max_history_messages
                else ()
            )
            history = []
            for message in recent_conversation:
                if not isinstance(message, Mapping):
                    raise TypeError("Each conversation message must be a mapping.")

                role = message.get("role")
                content = message.get("content")
                if (
                    not isinstance(role, str)
                    or role not in {"user", "assistant"}
                    or not isinstance(content, str)
                ):
                    raise ValueError(
                        "Conversation messages must have a user or assistant "
                        "role and string content."
                    )

                history.append({
                    "role": role,
                    "content": content,
                })

        total_chars = len(user_query) + system_context_chars + sum(
            len(message["content"])
            for message in history
        )
        while history and total_chars > self.max_context_chars:
            total_chars -= len(history.pop(0)["content"])

        messages = (
            [{"role": "system", "content": system_context}]
            if system_context
            else []
        )
        messages.extend(history)
        messages.append({
            "role": "user",
            "content": user_query,
        })
        return messages

    def _request(
        self,
        messages: list[dict[str, Any]],
    ) -> LLMResponse | Mapping[str, Any] | None:
        start_time = perf_counter()

        try:
            preferred_provider = self.router.select_provider()
            response = self.router.execute_with_failover(
                messages=messages,
                tools=self.tool_definitions,
            )
        except Exception as error:
            provider_error = classify_provider_error(error)
            logger.error(
                "Provider router failed | category=%s.",
                provider_error.category.value,
            )
            return {
                "error": "Provider router failed",
                "details": [provider_error.to_dict()],
            }

        elapsed = perf_counter() - start_time

        if not isinstance(response, LLMResponse):
            if isinstance(response, Mapping) and response.get("error"):
                details = response.get("details", [])
                failed_providers = [
                    item.get("provider")
                    for item in details
                    if isinstance(item, Mapping) and item.get("provider")
                ]
                logger.error(
                    "All providers failed after %.3f seconds. Providers: %s",
                    elapsed,
                    ", ".join(failed_providers) or "none"
                )
                return response
            else:
                logger.warning(
                    "No eligible provider returned a response after %.3f seconds.",
                    elapsed
                )
                if response is None:
                    return None
                return {
                    "error": "Provider returned an invalid response",
                    "details": [{
                        "category": "INVALID_RESPONSE",
                        "safe_message": (
                            "The provider returned an invalid response."
                        ),
                    }],
                    "terminal": True,
                }

        logger.info(
            "Provider response | provider=%s | duration=%.3f seconds",
            response.provider or "unknown",
            elapsed
        )

        preferred_name = getattr(preferred_provider, "provider_name", None)
        if (
            preferred_name
            and response.provider
            and response.provider != preferred_name
        ):
            logger.warning(
                "Provider failover | preferred=%s | selected=%s",
                preferred_name,
                response.provider
            )

        return response

    def _fallback_result(
        self,
        user_query: str,
        failure: Mapping[str, Any] | None,
    ) -> AgentResult:
        details = failure.get("details", []) if failure else []
        detail_items = details if isinstance(details, list) else []
        latest_detail = next(
            (
                detail
                for detail in reversed(detail_items)
                if isinstance(detail, Mapping)
            ),
            {},
        )
        category = latest_detail.get("category")
        if not category:
            monitor = getattr(self.router, "monitor", None)
            provider_states = getattr(monitor, "providers", {})
            if isinstance(provider_states, Mapping):
                last_failure = max(
                    (
                        state
                        for state in provider_states.values()
                        if isinstance(state, Mapping)
                        and state.get("last_error_category")
                    ),
                    key=lambda state: state.get("last_failure") or 0,
                    default=None,
                )
                if last_failure:
                    category = last_failure["last_error_category"]
        terminal = bool(failure and failure.get("terminal"))
        status = "provider_error" if terminal else "provider_unavailable"
        provider_message = (
            "The provider rejected the request. This is a deterministic "
            "response using local business tools."
            if terminal
            else "LLM providers are unavailable; this is a deterministic "
            "response using local business tools."
        )
        content = self.deterministic_fallback.respond(
            user_query,
            provider_message=provider_message,
        )
        logger.warning(
            "Using deterministic fallback | status=%s | category=%s",
            status,
            category or "unknown",
        )
        return AgentResult(
            content=content,
            source="deterministic_fallback",
            status=status,
            error_category=category,
        )

    def _normalize_tool_call(
        self,
        tool_call: ToolCall,
        iteration: int,
        index: int,
    ) -> dict[str, Any]:
        arguments_valid = isinstance(tool_call.arguments, dict)
        arguments = (
            deepcopy(tool_call.arguments)
            if arguments_valid
            else {}
        )
        call_id = (
            tool_call.id
            if isinstance(tool_call.id, str) and tool_call.id
            else f"agent_{iteration}_{index}"
        )
        return {
            "id": call_id,
            "name": tool_call.name,
            "arguments": arguments,
            "arguments_valid": arguments_valid,
        }

    def _execute_tool_call(self, tool_call: dict[str, Any]) -> Any:
        name = tool_call["name"]
        arguments = tool_call["arguments"]

        if name not in self._definitions_by_name:
            logger.warning("Rejected unallowlisted tool request.")
            return {"error": "Tool is not allowed."}

        if not tool_call["arguments_valid"] or not isinstance(arguments, dict):
            logger.warning("Rejected invalid arguments for tool: %s", name)
            return {"error": "Invalid tool arguments."}

        if not self._validators[name].is_valid(arguments):
            logger.warning("Rejected invalid arguments for tool: %s", name)
            return {"error": "Invalid tool arguments."}

        if "metric" in arguments and not validate_metric(arguments["metric"]):
            logger.warning("Rejected unsupported metric for tool: %s", name)
            return {"error": "Unsupported metric."}

        start_time = perf_counter()
        try:
            result = self.tool_dispatcher(name, arguments)
        except Exception as error:
            logger.error(
                "Tool dispatch failed for %s (%s).",
                name,
                type(error).__name__
            )
            result = {"error": "Tool execution failed."}

        logger.info(
            "Tool execution | tool=%s | duration=%.3f seconds",
            name,
            perf_counter() - start_time
        )
        return result
