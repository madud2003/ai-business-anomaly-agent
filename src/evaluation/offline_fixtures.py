from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from src.multi_provider_agent import MultiProviderAgent
from src.providers.errors import ErrorCategory, ProviderError
from src.providers.provider_monitor import ProviderMonitor
from src.providers.provider_router import ProviderRouter
from src.providers.response import LLMResponse, ToolCall
from src.providers.retry_policy import RetryPolicy


class OfflineProvider:
    """Scripted provider fixture that cannot perform network requests."""

    def __init__(
        self,
        provider_name: str,
        script: Sequence[Mapping[str, Any]],
        repeat_last: bool = False,
    ):
        self.provider_name = provider_name
        self.script = [dict(action) for action in script]
        self.repeat_last = repeat_last
        self.calls = 0
        self.requests = []

    def generate(self, messages, tools=None) -> LLMResponse | None:
        self.requests.append(deepcopy(messages))
        if self.calls < len(self.script):
            action = self.script[self.calls]
        elif self.repeat_last and self.script:
            action = self.script[-1]
        else:
            raise RuntimeError("Offline provider script was exhausted.")
        self.calls += 1

        category = action.get("error_category")
        if category is not None:
            try:
                error_category = ErrorCategory(category)
            except ValueError as error:
                raise ValueError(
                    f"Unsupported scripted error category: {category}."
                ) from error
            raise ProviderError(error_category, self.provider_name)

        if action.get("invalid_response"):
            return None

        tool_calls = []
        for index, call in enumerate(action.get("tool_calls", []), start=1):
            if not isinstance(call, Mapping):
                raise ValueError("Scripted tool call must be an object.")
            arguments = call.get("arguments", {})
            if not isinstance(arguments, dict):
                arguments = {}
            tool_calls.append(ToolCall(
                id=f"offline_{self.calls}_{index}",
                name=call.get("name", ""),
                arguments=deepcopy(arguments),
            ))

        return LLMResponse(
            content=action.get("content"),
            tool_calls=tool_calls,
            provider=self.provider_name,
            model="offline-dummy",
            latency=0.001,
        )


def create_offline_agent(
    provider_configs: Sequence[Mapping[str, Any]],
    dispatcher,
    *,
    max_attempts: int = 2,
    max_iterations: int = 5,
    cooldown_seconds: float = 60,
) -> tuple[MultiProviderAgent, ProviderMonitor, dict[str, OfflineProvider]]:
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer.")
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")

    monitor = ProviderMonitor(
        cooldown_seconds=cooldown_seconds,
        quota_cooldown_seconds=3600,
        rate_limit_cooldown_seconds=60,
    )
    providers = {}
    for config in provider_configs:
        name = config.get("name")
        script = config.get("script")
        if not isinstance(name, str) or not name:
            raise ValueError("Offline provider needs a non-empty name.")
        if name in providers:
            raise ValueError(f"Duplicate offline provider name: {name}.")
        if not isinstance(script, list):
            raise ValueError("Offline provider script must be an array.")
        provider = OfflineProvider(
            name,
            script,
            repeat_last=bool(config.get("repeat_last", False)),
        )
        providers[name] = provider
        monitor.register(name)

    router = ProviderRouter(
        providers,
        monitor,
        retry_policy=RetryPolicy(
            max_attempts=max_attempts,
            initial_delay_seconds=0,
            max_delay_seconds=0,
            jitter_fraction=0,
        ),
        sleeper=lambda _delay: None,
    )
    agent = MultiProviderAgent(
        router,
        dispatcher,
        max_iterations=max_iterations,
    )
    return agent, monitor, providers
