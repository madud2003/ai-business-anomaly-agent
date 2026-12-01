import math
import time
from collections.abc import Callable

from src.agent_logger import logger
from src.providers.errors import (
    ErrorCategory,
    ProviderError,
    classify_provider_error,
)
from src.providers.retry_policy import RetryPolicy


class ProviderRouter:

    def __init__(
        self,
        providers,
        monitor,
        retry_policy: RetryPolicy | None = None,
        sleeper: Callable[[float], None] = time.sleep,
    ):
        if not callable(sleeper):
            raise TypeError("sleeper must be callable.")

        self.providers = providers
        self.monitor = monitor
        self.retry_policy = retry_policy or RetryPolicy()
        self.sleeper = sleeper

    def get_eligible_providers(self):

        eligible = []

        for name, provider in self.providers.items():

            if self.monitor.is_eligible(name):

                latency = self.monitor.get_average_latency(name)

                eligible.append({
                    "name": name,
                    "provider": provider,
                    "latency": latency
                })

        return eligible

    def get_ranking(self):

        eligible = self.get_eligible_providers()

        eligible.sort(
            key=lambda item: (
                item["latency"],
                self.monitor.providers[item["name"]]["failure_count"],
            )
        )

        return eligible

    def select_provider(self):

        ranking = self.get_ranking()

        if not ranking:
            return None

        return ranking[0]["provider"]

    def execute_with_failover(self, messages, tools=None):

        ranking = self.get_ranking()

        if not ranking:
            return None

        errors = []

        for index, item in enumerate(ranking):

            provider_name = item["name"]
            provider = item["provider"]
            model_name = getattr(provider, "model_name", None) or "unknown"
            logger.info(
                "Trying provider: %s | model=%s",
                provider_name,
                model_name,
            )
            final_error = None

            for attempt in range(1, self.retry_policy.max_attempts + 1):
                attempt_started = time.perf_counter()
                try:
                    response = provider.generate(
                        messages=messages,
                        tools=tools,
                    )
                    latency = getattr(response, "latency", None)
                    if (
                        isinstance(latency, bool)
                        or not isinstance(latency, (int, float))
                        or not math.isfinite(latency)
                        or latency < 0
                    ):
                        raise ProviderError(
                            ErrorCategory.INVALID_RESPONSE,
                            provider_name,
                        )

                    prior_status = self.monitor.get_status(provider_name)
                    self.monitor.record_success(provider_name, latency)
                    if (
                        prior_status["failure_count"]
                        or prior_status["suppressed"]
                        or prior_status["cooling_down"]
                    ):
                        logger.info(
                            "Provider recovered | provider=%s",
                            provider_name,
                        )
                    logger.info(
                        "Provider request succeeded | provider=%s | duration=%.3f seconds",
                        provider_name,
                        time.perf_counter() - attempt_started,
                    )
                    return response

                except Exception as error:
                    provider_error = classify_provider_error(
                        error,
                        provider_name,
                    )
                    self.monitor.record_failure(
                        provider_name,
                        provider_error.category,
                    )
                    final_error = provider_error
                    logger.warning(
                        "Provider request failed | provider=%s | model=%s | category=%s | status=%s | sdk_error_type=%s | attempt=%s | duration=%.3f seconds",
                        provider_name,
                        model_name,
                        provider_error.category.value,
                        provider_error.status_code or "unknown",
                        provider_error.metadata.get(
                            "sdk_error_type",
                            "unknown",
                        ),
                        attempt,
                        time.perf_counter() - attempt_started,
                    )

                    delay = self.retry_policy.delay_before_retry(
                        provider_error,
                        attempt,
                    )
                    if delay is not None:
                        logger.info(
                            "Retrying provider | provider=%s | category=%s | attempt=%s | delay=%.3f seconds",
                            provider_name,
                            provider_error.category.value,
                            attempt + 1,
                            delay,
                        )
                        self.sleeper(delay)
                        continue

                    self.monitor.apply_error_policy(
                        provider_name,
                        provider_error,
                    )
                    failed_status = self.monitor.get_status(provider_name)
                    if (
                        failed_status["suppressed"]
                        or failed_status["cooling_down"]
                        or failed_status["needs_attention"]
                    ):
                        logger.warning(
                            "Provider suppressed | provider=%s | reason=%s | until=%s",
                            provider_name,
                            failed_status["suppression_reason"]
                            or "COOLDOWN",
                            (
                                "permanent"
                                if failed_status["suppression_permanent"]
                                else failed_status["suppressed_until"]
                                or failed_status["cooldown_until"]
                            ),
                        )
                    break

            if final_error is None:
                continue

            errors.append({
                **final_error.to_dict(),
                "attempts": attempt,
            })

            if final_error.category == ErrorCategory.INVALID_REQUEST:
                logger.warning(
                    "Provider failover stopped for rejected request | provider=%s",
                    provider_name,
                )
                return {
                    "error": "Provider rejected the request",
                    "details": errors,
                    "terminal": True,
                }

            if index + 1 < len(ranking):
                fallback_provider = ranking[index + 1]["name"]
                self.monitor.record_failover(
                    provider_name,
                    fallback_provider,
                    reason=final_error.category.value,
                )
                logger.info(
                    "Provider failover | failed=%s | fallback=%s | category=%s",
                    provider_name,
                    fallback_provider,
                    final_error.category.value,
                )

        logger.error("All eligible providers failed.")
        return {
            "error": "All LLM providers unavailable",
            "details": errors,
        }