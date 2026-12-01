import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.deterministic_fallback import DeterministicFallback
from src.multi_provider_agent import MultiProviderAgent
from src.providers.errors import (
    ErrorCategory,
    ProviderError,
    classify_provider_error,
)
from src.providers.gemini_provider import GeminiProvider
from src.providers.nvidia_provider import NVIDIAProvider
from src.providers.provider_monitor import ProviderMonitor
from src.providers.provider_router import ProviderRouter
from src.providers.response import AgentResult, LLMResponse
from src.providers.retry_policy import RetryPolicy


class FakeHttpError(Exception):
    def __init__(self, status_code, message="private error payload", headers=None):
        super().__init__(message)
        self.status_code = status_code
        self.response = SimpleNamespace(headers=headers or {})


class FakeTimeoutError(TimeoutError):
    pass


class FakeQuotaError(Exception):
    def __init__(self):
        super().__init__("quota exhausted")
        self.code = 429
        self.status = "RESOURCE_EXHAUSTED"
        self.response_json = {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "quota exhausted",
            }
        }


class SequenceProvider:
    def __init__(self, name, responses):
        self.name = name
        self.responses = list(responses)
        self.calls = 0

    @property
    def provider_name(self):
        return self.name

    def generate(self, messages, tools=None):
        self.calls += 1
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class ProviderResilienceTests(unittest.TestCase):
    def test_error_classification_and_safe_messages(self):
        cases = [
            (
                FakeHttpError(
                    429,
                    headers={"Retry-After": "3"},
                ),
                ErrorCategory.RATE_LIMIT,
            ),
            (FakeQuotaError(), ErrorCategory.QUOTA_EXHAUSTED),
            (FakeHttpError(401), ErrorCategory.AUTHENTICATION),
            (FakeHttpError(403), ErrorCategory.PERMISSION_DENIED),
            (FakeTimeoutError("secret credential"), ErrorCategory.TIMEOUT),
            (FakeHttpError(503), ErrorCategory.SERVER_ERROR),
            (FakeHttpError(400), ErrorCategory.INVALID_REQUEST),
            (RuntimeError("unrecognized failure"), ErrorCategory.UNKNOWN),
        ]

        for error, expected_category in cases:
            with self.subTest(category=expected_category):
                classified = classify_provider_error(error, "gemini")
                self.assertEqual(classified.category, expected_category)
                self.assertEqual(classified.provider_name, "gemini")
                self.assertNotIn("private error payload", str(classified))
                self.assertNotIn("secret credential", str(classified))

        rate_limit = classify_provider_error(cases[0][0])
        self.assertEqual(rate_limit.retry_after, 3)
        self.assertTrue(rate_limit.retryable)
        self.assertFalse(classify_provider_error(FakeQuotaError()).retryable)

    def test_retry_policy_backoff_limits_retry_after_and_quota_opt_in(self):
        policy = RetryPolicy(
            max_attempts=3,
            initial_delay_seconds=0.5,
            max_delay_seconds=1,
            jitter_fraction=0,
        )
        timeout = ProviderError(ErrorCategory.TIMEOUT)
        self.assertEqual(policy.delay_before_retry(timeout, 1), 0.5)
        self.assertEqual(policy.delay_before_retry(timeout, 2), 1)
        self.assertIsNone(policy.delay_before_retry(timeout, 3))

        retry_after = ProviderError(
            ErrorCategory.RATE_LIMIT,
            retry_after=0.75,
        )
        self.assertEqual(policy.delay_before_retry(retry_after, 1), 0.75)
        too_long = ProviderError(
            ErrorCategory.RATE_LIMIT,
            retry_after=5,
        )
        self.assertIsNone(policy.delay_before_retry(too_long, 1))

        quota = ProviderError(ErrorCategory.QUOTA_EXHAUSTED)
        self.assertIsNone(policy.delay_before_retry(quota, 1))
        quota_policy = RetryPolicy(
            max_attempts=2,
            max_delay_seconds=1,
            jitter_fraction=0,
            retryable_categories={ErrorCategory.QUOTA_EXHAUSTED},
            allow_quota_retries=True,
        )
        self.assertEqual(quota_policy.delay_before_retry(quota, 1), 0.25)

    def test_monitor_suppression_attention_recovery_and_cooldown(self):
        monitor = ProviderMonitor(
            cooldown_seconds=10,
            rate_limit_cooldown_seconds=5,
        )
        monitor.register("provider")
        with patch("src.providers.provider_monitor.time.time", return_value=100):
            rate_error = ProviderError(
                ErrorCategory.RATE_LIMIT,
                "provider",
                retry_after=5,
            )
            monitor.record_failure("provider", rate_error.category)
            monitor.apply_error_policy("provider", rate_error)
            self.assertFalse(monitor.is_eligible("provider"))

        with patch("src.providers.provider_monitor.time.time", return_value=106):
            self.assertTrue(monitor.is_eligible("provider"))
            monitor.record_success("provider", 0.2)
            self.assertEqual(
                monitor.get_status("provider")["recovery_status"],
                "Recovered",
            )

        auth_error = ProviderError(ErrorCategory.AUTHENTICATION, "provider")
        monitor.record_failure("provider", auth_error.category)
        monitor.apply_error_policy("provider", auth_error)
        status = monitor.get_status("provider")
        self.assertEqual(status["health"], "Needs attention")
        self.assertTrue(status["suppression_permanent"])
        self.assertFalse(monitor.is_eligible("provider"))

        monitor.clear_suppression("provider")
        self.assertTrue(monitor.is_eligible("provider"))

        monitor.reset()
        for _ in range(3):
            monitor.record_failure("provider", ErrorCategory.TIMEOUT)
        self.assertEqual(monitor.get_status("provider")["health"], "Cooling down")
        self.assertEqual(
            monitor.get_status("provider")["error_counts"]["TIMEOUT"],
            3,
        )

    def test_router_retries_transient_error_once_and_records_attempts(self):
        provider = SequenceProvider(
            "gemini",
            [
                FakeTimeoutError("timeout"),
                LLMResponse(
                    content="recovered",
                    provider="gemini",
                    latency=0.2,
                ),
            ],
        )
        monitor = ProviderMonitor()
        monitor.register("gemini")
        delays = []
        router = ProviderRouter(
            {"gemini": provider},
            monitor,
            retry_policy=RetryPolicy(
                max_attempts=2,
                initial_delay_seconds=0.1,
                jitter_fraction=0,
            ),
            sleeper=delays.append,
        )

        response = router.execute_with_failover(
            [{"role": "user", "content": "test"}]
        )

        self.assertEqual(response.content, "recovered")
        self.assertEqual(provider.calls, 2)
        self.assertEqual(delays, [0.1])
        status = monitor.get_status("gemini")
        self.assertEqual(status["request_attempts"], 2)
        self.assertEqual(status["failed_requests"], 1)
        self.assertEqual(status["successful_requests"], 1)
        self.assertEqual(status["recovery_status"], "Recovered")

    def test_authentication_suppresses_and_fails_over_without_retry(self):
        primary = SequenceProvider(
            "primary",
            [FakeHttpError(401)],
        )
        fallback = SequenceProvider(
            "fallback",
            [LLMResponse(content="ok", provider="fallback", latency=0.1)],
        )
        monitor = ProviderMonitor()
        monitor.register("primary")
        monitor.register("fallback")
        router = ProviderRouter(
            {"primary": primary, "fallback": fallback},
            monitor,
            sleeper=lambda _: self.fail("Authentication must not retry."),
        )

        response = router.execute_with_failover(
            [{"role": "user", "content": "test"}]
        )

        self.assertEqual(response.provider, "fallback")
        self.assertEqual(primary.calls, 1)
        self.assertEqual(fallback.calls, 1)
        self.assertTrue(
            monitor.get_status("primary")["suppression_permanent"]
        )
        self.assertEqual(monitor.get_status("primary")["health"], "Needs attention")

    def test_quota_suppresses_and_invalid_request_does_not_fail_over(self):
        quota_provider = SequenceProvider("quota", [FakeQuotaError()])
        secondary = SequenceProvider(
            "secondary",
            [LLMResponse(content="unused", provider="secondary", latency=0.1)],
        )
        monitor = ProviderMonitor()
        monitor.register("quota")
        monitor.register("secondary")
        router = ProviderRouter(
            {"quota": quota_provider, "secondary": secondary},
            monitor,
            sleeper=lambda _: self.fail("Quota errors must not retry by default."),
        )
        response = router.execute_with_failover(
            [{"role": "user", "content": "test"}]
        )
        self.assertEqual(response.provider, "secondary")
        self.assertEqual(quota_provider.calls, 1)
        self.assertEqual(
            monitor.get_status("quota")["suppression_reason"],
            "QUOTA_EXHAUSTED",
        )

        invalid = SequenceProvider("invalid", [FakeHttpError(400)])
        untouched = SequenceProvider(
            "untouched",
            [LLMResponse(content="unused", provider="untouched", latency=0.1)],
        )
        monitor = ProviderMonitor()
        monitor.register("invalid")
        monitor.register("untouched")
        router = ProviderRouter(
            {"invalid": invalid, "untouched": untouched},
            monitor,
            sleeper=lambda _: self.fail("Invalid requests must not retry."),
        )
        result = router.execute_with_failover(
            [{"role": "user", "content": "invalid"}]
        )
        self.assertTrue(result["terminal"])
        self.assertEqual(invalid.calls, 1)
        self.assertEqual(untouched.calls, 0)

    def test_agent_returns_structured_deterministic_fallback(self):
        providers = {
            name: SequenceProvider(name, [RuntimeError("offline")])
            for name in ("gemini", "nvidia")
        }
        monitor = ProviderMonitor()
        for name in providers:
            monitor.register(name)
        router = ProviderRouter(
            providers,
            monitor,
            sleeper=lambda _: self.fail("Unknown errors must not retry."),
        )
        dispatcher = Mock(return_value={
            "metric": "revenue",
            "mean": 42,
            "median": 40,
            "minimum": 10,
            "maximum": 80,
            "latest_value": 50,
            "data_points": 12,
        })
        agent = MultiProviderAgent(router, dispatcher)

        result = agent.run_result("What is the average revenue?")

        self.assertIsInstance(result, AgentResult)
        self.assertEqual(result.source, "deterministic_fallback")
        self.assertEqual(result.status, "provider_unavailable")
        self.assertEqual(result.error_category, "UNKNOWN")
        self.assertIn("average: 42", result.content)
        dispatcher.assert_called_once_with(
            "get_metric_summary",
            {"metric": "revenue"},
        )
        self.assertEqual(
            agent.run("Try all providers."),
            "The business analysis service is currently unavailable. "
            "Please try again later.",
        )

    def test_fallback_reuses_business_reasoning(self):
        def dispatcher(tool_name, arguments):
            if tool_name != "get_anomaly_history":
                return {"error": "unexpected tool"}
            deviations = {
                "traffic": 30,
                "conversion_rate": -25,
            }
            deviation = deviations.get(arguments["metric"])
            if deviation is None:
                return []
            return [{
                "metric": arguments["metric"],
                "percentage_deviation": deviation,
            }]

        fallback = DeterministicFallback(dispatcher)
        result = fallback.respond("Explain the business patterns.")

        self.assertIn("Traffic-Conversion Mismatch", result)

    def test_adapters_disable_sdk_retries_and_normalize_errors(self):
        gemini_client = Mock()
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
            patch(
                "src.providers.gemini_provider.genai.Client",
                return_value=gemini_client,
            ) as gemini_factory,
        ):
            gemini = GeminiProvider(
                model_name="test-model",
                timeout_seconds=5,
            )
            options = gemini_factory.call_args.kwargs["http_options"]
            self.assertEqual(options.retry_options.attempts, 1)
            self.assertEqual(options.timeout, 5000)
            gemini_client.models.generate_content.side_effect = FakeHttpError(
                429,
                "quota exceeded: private provider details",
            )
            with self.assertRaises(ProviderError) as raised:
                gemini.generate([{"role": "user", "content": "safe"}])
            self.assertEqual(raised.exception.category, ErrorCategory.QUOTA_EXHAUSTED)
            self.assertNotIn("private provider details", str(raised.exception))

        nvidia_client = Mock()
        with (
            patch.dict(
                os.environ,
                {"NVIDIA_API_KEY": "test-key", "NVIDIA_MODEL": "test-model"},
            ),
            patch(
                "src.providers.nvidia_provider.OpenAI",
                return_value=nvidia_client,
            ) as nvidia_factory,
        ):
            nvidia = NVIDIAProvider(timeout_seconds=5)
            self.assertEqual(nvidia_factory.call_args.kwargs["max_retries"], 0)
            self.assertEqual(nvidia_factory.call_args.kwargs["timeout"], 5)
            nvidia_client.chat.completions.create.side_effect = FakeHttpError(503)
            with self.assertRaises(ProviderError) as raised:
                nvidia.generate([{"role": "user", "content": "safe"}])
            self.assertEqual(raised.exception.category, ErrorCategory.SERVER_ERROR)


if __name__ == "__main__":
    unittest.main()
