import unittest

from src.providers.provider_analytics import ProviderAnalytics
from src.providers.errors import ErrorCategory, ProviderError
from src.providers.provider_monitor import ProviderMonitor
from src.providers.provider_router import ProviderRouter


class DummyResponse:
    def __init__(self, latency=0.5):
        self.content = "ok"
        self.latency = latency
        self.tool_calls = []


class DummyProvider:
    def __init__(self, name, should_fail=False):
        self.name = name
        self.should_fail = should_fail

    def generate(self, messages, tools=None):
        if self.should_fail:
            raise RuntimeError("simulated provider failure")
        return DummyResponse()


class ProviderAnalyticsTests(unittest.TestCase):
    def test_empty_monitoring_state_and_unknown_health(self):
        monitor = ProviderMonitor()
        monitor.register("gemini")
        router = ProviderRouter(
            {"gemini": DummyProvider("gemini")},
            monitor,
        )
        analytics = ProviderAnalytics(monitor, router)

        provider = analytics.get_provider_metrics()[0]

        self.assertEqual(provider["health"], "Unknown")
        self.assertIsNone(provider["average_latency"])
        self.assertIsNone(provider["success_rate"])
        self.assertEqual(
            analytics.get_summary(),
            {
                "providers_registered": 1,
                "healthy_providers": 0,
                "request_attempts": 0,
                "successful_requests": 0,
                "failed_requests": 0,
                "failover_events": 0,
                "error_counts": {},
            },
        )
        self.assertEqual(
            analytics.get_routing_info()["preferred_provider"],
            "gemini",
        )

    def test_success_failure_latency_and_ranking_metrics(self):
        monitor = ProviderMonitor()
        monitor.register("gemini")
        monitor.register("nvidia")
        router = ProviderRouter(
            {
                "gemini": DummyProvider("gemini"),
                "nvidia": DummyProvider("nvidia"),
            },
            monitor,
        )
        analytics = ProviderAnalytics(monitor, router)

        monitor.record_success("gemini", 0.2)
        monitor.record_success("gemini", 0.4)
        monitor.record_success("nvidia", 0.8)
        monitor.record_failure("gemini")

        metrics = {
            item["provider"]: item
            for item in analytics.get_provider_metrics()
        }
        gemini = metrics["gemini"]

        self.assertAlmostEqual(gemini["average_latency"], 0.3)
        self.assertEqual(gemini["request_attempts"], 3)
        self.assertEqual(gemini["successful_requests"], 2)
        self.assertEqual(gemini["failed_requests"], 1)
        self.assertAlmostEqual(gemini["success_rate"], 2 / 3)
        self.assertEqual(gemini["health"], "Degraded")
        self.assertEqual(len(analytics.get_latency_history()), 3)
        self.assertEqual(
            analytics.get_routing_info()["preferred_provider"],
            "gemini",
        )

    def test_cooldown_unavailable_and_reset(self):
        monitor = ProviderMonitor(cooldown_seconds=60)
        monitor.register("cooling")
        monitor.register("unconfigured", available=False)
        router = ProviderRouter(
            {
                "cooling": DummyProvider("cooling"),
                "unconfigured": DummyProvider("unconfigured"),
            },
            monitor,
        )
        analytics = ProviderAnalytics(monitor, router)

        for _ in range(3):
            monitor.record_failure("cooling")

        metrics = {
            item["provider"]: item
            for item in analytics.get_provider_metrics()
        }
        self.assertEqual(metrics["cooling"]["health"], "Cooling down")
        self.assertTrue(metrics["cooling"]["cooldown_active"])
        self.assertEqual(metrics["unconfigured"]["health"], "Unavailable")
        self.assertFalse(metrics["unconfigured"]["eligible"])
        self.assertEqual(
            analytics.get_routing_info()["eligible_providers"],
            [],
        )

        monitor.reset()
        self.assertEqual(analytics.get_summary()["request_attempts"], 0)
        self.assertTrue(monitor.providers["cooling"]["available"])

    def test_error_categories_and_suppression_are_exposed(self):
        monitor = ProviderMonitor()
        monitor.register("gemini")
        router = ProviderRouter(
            {"gemini": DummyProvider("gemini")},
            monitor,
        )
        error = ProviderError(ErrorCategory.AUTHENTICATION, "gemini")
        monitor.record_failure("gemini", error.category)
        monitor.apply_error_policy("gemini", error)
        analytics = ProviderAnalytics(monitor, router)

        provider = analytics.get_provider_metrics()[0]
        self.assertEqual(provider["last_error_category"], "AUTHENTICATION")
        self.assertEqual(provider["error_counts"], {"AUTHENTICATION": 1})
        self.assertTrue(provider["suppressed"])
        self.assertTrue(provider["needs_attention"])
        self.assertEqual(
            analytics.get_summary()["error_counts"],
            {"AUTHENTICATION": 1},
        )

    def test_router_failover_tracking_counts_attempts_separately(self):
        monitor = ProviderMonitor(failover_history_size=2)
        monitor.register("primary")
        monitor.register("fallback")
        router = ProviderRouter(
            {
                "primary": DummyProvider("primary", should_fail=True),
                "fallback": DummyProvider("fallback"),
            },
            monitor,
        )

        response = router.execute_with_failover(
            messages=[{"role": "user", "content": "hello"}]
        )
        analytics = ProviderAnalytics(monitor, router)
        metrics = {
            item["provider"]: item
            for item in analytics.get_provider_metrics()
        }

        self.assertEqual(response.content, "ok")
        self.assertEqual(metrics["primary"]["request_attempts"], 1)
        self.assertEqual(metrics["primary"]["failed_requests"], 1)
        self.assertEqual(metrics["fallback"]["request_attempts"], 1)
        self.assertEqual(metrics["fallback"]["successful_requests"], 1)
        self.assertEqual(analytics.get_summary()["failover_events"], 1)
        event = analytics.get_failover_history()[0]
        self.assertEqual(event["failed_provider"], "primary")
        self.assertEqual(event["fallback_provider"], "fallback")
        self.assertEqual(event["reason"], "UNKNOWN")

    def test_router_ranking_uses_monitored_latency(self):
        monitor = ProviderMonitor()
        monitor.register("slow")
        monitor.register("fast")
        router = ProviderRouter(
            {
                "slow": DummyProvider("slow"),
                "fast": DummyProvider("fast"),
            },
            monitor,
        )
        monitor.record_success("slow", 1.0)
        monitor.record_success("fast", 0.2)

        ranking = ProviderAnalytics(
            monitor,
            router,
        ).get_routing_info()["ranking"]

        self.assertEqual(
            [item["provider"] for item in ranking],
            ["fast", "slow"],
        )
        self.assertEqual(ranking[0]["rank"], 1)
