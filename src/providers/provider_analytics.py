from math import isfinite
from typing import Any

from src.providers.provider_monitor import ProviderMonitor
from src.providers.provider_router import ProviderRouter


class ProviderAnalytics:
    """Expose structured provider health and performance data."""

    def __init__(
        self,
        monitor: ProviderMonitor,
        router: ProviderRouter,
    ):
        self.monitor = monitor
        self.router = router

    def get_provider_metrics(self) -> list[dict[str, Any]]:
        provider_names = list(dict.fromkeys(
            [*self.monitor.providers, *self.router.providers]
        ))
        metrics = []

        for name in provider_names:
            if name not in self.monitor.providers:
                metrics.append({
                    "provider": name,
                    "health": "Unknown",
                    "eligible": False,
                    "average_latency": None,
                    "latency_history": [],
                    "request_attempts": 0,
                    "successful_requests": 0,
                    "failed_requests": 0,
                    "failure_count": 0,
                    "consecutive_failure_count": 0,
                    "success_rate": None,
                    "last_success": None,
                    "cooldown_active": False,
                    "cooldown_until": None,
                    "last_error_category": None,
                    "error_counts": {},
                    "suppressed": False,
                    "suppression_reason": None,
                    "suppressed_until": None,
                    "suppression_permanent": False,
                    "needs_attention": False,
                    "last_recovery": None,
                    "recovery_status": "Unknown",
                })
                continue

            status = self.monitor.get_status(name)
            attempts = status["request_attempts"]
            average_latency = status["average_latency"]

            metrics.append({
                "provider": name,
                "health": status["health"],
                "eligible": status["eligible"],
                "average_latency": (
                    average_latency if isfinite(average_latency) else None
                ),
                "latency_history": status["latency_history"],
                "request_attempts": attempts,
                "successful_requests": status["successful_requests"],
                "failed_requests": status["failed_requests"],
                "failure_count": status["failed_requests"],
                "consecutive_failure_count": status["failure_count"],
                "success_rate": (
                    status["successful_requests"] / attempts
                    if attempts
                    else None
                ),
                "last_success": status["last_success"],
                "cooldown_active": status["cooling_down"],
                "cooldown_until": (
                    status["cooldown_until"]
                    if status["cooldown_until"]
                    else None
                ),
                "last_error_category": status["last_error_category"],
                "error_counts": status["error_counts"],
                "suppressed": status["suppressed"],
                "suppression_reason": status["suppression_reason"],
                "suppressed_until": status["suppressed_until"],
                "suppression_permanent": status["suppression_permanent"],
                "needs_attention": status["needs_attention"],
                "last_recovery": status["last_recovery"],
                "recovery_status": status["recovery_status"],
            })

        return metrics

    def get_summary(self) -> dict[str, Any]:
        providers = self.get_provider_metrics()
        error_counts: dict[str, int] = {}
        for provider in providers:
            for category, count in provider["error_counts"].items():
                error_counts[category] = (
                    error_counts.get(category, 0) + count
                )

        return {
            "providers_registered": len(providers),
            "healthy_providers": sum(
                provider["health"] == "Healthy"
                for provider in providers
            ),
            "request_attempts": sum(
                provider["request_attempts"]
                for provider in providers
            ),
            "successful_requests": sum(
                provider["successful_requests"]
                for provider in providers
            ),
            "failed_requests": sum(
                provider["failed_requests"]
                for provider in providers
            ),
            "failover_events": self.monitor.failover_events,
            "error_counts": error_counts,
        }

    def get_provider_comparison(self) -> list[dict[str, Any]]:
        return self.get_provider_metrics()

    def get_latency_history(self) -> list[dict[str, Any]]:
        history = []
        for provider in self.get_provider_metrics():
            for measurement in provider["latency_history"]:
                history.append({
                    "provider": provider["provider"],
                    "timestamp": measurement["timestamp"],
                    "latency_seconds": measurement["latency"],
                })
        return history

    def get_routing_info(self) -> dict[str, Any]:
        ranking = self.router.get_ranking()
        ranked_providers = [
            {
                "rank": index,
                "provider": item["name"],
                "average_latency": (
                    item["latency"]
                    if isfinite(item["latency"])
                    else None
                ),
            }
            for index, item in enumerate(ranking, start=1)
        ]
        return {
            "eligible_providers": [
                item["provider"] for item in ranked_providers
            ],
            "ranking": ranked_providers,
            "preferred_provider": (
                ranked_providers[0]["provider"]
                if ranked_providers
                else None
            ),
        }

    def get_failover_history(self) -> list[dict[str, Any]]:
        return self.monitor.get_failover_history()
