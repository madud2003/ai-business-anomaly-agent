import time
from collections import deque

from src.providers.errors import ErrorCategory, ProviderError


class ProviderMonitor:

    def __init__(
        self,
        window_size=10,
        cooldown_seconds=60,
        failover_history_size=100,
        rate_limit_cooldown_seconds=60,
        quota_cooldown_seconds=3600,
    ):
        if type(window_size) is not int or window_size < 1:
            raise ValueError("window_size must be a positive integer.")
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds cannot be negative.")
        if (
            type(failover_history_size) is not int
            or failover_history_size < 1
        ):
            raise ValueError(
                "failover_history_size must be a positive integer."
            )
        if rate_limit_cooldown_seconds < 0 or quota_cooldown_seconds < 0:
            raise ValueError("Suppression durations cannot be negative.")

        self.window_size = window_size
        self.cooldown_seconds = cooldown_seconds
        self.rate_limit_cooldown_seconds = rate_limit_cooldown_seconds
        self.quota_cooldown_seconds = quota_cooldown_seconds
        self.providers = {}
        self.failover_events = 0
        self.failover_history = deque(maxlen=failover_history_size)

    def register(self, provider_name, available=True):
        if provider_name in self.providers:
            self.providers[provider_name]["available"] = available
            return

        self.providers[provider_name] = {
            "latencies": deque(maxlen=self.window_size),
            "latency_history": deque(maxlen=self.window_size),
            "failure_count": 0,
            "request_attempts": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "last_success": None,
            "last_failure": None,
            "last_recovery": None,
            "cooldown_until": 0,
            "available": available,
            "error_counts": {},
            "last_error_category": None,
            "suppression_reason": None,
            "suppressed_until": None,
            "suppression_permanent": False,
            "needs_attention": False,
        }

    def record_success(self, provider_name, latency):
        state = self.providers[provider_name]

        timestamp = time.time()
        was_recovering = (
            state["failure_count"] > 0
            or state["suppression_reason"] is not None
            or state["cooldown_until"] > timestamp
        )
        state["request_attempts"] += 1
        state["successful_requests"] += 1
        state["latencies"].append(latency)
        state["latency_history"].append({
            "timestamp": timestamp,
            "latency": latency,
        })
        state["failure_count"] = 0
        state["last_success"] = timestamp
        state["cooldown_until"] = 0
        if was_recovering:
            state["last_recovery"] = timestamp
        if not state["suppression_permanent"]:
            state["suppression_reason"] = None
            state["suppressed_until"] = None
            state["needs_attention"] = False

    def record_failure(
        self,
        provider_name,
        error_category: ErrorCategory | str | None = None,
    ):
        state = self.providers[provider_name]

        state["request_attempts"] += 1
        state["failed_requests"] += 1
        state["failure_count"] += 1
        state["last_failure"] = time.time()
        if error_category is not None:
            category = ErrorCategory(error_category).value
            counts = state["error_counts"]
            counts[category] = counts.get(category, 0) + 1
            state["last_error_category"] = category

        # Temporary cooldown after 3 consecutive failures
        if state["failure_count"] >= 3:
            state["cooldown_until"] = (
                time.time() + self.cooldown_seconds
            )

    def apply_error_policy(
        self,
        provider_name: str,
        error: ProviderError,
    ) -> None:
        category = error.category

        if category in {
            ErrorCategory.AUTHENTICATION,
            ErrorCategory.PERMISSION_DENIED,
        }:
            self.suppress(
                provider_name,
                reason=category.value,
                permanent=True,
                needs_attention=True,
            )
        elif category == ErrorCategory.QUOTA_EXHAUSTED:
            duration = max(
                self.quota_cooldown_seconds,
                error.retry_after or 0,
            )
            self.suppress(
                provider_name,
                reason=category.value,
                duration=duration,
            )
        elif category == ErrorCategory.RATE_LIMIT:
            duration = (
                error.retry_after
                if error.retry_after is not None
                else self.rate_limit_cooldown_seconds
            )
            self.suppress(
                provider_name,
                reason=category.value,
                duration=duration,
            )

    def suppress(
        self,
        provider_name: str,
        *,
        reason: ErrorCategory | str,
        duration: float | None = None,
        permanent: bool = False,
        needs_attention: bool = False,
    ) -> None:
        reason = ErrorCategory(reason).value
        state = self.providers[provider_name]
        state["suppression_reason"] = reason
        state["suppression_permanent"] = permanent
        state["needs_attention"] = needs_attention
        state["suppressed_until"] = (
            None
            if permanent
            else time.time() + max(0.0, duration or 0.0)
        )

    def clear_suppression(self, provider_name: str) -> None:
        state = self.providers[provider_name]
        state["suppression_reason"] = None
        state["suppressed_until"] = None
        state["suppression_permanent"] = False
        state["needs_attention"] = False
        state["cooldown_until"] = 0
        state["failure_count"] = 0
        state["last_recovery"] = time.time()

    def record_failover(
        self,
        failed_provider,
        fallback_provider,
        reason=None,
    ):
        if reason is not None:
            try:
                reason = ErrorCategory(reason).value
            except (TypeError, ValueError):
                reason = ErrorCategory.UNKNOWN.value
        event = {
            "timestamp": time.time(),
            "failed_provider": failed_provider,
            "fallback_provider": fallback_provider,
            "reason": reason,
        }
        self.failover_events += 1
        self.failover_history.append(event)

    def is_eligible(self, provider_name):
        state = self.providers[provider_name]
        now = time.time()

        return (
            state["available"]
            and not state["suppression_permanent"]
            and now >= state["cooldown_until"]
            and (
                state["suppressed_until"] is None
                or now >= state["suppressed_until"]
            )
        )

    def get_average_latency(self, provider_name):
        state = self.providers[provider_name]

        latencies = state["latencies"]

        if not latencies:
            return float("inf")

        return sum(latencies) / len(latencies)

    def get_status(self, provider_name):
        state = self.providers[provider_name]
        now = time.time()
        cooling_down = now < state["cooldown_until"]
        suppressed = (
            state["suppression_permanent"]
            or (
                state["suppressed_until"] is not None
                and now < state["suppressed_until"]
            )
        )

        if not state["available"]:
            health = "Unavailable"
        elif state["needs_attention"]:
            health = "Needs attention"
        elif suppressed:
            health = "Suppressed"
        elif cooling_down:
            health = "Cooling down"
        elif not state["request_attempts"]:
            health = "Unknown"
        elif state["failure_count"]:
            health = (
                "Degraded"
                if state["successful_requests"]
                else "Unavailable"
            )
        else:
            health = "Healthy"

        if state["needs_attention"]:
            recovery_status = "Needs attention"
        elif suppressed:
            recovery_status = "Suppressed"
        elif state["failure_count"]:
            recovery_status = "Failing"
        elif state["last_recovery"] is not None:
            recovery_status = "Recovered"
        elif state["request_attempts"]:
            recovery_status = "Operational"
        else:
            recovery_status = "Unknown"

        return {
            "provider": provider_name,
            "eligible": self.is_eligible(provider_name),
            "average_latency": self.get_average_latency(provider_name),
            "failure_count": state["failure_count"],
            "request_attempts": state["request_attempts"],
            "successful_requests": state["successful_requests"],
            "failed_requests": state["failed_requests"],
            "last_success": state["last_success"],
            "last_failure": state["last_failure"],
            "last_recovery": state["last_recovery"],
            "cooldown_until": state["cooldown_until"],
            "cooling_down": cooling_down,
            "available": state["available"],
            "error_counts": dict(state["error_counts"]),
            "last_error_category": state["last_error_category"],
            "suppression_reason": state["suppression_reason"],
            "suppressed_until": state["suppressed_until"],
            "suppressed": suppressed,
            "suppression_permanent": state["suppression_permanent"],
            "needs_attention": state["needs_attention"],
            "recovery_status": recovery_status,
            "health": health,
            "latency_history": list(state["latency_history"]),
        }

    def get_failover_history(self):
        return [dict(event) for event in self.failover_history]

    def reset(self):
        for provider_name, state in self.providers.items():
            available = state["available"]
            self.providers[provider_name] = {
                "latencies": deque(maxlen=self.window_size),
                "latency_history": deque(maxlen=self.window_size),
                "failure_count": 0,
                "request_attempts": 0,
                "successful_requests": 0,
                "failed_requests": 0,
                "last_success": None,
                "last_failure": None,
                "last_recovery": None,
                "cooldown_until": 0,
                "available": available,
                "error_counts": {},
                "last_error_category": None,
                "suppression_reason": None,
                "suppressed_until": None,
                "suppression_permanent": False,
                "needs_attention": False,
            }

        self.failover_events = 0
        self.failover_history.clear()