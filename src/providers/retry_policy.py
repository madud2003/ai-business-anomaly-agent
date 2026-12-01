from collections.abc import Iterable
import math
import random

from src.config import positive_int_setting
from src.providers.errors import (
    DEFAULT_RETRYABLE_CATEGORIES,
    ErrorCategory,
    ProviderError,
)


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


class RetryPolicy:
    """Bounded, router-owned retry policy for transient provider failures."""

    def __init__(
        self,
        max_attempts: int | None = None,
        initial_delay_seconds: float = 0.25,
        max_delay_seconds: float = 2.0,
        exponential_base: float = 2.0,
        jitter_fraction: float = 0.1,
        retryable_categories: Iterable[ErrorCategory] = (
            DEFAULT_RETRYABLE_CATEGORIES
        ),
        allow_quota_retries: bool = False,
    ):
        if max_attempts is None:
            max_attempts = positive_int_setting(
                "PROVIDER_MAX_ATTEMPTS",
                2,
                maximum=5,
            )
        if type(max_attempts) is not int or not 1 <= max_attempts <= 10:
            raise ValueError("max_attempts must be between 1 and 10.")
        if (
            not _is_finite_number(initial_delay_seconds)
            or not _is_finite_number(max_delay_seconds)
            or initial_delay_seconds < 0
            or initial_delay_seconds > 120
            or max_delay_seconds < 0
            or max_delay_seconds > 120
        ):
            raise ValueError(
                "Retry delays must be finite and between 0 and 120 seconds."
            )
        if (
            not _is_finite_number(exponential_base)
            or exponential_base < 1
            or exponential_base > 10
        ):
            raise ValueError("exponential_base must be between 1 and 10.")
        if (
            not _is_finite_number(jitter_fraction)
            or not 0 <= jitter_fraction <= 1
        ):
            raise ValueError("jitter_fraction must be between 0 and 1.")
        if type(allow_quota_retries) is not bool:
            raise TypeError("allow_quota_retries must be a boolean.")

        self.max_attempts = max_attempts
        self.initial_delay_seconds = initial_delay_seconds
        self.max_delay_seconds = max_delay_seconds
        self.exponential_base = exponential_base
        self.jitter_fraction = jitter_fraction
        self.retryable_categories = frozenset(
            ErrorCategory(category) for category in retryable_categories
        )
        self.allow_quota_retries = allow_quota_retries

    def delay_before_retry(
        self,
        error: ProviderError,
        failed_attempt: int,
    ) -> float | None:
        if type(failed_attempt) is not int or failed_attempt < 1:
            raise ValueError("failed_attempt must be a positive integer.")
        if failed_attempt >= self.max_attempts:
            return None
        if error.category not in self.retryable_categories:
            return None
        if error.category == ErrorCategory.QUOTA_EXHAUSTED:
            if not self.allow_quota_retries:
                return None
        elif not error.retryable:
            return None

        if error.retry_after is not None:
            if error.retry_after > self.max_delay_seconds:
                return None
            return error.retry_after

        delay = self.initial_delay_seconds * (
            self.exponential_base ** (failed_attempt - 1)
        )
        delay = min(delay, self.max_delay_seconds)
        jitter = random.uniform(0, delay * self.jitter_fraction)
        return min(delay + jitter, self.max_delay_seconds)
