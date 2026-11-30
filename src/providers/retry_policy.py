from collections.abc import Iterable
import random

from src.providers.errors import (
    DEFAULT_RETRYABLE_CATEGORIES,
    ErrorCategory,
    ProviderError,
)


class RetryPolicy:
    """Bounded, router-owned retry policy for transient provider failures."""

    def __init__(
        self,
        max_attempts: int = 2,
        initial_delay_seconds: float = 0.25,
        max_delay_seconds: float = 2.0,
        exponential_base: float = 2.0,
        jitter_fraction: float = 0.1,
        retryable_categories: Iterable[ErrorCategory] = (
            DEFAULT_RETRYABLE_CATEGORIES
        ),
        allow_quota_retries: bool = False,
    ):
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer.")
        if initial_delay_seconds < 0 or max_delay_seconds < 0:
            raise ValueError("Retry delays cannot be negative.")
        if exponential_base < 1:
            raise ValueError("exponential_base must be at least 1.")
        if not 0 <= jitter_fraction <= 1:
            raise ValueError("jitter_fraction must be between 0 and 1.")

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
