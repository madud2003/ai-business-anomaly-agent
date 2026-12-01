from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from enum import Enum
import math
from typing import Any


class ErrorCategory(str, Enum):
    RATE_LIMIT = "RATE_LIMIT"
    QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"
    AUTHENTICATION = "AUTHENTICATION"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    TIMEOUT = "TIMEOUT"
    SERVER_ERROR = "SERVER_ERROR"
    CONNECTION_ERROR = "CONNECTION_ERROR"
    INVALID_REQUEST = "INVALID_REQUEST"
    INVALID_RESPONSE = "INVALID_RESPONSE"
    TOOL_ERROR = "TOOL_ERROR"
    UNKNOWN = "UNKNOWN"


SAFE_ERROR_MESSAGES = {
    ErrorCategory.RATE_LIMIT: "The provider rate limit was reached.",
    ErrorCategory.QUOTA_EXHAUSTED: "The provider quota is exhausted.",
    ErrorCategory.AUTHENTICATION: "Provider authentication failed.",
    ErrorCategory.PERMISSION_DENIED: "Provider access was denied.",
    ErrorCategory.TIMEOUT: "The provider request timed out.",
    ErrorCategory.SERVER_ERROR: "The provider returned a server error.",
    ErrorCategory.CONNECTION_ERROR: "Could not connect to the provider.",
    ErrorCategory.INVALID_REQUEST: "The provider rejected the request.",
    ErrorCategory.INVALID_RESPONSE: "The provider returned an invalid response.",
    ErrorCategory.TOOL_ERROR: "The provider returned an invalid tool request.",
    ErrorCategory.UNKNOWN: "The provider request failed.",
}

DEFAULT_RETRYABLE_CATEGORIES = frozenset({
    ErrorCategory.RATE_LIMIT,
    ErrorCategory.TIMEOUT,
    ErrorCategory.SERVER_ERROR,
    ErrorCategory.CONNECTION_ERROR,
})


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


class ProviderError(Exception):
    def __init__(
        self,
        category: ErrorCategory,
        provider_name: str | None = None,
        *,
        retryable: bool | None = None,
        retry_after: float | None = None,
        status_code: int | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.category = ErrorCategory(category)
        self.provider_name = provider_name
        self.safe_message = SAFE_ERROR_MESSAGES[self.category]
        self.retryable = (
            self.category in DEFAULT_RETRYABLE_CATEGORIES
            if retryable is None
            else retryable
        )
        if type(self.retryable) is not bool:
            raise TypeError("retryable must be a boolean.")
        self.retry_after = (
            retry_after
            if _is_finite_number(retry_after)
            and retry_after >= 0
            else None
        )
        self.status_code = (
            status_code
            if isinstance(status_code, int)
            and not isinstance(status_code, bool)
            else None
        )
        safe_metadata = metadata or {}
        self.metadata = {
            "sdk_error_type": safe_metadata["sdk_error_type"]
        } if isinstance(safe_metadata.get("sdk_error_type"), str) else {}
        super().__init__(self.safe_message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category.value,
            "provider": self.provider_name,
            "safe_message": self.safe_message,
            "retryable": self.retryable,
            "retry_after": self.retry_after,
            "status_code": self.status_code,
        }


def classify_provider_error(
    error: BaseException,
    provider_name: str | None = None,
) -> ProviderError:
    if isinstance(error, ProviderError):
        if provider_name and not error.provider_name:
            return ProviderError(
                error.category,
                provider_name,
                retryable=error.retryable,
                retry_after=error.retry_after,
                status_code=error.status_code,
                metadata=error.metadata,
            )
        return error

    status_code = _status_code(error)
    class_name = type(error).__name__.lower()
    markers = _error_markers(error)
    marker_text = " ".join(markers).lower()
    message_text = str(error).lower()
    retry_after = _retry_after(error)

    quota_signals = (
        "quota",
        "resource_exhausted",
        "resource exhausted",
        "daily limit",
        "billing limit",
    )
    structured_markers = " ".join(
        _structured_error_markers(error)
    ).lower()
    if any(signal in structured_markers for signal in quota_signals):
        category = ErrorCategory.QUOTA_EXHAUSTED
    elif (
        "authentication" in class_name
        or "unauthorized" in class_name
        or status_code == 401
        or "invalid api key" in message_text
        or "authentication failed" in message_text
    ):
        category = ErrorCategory.AUTHENTICATION
    elif (
        "permissiondenied" in class_name
        or "forbidden" in class_name
        or status_code == 403
        or "permission denied" in message_text
    ):
        category = ErrorCategory.PERMISSION_DENIED
    elif (
        any(signal in marker_text or signal in message_text for signal in quota_signals)
        and status_code in {None, 429}
    ):
        category = ErrorCategory.QUOTA_EXHAUSTED
    elif (
        "ratelimit" in class_name
        or status_code == 429
        or "too many requests" in message_text
    ):
        category = ErrorCategory.RATE_LIMIT
    elif "timeout" in class_name or status_code in {408, 504}:
        category = ErrorCategory.TIMEOUT
    elif "connection" in class_name or isinstance(error, ConnectionError):
        category = ErrorCategory.CONNECTION_ERROR
    elif "badrequest" in class_name or status_code in {400, 422}:
        category = ErrorCategory.INVALID_REQUEST
    elif "invalid request" in message_text:
        category = ErrorCategory.INVALID_REQUEST
    elif status_code is not None and 500 <= status_code <= 599:
        category = ErrorCategory.SERVER_ERROR
    elif status_code == 401:
        category = ErrorCategory.AUTHENTICATION
    elif status_code == 403:
        category = ErrorCategory.PERMISSION_DENIED
    elif status_code in {400, 404, 413, 422}:
        category = ErrorCategory.INVALID_REQUEST
    else:
        category = ErrorCategory.UNKNOWN

    return ProviderError(
        category,
        provider_name,
        retry_after=retry_after,
        status_code=status_code,
        metadata={"sdk_error_type": type(error).__name__},
    )


def _status_code(error: BaseException) -> int | None:
    for candidate in (
        getattr(error, "status_code", None),
        getattr(error, "code", None),
    ):
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            return candidate

    for item in _walk_error_data(getattr(error, "response_json", None)):
        if isinstance(item, dict):
            code = item.get("code")
            if isinstance(code, int) and not isinstance(code, bool):
                return code
    return None


def _error_markers(error: BaseException) -> list[str]:
    markers = []
    for value in (
        getattr(error, "status", None),
        getattr(error, "code", None),
        getattr(error, "message", None),
        str(error),
    ):
        if isinstance(value, str):
            markers.append(value)
        elif isinstance(value, int):
            markers.append(str(value))

    for item in _walk_error_data(getattr(error, "response_json", None)):
        if isinstance(item, dict):
            for key in ("status", "reason", "code", "message"):
                value = item.get(key)
                if isinstance(value, str):
                    markers.append(value)
    return markers


def _structured_error_markers(error: BaseException) -> list[str]:
    markers = []
    for value in (
        getattr(error, "status", None),
        getattr(error, "code", None),
    ):
        if isinstance(value, (str, int)):
            markers.append(str(value))

    for item in _walk_error_data(getattr(error, "response_json", None)):
        if isinstance(item, dict):
            for key in ("status", "reason", "code", "message"):
                value = item.get(key)
                if isinstance(value, (str, int)):
                    markers.append(str(value))
    return markers


def _walk_error_data(value: Any, depth: int = 0):
    if depth > 4:
        return
    if isinstance(value, dict):
        yield value
        for nested in value.values():
            yield from _walk_error_data(nested, depth + 1)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            yield from _walk_error_data(nested, depth + 1)


def _retry_after(error: BaseException) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        try:
            header_items = headers.items()
        except AttributeError:
            header_items = ()
        normalized_headers = {
            str(name).lower(): value
            for name, value in header_items
        }
        for name in ("retry-after", "retry-after-ms"):
            seconds = _parse_retry_after(
                normalized_headers.get(name),
                milliseconds=name.endswith("-ms"),
            )
            if seconds is not None:
                return seconds

    for item in _walk_error_data(getattr(error, "response_json", None)):
        if not isinstance(item, dict):
            continue
        for key in ("retryAfter", "retry_after", "retryDelay", "retry_delay"):
            seconds = _parse_retry_after(item.get(key))
            if seconds is not None:
                return seconds
    return None


def _parse_retry_after(value: Any, milliseconds: bool = False) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            seconds = float(value) / (1000 if milliseconds else 1)
        except OverflowError:
            return None
        return seconds if _is_finite_number(seconds) and seconds >= 0 else None

    if not isinstance(value, str):
        return None

    cleaned = value.strip()
    if not cleaned:
        return None

    try:
        seconds = float(cleaned)
        if milliseconds:
            seconds /= 1000
        return seconds if _is_finite_number(seconds) and seconds >= 0 else None
    except ValueError:
        pass

    if cleaned.endswith("s"):
        try:
            seconds = float(cleaned[:-1])
            return max(0.0, seconds) if _is_finite_number(seconds) else None
        except (ValueError, OverflowError):
            return None

    try:
        retry_time = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError, OverflowError):
        return None
    if retry_time.tzinfo is None:
        retry_time = retry_time.replace(tzinfo=timezone.utc)
    return max(0.0, (retry_time - datetime.now(timezone.utc)).total_seconds())
