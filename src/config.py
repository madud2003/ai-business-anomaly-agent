import math
import os


class ConfigurationError(ValueError):
    """Raised when an environment setting is invalid."""


def positive_int_setting(
    name: str,
    default: int,
    *,
    maximum: int,
) -> int:
    if type(default) is not int or not 1 <= default <= maximum:
        raise ValueError("The integer setting default is invalid.")

    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default

    try:
        value = int(raw_value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be an integer.") from error

    if not 1 <= value <= maximum:
        raise ConfigurationError(
            f"{name} must be between 1 and {maximum}."
        )
    return value


def non_negative_int_setting(
    name: str,
    default: int,
    *,
    maximum: int,
) -> int:
    if type(default) is not int or not 0 <= default <= maximum:
        raise ValueError("The integer setting default is invalid.")

    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default

    try:
        value = int(raw_value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be an integer.") from error

    if not 0 <= value <= maximum:
        raise ConfigurationError(
            f"{name} must be between 0 and {maximum}."
        )
    return value


def positive_float_value(
    name: str,
    value: int | float,
    *,
    maximum: float,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(
            f"{name} must be greater than 0 and no more than {maximum}."
        )
    try:
        is_finite = math.isfinite(value)
    except OverflowError:
        is_finite = False
    if (
        not is_finite
        or value <= 0
        or value > maximum
    ):
        raise ConfigurationError(
            f"{name} must be greater than 0 and no more than {maximum}."
        )
    return float(value)


def positive_float_setting(
    name: str,
    default: float,
    *,
    maximum: float,
) -> float:
    default_value = positive_float_value(
        name,
        default,
        maximum=maximum,
    )
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default_value

    try:
        value = float(raw_value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a number.") from error

    return positive_float_value(name, value, maximum=maximum)
