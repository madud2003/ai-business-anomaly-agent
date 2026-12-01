from collections.abc import Mapping, Sequence
from typing import Any

from jsonschema import Draft202012Validator


MAX_ANOMALY_HISTORY_LIMIT = 20
MAX_ACTIVE_ALERT_LIMIT = 100


JSON_SCHEMA_TYPES = {
    "array",
    "boolean",
    "integer",
    "number",
    "object",
    "string",
}


UNIFIED_TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "get_anomaly_history",
        "description": (
            "Retrieve recent anomaly records for a business metric."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "metric": {
                    "type": "string",
                    "description": "Business metric to retrieve.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of anomaly records.",
                    "minimum": 1,
                    "maximum": MAX_ANOMALY_HISTORY_LIMIT,
                },
            },
            "required": ["metric"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_metric_summary",
        "description": (
            "Retrieve summary statistics for a business metric."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "metric": {
                    "type": "string",
                    "description": "Business metric to summarize.",
                },
            },
            "required": ["metric"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_active_alerts",
        "description": "Retrieve active business alerts.",
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Optional maximum number of alerts.",
                    "minimum": 1,
                    "maximum": MAX_ACTIVE_ALERT_LIMIT,
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
)

ALLOWED_TOOL_NAMES = frozenset(
    tool["name"] for tool in UNIFIED_TOOL_DEFINITIONS
)
_TOOL_VALIDATORS = {
    tool["name"]: Draft202012Validator(tool["parameters"])
    for tool in UNIFIED_TOOL_DEFINITIONS
}


def validate_tool_arguments(name: Any, arguments: Any) -> bool:
    if not isinstance(name, str) or not isinstance(arguments, Mapping):
        return False
    validator = _TOOL_VALIDATORS.get(name)
    return validator is not None and validator.is_valid(dict(arguments))


def validate_tool_definitions(
    tool_definitions: Sequence[Mapping[str, Any]],
) -> None:
    if isinstance(tool_definitions, (str, bytes)) or not isinstance(
        tool_definitions, Sequence
    ):
        raise TypeError("Tool definitions must be a sequence.")

    names = set()

    for index, tool in enumerate(tool_definitions):
        if not isinstance(tool, Mapping):
            raise TypeError(f"Tool definition at index {index} must be a mapping.")

        name = tool.get("name")
        description = tool.get("description")
        parameters = tool.get("parameters")

        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Tool definition at index {index} has no valid name.")

        if name not in ALLOWED_TOOL_NAMES:
            raise ValueError(f"Tool name is not allowlisted: {name}")

        if name in names:
            raise ValueError(f"Duplicate tool name: {name}")
        names.add(name)

        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"Tool {name} must have a description.")

        _validate_schema(parameters, f"{name}.parameters")

        if parameters.get("type") != "object":
            raise ValueError(f"Tool {name} parameters must have type 'object'.")


def _validate_schema(schema: Any, path: str) -> None:
    if not isinstance(schema, Mapping):
        raise TypeError(f"JSON Schema at {path} must be a mapping.")

    schema_type = schema.get("type")
    if schema_type not in JSON_SCHEMA_TYPES:
        raise ValueError(
            f"Unsupported JSON Schema type at {path}: {schema_type!r}."
        )

    if schema_type == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])

        if not isinstance(properties, Mapping):
            raise TypeError(f"JSON Schema properties at {path} must be a mapping.")

        if not isinstance(required, list) or any(
            not isinstance(name, str) for name in required
        ):
            raise TypeError(f"JSON Schema required at {path} must be a list of strings.")

        missing_properties = set(required) - set(properties)
        if missing_properties:
            raise ValueError(
                f"JSON Schema at {path} requires undefined properties: "
                f"{sorted(missing_properties)}."
            )

        additional_properties = schema.get("additionalProperties")
        if additional_properties is not None and not isinstance(
            additional_properties, bool
        ):
            raise TypeError(
                f"JSON Schema additionalProperties at {path} must be a boolean."
            )

        for name, property_schema in properties.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"JSON Schema at {path} has an invalid property name.")
            _validate_schema(property_schema, f"{path}.{name}")

    elif schema_type == "array":
        if "items" not in schema:
            raise ValueError(f"JSON Schema array at {path} must define items.")
        _validate_schema(schema["items"], f"{path}.items")
