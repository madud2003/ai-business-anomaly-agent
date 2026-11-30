from collections.abc import Mapping, Sequence
from typing import Any

from google.genai import types

from src.providers.unified_tools import (
    JSON_SCHEMA_TYPES,
    UNIFIED_TOOL_DEFINITIONS,
    validate_tool_definitions,
)


_GEMINI_TYPES = {
    "array": types.Type.ARRAY,
    "boolean": types.Type.BOOLEAN,
    "integer": types.Type.INTEGER,
    "number": types.Type.NUMBER,
    "object": types.Type.OBJECT,
    "string": types.Type.STRING,
}

_SCHEMA_FIELD_NAMES = {
    "additionalProperties": "additional_properties",
    "maxItems": "max_items",
    "maxLength": "max_length",
    "maxProperties": "max_properties",
    "minItems": "min_items",
    "minLength": "min_length",
    "minProperties": "min_properties",
}


def _convert_schema(schema: Mapping[str, Any]) -> types.Schema:
    schema_type = schema["type"]

    if schema_type not in JSON_SCHEMA_TYPES:
        raise ValueError(f"Unsupported JSON Schema type: {schema_type!r}.")

    converted: dict[str, Any] = {
        "type": _GEMINI_TYPES[schema_type],
    }

    for field in (
        "description",
        "default",
        "enum",
        "format",
        "maximum",
        "minimum",
        "pattern",
        "required",
        "title",
    ):
        if field in schema:
            converted[field] = schema[field]

    for source_name, target_name in _SCHEMA_FIELD_NAMES.items():
        if source_name in schema:
            converted[target_name] = schema[source_name]

    if schema_type == "object":
        converted["properties"] = {
            name: _convert_schema(property_schema)
            for name, property_schema in schema.get("properties", {}).items()
        }

    if schema_type == "array":
        converted["items"] = _convert_schema(schema["items"])

    return types.Schema(**converted)


def convert_to_gemini_tools(
    tool_definitions: Sequence[Mapping[str, Any]] = UNIFIED_TOOL_DEFINITIONS,
) -> list[types.Tool]:
    validate_tool_definitions(tool_definitions)

    if not tool_definitions:
        return []

    declarations = [
        types.FunctionDeclaration(
            name=tool["name"],
            description=tool["description"],
            parameters=_convert_schema(tool["parameters"]),
        )
        for tool in tool_definitions
    ]

    return [
        types.Tool(function_declarations=declarations)
    ]
