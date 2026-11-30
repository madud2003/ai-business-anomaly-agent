from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from src.providers.unified_tools import (
    UNIFIED_TOOL_DEFINITIONS,
    validate_tool_definitions,
)


def convert_to_nvidia_tools(
    tool_definitions: Sequence[Mapping[str, Any]] = UNIFIED_TOOL_DEFINITIONS,
) -> list[dict[str, Any]]:
    validate_tool_definitions(tool_definitions)

    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": deepcopy(tool["parameters"]),
            },
        }
        for tool in tool_definitions
    ]
