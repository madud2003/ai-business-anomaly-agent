import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from src.providers.base_provider import BaseLLMProvider
from src.providers.nvidia_provider import NVIDIAProvider
from src.providers.nvidia_tool_converter import convert_to_nvidia_tools
from src.providers.unified_tools import UNIFIED_TOOL_DEFINITIONS


EXPECTED_TYPES = {
    "get_anomaly_history": {
        "metric": "string",
        "limit": "integer",
    },
    "get_metric_summary": {
        "metric": "string",
    },
    "get_active_alerts": {
        "limit": "integer",
    },
}

EXPECTED_REQUIRED = {
    "get_anomaly_history": ["metric"],
    "get_metric_summary": ["metric"],
    "get_active_alerts": [],
}


class ToolConverterTests(unittest.TestCase):
    def setUp(self):
        self.tools = convert_to_nvidia_tools()

    def test_nvidia_conversion_preserves_unified_tool_schemas(self):
        self.assertEqual(len(self.tools), 3)

        for tool in self.tools:
            self.assertEqual(tool["type"], "function")

            function = tool["function"]
            name = function["name"]
            self.assertIn(name, EXPECTED_TYPES)
            self.assertTrue(function["description"])
            parameters = function["parameters"]
            self.assertEqual(parameters["type"], "object")
            self.assertEqual(
                parameters["required"],
                EXPECTED_REQUIRED[name],
            )
            self.assertNotIn("additionalProperties", parameters)
            self.assertEqual(
                {
                    property_name: schema["type"]
                    for property_name, schema in parameters["properties"].items()
                },
                EXPECTED_TYPES[name],
            )

    def test_provider_passes_converted_tools_to_sdk(self):
        request = Mock(
            return_value=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="NVIDIA response",
                            tool_calls=None,
                        ),
                        finish_reason="stop",
                    )
                ]
            )
        )
        provider = object.__new__(NVIDIAProvider)
        BaseLLMProvider.__init__(provider, "nvidia-test")
        provider.client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=request),
            )
        )

        provider.generate(
            messages=[{"role": "user", "content": "test"}],
            tools=UNIFIED_TOOL_DEFINITIONS,
        )

        self.assertEqual(
            request.call_args.kwargs["tools"],
            convert_to_nvidia_tools(),
        )

    def test_rejects_non_allowlisted_tool(self):
        invalid_tool = copy.deepcopy(UNIFIED_TOOL_DEFINITIONS[0])
        invalid_tool["name"] = "execute_sql"

        with self.assertRaisesRegex(ValueError, "not allowlisted"):
            convert_to_nvidia_tools([invalid_tool])


if __name__ == "__main__":
    unittest.main()
