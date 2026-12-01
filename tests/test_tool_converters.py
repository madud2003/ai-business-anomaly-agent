import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from google.genai import types

from src.providers.base_provider import BaseLLMProvider
from src.providers.gemini_tool_converter import convert_to_gemini_tools
from src.providers.gemini_provider import GeminiProvider
from src.providers.nvidia_tool_converter import convert_to_nvidia_tools
from src.providers.nvidia_provider import NVIDIAProvider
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
        self.nvidia_tools = convert_to_nvidia_tools()
        self.gemini_tools = convert_to_gemini_tools()

    def test_nvidia_conversion_structure(self):
        self.assertEqual(len(self.nvidia_tools), 3)

        for tool in self.nvidia_tools:
            self.assertEqual(tool["type"], "function")

            function = tool["function"]
            name = function["name"]
            self.assertIn(name, EXPECTED_TYPES)
            self.assertTrue(function["description"])
            self.assertEqual(
                function["parameters"]["type"],
                "object"
            )
            self.assertEqual(
                function["parameters"]["required"],
                EXPECTED_REQUIRED[name]
            )

            properties = function["parameters"]["properties"]
            self.assertEqual(
                {
                    property_name: schema["type"]
                    for property_name, schema in properties.items()
                },
                EXPECTED_TYPES[name]
            )

    def test_gemini_conversion_uses_sdk_types(self):
        self.assertEqual(len(self.gemini_tools), 1)
        self.assertIsInstance(self.gemini_tools[0], types.Tool)

        declarations = self.gemini_tools[0].function_declarations
        self.assertEqual(len(declarations), 3)

        config = types.GenerateContentConfig(tools=self.gemini_tools)
        self.assertEqual(config.tools, self.gemini_tools)

        for declaration in declarations:
            name = declaration.name
            self.assertIn(name, EXPECTED_TYPES)
            self.assertTrue(declaration.description)
            self.assertEqual(
                declaration.parameters.type,
                types.Type.OBJECT
            )
            self.assertEqual(
                declaration.parameters.required or [],
                EXPECTED_REQUIRED[name]
            )

            properties = declaration.parameters.properties
            self.assertEqual(
                {
                    property_name: property_schema.type.value.lower()
                    for property_name, property_schema in properties.items()
                },
                EXPECTED_TYPES[name]
            )

    def test_conversion_consistency(self):
        nvidia_by_name = {
            tool["function"]["name"]: tool["function"]
            for tool in self.nvidia_tools
        }
        gemini_by_name = {
            declaration.name: declaration
            for declaration in self.gemini_tools[0].function_declarations
        }

        self.assertEqual(set(nvidia_by_name), set(gemini_by_name))

        for name, nvidia_function in nvidia_by_name.items():
            gemini_declaration = gemini_by_name[name]
            self.assertEqual(
                nvidia_function["description"],
                gemini_declaration.description
            )

            nvidia_parameters = nvidia_function["parameters"]
            gemini_parameters = gemini_declaration.parameters
            self.assertEqual(
                set(nvidia_parameters["properties"]),
                set(gemini_parameters.properties)
            )
            self.assertEqual(
                nvidia_parameters["required"],
                gemini_parameters.required or []
            )

    def test_providers_convert_unified_tools_before_calling_sdk(self):
        gemini_request = Mock(
            return_value=SimpleNamespace(
                text="Gemini response",
                function_calls=[]
            )
        )
        gemini_provider = object.__new__(GeminiProvider)
        BaseLLMProvider.__init__(gemini_provider, "gemini-test")
        gemini_provider.client = SimpleNamespace(
            models=SimpleNamespace(generate_content=gemini_request)
        )

        gemini_provider.generate(
            messages=[{"role": "user", "content": "test"}],
            tools=UNIFIED_TOOL_DEFINITIONS
        )

        gemini_sdk_tools = gemini_request.call_args.kwargs["config"]["tools"]
        self.assertIsInstance(gemini_sdk_tools[0], types.Tool)
        self.assertEqual(
            {
                declaration.name
                for declaration in gemini_sdk_tools[0].function_declarations
            },
            set(EXPECTED_TYPES)
        )

        nvidia_request = Mock(
            return_value=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="NVIDIA response",
                            tool_calls=None
                        ),
                        finish_reason="stop"
                    )
                ]
            )
        )
        nvidia_provider = object.__new__(NVIDIAProvider)
        BaseLLMProvider.__init__(nvidia_provider, "nvidia-test")
        nvidia_provider.client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=nvidia_request)
            )
        )

        nvidia_provider.generate(
            messages=[{"role": "user", "content": "test"}],
            tools=UNIFIED_TOOL_DEFINITIONS
        )

        self.assertEqual(
            nvidia_request.call_args.kwargs["tools"],
            convert_to_nvidia_tools()
        )

    def test_rejects_non_allowlisted_tool(self):
        invalid_tool = copy.deepcopy(UNIFIED_TOOL_DEFINITIONS[0])
        invalid_tool["name"] = "execute_sql"

        with self.assertRaisesRegex(ValueError, "not allowlisted"):
            convert_to_nvidia_tools([invalid_tool])

        with self.assertRaisesRegex(ValueError, "not allowlisted"):
            convert_to_gemini_tools([invalid_tool])


if __name__ == "__main__":
    unittest.main()
