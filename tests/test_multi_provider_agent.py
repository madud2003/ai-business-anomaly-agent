import copy
import json
import unittest
from unittest.mock import Mock

from src.multi_provider_agent import (
    FALLBACK_RESPONSE,
    MultiProviderAgent,
)
from src.providers.gemini_provider import _convert_messages as convert_gemini_messages
from src.providers.nvidia_provider import _convert_messages as convert_nvidia_messages
from src.providers.provider_monitor import ProviderMonitor
from src.providers.provider_router import ProviderRouter
from src.providers.response import LLMResponse, ToolCall


class DummyProvider:

    def __init__(self, name, responses):
        self.name = name
        self.responses = list(responses)
        self.messages = []
        self.tools = []

    @property
    def provider_name(self):
        return self.name

    def is_available(self):
        return True

    def generate(self, messages, tools=None):
        self.messages.append(copy.deepcopy(messages))
        self.tools.append(tools)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class MultiProviderAgentTests(unittest.TestCase):

    def make_agent(
        self,
        providers,
        dispatcher=None,
        max_iterations=5,
        max_history_messages=20,
    ):
        monitor = ProviderMonitor()
        for name in providers:
            monitor.register(name)

        router = ProviderRouter(providers, monitor)
        dispatcher = dispatcher or Mock(return_value={"ok": True})
        agent = MultiProviderAgent(
            router=router,
            tool_dispatcher=dispatcher,
            max_iterations=max_iterations,
            max_history_messages=max_history_messages,
        )
        return agent, monitor, dispatcher

    @staticmethod
    def response(provider, content=None, tool_calls=None, latency=0.01):
        return LLMResponse(
            content=content,
            tool_calls=tool_calls or [],
            provider=provider,
            model="test-model",
            latency=latency,
        )

    def test_normal_response_and_conversation_history(self):
        provider = DummyProvider(
            "gemini",
            [self.response("gemini", content="Revenue averaged 42.")],
        )
        agent, _, _ = self.make_agent(
            {"gemini": provider},
            max_history_messages=1,
        )

        answer = agent.run(
            "What is the current average?",
            conversation=[
                {"role": "user", "content": "Older question"},
                {"role": "assistant", "content": "Older answer"},
            ],
        )

        self.assertEqual(answer, "Revenue averaged 42.")
        self.assertEqual(
            provider.messages[0],
            [
                {"role": "assistant", "content": "Older answer"},
                {"role": "user", "content": "What is the current average?"},
            ],
        )
        self.assertEqual(provider.tools[0][0]["name"], "get_anomaly_history")

    def test_one_tool_call_and_final_response(self):
        provider = DummyProvider(
            "gemini",
            [
                self.response(
                    "gemini",
                    tool_calls=[
                        ToolCall(
                            id="summary-1",
                            name="get_metric_summary",
                            arguments={"metric": "revenue"},
                        )
                    ],
                ),
                self.response("gemini", content="Revenue mean is 42."),
            ],
        )
        dispatcher = Mock(return_value={"mean": 42})
        agent, _, _ = self.make_agent(
            {"gemini": provider},
            dispatcher=dispatcher,
        )

        answer = agent.run("What is the average revenue?")

        self.assertEqual(answer, "Revenue mean is 42.")
        dispatcher.assert_called_once_with(
            "get_metric_summary",
            {"metric": "revenue"},
        )
        self.assertEqual(
            provider.messages[1][-1],
            {
                "role": "tool",
                "tool_call_id": "summary-1",
                "name": "get_metric_summary",
                "content": {"mean": 42},
            },
        )

    def test_multiple_tool_calls(self):
        provider = DummyProvider(
            "nvidia",
            [
                self.response(
                    "nvidia",
                    tool_calls=[
                        ToolCall(
                            id="summary-1",
                            name="get_metric_summary",
                            arguments={"metric": "traffic"},
                        ),
                        ToolCall(
                            id="alerts-1",
                            name="get_active_alerts",
                            arguments={"limit": 2},
                        ),
                    ],
                ),
                self.response("nvidia", content="Traffic is summarized."),
            ],
        )
        dispatcher = Mock(side_effect=[{"maximum": 100}, [{"status": "Open"}]])
        agent, _, _ = self.make_agent(
            {"nvidia": provider},
            dispatcher=dispatcher,
        )

        answer = agent.run("Summarize traffic and active alerts.")

        self.assertEqual(answer, "Traffic is summarized.")
        self.assertEqual(dispatcher.call_count, 2)
        self.assertEqual(
            [message["role"] for message in provider.messages[1][-2:]],
            ["tool", "tool"],
        )

    def test_unknown_tool_is_rejected(self):
        provider = DummyProvider(
            "gemini",
            [
                self.response(
                    "gemini",
                    tool_calls=[
                        ToolCall(
                            id="unknown-1",
                            name="execute_sql",
                            arguments={},
                        )
                    ],
                ),
                self.response("gemini", content="That request is unsupported."),
            ],
        )
        dispatcher = Mock()
        agent, _, _ = self.make_agent(
            {"gemini": provider},
            dispatcher=dispatcher,
        )

        answer = agent.run("Run an unregistered tool.")

        self.assertEqual(answer, "That request is unsupported.")
        dispatcher.assert_not_called()
        self.assertEqual(
            provider.messages[1][-1]["content"],
            {"error": "Tool is not allowed."},
        )

    def test_invalid_tool_arguments_are_rejected(self):
        provider = DummyProvider(
            "gemini",
            [
                self.response(
                    "gemini",
                    tool_calls=[
                        ToolCall(
                            id="invalid-1",
                            name="get_metric_summary",
                            arguments={"metric": 42},
                        )
                    ],
                ),
                self.response("gemini", content="The arguments are invalid."),
            ],
        )
        dispatcher = Mock()
        agent, _, _ = self.make_agent(
            {"gemini": provider},
            dispatcher=dispatcher,
        )

        answer = agent.run("Summarize revenue.")

        self.assertEqual(answer, "The arguments are invalid.")
        dispatcher.assert_not_called()
        self.assertEqual(
            provider.messages[1][-1]["content"],
            {"error": "Invalid tool arguments."},
        )

    def test_unsupported_metric_is_rejected(self):
        provider = DummyProvider(
            "gemini",
            [
                self.response(
                    "gemini",
                    tool_calls=[
                        ToolCall(
                            id="invalid-metric-1",
                            name="get_metric_summary",
                            arguments={"metric": "unsupported_metric"},
                        )
                    ],
                ),
                self.response("gemini", content="The metric is unsupported."),
            ],
        )
        dispatcher = Mock()
        agent, _, _ = self.make_agent(
            {"gemini": provider},
            dispatcher=dispatcher,
        )

        answer = agent.run("Summarize an unsupported metric.")

        self.assertEqual(answer, "The metric is unsupported.")
        dispatcher.assert_not_called()
        self.assertEqual(
            provider.messages[1][-1]["content"],
            {"error": "Unsupported metric."},
        )

    def test_tool_execution_failure_returns_controlled_result(self):
        provider = DummyProvider(
            "gemini",
            [
                self.response(
                    "gemini",
                    tool_calls=[
                        ToolCall(
                            id="failure-1",
                            name="get_anomaly_history",
                            arguments={"metric": "refunds"},
                        )
                    ],
                ),
                self.response("gemini", content="The lookup failed."),
            ],
        )
        dispatcher = Mock(side_effect=RuntimeError("database unavailable"))
        agent, _, _ = self.make_agent(
            {"gemini": provider},
            dispatcher=dispatcher,
        )

        result = agent.run_result("Show refund anomaly history.")

        self.assertEqual(result.content, "The lookup failed.")
        self.assertEqual(result.source, "llm_generated")
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.error_category, "TOOL_ERROR")
        self.assertEqual(
            provider.messages[1][-1]["content"],
            {"error": "Tool execution failed."},
        )

    def test_provider_failover(self):
        nvidia = DummyProvider(
            "nvidia",
            [RuntimeError("NVIDIA unavailable")],
        )
        gemini = DummyProvider(
            "gemini",
            [self.response("gemini", content="Failover response.")],
        )
        agent, monitor, _ = self.make_agent({
            "nvidia": nvidia,
            "gemini": gemini,
        })

        answer = agent.run("Try either provider.")

        self.assertEqual(answer, "Failover response.")
        self.assertEqual(monitor.providers["nvidia"]["failure_count"], 1)
        self.assertEqual(monitor.providers["gemini"]["failure_count"], 0)

    def test_all_providers_unavailable(self):
        providers = {
            "nvidia": DummyProvider(
                "nvidia",
                [RuntimeError("NVIDIA unavailable")],
            ),
            "gemini": DummyProvider(
                "gemini",
                [RuntimeError("Gemini unavailable")],
            ),
        }
        agent, _, _ = self.make_agent(providers)

        self.assertEqual(agent.run("Try all providers."), FALLBACK_RESPONSE)

    def test_maximum_iteration_limit_stops_tool_execution(self):
        call = ToolCall(
            id="loop-1",
            name="get_active_alerts",
            arguments={},
        )
        provider = DummyProvider(
            "gemini",
            [
                self.response("gemini", tool_calls=[call]),
                self.response("gemini", tool_calls=[call]),
            ],
        )
        dispatcher = Mock(return_value=[])
        agent, _, _ = self.make_agent(
            {"gemini": provider},
            dispatcher=dispatcher,
            max_iterations=2,
        )

        answer = agent.run("Keep requesting alerts.")

        self.assertIn("maximum processing limit", answer)
        self.assertEqual(dispatcher.call_count, 1)
        self.assertEqual(len(provider.messages), 2)

    def test_provider_message_conversions(self):
        messages = [
            {"role": "user", "content": "Summarize revenue."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "tool-1",
                        "name": "get_metric_summary",
                        "arguments": {"metric": "revenue"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "tool-1",
                "name": "get_metric_summary",
                "content": {"mean": 42},
            },
        ]

        nvidia_messages = convert_nvidia_messages(messages)
        self.assertEqual(
            nvidia_messages[1]["tool_calls"][0]["function"]["arguments"],
            json.dumps({"metric": "revenue"}, separators=(",", ":")),
        )
        self.assertEqual(nvidia_messages[2]["content"], '{"mean":42}')

        gemini_messages, system_instruction = convert_gemini_messages(messages)
        self.assertIsNone(system_instruction)
        self.assertEqual(gemini_messages[1].role, "model")
        self.assertEqual(
            gemini_messages[1].parts[0].function_call.name,
            "get_metric_summary",
        )
        self.assertEqual(gemini_messages[2].role, "user")
        self.assertEqual(
            gemini_messages[2].parts[0].function_response.name,
            "get_metric_summary",
        )


if __name__ == "__main__":
    unittest.main()
