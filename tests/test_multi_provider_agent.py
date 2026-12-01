import copy
import unittest
from unittest.mock import Mock

from src.multi_provider_agent import (
    FALLBACK_RESPONSE,
    MultiProviderAgent,
)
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
        max_query_chars=None,
        max_context_chars=None,
        max_tool_calls_per_iteration=None,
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
            max_query_chars=max_query_chars,
            max_context_chars=max_context_chars,
            max_tool_calls_per_iteration=max_tool_calls_per_iteration,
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
            "primary",
            [self.response("primary", content="Revenue averaged 42.")],
        )
        agent, _, _ = self.make_agent(
            {"primary": provider},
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

    def test_system_context_precedes_conversation_messages(self):
        provider = DummyProvider(
            "primary",
            [self.response("primary", content="The evidence is clear.")],
        )
        agent, _, _ = self.make_agent({"primary": provider})

        agent.run_result(
            "What changed?",
            conversation=[
                {"role": "user", "content": "Earlier question"},
                {"role": "assistant", "content": "Earlier answer"},
            ],
            system_context="Selected date range contains anomaly evidence.",
        )

        messages = provider.messages[0]
        self.assertEqual(
            messages,
            [
                {
                    "role": "system",
                    "content": "Selected date range contains anomaly evidence.",
                },
                {"role": "user", "content": "Earlier question"},
                {"role": "assistant", "content": "Earlier answer"},
                {"role": "user", "content": "What changed?"},
            ],
        )

    def test_system_context_and_user_query_share_the_context_limit(self):
        provider = DummyProvider(
            "primary",
            [self.response("primary", content="unused")],
        )
        agent, _, _ = self.make_agent(
            {"primary": provider},
            max_query_chars=10,
            max_context_chars=10,
        )

        with self.assertRaisesRegex(ValueError, "exceed max_context_chars"):
            agent.run_result("query", system_context="123456")

        self.assertEqual(provider.messages, [])

    def test_query_length_is_bounded_before_provider_request(self):
        provider = DummyProvider(
            "primary",
            [self.response("primary", content="unused")],
        )
        agent, _, _ = self.make_agent(
            {"primary": provider},
            max_query_chars=5,
            max_context_chars=10,
        )

        with self.assertRaisesRegex(ValueError, "must not exceed 5"):
            agent.run("query too long")

        self.assertEqual(provider.messages, [])

    def test_context_limit_keeps_recent_history(self):
        provider = DummyProvider(
            "primary",
            [self.response("primary", content="done")],
        )
        agent, _, _ = self.make_agent(
            {"primary": provider},
            max_query_chars=10,
            max_context_chars=10,
        )

        agent.run(
            "query",
            conversation=[
                {"role": "user", "content": "older"},
                {"role": "assistant", "content": "new"},
            ],
        )

        self.assertEqual(
            provider.messages[0],
            [
                {"role": "assistant", "content": "new"},
                {"role": "user", "content": "query"},
            ],
        )

    def test_discards_old_conversation_messages_before_validating_them(self):
        provider = DummyProvider(
            "primary",
            [self.response("primary", content="done")],
        )
        agent, _, _ = self.make_agent(
            {"primary": provider},
            max_history_messages=1,
        )

        agent.run(
            "query",
            conversation=[
                {"role": "system", "content": "discard this message"},
                {"role": "assistant", "content": "recent"},
            ],
        )

        self.assertEqual(
            provider.messages[0],
            [
                {"role": "assistant", "content": "recent"},
                {"role": "user", "content": "query"},
            ],
        )

    def test_oversized_provider_response_is_rejected(self):
        provider = DummyProvider(
            "primary",
            [self.response("primary", content="x" * 11)],
        )
        agent, _, _ = self.make_agent(
            {"primary": provider},
            max_query_chars=10,
            max_context_chars=10,
        )

        result = agent.run_result("query")

        self.assertEqual(result.status, "partial")
        self.assertEqual(
            result.content,
            "The provider response exceeded the size limit.",
        )

    def test_one_tool_call_and_final_response(self):
        provider = DummyProvider(
            "primary",
            [
                self.response(
                    "primary",
                    tool_calls=[
                        ToolCall(
                            id="summary-1",
                            name="get_metric_summary",
                            arguments={"metric": "revenue"},
                        )
                    ],
                ),
                self.response("primary", content="Revenue mean is 42."),
            ],
        )
        dispatcher = Mock(return_value={"mean": 42})
        agent, _, _ = self.make_agent(
            {"primary": provider},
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

    def test_tool_call_count_is_bounded_before_dispatch(self):
        provider = DummyProvider(
            "primary",
            [
                self.response(
                    "primary",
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
                )
            ],
        )
        dispatcher = Mock()
        agent, _, _ = self.make_agent(
            {"primary": provider},
            dispatcher=dispatcher,
            max_tool_calls_per_iteration=1,
        )

        result = agent.run_result("Summarize traffic and alerts.")

        self.assertEqual(result.status, "partial")
        dispatcher.assert_not_called()

    def test_empty_provider_response_stops_without_repeating(self):
        provider = DummyProvider("primary", [self.response("primary")])
        agent, _, _ = self.make_agent({"primary": provider})

        result = agent.run_result("Summarize revenue.")

        self.assertEqual(result.content, "The agent did not return a response.")
        self.assertEqual(len(provider.messages), 1)

    def test_unknown_tool_is_rejected(self):
        provider = DummyProvider(
            "primary",
            [
                self.response(
                    "primary",
                    tool_calls=[
                        ToolCall(
                            id="unknown-1",
                            name="execute_sql",
                            arguments={},
                        )
                    ],
                ),
                self.response("primary", content="That request is unsupported."),
            ],
        )
        dispatcher = Mock()
        agent, _, _ = self.make_agent(
            {"primary": provider},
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
            "primary",
            [
                self.response(
                    "primary",
                    tool_calls=[
                        ToolCall(
                            id="invalid-1",
                            name="get_metric_summary",
                            arguments={"metric": 42},
                        )
                    ],
                ),
                self.response("primary", content="The arguments are invalid."),
            ],
        )
        dispatcher = Mock()
        agent, _, _ = self.make_agent(
            {"primary": provider},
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
            "primary",
            [
                self.response(
                    "primary",
                    tool_calls=[
                        ToolCall(
                            id="invalid-metric-1",
                            name="get_metric_summary",
                            arguments={"metric": "unsupported_metric"},
                        )
                    ],
                ),
                self.response("primary", content="The metric is unsupported."),
            ],
        )
        dispatcher = Mock()
        agent, _, _ = self.make_agent(
            {"primary": provider},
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
            "primary",
            [
                self.response(
                    "primary",
                    tool_calls=[
                        ToolCall(
                            id="failure-1",
                            name="get_anomaly_history",
                            arguments={"metric": "refunds"},
                        )
                    ],
                ),
                self.response("primary", content="The lookup failed."),
            ],
        )
        dispatcher = Mock(side_effect=RuntimeError("database unavailable"))
        agent, _, _ = self.make_agent(
            {"primary": provider},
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
        primary = DummyProvider(
            "primary",
            [self.response("primary", content="Failover response.")],
        )
        agent, monitor, _ = self.make_agent({
            "nvidia": nvidia,
            "primary": primary,
        })

        answer = agent.run("Try either provider.")

        self.assertEqual(answer, "Failover response.")
        self.assertEqual(monitor.providers["nvidia"]["failure_count"], 1)
        self.assertEqual(monitor.providers["primary"]["failure_count"], 0)

    def test_all_providers_unavailable(self):
        providers = {
            "nvidia": DummyProvider(
                "nvidia",
                [RuntimeError("NVIDIA unavailable")],
            ),
            "primary": DummyProvider(
                "primary",
                [RuntimeError("Primary unavailable")],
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
            "primary",
            [
                self.response("primary", tool_calls=[call]),
                self.response("primary", tool_calls=[call]),
            ],
        )
        dispatcher = Mock(return_value=[])
        agent, _, _ = self.make_agent(
            {"primary": provider},
            dispatcher=dispatcher,
            max_iterations=2,
        )

        answer = agent.run("Keep requesting alerts.")

        self.assertIn("maximum processing limit", answer)
        self.assertEqual(dispatcher.call_count, 1)
        self.assertEqual(len(provider.messages), 2)

if __name__ == "__main__":
    unittest.main()
