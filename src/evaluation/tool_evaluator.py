from collections.abc import Mapping
from copy import deepcopy
from typing import Any
from unittest.mock import patch

from src.agent_tools import execute_tool, get_active_alerts
from src.evaluation.dataset_loader import EvaluationDatasetError
from src.evaluation.offline_fixtures import create_offline_agent
from src.evaluation.scoring import score_tool_behavior


_get_active_alerts = get_active_alerts


def evaluate_tool_case(case: Mapping[str, Any]) -> dict[str, Any]:
    inputs = case.get("input")
    expected = case.get("expected")
    if not isinstance(inputs, Mapping) or not isinstance(expected, Mapping):
        raise EvaluationDatasetError(
            f"Tool case {case['id']} needs input and expected objects."
        )

    raw_calls = inputs.get("tool_calls")
    if raw_calls is None:
        single_call = inputs.get("tool_call")
        raw_calls = [single_call] if single_call is not None else []
    if not isinstance(raw_calls, list) or any(
        not isinstance(call, Mapping) for call in raw_calls
    ):
        raise EvaluationDatasetError(
            f"Tool case {case['id']} tool_calls must be objects."
        )
    scripted_calls = [
        {
            "name": call.get("name", ""),
            "arguments": call.get("arguments", {}),
        }
        for call in raw_calls
    ]
    first_action = {"tool_calls": scripted_calls}
    if not scripted_calls:
        first_action = {
            "content": inputs.get(
                "provider_response",
                "Offline response without a tool call.",
            )
        }

    provider_configs = [{
        "name": "tool_evaluator",
        "script": [
            first_action,
            {"content": "Offline scripted tool scenario completed."},
        ],
    }]
    calls = []

    def dispatcher(name: str, arguments: dict[str, Any]) -> Any:
        calls.append({
            "name": name,
            "arguments": deepcopy(arguments),
        })
        return execute_tool(name, arguments)

    def mock_result(tool_name: str):
        result_map = inputs.get("dispatcher_results")
        if isinstance(result_map, Mapping) and tool_name in result_map:
            return deepcopy(result_map[tool_name])
        return deepcopy(inputs.get("dispatcher_result"))

    def mock_summary(metric: str) -> Any:
        if inputs.get("dispatcher_raises"):
            raise RuntimeError("Simulated dispatcher failure.")
        return mock_result("get_metric_summary")

    def mock_history(metric: str, limit: int = 10) -> Any:
        if inputs.get("dispatcher_raises"):
            raise RuntimeError("Simulated dispatcher failure.")
        return mock_result("get_anomaly_history")

    def mock_alerts(limit=None) -> Any:
        if inputs.get("dispatcher_raises"):
            raise RuntimeError("Simulated dispatcher failure.")
        if inputs.get("exercise_real_limit_validation"):
            return _get_active_alerts(limit=limit)
        return mock_result("get_active_alerts")

    agent, monitor, providers = create_offline_agent(
        provider_configs,
        dispatcher,
        max_attempts=1,
        max_iterations=inputs.get("max_iterations", 3),
    )
    with (
        patch("src.agent_tools.get_metric_summary", side_effect=mock_summary),
        patch("src.agent_tools.get_anomaly_history", side_effect=mock_history),
        patch("src.agent_tools.get_active_alerts", side_effect=mock_alerts),
    ):
        result = agent.run_result(case["query"])

    tool_messages = [
        message
        for request in providers["tool_evaluator"].requests
        for message in request
        if message.get("role") == "tool"
    ]
    tool_results = [message.get("content") for message in tool_messages]
    tool_error = any(
        isinstance(value, Mapping) and "error" in value
        for value in tool_results
    )
    observed = {
        "tool_calls": scripted_calls,
        "tool_name": (
            scripted_calls[0]["name"] if scripted_calls else None
        ),
        "arguments": (
            scripted_calls[0]["arguments"] if scripted_calls else None
        ),
        "dispatcher_called": bool(calls),
        "dispatcher_calls": calls,
        "dispatcher_result": tool_results[0] if tool_results else None,
        "dispatcher_results": tool_results,
        "tool_error": tool_error,
        "status": result.status,
        "source": result.source,
        "provider_attempts": monitor.get_status("tool_evaluator")[
            "request_attempts"
        ],
    }
    score = score_tool_behavior(
        case["id"],
        expected,
        observed,
        case["scoring_criteria"],
    )
    return {
        "test_id": case["id"],
        "category": "tool",
        "passed": score["passed"],
        "expected": dict(expected),
        "observed": observed,
        "score": score,
        "evaluation_method": "scripted_dummy_provider_and_patched_dispatcher",
    }
