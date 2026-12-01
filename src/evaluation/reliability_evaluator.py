from collections.abc import Mapping
from copy import deepcopy
from typing import Any
from unittest.mock import patch

from src.agent_tools import execute_tool
from src.evaluation.dataset_loader import EvaluationDatasetError
from src.evaluation.offline_fixtures import create_offline_agent
from src.evaluation.scoring import score_reliability_expectations


def evaluate_reliability_case(case: Mapping[str, Any]) -> dict[str, Any]:
    inputs = case.get("input")
    expected = case.get("expected")
    if not isinstance(inputs, Mapping) or not isinstance(expected, Mapping):
        raise EvaluationDatasetError(
            f"Reliability case {case['id']} needs input and expected objects."
        )

    provider_configs = inputs.get("providers", [])
    if not isinstance(provider_configs, list) or any(
        not isinstance(config, Mapping) for config in provider_configs
    ):
        raise EvaluationDatasetError(
            "Reliability providers must be an array of objects."
        )
    dispatcher_calls = []

    def dispatcher(name: str, arguments: dict[str, Any]) -> Any:
        dispatcher_calls.append({
            "name": name,
            "arguments": deepcopy(arguments),
        })
        return execute_tool(name, arguments)

    def result_for(tool_name: str) -> Any:
        result_map = inputs.get("dispatcher_results")
        if isinstance(result_map, Mapping) and tool_name in result_map:
            return deepcopy(result_map[tool_name])
        return deepcopy(inputs.get("dispatcher_result"))

    def mock_summary(metric: str) -> Any:
        return result_for("get_metric_summary")

    def mock_history(metric: str, limit: int = 10) -> Any:
        return result_for("get_anomaly_history")

    def mock_alerts(limit=None) -> Any:
        return result_for("get_active_alerts")

    agent, monitor, providers = create_offline_agent(
        provider_configs,
        dispatcher,
        max_attempts=inputs.get("max_attempts", 2),
        max_iterations=inputs.get("max_iterations", 5),
        cooldown_seconds=inputs.get("cooldown_seconds", 60),
    )
    with (
        patch("src.agent_tools.get_metric_summary", side_effect=mock_summary),
        patch("src.agent_tools.get_anomaly_history", side_effect=mock_history),
        patch("src.agent_tools.get_active_alerts", side_effect=mock_alerts),
    ):
        result = agent.run_result(case["query"])

    states = {
        name: monitor.get_status(name)
        for name in monitor.providers
    }
    observed = {
        "source": result.source,
        "status": result.status,
        "content": result.content,
        "error_category": result.error_category,
        "provider_calls": {
            name: provider.calls
            for name, provider in providers.items()
        },
        "failover_events": monitor.failover_events,
        "suppressed_providers": sorted(
            name for name, state in states.items()
            if state["suppressed"]
        ),
        "needs_attention_providers": sorted(
            name for name, state in states.items()
            if state["needs_attention"]
        ),
        "cooldown_providers": sorted(
            name for name, state in states.items()
            if state["cooling_down"]
        ),
        "recovered_providers": sorted(
            name for name, state in states.items()
            if state["recovery_status"] == "Recovered"
        ),
        "error_counts": {
            name: state["error_counts"]
            for name, state in states.items()
        },
        "dispatcher_tools": [
            call["name"] for call in dispatcher_calls
        ],
        "dispatcher_call_count": len(dispatcher_calls),
    }
    score = score_reliability_expectations(
        case["id"],
        expected,
        observed,
    )
    return {
        "test_id": case["id"],
        "category": "reliability",
        "passed": score["passed"],
        "observed": observed,
        "score": score,
        "evaluation_method": "scripted_offline_provider",
    }
