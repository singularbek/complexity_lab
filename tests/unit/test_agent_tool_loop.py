"""Focused tests for bounded tool-calling and recoverable tool failures."""

import json
from typing import Any

import pytest

from complexity_lab.application.agent.models import (
    ExperimentFinding,
    Hypothesis,
    ProviderStep,
    ScientificReport,
    ToolCall,
)
from complexity_lab.application.agent.orchestrator import ScientificAgent


def _report_json() -> str:
    return ScientificReport(
        research_goal="test goal",
        hypothesis=Hypothesis(
            statement="The tool output is measurable.",
            reasoning="The tool computes the observable.",
            expected_outcome="A structured result is returned.",
        ),
        experiments_executed=[
            ExperimentFinding(
                experiment_name="tool_test",
                experiment_id="exp_test",
                status="COMPLETED",
                key_metrics={"mean_density": 0.5},
                interpretation="Measured by the tool.",
            )
        ],
        synthesis="The tool returned a measured result.",
        conclusion="INCONCLUSIVE pending more seeds.",
    ).model_dump_json()


class ScriptedProvider:
    def __init__(self, steps: list[ProviderStep]) -> None:
        self.steps = steps
        self.messages: list[list[dict[str, Any]]] = []

    def step_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ProviderStep:
        self.messages.append(messages.copy())
        _ = tools
        return self.steps.pop(0)


def test_tool_call_loop_appends_tool_result_with_call_id() -> None:
    provider = ScriptedProvider(
        [
            ProviderStep(
                tool_calls=[
                    ToolCall(
                        tool_call_id="call-1",
                        name="list_simulations",
                        arguments="{}",
                    )
                ]
            ),
            ProviderStep(content=_report_json()),
        ]
    )

    report = ScientificAgent(provider=provider).investigate("test goal")  # type: ignore[arg-type]

    assert report.research_goal == "test goal"
    tool_messages = [
        message
        for message in provider.messages[-1]
        if message.get("role") == "tool"
    ]
    assert tool_messages[0]["tool_call_id"] == "call-1"
    assert "available_simulations" in tool_messages[0]["content"]


def test_tool_errors_are_returned_to_provider_for_recovery() -> None:
    provider = ScriptedProvider(
        [
            ProviderStep(
                tool_calls=[
                    ToolCall(
                        tool_call_id="call-bad",
                        name="missing_tool",
                        arguments=json.dumps({}),
                    )
                ]
            ),
            ProviderStep(content=_report_json()),
        ]
    )

    ScientificAgent(provider=provider).investigate("test goal")  # type: ignore[arg-type]

    tool_message = next(
        message
        for message in provider.messages[-1]
        if message.get("role") == "tool"
    )
    assert "could not be executed" in tool_message["content"]


def test_tool_loop_obeys_max_iterations() -> None:
    provider = ScriptedProvider(
        [
            ProviderStep(
                tool_calls=[
                    ToolCall(
                        tool_call_id=f"call-{index}",
                        name="list_simulations",
                        arguments="{}",
                    )
                ]
            )
            for index in range(2)
        ]
    )

    with pytest.raises(ValueError, match="within 2 iterations"):
        ScientificAgent(provider=provider, max_iterations=2).investigate("test goal")  # type: ignore[arg-type]
