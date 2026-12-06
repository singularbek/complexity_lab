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
from complexity_lab.application.agent.orchestrator import (
    AgentRunError,
    ScientificAgent,
    _extract_json,
)


def _report_json(include_finding: bool = True) -> str:
    return ScientificReport(
        research_goal="test goal",
        hypothesis=Hypothesis(
            statement="The tool output is measurable.",
            reasoning="The tool computes the observable.",
            expected_outcome="A structured result is returned.",
        ),
        experiments_executed=(
            [
            ExperimentFinding(
                experiment_name="tool_test",
                experiment_id="exp_test",
                status="COMPLETED",
                key_metrics={"mean_density": 0.5},
                interpretation="Measured by the tool.",
                )
            ]
            if include_finding
            else []
        ),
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
        json_mode: bool = False,
    ) -> ProviderStep:
        self.messages.append(messages.copy())
        _ = tools, json_mode
        return self.steps.pop(0)


class ToolBackedProvider:
    def __init__(self, error_first: bool = False, unknown_id_first: bool = False) -> None:
        self.error_first = error_first
        self.unknown_id_first = unknown_id_first
        self.messages: list[list[dict[str, Any]]] = []
        self.report_count = 0

    def step_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        json_mode: bool = False,
    ) -> ProviderStep:
        self.messages.append(messages.copy())
        _ = tools
        if json_mode:
            return ProviderStep(
                content=json.dumps(
                    {
                        "hypothesis": {
                            "statement": "The tool output is measurable.",
                            "reasoning": "The tool computes the observable.",
                            "expected_outcome": "A structured result is returned.",
                        },
                        "synthesis": "The tool returned a measured result.",
                        "conclusion": "INCONCLUSIVE pending more seeds.",
                        "suggested_next_steps": [],
                    }
                )
            )
        tool_messages = [message for message in messages if message.get("role") == "tool"]
        if not tool_messages or (
            self.error_first and "error" in tool_messages[-1].get("content", "")
        ):
            name = "missing_tool" if self.error_first and not tool_messages else "run_experiment"
            arguments: dict[str, Any] = {}
            if name == "run_experiment":
                arguments = {
                    "parameters": {"rule": "B3/S23", "init_density": 0.25},
                    "steps": 10,
                    "grid_rows": 8,
                    "grid_cols": 8,
                }
            return ProviderStep(
                tool_calls=[
                    ToolCall(
                        tool_call_id=f"call-{len(tool_messages)}",
                        name=name,
                        arguments=arguments,
                    )
                ]
            )

        result = json.loads(tool_messages[-1]["content"])
        experiment_id = "mangled" if self.unknown_id_first and self.report_count == 0 else result[
            "experiment_id"
        ]
        self.report_count += 1
        report = json.loads(_report_json(include_finding=False))
        report["experiments_executed"] = [
            {
                "experiment_name": "tool_test",
                "experiment_id": experiment_id,
                "status": "COMPLETED",
                "key_metrics": {"mean_density": 0.5},
                "interpretation": "Measured by the tool.",
            }
        ]
        return ProviderStep(content=json.dumps(report))


def test_tool_call_loop_appends_tool_result_with_call_id() -> None:
    provider = ToolBackedProvider()

    report = ScientificAgent(provider=provider).investigate("test goal")  # type: ignore[arg-type]

    assert report.research_goal == "test goal"
    tool_messages = [
        message
        for batch in provider.messages
        for message in batch
        if message.get("role") == "tool"
    ]
    assert tool_messages[0]["tool_call_id"] == "call-0"
    assert "experiment_id" in tool_messages[0]["content"]


def test_tool_errors_are_returned_to_provider_for_recovery() -> None:
    provider = ToolBackedProvider(error_first=True)

    ScientificAgent(provider=provider).investigate("test goal")  # type: ignore[arg-type]

    tool_message = next(
        message
        for batch in provider.messages
        for message in batch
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


def test_final_report_json_can_be_extracted_from_markdown() -> None:
    assert _extract_json("Here is the report:\n```json\n{\"value\": 1}\n```") == (
        '{"value": 1}'
    )


def test_report_metrics_are_overwritten_by_tool_results() -> None:
    agent = ScientificAgent(provider=ScriptedProvider([]))  # type: ignore[arg-type]
    finding = agent._enrich_report(
        ScientificReport.model_validate_json(_report_json()),
        {
            "exp_test": {
                "status": "COMPLETED",
                "observables": {"mean_density": 0.25},
                "parameters": {"rule": "B3/S23"},
                "seed": 7,
                "steps_run": 10,
                "grid_size": [8, 8],
            }
        },
    ).experiments_executed[0]
    assert finding.key_metrics["mean_density"] != 0.5
    assert finding.status == "COMPLETED"
    assert finding.parameters["rule"] == "B3/S23"
    assert finding.parameters["grid_rows"] == 8
    assert finding.parameters["grid_cols"] == 8


def test_report_with_unknown_experiment_id_is_retried() -> None:
    provider = ToolBackedProvider(unknown_id_first=True)

    report = ScientificAgent(provider=provider).investigate("test goal")  # type: ignore[arg-type]

    assert report.experiments_executed[0].experiment_id.startswith("exp_")


def test_report_without_findings_is_rejected() -> None:
    provider = ScriptedProvider(
        [ProviderStep(content=_report_json(include_finding=False))]
    )

    with pytest.raises(ValueError, match="experiment tool results"):
        ScientificAgent(provider=provider, max_iterations=1).investigate("test goal")  # type: ignore[arg-type]


def test_cutoff_finish_reason_is_reported() -> None:
    provider = ScriptedProvider([ProviderStep(finish_reason="length", content="partial")])

    with pytest.raises(AgentRunError, match="finish_reason=length") as failure:
        ScientificAgent(provider=provider).investigate("test goal")  # type: ignore[arg-type]

    assert failure.value.finish_reason == "length"
    assert failure.value.raw_reply == "partial"


def test_invalid_final_json_reports_bounded_diagnostics() -> None:
    invalid = "x" * 2000
    provider = ScriptedProvider(
        [
            ProviderStep(content=invalid),
            ProviderStep(content=_report_json(include_finding=False)),
        ]
    )

    with pytest.raises(AgentRunError, match="experiment tool results") as failure:
        ScientificAgent(provider=provider, max_iterations=2).investigate("test goal")  # type: ignore[arg-type]

    assert failure.value.raw_reply == invalid
