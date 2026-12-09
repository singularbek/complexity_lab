"""Tests for shared experiment-run lookup and batch comparison."""

import json
from typing import Any

from complexity_lab.application.agent.models import ProviderStep, ToolCall
from complexity_lab.application.agent.orchestrator import ScientificAgent
from complexity_lab.application.agent.tools import (
    CompareExperimentsTool,
    RunExperimentTool,
    ToolRegistry,
)
from complexity_lab.application.experiment_service import ExperimentService


def _run(service: ExperimentService, rule: str = "B3/S23") -> dict[str, Any]:
    return RunExperimentTool(service=service).execute(
        parameters={"rule": rule},
        seed=42,
        steps=2,
        grid_rows=4,
        grid_cols=4,
    )


def test_compare_looks_up_existing_ids_without_rerunning() -> None:
    service = ExperimentService()
    first = _run(service)
    compare = CompareExperimentsTool(service=service).execute(
        experiment_ids=[first["experiment_id"]]
    )

    assert compare["sample_size"] == 1
    assert compare["comparison"][0]["experiment_id"] == first["experiment_id"]
    assert len(service.run_store.payloads()) == 1


def test_compare_executes_inline_and_mixes_existing_ids() -> None:
    service = ExperimentService()
    first = _run(service)
    compare = CompareExperimentsTool(service=service).execute(
        experiment_ids=[first["experiment_id"]],
        experiments=[
            {
                "parameters": {"rule": "B36/S23"},
                "seed": 7,
                "steps": 2,
                "grid_rows": 4,
                "grid_cols": 4,
            }
        ],
    )

    assert compare["sample_size"] == 2
    assert len(service.run_store.payloads()) == 2
    assert all("deltas_from_first" in row for row in compare["comparison"])
    assert compare["summary"]["sample_size"] == 2


def test_compare_reports_missing_ids_without_crashing() -> None:
    result = CompareExperimentsTool(service=ExperimentService()).execute(
        experiment_ids=["exp_missing"]
    )

    assert result["missing_experiment_ids"] == ["exp_missing"]
    assert "error" in result


class CompareProvider:
    def __init__(self, experiment_id: str) -> None:
        self.experiment_id = experiment_id

    def step_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        json_mode: bool = False,
    ) -> ProviderStep:
        _ = json_mode
        if not tools:
            return ProviderStep(
                content=json.dumps(
                    {
                        "hypothesis": {
                            "statement": "Stored results can be compared.",
                            "reasoning": "The comparison used a registered run.",
                            "expected_outcome": "The stored experiment is reported.",
                        },
                        "synthesis": "The stored result was used without rerunning it.",
                        "conclusion": "INCONCLUSIVE with one stored run.",
                        "suggested_next_steps": [],
                    }
                )
            )
        if any(message.get("role") == "tool" for message in messages):
            return ProviderStep(content="tools complete")
        return ProviderStep(
            tool_calls=[
                ToolCall(
                    tool_call_id="compare-1",
                    name="compare_experiments",
                    arguments={"experiment_ids": [self.experiment_id]},
                )
            ]
        )


def test_agent_indexes_results_nested_in_compare_payload() -> None:
    service = ExperimentService()
    first = _run(service)
    registry = ToolRegistry(service=service)
    agent = ScientificAgent(
        provider=CompareProvider(first["experiment_id"]),  # type: ignore[arg-type]
        tool_registry=registry,
    )

    report = agent.investigate("compare stored result")

    assert [finding.experiment_id for finding in report.experiments_executed] == [
        first["experiment_id"]
    ]
