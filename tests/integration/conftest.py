"""Shared fixtures and stubs for integration tests."""

import json
from typing import Any

import pytest

from complexity_lab.application.agent.models import (
    CampaignConclusion,
    ExperimentFinding,
    ExperimentPlan,
    Hypothesis,
    PlannedExperiment,
    ProviderStep,
    RoundReflection,
    ScientificReport,
    ToolCall,
)


class StubProvider:
    """Deterministic stub provider for integration tests — no API key required."""

    def formulate_plan(
        self,
        goal: str,
        available_simulations: list[str],
        tool_schemas: list[dict[str, Any]],
    ) -> ExperimentPlan:
        _ = available_simulations, tool_schemas
        hyp = Hypothesis(
            statement="Periodic boundaries preserve density better than fixed boundaries.",
            reasoning="Periodic boundaries prevent edge dissipation.",
            expected_outcome="Higher final density with periodic boundaries.",
        )
        return ExperimentPlan(
            goal=goal,
            hypothesis=hyp,
            planned_experiments=[
                PlannedExperiment(
                    experiment_name="Periodic_Test",
                    parameters={
                        "rule": "B3/S23",
                        "boundary": "periodic",
                        "init_mode": "random",
                        "init_density": 0.25,
                    },
                    seed=42,
                    steps=15,
                    grid_size=(16, 16),
                ),
                PlannedExperiment(
                    experiment_name="Fixed_Test",
                    parameters={
                        "rule": "B3/S23",
                        "boundary": "fixed",
                        "init_mode": "random",
                        "init_density": 0.25,
                    },
                    seed=42,
                    steps=15,
                    grid_size=(16, 16),
                ),
            ],
        )

    def synthesize(
        self,
        goal: str,
        hypothesis: Hypothesis,
        findings: list[ExperimentFinding],
    ) -> tuple[str, str, list[str]]:
        _ = goal, hypothesis
        density_summary = "; ".join(
            f"{f.experiment_name}: density={f.key_metrics.get('mean_density', 0):.4f}"
            for f in findings
        )
        return (
            f"Synthesis: {density_summary}",
            "Hypothesis is SUPPORTED by empirical simulation data.",
            ["Run more seeds.", "Test higher resolution grids."],
        )

    def step_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ProviderStep:
        _ = tools
        if len(messages) == 2:
            return ProviderStep(
                tool_calls=[
                    ToolCall(
                        tool_call_id="call-periodic",
                        name="run_experiment",
                        arguments={
                            "simulation_type": "cellular_automaton",
                            "parameters": {
                                "rule": "B3/S23",
                                "boundary": "periodic",
                                "init_mode": "random",
                                "init_density": 0.25,
                            },
                            "seed": 42,
                            "steps": 15,
                            "grid_rows": 16,
                            "grid_cols": 16,
                        },
                    ),
                    ToolCall(
                        tool_call_id="call-fixed",
                        name="run_experiment",
                        arguments={
                            "simulation_type": "cellular_automaton",
                            "parameters": {
                                "rule": "B3/S23",
                                "boundary": "fixed",
                                "init_mode": "random",
                                "init_density": 0.25,
                            },
                            "seed": 42,
                            "steps": 15,
                            "grid_rows": 16,
                            "grid_cols": 16,
                        },
                    ),
                ]
            )

        tool_results = [
            json.loads(message["content"])
            for message in messages
            if message.get("role") == "tool"
        ]
        findings = [
            ExperimentFinding(
                experiment_name=f"Experiment_{index}",
                experiment_id=str(result.get("experiment_id", "unknown")),
                status=str(result.get("status", "FAILED")),
                key_metrics=result.get("observables", {}),
                interpretation="Observed metrics returned by the deterministic tool.",
                parameters=result.get("parameters", {}),
            )
            for index, result in enumerate(tool_results, start=1)
        ]
        report = ScientificReport(
            research_goal="stub research goal",
            hypothesis=Hypothesis(
                statement="Periodic boundaries preserve density better than fixed boundaries.",
                reasoning="Periodic boundaries prevent edge dissipation.",
                expected_outcome="Higher final density with periodic boundaries.",
            ),
            experiments_executed=findings,
            synthesis="The empirical evidence was returned by registered deterministic tools.",
            conclusion="The hypothesis is SUPPORTED by the observed experiment results.",
            suggested_next_steps=["Run more seeds."],
        )
        return ProviderStep(content=report.model_dump_json())

    def reflect_round(
        self,
        goal: str,
        round_number: int,
        hypothesis: Hypothesis,
        findings: list[ExperimentFinding],
        summary: dict[str, Any],
    ) -> RoundReflection:
        _ = goal, hypothesis, findings
        return RoundReflection(
            reflection=(
                f"Round {round_number} observed {summary['finding_count']} findings with IDs "
                f"{summary['experiment_ids']} and mean metrics {summary['averages']}."
            ),
            next_subgoal=(
                "Repeat the comparison with an additional seed."
                if round_number == 1
                else None
            ),
            early_stop=False,
        )

    def synthesize_campaign(
        self,
        goal: str,
        round_summaries: list[dict[str, Any]],
    ) -> CampaignConclusion:
        _ = goal
        ids = [
            experiment_id
            for item in round_summaries
            for experiment_id in item["summary"]["experiment_ids"]
        ]
        return CampaignConclusion(
            meta_synthesis=f"Observed experiment IDs {ids} across {len(round_summaries)} rounds.",
            verdict="SUPPORTED",
            confidence_notes=(
                "The stub evidence is deterministic and uses one seed per configuration."
            ),
            final_conclusion="The hypothesis is supported by the observed comparisons.",
        )


@pytest.fixture
def stub_provider() -> StubProvider:
    return StubProvider()
