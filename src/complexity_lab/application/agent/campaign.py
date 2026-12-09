"""Multi-round Autonomous Research Campaign engine for reflective scientific discovery."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from complexity_lab.application.agent.models import (
    ExperimentFinding,
    Hypothesis,
    RoundReflection,
    ScientificReport,
)
from complexity_lab.application.agent.orchestrator import ScientificAgent
from complexity_lab.application.agent.providers import LLMProvider
from complexity_lab.application.agent.tools import ToolRegistry
from complexity_lab.application.experiment_service import ExperimentService
from complexity_lab.infrastructure.telemetry import NullTelemetrySink, TelemetryRun, TelemetrySink


class CampaignRound(BaseModel):
    """Encapsulates a single iterative scientific research cycle."""

    round_number: int
    hypothesis: Hypothesis
    report: ScientificReport
    reflection: RoundReflection
    summary: dict[str, Any] = Field(default_factory=dict)


class ResearchCampaignReport(BaseModel):
    """Comprehensive multi-round research campaign report."""

    campaign_goal: str
    total_rounds: int
    rounds: list[CampaignRound]
    meta_synthesis: str = Field(..., description="Integrated cross-round theoretical analysis")
    final_conclusion: str
    verdict: Literal["SUPPORTED", "REFUTED", "INCONCLUSIVE"]
    confidence_notes: str
    visual_artifacts: list[str] = Field(default_factory=list)

    def to_markdown(self) -> str:
        """Render the entire multi-round research campaign as a Markdown journal."""
        lines: list[str] = [
            f"# Autonomous Scientific Campaign: {self.campaign_goal}",
            "",
            f"**Total Research Rounds Executed:** {self.total_rounds}",
            "",
            "---",
            "",
            "## Executive Meta-Synthesis & Scientific Conclusions",
            self.meta_synthesis,
            "",
            f"> **Verdict:** {self.verdict}",
            f"> **Final Conclusion:** {self.final_conclusion}",
            "",
            f"**Confidence Notes:** {self.confidence_notes}",
            "",
            "---",
            "",
            "## Chronological Investigation Journal",
        ]

        for rnd in self.rounds:
            lines.extend([
                f"### Round {rnd.round_number}: {rnd.hypothesis.statement}",
                f"- **Rationale:** {rnd.hypothesis.reasoning}",
                f"- **Expected:** {rnd.hypothesis.expected_outcome}",
                "",
                "#### Empirical Findings & Metrics",
                "| Experiment | ID | Mean Density | Final Entropy | Periodic |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for exp in rnd.report.experiments_executed:
                m = exp.key_metrics
                density = f"{m.get('mean_density', 0.0):.4f}" if "mean_density" in m else "N/A"
                entropy = f"{m.get('final_entropy', 0.0):.4f}" if "final_entropy" in m else "N/A"
                periodic = str(m.get("is_periodic", False))
                eid = exp.experiment_id
                name = exp.experiment_name
                lines.append(f"| {name} | `{eid}` | {density} | {entropy} | {periodic} |")

            lines.extend([
                "",
                f"**Round Outcome:** {rnd.report.conclusion}",
                "",
                "**Scientific Reflection & Hypothesis Refinement:**",
                f"{rnd.reflection.reflection}",
                "",
            ])

        if self.visual_artifacts:
            lines.extend([
                "---",
                "",
                "## Generated Visual Figures & Trajectories",
            ])
            for art in self.visual_artifacts:
                lines.append(f"- `{art}`")

        return "\n".join(lines)


class AutonomousResearchCampaign:
    """Orchestrates iterative multi-round scientific investigations.

    Either a fully-configured ``agent`` or a ``provider`` must be supplied.
    If only a ``provider`` is given, an agent is constructed from it together
    with the optional ``tool_registry`` and ``observer_callback``.
    """

    def __init__(
        self,
        agent: ScientificAgent | None = None,
        provider: LLMProvider | None = None,
        tool_registry: ToolRegistry | None = None,
        observer_callback: Callable[[str, Any], None] | None = None,
        telemetry_sink: TelemetrySink | None = None,
    ) -> None:
        if agent is None and provider is None:
            raise ValueError(
                "AutonomousResearchCampaign requires either 'agent' or 'provider' to be set."
            )
        self.observer = observer_callback or (lambda _event, _payload: None)
        self.telemetry_sink = telemetry_sink or NullTelemetrySink()
        self.tool_registry = tool_registry or ToolRegistry(
            service=ExperimentService(telemetry_sink=self.telemetry_sink)
        )
        if agent is None:
            if provider is None:
                raise ValueError(
                    "AutonomousResearchCampaign requires either 'agent' or 'provider' to be set."
                )
            agent = ScientificAgent(
                provider=provider,
                tool_registry=self.tool_registry,
                observer_callback=self.observer,
                telemetry_sink=self.telemetry_sink,
            )
        self.agent = agent
        self.provider = provider or agent.provider

    def execute_campaign(
        self,
        campaign_goal: str,
        max_rounds: int = 2,
        output_path: Path | str | None = None,
        artifacts_dir: Path | str = "artifacts",
    ) -> ResearchCampaignReport:
        campaign_id = f"campaign_{uuid4().hex[:8]}"
        with self.telemetry_sink.start_run(
            "research_campaign",
            {"campaign_id": campaign_id},
        ) as telemetry_run:
            return self._execute_campaign(
                campaign_goal=campaign_goal,
                max_rounds=max_rounds,
                output_path=output_path,
                artifacts_dir=artifacts_dir,
                campaign_id=campaign_id,
                telemetry_run=telemetry_run,
            )

    def _execute_campaign(
        self,
        campaign_goal: str,
        max_rounds: int,
        output_path: Path | str | None,
        artifacts_dir: Path | str,
        campaign_id: str,
        telemetry_run: TelemetryRun,
    ) -> ResearchCampaignReport:
        """Run an autonomous multi-round research campaign with reflection and refinement."""
        art_dir = Path(artifacts_dir)
        art_dir.mkdir(parents=True, exist_ok=True)
        visual_artifacts: list[str] = []

        self.observer("campaign_started", {"goal": campaign_goal, "max_rounds": max_rounds})

        rounds: list[CampaignRound] = []
        current_subgoal = campaign_goal

        for round_idx in range(1, max_rounds + 1):
            self.observer("round_started", {"round": round_idx, "subgoal": current_subgoal})

            # Execute standard investigation for current round
            round_report_path = art_dir / f"round_{round_idx}_report.md"
            with self.telemetry_sink.start_span(
                "campaign.round",
                attributes={
                    "campaign_id": campaign_id,
                    "round_number": round_idx,
                },
                inputs={"subgoal": current_subgoal},
            ) as round_span:
                report = self.agent.investigate(
                    research_goal=current_subgoal,
                    output_path=round_report_path,
                    telemetry_context={
                        "campaign_id": campaign_id,
                        "round_number": round_idx,
                    },
                )
                round_span.set_outputs({
                    "experiment_count": len(report.experiments_executed),
                    "experiment_ids": [
                        finding.experiment_id for finding in report.experiments_executed
                    ],
                })

            summary = self._summarize_findings(report.experiments_executed)
            telemetry_run.set_tags({"campaign_id": campaign_id, "round_number": str(round_idx)})
            for key, value in summary.get("averages", {}).items():
                telemetry_run.log_metric(f"round_{round_idx}_{key}", float(value))
            if round_report_path.is_file():
                telemetry_run.log_artifact(round_report_path)
            reflection = self.provider.reflect_round(
                goal=campaign_goal,
                round_number=round_idx,
                hypothesis=report.hypothesis,
                findings=report.experiments_executed,
                summary=summary,
            )

            self._render_round_plot(report, art_dir, round_idx, visual_artifacts)
            if visual_artifacts:
                telemetry_run.log_artifact(visual_artifacts[-1])

            campaign_round = CampaignRound(
                round_number=round_idx,
                hypothesis=report.hypothesis,
                report=report,
                reflection=reflection,
                summary=summary,
            )
            rounds.append(campaign_round)
            self.observer(
                "round_completed",
                {"round": round_idx, "campaign_round": campaign_round},
            )

            if reflection.early_stop:
                break
            if reflection.next_subgoal and round_idx < max_rounds:
                current_subgoal = reflection.next_subgoal

        conclusion = self.provider.synthesize_campaign(
            goal=campaign_goal,
            round_summaries=[
                {
                    "round_number": rnd.round_number,
                    "hypothesis": rnd.hypothesis.model_dump(),
                    "summary": rnd.summary,
                    "reflection": rnd.reflection.model_dump(),
                }
                for rnd in rounds
            ],
        )

        campaign_report = ResearchCampaignReport(
            campaign_goal=campaign_goal,
            total_rounds=len(rounds),
            rounds=rounds,
            meta_synthesis=conclusion.meta_synthesis,
            final_conclusion=conclusion.final_conclusion,
            verdict=conclusion.verdict,
            confidence_notes=conclusion.confidence_notes,
            visual_artifacts=visual_artifacts,
        )

        if output_path is not None:
            dest = Path(output_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(campaign_report.to_markdown(), encoding="utf-8")
            self.observer("campaign_report_saved", {"path": str(dest)})
            telemetry_run.log_artifact(dest)

        self.observer("campaign_completed", {"report": campaign_report})
        return campaign_report

    @staticmethod
    def _summarize_findings(findings: list[ExperimentFinding]) -> dict[str, Any]:
        numeric_metrics: dict[str, list[float]] = {}
        periodic_count = 0
        extinct_count = 0
        seeds: set[Any] = set()
        for finding in findings:
            for key, value in finding.key_metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    numeric_metrics.setdefault(key, []).append(float(value))
            if finding.key_metrics.get("is_periodic") is True:
                periodic_count += 1
            if finding.key_metrics.get("is_extinct") is True:
                extinct_count += 1
            if "seed" in finding.parameters:
                seeds.add(finding.parameters["seed"])

        averages = {
            key: round(sum(values) / len(values), 6)
            for key, values in numeric_metrics.items()
            if values
        }
        spreads = {
            key: round(max(values) - min(values), 6)
            for key, values in numeric_metrics.items()
            if len(values) > 1
        }
        return {
            "finding_count": len(findings),
            "averages": averages,
            "spreads": spreads,
            "periodic_findings": periodic_count,
            "extinct_findings": extinct_count,
            "distinct_seeds": sorted(seeds, key=str),
            "experiment_ids": [finding.experiment_id for finding in findings],
        }

    def _render_round_plot(
        self,
        report: ScientificReport,
        art_dir: Path,
        round_number: int,
        visual_artifacts: list[str],
    ) -> None:
        if not report.experiments_executed:
            return
        finding = report.experiments_executed[0]
        params = finding.parameters
        plot_tool = self.tool_registry.get("plot_dynamics")
        plot_file = art_dir / f"round_{round_number}_dynamics.png"
        plot_res = plot_tool.execute(
            rule=str(params.get("rule", "B3/S23")),
            density=float(params.get("init_density", 0.25)),
            seed=int(params.get("seed", 42)),
            steps=max(10, int(params.get("steps", 60))),
            grid_rows=max(8, int(params.get("grid_rows", 32))),
            grid_cols=max(8, int(params.get("grid_cols", 32))),
            boundary=str(params.get("boundary", "periodic")),
            output_path=str(plot_file),
        )
        if plot_res.get("status") == "COMPLETED":
            visual_artifacts.append(str(plot_file))
            report.artifacts.append(str(plot_file))
        else:
            self.observer("campaign_plot_failed", {"round": round_number, "result": plot_res})
