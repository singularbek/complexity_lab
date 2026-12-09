"""Autonomous Scientific Agent orchestrating bounded tool calls and reporting."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from complexity_lab.application.agent.models import (
    ExperimentFinding,
    FinalReportDraft,
    ScientificReport,
    ToolCall,
)
from complexity_lab.application.agent.prompts import (
    FINAL_SYNTHESIS_PROMPT,
    REPORT_JSON_SKELETON,
    SYSTEM_PROMPT,
    TOOL_LOOP_PROMPT,
)
from complexity_lab.application.agent.providers import LLMProvider
from complexity_lab.application.agent.tools import ToolRegistry
from complexity_lab.infrastructure.telemetry import NullTelemetrySink, TelemetryRun, TelemetrySink
from complexity_lab.simulations.interfaces import SimulationRegistry


class AgentRunError(ValueError):
    """A user-facing failure with provider response diagnostics attached."""

    def __init__(
        self,
        message: str,
        finish_reason: str | None = None,
        raw_reply: str | None = None,
    ) -> None:
        super().__init__(message)
        self.finish_reason = finish_reason
        self.raw_reply = raw_reply


def _extract_json(text: str) -> str:
    """Extract a JSON object from plain text or a Markdown fenced response."""
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("\n", 1)
        if len(parts) == 2:
            text = parts[1].rsplit("```", 1)[0].strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text


def _compact_for_model(value: Any, depth: int = 0) -> Any:
    """Keep model-facing tool messages bounded while retaining useful extremes."""
    if depth >= 4:
        return str(value)
    if isinstance(value, dict):
        return {str(key): _compact_for_model(item, depth + 1) for key, item in value.items()}
    if isinstance(value, list):
        if len(value) > 20:
            return [
                *[_compact_for_model(item, depth + 1) for item in value[:10]],
                {"truncated_items": len(value) - 20},
                *[_compact_for_model(item, depth + 1) for item in value[-10:]],
            ]
        return [_compact_for_model(item, depth + 1) for item in value]
    if isinstance(value, str) and len(value) > 1000:
        return f"{value[:500]}...[truncated {len(value) - 1000} chars]...{value[-500:]}"
    return value


def _bounded_excerpt(text: str, limit: int = 400) -> str:
    """Keep retry diagnostics small while preserving the beginning and end."""
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return f"{text[:head]}...[truncated]...{text[-tail:]}"


class ScientificAgent:
    """Agent that reasons through registered deterministic tools before reporting."""

    def __init__(
        self,
        provider: LLMProvider,
        tool_registry: ToolRegistry | None = None,
        observer_callback: Callable[[str, Any], None] | None = None,
        max_iterations: int = 5,
        tool_names: tuple[str, ...] | None = None,
        telemetry_sink: TelemetrySink | None = None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        self.provider = provider
        self.tool_registry = tool_registry or ToolRegistry()
        self.observer = observer_callback or (lambda _event, _payload: None)
        self.telemetry_sink = telemetry_sink or NullTelemetrySink()
        self.max_iterations = max_iterations
        self.tool_names = tool_names or (
            "list_simulations",
            "inspect_simulation",
            "run_experiment",
            "compare_experiments",
        )

    def investigate(
        self,
        research_goal: str,
        output_path: Path | str | None = None,
        telemetry_context: dict[str, str | int] | None = None,
    ) -> ScientificReport:
        tags = {key: str(value) for key, value in (telemetry_context or {}).items()}
        with (
            self.telemetry_sink.start_run("agent_investigation", tags) as telemetry_run,
            self.telemetry_sink.start_span(
                "agent.investigate",
                attributes=tags,
                inputs={"research_goal": research_goal},
            ) as agent_span,
        ):
            report = self._investigate(
                research_goal=research_goal,
                output_path=output_path,
                telemetry_run=telemetry_run,
            )
            agent_span.set_outputs({"experiment_count": len(report.experiments_executed)})
            if output_path is not None and Path(output_path).is_file():
                telemetry_run.log_artifact(output_path)
            for artifact in report.artifacts:
                telemetry_run.log_artifact(artifact)
            for finding in report.experiments_executed:
                telemetry_run.set_tags({"experiment_id": finding.experiment_id})
            return report

    def _investigate(
        self,
        research_goal: str,
        output_path: Path | str | None,
        telemetry_run: TelemetryRun,
    ) -> ScientificReport:
        """Run a bounded provider/tool conversation and validate its final report."""
        self.observer("investigation_started", {"goal": research_goal})
        available_sims = SimulationRegistry.list_simulations()
        tool_schemas = self.tool_registry.get_schemas(self.tool_names)
        self.observer("environment_discovered", {"simulations": available_sims})

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": TOOL_LOOP_PROMPT.format(
                    goal=research_goal,
                    report_schema=REPORT_JSON_SKELETON,
                ),
            },
        ]
        last_validation_error = ""
        last_finish_reason: str | None = None
        last_raw_reply: str | None = None
        tool_results_by_experiment_id: dict[str, dict[str, Any]] = {}

        for iteration in range(1, self.max_iterations + 1):
            step = self.provider.step_with_tools(messages=messages, tools=tool_schemas)
            last_finish_reason = step.finish_reason
            last_raw_reply = step.content
            if step.finish_reason == "length":
                raise AgentRunError(
                    "Reply was cut off (finish_reason=length). Increase Ollama's context "
                    "length or shorten the prompt.",
                    finish_reason=step.finish_reason,
                    raw_reply=step.content,
                )
            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": step.content,
            }
            if step.tool_calls:
                assistant_message["tool_calls"] = [
                    {
                        "id": call.tool_call_id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": self._arguments_as_json(call.arguments),
                        },
                    }
                    for call in step.tool_calls
                ]
            messages.append(assistant_message)

            if step.tool_calls:
                turn_tool_messages: list[dict[str, Any]] = []
                for call in step.tool_calls:
                    if call.name == "run_experiment":
                        self.observer("executing_experiment", {"name": call.name})
                    self.observer(
                        "tool_call_started",
                        {"iteration": iteration, "tool_call": call},
                    )
                    with self.telemetry_sink.start_span(
                        f"tool.{call.name}",
                        attributes={"iteration": iteration, "tool_call_id": call.tool_call_id},
                        inputs={"arguments": call.arguments},
                    ) as tool_span:
                        result = self._execute_tool_call(call)
                        tool_span.set_outputs(result)
                    self._index_tool_results(result, tool_results_by_experiment_id)
                    tool_results_by_experiment_id.update(self.tool_registry.run_store.payloads())
                    experiment_id = result.get("experiment_id")
                    if isinstance(experiment_id, str):
                        telemetry_run.set_tags({"experiment_id": experiment_id})
                    for key, value in result.get("observables", {}).items():
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            telemetry_run.log_metric(key, float(value))
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": call.tool_call_id,
                        "content": json.dumps(_compact_for_model(result), default=str),
                    }
                    messages.append(tool_message)
                    turn_tool_messages.append(tool_message)
                    self.observer(
                        "tool_call_completed",
                        {"iteration": iteration, "tool_call": call, "result": result},
                    )
                    if call.name == "run_experiment":
                        self.observer("experiment_completed", {"result": result})
                messages = self._prune_messages(
                    messages,
                    tool_results_by_experiment_id,
                    assistant_message,
                    turn_tool_messages,
                )
                continue

            if not step.content:
                last_validation_error = "The provider returned neither report JSON nor tool calls."
            return self._synthesize_report(
                research_goal,
                tool_results_by_experiment_id,
                output_path,
                step,
            )

        raise AgentRunError(
            f"Provider did not return a valid ScientificReport within {self.max_iterations} "
            f"iterations: {last_validation_error}",
            finish_reason=last_finish_reason,
            raw_reply=last_raw_reply,
        )

    @staticmethod
    def _prune_messages(
        messages: list[dict[str, Any]],
        tool_results: dict[str, dict[str, Any]],
        assistant_message: dict[str, Any],
        tool_messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        summary = [
            {
                "experiment_id": experiment_id,
                "status": result.get("status"),
                "observables": _compact_for_model(result.get("observables", {})),
            }
            for experiment_id, result in tool_results.items()
        ]
        return [
            *messages[:2],
            {
                "role": "user",
                "content": "Previously verified experiment summary:\n"
                + json.dumps(summary, default=str),
            },
            assistant_message,
            *tool_messages,
        ]

    def _synthesize_report(
        self,
        research_goal: str,
        tool_results: dict[str, dict[str, Any]],
        output_path: Path | str | None,
        last_step: Any,
    ) -> ScientificReport:
        if not tool_results:
            raise AgentRunError(
                "The provider stopped without producing any experiment tool results.",
                finish_reason=last_step.finish_reason,
                raw_reply=last_step.content,
            )

        findings = self._findings_from_results(tool_results)
        final_prompt = FINAL_SYNTHESIS_PROMPT.format(
            goal=research_goal,
            findings=json.dumps(_compact_for_model(findings), default=str),
            draft_schema=(
                '{"hypothesis": {"statement": "string", "reasoning": "string", '
                '"expected_outcome": "string"}, "synthesis": "string", '
                '"conclusion": "string", "suggested_next_steps": ["string"]}'
            ),
        )
        final_step = self.provider.step_with_tools(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": final_prompt},
            ],
            tools=[],
            json_mode=True,
        )
        if final_step.finish_reason == "length":
            raise AgentRunError(
                "Reply was cut off (finish_reason=length). Increase Ollama's context "
                "length or shorten the prompt.",
                finish_reason=final_step.finish_reason,
                raw_reply=final_step.content,
            )
        if not final_step.content:
            raise AgentRunError(
                "The provider returned an empty final synthesis.",
                finish_reason=final_step.finish_reason,
                raw_reply=final_step.content,
            )
        try:
            draft = FinalReportDraft.model_validate_json(_extract_json(final_step.content))
        except ValidationError as error:
            raise AgentRunError(
                f"Final synthesis was not valid JSON: {_bounded_excerpt(str(error))}",
                finish_reason=final_step.finish_reason,
                raw_reply=final_step.content,
            ) from error

        report = ScientificReport(
            research_goal=research_goal,
            hypothesis=draft.hypothesis,
            experiments_executed=findings,
            synthesis=draft.synthesis,
            conclusion=draft.conclusion,
            suggested_next_steps=draft.suggested_next_steps,
        )
        self.observer("plan_formulated", {"hypothesis": report.hypothesis.statement})
        if output_path is not None:
            dest = Path(output_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(report.to_markdown(), encoding="utf-8")
            self.observer("report_saved", {"path": str(dest)})
        self.observer("investigation_completed", {"report": report})
        return report

    @staticmethod
    def _index_tool_results(
        payload: Any,
        results: dict[str, dict[str, Any]],
    ) -> None:
        """Index direct and nested experiment payloads returned by batch tools."""
        if isinstance(payload, dict):
            experiment_id = payload.get("experiment_id")
            if isinstance(experiment_id, str):
                results[experiment_id] = payload
            for value in payload.values():
                ScientificAgent._index_tool_results(value, results)
        elif isinstance(payload, list):
            for value in payload:
                ScientificAgent._index_tool_results(value, results)

    @staticmethod
    def _findings_from_results(
        tool_results: dict[str, dict[str, Any]],
    ) -> list[ExperimentFinding]:
        findings: list[ExperimentFinding] = []
        for experiment_id, result in tool_results.items():
            findings.append(
                ExperimentFinding(
                    experiment_name=str(result.get("experiment_name", experiment_id)),
                    experiment_id=experiment_id,
                    status=str(result.get("status", "FAILED")),
                    key_metrics=dict(result.get("observables", {})),
                    interpretation="Metrics returned by the deterministic experiment tool.",
                    parameters=dict(result.get("parameters", {})),
                )
            )
        return findings

    @staticmethod
    def _enrich_report(
        report: ScientificReport,
        tool_results: dict[str, dict[str, Any]],
    ) -> ScientificReport:
        if not tool_results:
            raise ValueError("Report requires at least one successful experiment tool result.")
        if not report.experiments_executed:
            raise ValueError("Report must include at least one experiment finding.")

        enriched_findings = []
        for finding in report.experiments_executed:
            if finding.experiment_id not in tool_results:
                raise ValueError(
                    f"Report references unknown experiment_id '{finding.experiment_id}'."
                )
            result = tool_results[finding.experiment_id]
            execution_parameters = {
                "seed": result.get("seed"),
                "steps": result.get("steps_run"),
                "grid_size": result.get("grid_size"),
            }
            grid_size = result.get("grid_size")
            if isinstance(grid_size, (list, tuple)) and len(grid_size) == 2:
                execution_parameters["grid_rows"] = grid_size[0]
                execution_parameters["grid_cols"] = grid_size[1]
            execution_parameters = {
                key: value for key, value in execution_parameters.items() if value is not None
            }
            enriched_findings.append(
                finding.model_copy(
                    update={
                        "status": str(result.get("status", "FAILED")),
                        "key_metrics": result.get("observables", {}),
                        "parameters": {
                            **dict(result.get("parameters", {})),
                            **execution_parameters,
                        },
                    }
                )
            )
        return report.model_copy(update={"experiments_executed": enriched_findings})

    @staticmethod
    def _arguments_as_json(arguments: str | dict[str, Any]) -> str:
        if isinstance(arguments, str):
            return arguments
        return json.dumps(arguments)

    def _execute_tool_call(self, call: ToolCall) -> dict[str, Any]:
        try:
            tool = self.tool_registry.get(call.name)
            arguments = self._parse_arguments(call.arguments)
            validated = tool.args_schema.model_validate(arguments)
            return tool.execute(**validated.model_dump())
        except (TypeError, ValueError, ValidationError, KeyError) as error:
            return {"error": f"Tool call '{call.name}' could not be executed: {error}"}
        except Exception as error:
            return {"error": f"Tool call '{call.name}' failed: {error}"}

    @staticmethod
    def _parse_arguments(arguments: str | dict[str, Any]) -> dict[str, Any]:
        if isinstance(arguments, dict):
            return arguments
        parsed = json.loads(arguments)
        if not isinstance(parsed, dict):
            raise ValueError("tool arguments must be a JSON object")
        return parsed
