"""Autonomous Scientific Agent orchestrating bounded tool calls and reporting."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from complexity_lab.application.agent.models import ScientificReport, ToolCall
from complexity_lab.application.agent.prompts import SYSTEM_PROMPT, TOOL_LOOP_PROMPT
from complexity_lab.application.agent.providers import LLMProvider
from complexity_lab.application.agent.tools import ToolRegistry
from complexity_lab.simulations.interfaces import SimulationRegistry


def _extract_json(text: str) -> str:
    """Extract a JSON object from plain text or a Markdown fenced response."""
    text = text.strip()
    if text.startswith("```"):
        parts = text.split("\n", 1)
        if len(parts) == 2:
            text = parts[1].rsplit("```", 1)[0].strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text


class ScientificAgent:
    """Agent that reasons through registered deterministic tools before reporting."""

    def __init__(
        self,
        provider: LLMProvider,
        tool_registry: ToolRegistry | None = None,
        observer_callback: Callable[[str, Any], None] | None = None,
        max_iterations: int = 8,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        self.provider = provider
        self.tool_registry = tool_registry or ToolRegistry()
        self.observer = observer_callback or (lambda _event, _payload: None)
        self.max_iterations = max_iterations

    def investigate(
        self,
        research_goal: str,
        output_path: Path | str | None = None,
    ) -> ScientificReport:
        """Run a bounded provider/tool conversation and validate its final report."""
        self.observer("investigation_started", {"goal": research_goal})
        available_sims = SimulationRegistry.list_simulations()
        tool_schemas = self.tool_registry.get_schemas()
        self.observer("environment_discovered", {"simulations": available_sims})

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": TOOL_LOOP_PROMPT.format(
                    goal=research_goal,
                    report_schema=ScientificReport.model_json_schema(),
                ),
            },
        ]
        last_validation_error = ""
        tool_results_by_experiment_id: dict[str, dict[str, Any]] = {}

        for iteration in range(1, self.max_iterations + 1):
            step = self.provider.step_with_tools(messages=messages, tools=tool_schemas)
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
                for call in step.tool_calls:
                    if call.name == "run_experiment":
                        self.observer("executing_experiment", {"name": call.name})
                    self.observer(
                        "tool_call_started",
                        {"iteration": iteration, "tool_call": call},
                    )
                    result = self._execute_tool_call(call)
                    experiment_id = result.get("experiment_id")
                    if isinstance(experiment_id, str):
                        tool_results_by_experiment_id[experiment_id] = result
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.tool_call_id,
                            "content": json.dumps(result, default=str),
                        }
                    )
                    self.observer(
                        "tool_call_completed",
                        {"iteration": iteration, "tool_call": call, "result": result},
                    )
                    if call.name == "run_experiment":
                        self.observer("experiment_completed", {"result": result})
                continue

            if not step.content:
                last_validation_error = "The provider returned neither report JSON nor tool calls."
                messages.append({"role": "user", "content": last_validation_error})
                continue

            try:
                report = ScientificReport.model_validate_json(_extract_json(step.content))
            except ValidationError as error:
                last_validation_error = str(error)
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "The final response failed ScientificReport validation. Return only "
                            f"corrected JSON matching the schema. Error:\n{error}"
                        ),
                    }
                )
                continue

            try:
                report = self._enrich_report(
                    report.model_copy(update={"research_goal": research_goal}),
                    tool_results_by_experiment_id,
                )
            except ValueError as error:
                last_validation_error = str(error)
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"{error} Valid experiment_ids: "
                            f"{sorted(tool_results_by_experiment_id)}. Return corrected JSON only."
                        ),
                    }
                )
                continue
            self.observer("plan_formulated", {"hypothesis": report.hypothesis.statement})
            if output_path is not None:
                dest = Path(output_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(report.to_markdown(), encoding="utf-8")
                self.observer("report_saved", {"path": str(dest)})
            self.observer("investigation_completed", {"report": report})
            return report

        raise ValueError(
            f"Provider did not return a valid ScientificReport within {self.max_iterations} "
            f"iterations: {last_validation_error}"
        )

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
