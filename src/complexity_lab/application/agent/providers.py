"""LLM Provider interfaces and external API engine for scientific planning."""

import json
import urllib.request
from typing import Any, Protocol

from pydantic import ValidationError

from complexity_lab.application.agent.models import (
    CampaignConclusion,
    ExperimentFinding,
    ExperimentPlan,
    Hypothesis,
    ProviderStep,
    RoundReflection,
    ToolCall,
)
from complexity_lab.application.agent.prompts import (
    CAMPAIGN_CONCLUSION_PROMPT,
    HYPOTHESIS_PROMPT,
    PLANNING_PROMPT,
    REFLECTION_PROMPT,
    SYNTHESIS_PROMPT,
    SYSTEM_PROMPT,
)


class LLMProvider(Protocol):
    """Protocol for LLM reasoning engines that power the Scientific Agent."""

    def formulate_plan(
        self,
        goal: str,
        available_simulations: list[str],
        tool_schemas: list[dict[str, Any]],
    ) -> ExperimentPlan:
        """Formulate a scientific hypothesis and generate a controlled experiment plan."""
        ...

    def synthesize(
        self,
        goal: str,
        hypothesis: Hypothesis,
        findings: list[ExperimentFinding],
    ) -> tuple[str, str, list[str]]:
        """Synthesize empirical findings into (synthesis_text, conclusion, next_steps)."""
        ...

    def step_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ProviderStep:
        """Return one assistant turn, optionally requesting registered tool calls."""
        ...

    def reflect_round(
        self,
        goal: str,
        round_number: int,
        hypothesis: Hypothesis,
        findings: list[ExperimentFinding],
        summary: dict[str, Any],
    ) -> RoundReflection:
        """Interpret one campaign round and propose a data-driven next sub-goal."""
        ...

    def synthesize_campaign(
        self,
        goal: str,
        round_summaries: list[dict[str, Any]],
    ) -> CampaignConclusion:
        """Produce a validated evidence-based campaign conclusion."""
        ...


class ExternalAPIProvider:
    """Provider connecting to an external OpenAI-compatible LLM endpoint.

    Uses the structured prompts from prompts.py to guide the model through
    hypothesis formulation, experiment planning, and synthesis.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 180.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return dict(json.loads(resp.read().decode("utf-8")))

    def _call_api(
        self,
        messages: list[dict[str, Any]],
        json_mode: bool = False,
    ) -> str:
        result = self._request(messages, json_mode=json_mode)
        return str(result["choices"][0]["message"]["content"])

    def step_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ProviderStep:
        """Execute one OpenAI-compatible chat turn with registered tools enabled."""
        result = self._request(messages, tools=tools)
        message = result["choices"][0]["message"]
        raw_tool_calls = message.get("tool_calls", []) or []
        tool_calls = [
            ToolCall(
                tool_call_id=str(call["id"]),
                name=str(call["function"]["name"]),
                arguments=str(call["function"].get("arguments", "{}")),
            )
            for call in raw_tool_calls
        ]
        content = message.get("content")
        return ProviderStep(
            content=str(content) if content is not None else None,
            tool_calls=tool_calls,
        )

    def _call_validated_json(
        self,
        messages: list[dict[str, Any]],
        model_type: type[RoundReflection] | type[CampaignConclusion],
    ) -> RoundReflection | CampaignConclusion:
        response = self._call_api(messages, json_mode=True)
        try:
            return model_type.model_validate_json(response)
        except ValidationError as error:
            retry_messages = [
                *messages,
                {"role": "assistant", "content": response},
                {
                    "role": "user",
                    "content": f"Correct the JSON to match the schema. Validation error: {error}",
                },
            ]
            return model_type.model_validate_json(
                self._call_api(retry_messages, json_mode=True)
            )

    def formulate_plan(
        self,
        goal: str,
        available_simulations: list[str],
        tool_schemas: list[dict[str, Any]],
    ) -> ExperimentPlan:
        """Build hypothesis + experiment plan using structured prompts."""
        _ = tool_schemas  # schemas available for future tool-call mode
        sim_list = (
            ", ".join(available_simulations)
            if available_simulations
            else "cellular_automaton"
        )

        # Step 1: formulate hypothesis
        hyp_user = HYPOTHESIS_PROMPT.format(goal=goal, simulations=sim_list)
        hyp_resp = self._call_api(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": hyp_user},
            ]
        )

        # Step 2: design experiments (JSON)
        plan_schema = ExperimentPlan.model_json_schema()
        plan_user = (
            PLANNING_PROMPT.format(statement=hyp_resp.strip())
            + f"\n\nRespond with valid JSON matching this schema:\n{plan_schema}"
            + f"\n\nUse goal: {goal!r}"
        )
        plan_resp = self._call_api(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": plan_user},
            ],
            json_mode=True,
        )
        try:
            return ExperimentPlan.model_validate_json(plan_resp)
        except ValidationError as error:
            correction_messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": plan_user},
                {"role": "assistant", "content": plan_resp},
                {
                    "role": "user",
                    "content": (
                        "The JSON response failed validation. Return corrected JSON only, "
                        f"matching the schema above. Validation error:\n{error}"
                    ),
                },
            ]
            corrected_plan_resp = self._call_api(correction_messages, json_mode=True)
            return ExperimentPlan.model_validate_json(corrected_plan_resp)

    def synthesize(
        self,
        goal: str,
        hypothesis: Hypothesis,
        findings: list[ExperimentFinding],
    ) -> tuple[str, str, list[str]]:
        """Synthesize findings using the SYNTHESIS_PROMPT, returning structured JSON."""
        _ = goal
        results_summary = "\n".join(
            f"- {f.experiment_name}: {f.key_metrics}" for f in findings
        )
        synth_user = (
            SYNTHESIS_PROMPT.format(
                results_summary=results_summary,
                statement=hypothesis.statement,
            )
            + "\n\nRespond with JSON: {\"synthesis\": str, \"conclusion\": str, "
            "\"suggested_next_steps\": list[str]}"
        )
        resp = self._call_api(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": synth_user},
            ],
            json_mode=True,
        )
        data: dict[str, Any] = json.loads(resp)
        return (
            str(data.get("synthesis", "")),
            str(data.get("conclusion", "")),
            list(data.get("suggested_next_steps", [])),
        )

    def reflect_round(
        self,
        goal: str,
        round_number: int,
        hypothesis: Hypothesis,
        findings: list[ExperimentFinding],
        summary: dict[str, Any],
    ) -> RoundReflection:
        prompt = REFLECTION_PROMPT.format(
            goal=goal,
            round_number=round_number,
            hypothesis=hypothesis.model_dump_json(),
            summary=json.dumps(
                {"findings": [f.model_dump() for f in findings], "summary": summary}
            ),
            schema=RoundReflection.model_json_schema(),
        )
        result = self._call_validated_json(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            RoundReflection,
        )
        assert isinstance(result, RoundReflection)
        return result

    def synthesize_campaign(
        self,
        goal: str,
        round_summaries: list[dict[str, Any]],
    ) -> CampaignConclusion:
        prompt = CAMPAIGN_CONCLUSION_PROMPT.format(
            goal=goal,
            summaries=json.dumps(round_summaries),
            schema=CampaignConclusion.model_json_schema(),
        )
        result = self._call_validated_json(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            CampaignConclusion,
        )
        assert isinstance(result, CampaignConclusion)
        return result
