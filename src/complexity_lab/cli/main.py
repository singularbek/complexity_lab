"""Command Line Interface entry point for the Complex Systems Laboratory."""

import contextlib
import json
import os
import urllib.error
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from complexity_lab.application.agent import (
    AutonomousResearchCampaign,
    ExternalAPIProvider,
    ScientificAgent,
    ToolRegistry,
)
from complexity_lab.application.experiment_service import ExperimentService
from complexity_lab.domain.value_objects import SimulationType
from complexity_lab.infrastructure.telemetry import (
    MlflowTelemetryAdapter,
    NullTelemetrySink,
    TelemetrySink,
)

app = typer.Typer(
    name="scientific-lab",
    help="Complex Systems Laboratory - Scientific Computing & Autonomous AI Agent Engine",
    add_completion=False,
)
console = Console()


def _load_dotenv() -> None:
    """Load simple KEY=VALUE settings from the project .env file."""
    env_path = Path(".env")
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"\''))


_load_dotenv()


def _is_ollama_url(base_url: str) -> bool:
    """Return whether a provider URL points at the local Ollama OpenAI API."""
    normalized = base_url.lower().rstrip("/")
    return normalized in {
        "http://localhost:11434/v1",
        "http://127.0.0.1:11434/v1",
    }


def _create_provider(
    model: str | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
    max_tokens: int | None = None,
) -> ExternalAPIProvider:
    resolved_base_url = base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
    configured_key = os.environ.get("LLM_API_KEY")
    if configured_key is None and _is_ollama_url(resolved_base_url):
        configured_key = "dummy-api-key"
    api_key = configured_key or "dummy-api-key"
    return ExternalAPIProvider(
        api_key=api_key,
        base_url=resolved_base_url,
        model=model or os.environ.get("LLM_MODEL", "gpt-4o"),
        timeout=timeout if timeout is not None else float(os.environ.get("LLM_TIMEOUT", "180")),
        max_tokens=(
            max_tokens
            if max_tokens is not None
            else int(os.environ.get("LLM_MAX_TOKENS", "2048"))
        ),
    )


def _create_telemetry_sink(enabled: bool | None) -> TelemetrySink:
    """Resolve telemetry configuration and isolate optional MLflow setup."""
    configured = os.environ.get("COMPLEXITY_LAB_TELEMETRY")
    if enabled is None and configured is not None:
        enabled = configured.strip().lower() in {"1", "true", "yes", "on"}
    if enabled is None:
        enabled = bool(
            os.environ.get("MLFLOW_TRACKING_URI")
            or os.environ.get("MLFLOW_EXPERIMENT_NAME")
        )
    if not enabled:
        return NullTelemetrySink()
    return MlflowTelemetryAdapter(
        tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
        experiment_name=os.environ.get("MLFLOW_EXPERIMENT_NAME", "complexity_lab"),
    )


def _tool_call_label(payload: dict[str, Any]) -> tuple[str, str]:
    call = payload.get("tool_call")
    name = str(getattr(call, "name", "unknown_tool"))
    arguments = getattr(call, "arguments", {})
    if isinstance(arguments, str):
        with contextlib.suppress(json.JSONDecodeError):
            arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        arguments = {"arguments": arguments}
    compact = json.dumps(arguments, default=str, separators=(",", ":"))
    return name, compact[:240]


def _tool_result_summary(result: Any) -> str:
    if not isinstance(result, dict):
        return str(result)
    if result.get("error"):
        return f"error={result['error']}"
    if result.get("experiment_id"):
        observables = result.get("observables", {})
        return (
            f"experiment_id={result['experiment_id']}, "
            f"density={observables.get('mean_density', 'n/a')}, "
            f"entropy={observables.get('final_entropy', 'n/a')}, "
            f"periodic={observables.get('is_periodic', 'n/a')}"
        )
    if result.get("available_simulations"):
        return f"available_simulations={result['available_simulations']}"
    return ", ".join(f"{key}={value}" for key, value in result.items())[:240]


def _print_llm_error(error: Exception, context: str) -> None:
    if isinstance(error, TimeoutError):
        message = "LLM request timed out; try a smaller model or raise the timeout."
    elif isinstance(error, urllib.error.HTTPError):
        message = f"LLM request failed with HTTP {error.code}. Check LLM_BASE_URL and LLM_API_KEY."
    elif isinstance(error, OSError):
        if isinstance(error, urllib.error.URLError):
            message = f"Could not reach the LLM endpoint: {error.reason}"
        else:
            message = f"LLM request failed: {error}"
    else:
        message = str(error)
    finish_reason = getattr(error, "finish_reason", None)
    raw_reply = getattr(error, "raw_reply", None)
    if finish_reason is not None:
        message += f" finish_reason={finish_reason}."
    if raw_reply:
        if len(raw_reply) <= 400:
            excerpt = raw_reply
        else:
            excerpt = f"{raw_reply[:200]} ... {raw_reply[-200:]}"
        message += f" Last raw reply start/end: {excerpt!r}"
    console.print(f"[bold red]{context} failed:[/bold red] {message}")


@app.command()
def info() -> None:
    """Display environment, version, and component status."""
    console.print(
        Panel.fit(
            "[bold green]Complex Systems Laboratory[/bold green]\n"
            "[dim]Version 1 — Scientific Computing Engine[/dim]\n"
            "[dim]Version 2 — Autonomous Scientific AI Agent[/dim]\n\n"
            "Engines: [bold cyan]Cellular Automaton (Conway, HighLife, Life-like)[/bold cyan]\n"
            "Analysis: [bold cyan]Spatial Entropy, Density, Periodicity, Activity[/bold cyan]\n"
            "Agent: [bold cyan]Hypothesis-Driven Tool Orchestrator[/bold cyan]",
            title="System Info",
            border_style="green",
        )
    )


@app.command()
def version() -> None:
    """Print the system version."""
    console.print("0.2.0")


@app.command()
def simulate(
    rule: str = typer.Option("B3/S23", "--rule", "-r", help="CA rule string"),
    steps: int = typer.Option(50, "--steps", "-s", help="Number of timesteps"),
    rows: int = typer.Option(32, "--rows", help="Grid height"),
    cols: int = typer.Option(32, "--cols", help="Grid width"),
    density: float = typer.Option(0.25, "--density", "-d", help="Random density"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    boundary: str = typer.Option("periodic", "--boundary", "-b", help="Boundary condition"),
    gif: Annotated[
        Path | None,
        typer.Option("--gif", help="Optional path to save animated GIF artifact"),
    ] = None,
    plot: Annotated[
        Path | None,
        typer.Option("--plot", help="Optional path to save dynamics plot figure"),
    ] = None,
    telemetry: Annotated[
        bool | None,
        typer.Option("--telemetry/--no-telemetry", help="Enable MLflow telemetry"),
    ] = None,
) -> None:
    """Run a deterministic simulation and print computed observables."""
    service = ExperimentService(telemetry_sink=_create_telemetry_sink(telemetry))
    console.print(
        f"[bold green]Running simulation:[/bold green] Rule={rule}, Size={rows}x{cols}, Seed={seed}"
    )

    art_dir = gif.parent if gif else (plot.parent if plot else None)

    exp = service.run_experiment(
        simulation_type=SimulationType.CELLULAR_AUTOMATON,
        parameters={
            "rule": rule,
            "boundary": boundary,
            "init_mode": "random",
            "init_density": density,
        },
        seed=seed,
        steps=steps,
        grid_size=(rows, cols),
        artifacts_dir=art_dir,
        render_gif=gif is not None,
        render_plot=plot is not None,
    )

    if exp.status != "COMPLETED" or exp.result is None:
        console.print(f"[bold red]Experiment Failed:[/bold red] {exp.error_message}")
        raise typer.Exit(code=1)

    res = exp.result
    obs = res.observables

    table = Table(title="Simulation Observables", border_style="cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", style="yellow")

    table.add_row("Experiment ID", exp.experiment_id)
    table.add_row("Status", exp.status.value)
    table.add_row("Execution Time", f"{res.runtime_seconds:.4f} s")
    table.add_row("Initial Alive Cells", str(obs.get("initial_alive")))
    table.add_row("Final Alive Cells", str(obs.get("final_alive")))
    table.add_row("Mean Density", f"{obs.get('mean_density', 0.0):.4f}")
    table.add_row("Final Shannon Entropy", f"{obs.get('final_entropy', 0.0):.4f} bits")
    table.add_row("Periodic Orbit Detected", str(obs.get("is_periodic")))
    table.add_row("Period", str(obs.get("period")))
    table.add_row("Mean Activity", f"{obs.get('mean_activity', 0.0):.2f} cells/step")
    table.add_row("Extinct", str(obs.get("is_extinct")))

    console.print(table)

    if exp.artifacts:
        console.print("\n[bold cyan]Generated Visual Artifacts:[/bold cyan]")
        for art in exp.artifacts:
            console.print(f"  • {art.name} ({art.artifact_type.value}): [green]{art.path}[/green]")


@app.command()
def agent(
    goal: Annotated[
        str,
        typer.Option(
            "--goal",
            "-g",
            help="Research goal for the autonomous scientific agent",
        ),
    ] = "Compare Conway Life B3/S23 vs HighLife B36/S23 activity and density",
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional path to save Markdown scientific report",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="LLM model; defaults to LLM_MODEL or gpt-4o"),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="OpenAI-compatible LLM URL; defaults to LLM_BASE_URL"),
    ] = None,
    timeout: Annotated[
        float | None,
        typer.Option("--timeout", help="LLM request timeout in seconds; defaults to LLM_TIMEOUT"),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", help="Maximum generated tokens; defaults to LLM_MAX_TOKENS"),
    ] = None,
    max_iterations: Annotated[
        int | None,
        typer.Option(
            "--max-iterations",
            help="Maximum agent tool turns; defaults to AGENT_MAX_ITERATIONS or 5",
        ),
    ] = None,
    telemetry: Annotated[
        bool | None,
        typer.Option("--telemetry/--no-telemetry", help="Enable MLflow telemetry"),
    ] = None,
) -> None:
    """Launch the Autonomous Scientific Agent to investigate a research goal."""
    console.print(
        Panel(
            f"[bold cyan]Scientific Agent Activated[/bold cyan]\n"
            f"Research Objective: [yellow]{goal}[/yellow]",
            title="Complex Systems Lab Agent",
            border_style="cyan",
        )
    )

    def on_event(event: str, payload: dict[str, Any]) -> None:
        if event == "plan_formulated":
            hyp = payload.get("hypothesis", "")
            console.print(f"\n[bold green]Hypothesis Formulated:[/bold green]\n{hyp}\n")
        elif event == "executing_experiment":
            exp_name = payload.get("name")
            console.print(f"[dim]Executing deterministic experiment: {exp_name}...[/dim]")
        elif event == "tool_call_started":
            name, arguments = _tool_call_label(payload)
            console.print(f"[bold cyan]Tool call:[/bold cyan] {name}({arguments})")
        elif event == "tool_call_completed":
            console.print(
                f"[dim]Tool result:[/dim] {_tool_result_summary(payload.get('result'))}"
            )
        elif event == "experiment_completed":
            result = payload.get("result", {})
            console.print(f"  -> [bold]Experiment completed:[/bold] {_tool_result_summary(result)}")
        elif event == "report_saved":
            path = payload.get("path")
            console.print(f"[bold green]Report saved to:[/bold green] [cyan]{path}[/cyan]")

    try:
        telemetry_sink = _create_telemetry_sink(telemetry)
        tool_registry = ToolRegistry(
            service=ExperimentService(telemetry_sink=telemetry_sink)
        )
        researcher = ScientificAgent(
            provider=_create_provider(
                model=model,
                base_url=base_url,
                timeout=timeout,
                max_tokens=max_tokens,
            ),
            observer_callback=on_event,
            max_iterations=max_iterations
            if max_iterations is not None
            else int(os.environ.get("AGENT_MAX_ITERATIONS", "5")),
            tool_registry=tool_registry,
            telemetry_sink=telemetry_sink,
        )
        report = researcher.investigate(research_goal=goal, output_path=output)
    except (ValueError, OSError) as error:
        _print_llm_error(error, "Scientific agent")
        raise typer.Exit(code=1) from error

    console.print("\n" + "=" * 60)
    console.print(Panel(report.synthesis, title="Synthesis", border_style="green"))
    console.print(
        Panel(
            f"[bold]{report.conclusion}[/bold]",
            title="Scientific Conclusion",
            border_style="yellow",
        )
    )

    if report.suggested_next_steps:
        console.print("[bold cyan]Recommended Follow-up Experiments:[/bold cyan]")
        for step in report.suggested_next_steps:
            console.print(f"  • {step}")


@app.command()
def campaign(
    goal: Annotated[
        str,
        typer.Option(
            "--goal",
            "-g",
            help="High-level research objective for the multi-round campaign",
        ),
    ] = "Investigate phase transitions and perturbation stability across boundary conditions",
    rounds: Annotated[
        int | None,
        typer.Option(
            "--rounds",
            "-r",
            help="Number of iterative research rounds; defaults to CAMPAIGN_ROUNDS or 2",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Optional file path to persist the full campaign journal",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="LLM model; defaults to LLM_MODEL or gpt-4o"),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="OpenAI-compatible LLM URL; defaults to LLM_BASE_URL"),
    ] = None,
    timeout: Annotated[
        float | None,
        typer.Option("--timeout", help="LLM request timeout in seconds; defaults to LLM_TIMEOUT"),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", help="Maximum generated tokens; defaults to LLM_MAX_TOKENS"),
    ] = None,
    max_iterations: Annotated[
        int | None,
        typer.Option(
            "--max-iterations",
            help="Maximum agent tool turns per round; defaults to AGENT_MAX_ITERATIONS or 5",
        ),
    ] = None,
    telemetry: Annotated[
        bool | None,
        typer.Option("--telemetry/--no-telemetry", help="Enable MLflow telemetry"),
    ] = None,
) -> None:
    """Launch an Autonomous Multi-Round Research Campaign with reflective hypothesis refinement."""
    scheduled_rounds = rounds if rounds is not None else int(os.environ.get("CAMPAIGN_ROUNDS", "2"))
    console.print(
        Panel(
            f"[bold cyan]Autonomous Scientific Campaign Initiated[/bold cyan]\n"
            f"Campaign Goal: [yellow]{goal}[/yellow]\n"
            f"Scheduled Rounds: [magenta]{scheduled_rounds}[/magenta]",
            title="Complex Systems Research Campaign",
            border_style="cyan",
        )
    )

    def on_event(event: str, payload: dict[str, Any]) -> None:
        if event == "round_started":
            r_num = payload.get("round")
            subgoal = payload.get("subgoal")
            console.print(
                f"\n[bold green]═══ Initiating Round {r_num} ═══[/bold green]\nTarget: {subgoal}"
            )
        elif event == "round_completed":
            r_num = payload.get("round")
            console.print(f"[dim]✔ Round {r_num} completed and synthesized.[/dim]")
        elif event == "campaign_report_saved":
            p = payload.get("path")
            console.print(
                f"\n[bold green]Campaign Journal persisted to:[/bold green] [cyan]{p}[/cyan]"
            )
        elif event == "tool_call_started":
            name, arguments = _tool_call_label(payload)
            console.print(f"[bold cyan]Tool call:[/bold cyan] {name}({arguments})")
        elif event == "tool_call_completed":
            console.print(
                f"[dim]Tool result:[/dim] {_tool_result_summary(payload.get('result'))}"
            )

    try:
        telemetry_sink = _create_telemetry_sink(telemetry)
        provider = _create_provider(
            model=model,
            base_url=base_url,
            timeout=timeout,
            max_tokens=max_tokens,
        )
        tool_registry = ToolRegistry(
            service=ExperimentService(telemetry_sink=telemetry_sink)
        )
        researcher = ScientificAgent(
            provider=provider,
            observer_callback=on_event,
            tool_registry=tool_registry,
            telemetry_sink=telemetry_sink,
            max_iterations=max_iterations
            if max_iterations is not None
            else int(os.environ.get("AGENT_MAX_ITERATIONS", "5")),
        )
        runner = AutonomousResearchCampaign(
            agent=researcher,
            observer_callback=on_event,
            telemetry_sink=telemetry_sink,
        )
        camp_report = runner.execute_campaign(
            campaign_goal=goal,
            max_rounds=scheduled_rounds,
            output_path=output,
        )
    except (ValueError, OSError) as error:
        _print_llm_error(error, "Research campaign")
        raise typer.Exit(code=1) from error

    console.print("\n" + "=" * 60)
    console.print(Panel(camp_report.meta_synthesis, title="Meta-Synthesis", border_style="green"))
    console.print(
        Panel(
            f"[bold]{camp_report.final_conclusion}[/bold]",
            title="Campaign Conclusion",
            border_style="yellow",
        )
    )
    console.print(f"[bold]Verdict:[/bold] {camp_report.verdict}")
    console.print(f"[bold]Confidence notes:[/bold] {camp_report.confidence_notes}")


if __name__ == "__main__":
    app()
