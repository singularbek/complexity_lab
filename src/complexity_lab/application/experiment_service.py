"""Application service for orchestrating deterministic experiment execution."""

import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from complexity_lab.analysis.metrics import summarize_trajectory
from complexity_lab.domain.artifacts import Artifact
from complexity_lab.domain.exceptions import DomainValidationError, SimulationError
from complexity_lab.domain.experiments import Experiment, ExperimentParameters
from complexity_lab.domain.value_objects import ArtifactType, SimulationType
from complexity_lab.infrastructure.telemetry import NullTelemetrySink, TelemetryRun, TelemetrySink
from complexity_lab.simulations.interfaces import SimulationRegistry
from complexity_lab.visualization.plots import plot_time_series
from complexity_lab.visualization.renderers import render_grid_image, render_trajectory_gif


class ExperimentRunRecord(BaseModel):
    """Stored result payload for a completed or failed experiment run."""

    experiment_id: str
    config: dict[str, Any] = Field(default_factory=dict)
    status: str
    observables: dict[str, Any] = Field(default_factory=dict)
    raw_result: dict[str, Any] = Field(default_factory=dict)

    model_config = {"frozen": True}


class ExperimentRunStore:
    """Process-local registry shared by experiment tools in one agent run."""

    def __init__(self) -> None:
        self._records: dict[str, ExperimentRunRecord] = {}

    def register(self, payload: dict[str, Any]) -> ExperimentRunRecord | None:
        experiment_id = payload.get("experiment_id")
        if not isinstance(experiment_id, str) or not experiment_id:
            return None
        config = dict(payload.get("parameters", {}))
        for key in ("seed", "steps_run", "grid_size"):
            if key in payload:
                config[key] = payload[key]
        record = ExperimentRunRecord(
            experiment_id=experiment_id,
            config=config,
            status=str(payload.get("status", "FAILED")),
            observables=dict(payload.get("observables", {})),
            raw_result=dict(payload),
        )
        self._records[experiment_id] = record
        return record

    def get(self, experiment_id: str) -> ExperimentRunRecord | None:
        return self._records.get(experiment_id)

    def payloads(self) -> dict[str, dict[str, Any]]:
        return {key: dict(record.raw_result) for key, record in self._records.items()}


class ExperimentService:
    """Orchestrates experiment lifecycles, simulation execution, and analysis."""

    def __init__(
        self,
        telemetry_sink: TelemetrySink | None = None,
        run_store: ExperimentRunStore | None = None,
    ) -> None:
        self.telemetry_sink = telemetry_sink or NullTelemetrySink()
        self.run_store = run_store or ExperimentRunStore()

    def run_experiment(
        self,
        simulation_type: SimulationType = SimulationType.CELLULAR_AUTOMATON,
        parameters: dict[str, Any] | None = None,
        seed: int = 42,
        steps: int = 50,
        grid_size: tuple[int, int] = (32, 32),
        artifacts_dir: Path | str | None = None,
        render_gif: bool = False,
        render_plot: bool = False,
    ) -> Experiment:
        """Create, execute, analyze, and complete an experiment deterministically.

        Args:
            simulation_type: Enum classification of the simulation.
            parameters: Raw parameter overrides.
            seed: Deterministic random seed.
            steps: Number of simulation steps.
            grid_size: Dimensions of the grid (rows, cols).
            artifacts_dir: Optional directory to persist visual artifacts.
            render_gif: Whether to render and persist an animated GIF artifact.
            render_plot: Whether to render and persist a dynamics plot figure artifact.

        Returns:
            Completed domain Experiment entity with result observables, time series, and artifacts.
        """
        telemetry_tags = {
            "simulation_type": simulation_type.value,
            "seed": str(seed),
            "rule": str((parameters or {}).get("rule", "unknown")),
            "boundary": str((parameters or {}).get("boundary", "unknown")),
        }
        with self.telemetry_sink.start_run("experiment", telemetry_tags) as telemetry_run:
            return self._run_experiment(
                simulation_type=simulation_type,
                parameters=parameters,
                seed=seed,
                steps=steps,
                grid_size=grid_size,
                artifacts_dir=artifacts_dir,
                render_gif=render_gif,
                render_plot=render_plot,
                telemetry_run=telemetry_run,
            )

    def _run_experiment(
        self,
        simulation_type: SimulationType,
        parameters: dict[str, Any] | None,
        seed: int,
        steps: int,
        grid_size: tuple[int, int],
        artifacts_dir: Path | str | None,
        render_gif: bool,
        render_plot: bool,
        telemetry_run: TelemetryRun,
    ) -> Experiment:
        raw_params = dict(parameters or {})
        raw_params.setdefault("steps", steps)
        raw_params.setdefault("grid_size", grid_size)

        domain_params = ExperimentParameters(
            steps=steps,
            grid_size=grid_size,
            extra_params=raw_params,
        )

        experiment = Experiment(
            simulation_type=simulation_type,
            parameters=domain_params,
            seed=seed,
        )

        experiment.start()
        start_time = time.perf_counter()

        try:
            sim_cls = SimulationRegistry.get(simulation_type.value)
            sim = sim_cls()
            sim.initialize(seed=seed, parameters=raw_params)

            with self.telemetry_sink.start_span(
                "simulation.run",
                attributes={
                    "experiment_id": experiment.experiment_id,
                    "seed": seed,
                    "steps": steps,
                    "rule": raw_params.get("rule", "unknown"),
                    "boundary": raw_params.get("boundary", "unknown"),
                },
                inputs={"parameters": raw_params},
            ) as simulation_span:
                trajectory = sim.run(steps=steps)
                simulation_span.set_outputs({"trajectory_length": len(trajectory)})
            elapsed = time.perf_counter() - start_time

            activity = getattr(sim, "activity_history", None)
            result = summarize_trajectory(
                trajectory=trajectory,
                activity_history=activity,
                runtime_seconds=elapsed,
            )

            artifacts: list[Artifact] = []
            if artifacts_dir is not None:
                out_dir = Path(artifacts_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                exp_prefix = experiment.experiment_id

                # Render final grid state
                if trajectory:
                    final_path = out_dir / f"{exp_prefix}_final.png"
                    render_grid_image(trajectory[-1], final_path)
                    artifacts.append(
                        Artifact(
                            name="final_state_image",
                            artifact_type=ArtifactType.IMAGE,
                            path=final_path,
                            mime_type="image/png",
                        )
                    )

                # Render dynamics time series plot
                if render_plot and result.time_series:
                    plot_path = out_dir / f"{exp_prefix}_dynamics.png"
                    plot_time_series(result.time_series, plot_path)
                    artifacts.append(
                        Artifact(
                            name="dynamics_plot",
                            artifact_type=ArtifactType.FIGURE,
                            path=plot_path,
                            mime_type="image/png",
                        )
                    )

                # Render trajectory animation GIF
                if render_gif and trajectory:
                    gif_path = out_dir / f"{exp_prefix}_animation.gif"
                    render_trajectory_gif(trajectory, gif_path)
                    artifacts.append(
                        Artifact(
                            name="trajectory_gif",
                            artifact_type=ArtifactType.ANIMATION,
                            path=gif_path,
                            mime_type="image/gif",
                        )
                    )

            experiment.complete(result=result, artifacts=artifacts)
            for key, value in result.observables.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    telemetry_run.log_metric(key, float(value))
            telemetry_run.set_tags(
                {"experiment_id": experiment.experiment_id, "status": "COMPLETED"}
            )
            for artifact in artifacts:
                telemetry_run.log_artifact(artifact.path)

        except (SimulationError, DomainValidationError, Exception) as exc:
            experiment.fail(str(exc))
            telemetry_run.set_tags({"experiment_id": experiment.experiment_id, "status": "FAILED"})

        return experiment

