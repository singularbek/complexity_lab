"""Offline tests for the failure-isolated MLflow telemetry adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from complexity_lab.infrastructure.telemetry import (
    MlflowTelemetryAdapter,
    NullTelemetrySink,
)


class FakeSpan:
    def __init__(self) -> None:
        self.inputs: dict[str, Any] = {}
        self.outputs: dict[str, Any] = {}
        self.attributes: dict[str, Any] = {}

    def __enter__(self) -> FakeSpan:
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False

    def set_inputs(self, inputs: dict[str, Any]) -> None:
        self.inputs = inputs

    def set_outputs(self, outputs: dict[str, Any]) -> None:
        self.outputs = outputs

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        self.attributes = attributes

    def record_exception(self, error: BaseException) -> None:
        _ = error

    def set_status(self, status: str) -> None:
        _ = status


class FakeRun:
    def __enter__(self) -> FakeRun:
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False


class FakeMlflow:
    def __init__(self) -> None:
        self.tracking_uri = ""
        self.experiment = ""
        self.metrics: list[tuple[str, float]] = []
        self.artifacts: list[str] = []
        self.span = FakeSpan()

    def set_tracking_uri(self, uri: str) -> None:
        self.tracking_uri = uri

    def set_experiment(self, name: str) -> None:
        self.experiment = name

    def start_run(self, **_kwargs: Any) -> FakeRun:
        return FakeRun()

    def set_tags(self, _tags: dict[str, str]) -> None:
        pass

    def log_metric(self, key: str, value: float, **_kwargs: Any) -> None:
        self.metrics.append((key, value))

    def log_artifact(self, path: str) -> None:
        self.artifacts.append(path)

    def start_span(self, **_kwargs: Any) -> FakeSpan:
        return self.span


def test_mlflow_adapter_logs_runs_spans_metrics_and_artifacts(tmp_path: Path) -> None:
    fake = FakeMlflow()
    sink = MlflowTelemetryAdapter(
        tracking_uri="sqlite:///telemetry.db",
        experiment_name="offline",
        mlflow_module=fake,
    )
    artifact = tmp_path / "report.md"
    artifact.write_text("offline report", encoding="utf-8")

    with sink.start_run("test", {"campaign_id": "campaign_1"}) as run:
        with sink.start_span(
            "tool.run_experiment",
            attributes={"experiment_id": "exp_1"},
            inputs={"seed": 42},
        ) as span:
            span.set_outputs({"mean_density": 0.5})
        run.log_metric("mean_density", 0.5)
        run.log_artifact(artifact)

    assert fake.tracking_uri == "sqlite:///telemetry.db"
    assert fake.experiment == "offline"
    assert fake.span.outputs == {"mean_density": 0.5}
    assert fake.metrics == [("mean_density", 0.5)]
    assert fake.artifacts == [str(artifact)]


def test_null_sink_is_safe() -> None:
    sink = NullTelemetrySink()
    with sink.start_run("test") as run, sink.start_span("span") as span:
        span.set_inputs({"value": 1})
        span.set_outputs({"value": 2})
        run.log_metric("value", 2.0)
