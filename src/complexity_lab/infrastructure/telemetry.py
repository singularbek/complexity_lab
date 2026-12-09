"""Telemetry ports and a failure-isolated MLflow adapter."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Protocol, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


class TelemetrySpan(Protocol):
    """Operations available on an active telemetry span."""

    def set_inputs(self, inputs: Mapping[str, Any]) -> None: ...

    def set_outputs(self, outputs: Mapping[str, Any]) -> None: ...

    def set_attributes(self, attributes: Mapping[str, Any]) -> None: ...

    def set_error(self, error: BaseException) -> None: ...


class TelemetryRun(Protocol):
    """Operations available on an active telemetry run."""

    def set_tags(self, tags: Mapping[str, str]) -> None: ...

    def log_metric(self, key: str, value: float, step: int | None = None) -> None: ...

    def log_artifact(self, path: Path | str) -> None: ...


class TelemetrySink(Protocol):
    """Application-facing port for runs, nested spans, metrics, and artifacts."""

    def start_run(
        self,
        name: str,
        tags: Mapping[str, str] | None = None,
    ) -> AbstractContextManager[TelemetryRun]: ...

    def start_span(
        self,
        name: str,
        attributes: Mapping[str, Any] | None = None,
        inputs: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[TelemetrySpan]: ...


class _NullSpan:
    def set_inputs(self, inputs: Mapping[str, Any]) -> None:
        _ = inputs

    def set_outputs(self, outputs: Mapping[str, Any]) -> None:
        _ = outputs

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        _ = attributes

    def set_error(self, error: BaseException) -> None:
        _ = error


class _NullRun:
    def set_tags(self, tags: Mapping[str, str]) -> None:
        _ = tags

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        _ = key, value, step

    def log_artifact(self, path: Path | str) -> None:
        _ = path


class _NullContext(AbstractContextManager[T]):
    def __init__(self, value: T) -> None:
        self.value = value

    def __enter__(self) -> T:
        return self.value

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        _ = exc_type, exc_value, traceback
        return False


class NullTelemetrySink:
    """No-op telemetry implementation used by default and when MLflow is unavailable."""

    def start_run(
        self,
        name: str,
        tags: Mapping[str, str] | None = None,
    ) -> AbstractContextManager[TelemetryRun]:
        _ = name, tags
        return _NullContext(_NullRun())

    def start_span(
        self,
        name: str,
        attributes: Mapping[str, Any] | None = None,
        inputs: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[TelemetrySpan]:
        _ = name, attributes, inputs
        return _NullContext(_NullSpan())


class _MlflowRun:
    def __init__(self, mlflow: Any) -> None:
        self._mlflow = mlflow

    def set_tags(self, tags: Mapping[str, str]) -> None:
        _safe_call("set run tags", self._mlflow.set_tags, dict(tags))

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        kwargs = {} if step is None else {"step": step}
        _safe_call("log metric", self._mlflow.log_metric, key, value, **kwargs)

    def log_artifact(self, path: Path | str) -> None:
        _safe_call("log artifact", self._mlflow.log_artifact, str(path))


class _MlflowSpan:
    def __init__(self, span: Any) -> None:
        self._span = span

    def set_inputs(self, inputs: Mapping[str, Any]) -> None:
        _safe_call("set span inputs", self._span.set_inputs, dict(inputs))

    def set_outputs(self, outputs: Mapping[str, Any]) -> None:
        _safe_call("set span outputs", self._span.set_outputs, dict(outputs))

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        _safe_call("set span attributes", self._span.set_attributes, dict(attributes))

    def set_error(self, error: BaseException) -> None:
        if hasattr(self._span, "record_exception"):
            _safe_call("record span exception", self._span.record_exception, error)
        if hasattr(self._span, "set_status"):
            _safe_call("set span error status", self._span.set_status, "ERROR")


class _MlflowRunContext(AbstractContextManager[TelemetryRun]):
    def __init__(self, adapter: MlflowTelemetryAdapter, name: str, tags: Mapping[str, str]) -> None:
        self._adapter = adapter
        self._name = name
        self._tags = tags
        self._context: Any = None

    def __enter__(self) -> TelemetryRun:
        if self._adapter._mlflow is None:
            return _NullRun()
        try:
            start_run_kwargs: dict[str, Any] = {
                "run_name": self._name,
                "tags": dict(self._tags),
            }
            active_run = getattr(self._adapter._mlflow, "active_run", lambda: None)()
            if active_run is not None:
                start_run_kwargs["nested"] = True
            self._context = self._adapter._mlflow.start_run(**start_run_kwargs)
            self._context.__enter__()
            return _MlflowRun(self._adapter._mlflow)
        except Exception as error:
            logger.warning("MLflow run telemetry unavailable: %s", error)
            self._context = None
            return _NullRun()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        if self._context is not None:
            try:
                self._context.__exit__(exc_type, exc_value, traceback)
            except Exception as error:
                logger.warning("MLflow run finalization failed: %s", error)
        return False


class _MlflowSpanContext(AbstractContextManager[TelemetrySpan]):
    def __init__(
        self,
        adapter: MlflowTelemetryAdapter,
        name: str,
        attributes: Mapping[str, Any],
        inputs: Mapping[str, Any],
    ) -> None:
        self._adapter = adapter
        self._name = name
        self._attributes = attributes
        self._inputs = inputs
        self._context: Any = None
        self._span: _MlflowSpan | None = None

    def __enter__(self) -> TelemetrySpan:
        if self._adapter._mlflow is None or not hasattr(self._adapter._mlflow, "start_span"):
            return _NullSpan()
        try:
            raw_span = self._adapter._mlflow.start_span(
                name=self._name,
                attributes=dict(self._attributes),
            )
            self._context = raw_span
            entered_span = raw_span.__enter__()
            self._span = _MlflowSpan(entered_span)
            if self._inputs:
                self._span.set_inputs(self._inputs)
            return self._span
        except Exception as error:
            logger.warning("MLflow span telemetry unavailable: %s", error)
            self._context = None
            return _NullSpan()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        if exc_value is not None and self._span is not None:
            self._span.set_error(exc_value)
        if self._context is not None:
            try:
                self._context.__exit__(exc_type, exc_value, traceback)
            except Exception as error:
                logger.warning("MLflow span finalization failed: %s", error)
        return False


def _safe_call(description: str, function: Any, *args: Any, **kwargs: Any) -> None:
    try:
        function(*args, **kwargs)
    except Exception as error:
        logger.warning("MLflow telemetry failed to %s: %s", description, error)


class MlflowTelemetryAdapter:
    """Failure-isolated MLflow implementation of :class:`TelemetrySink`."""

    def __init__(
        self,
        tracking_uri: str = "sqlite:///mlflow.db",
        experiment_name: str = "complexity_lab",
        mlflow_module: Any | None = None,
    ) -> None:
        self._mlflow = mlflow_module
        if self._mlflow is None:
            try:
                self._mlflow = importlib.import_module("mlflow")
            except ImportError as error:
                logger.warning("MLflow is not installed; telemetry is disabled: %s", error)
                return
        _safe_call("configure tracking URI", self._mlflow.set_tracking_uri, tracking_uri)
        _safe_call("select experiment", self._mlflow.set_experiment, experiment_name)

    def start_run(
        self,
        name: str,
        tags: Mapping[str, str] | None = None,
    ) -> AbstractContextManager[TelemetryRun]:
        return _MlflowRunContext(self, name, tags or {})

    def start_span(
        self,
        name: str,
        attributes: Mapping[str, Any] | None = None,
        inputs: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[TelemetrySpan]:
        return _MlflowSpanContext(self, name, attributes or {}, inputs or {})


__all__ = ["MlflowTelemetryAdapter", "NullTelemetrySink", "TelemetrySink"]
