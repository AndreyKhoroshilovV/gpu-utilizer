"""Optional OpenTelemetry propagation for sampled placement decisions."""

from __future__ import annotations

import logging
import sys
from importlib import import_module

logger = logging.getLogger(__name__)


def current_parent() -> str | None:
    """Capture only the current W3C traceparent. Do not retain baggage."""
    try:
        trace = sys.modules.get("opentelemetry.trace")
        if trace is not None:
            span = trace.get_current_span().get_span_context()
            if span.is_valid:
                return f"00-{span.trace_id:032x}-{span.span_id:016x}-{int(span.trace_flags):02x}"
    except Exception:
        logger.debug("Trace context unavailable", exc_info=True)
    return None


def record_placement(parents: list[bytes | None], data: dict) -> None:
    """Attach the first submitter as parent and link the remaining batch peers."""
    trace = sys.modules.get("opentelemetry.trace")
    if trace is None:
        return
    attributes = {k: data[k] for k in ("strategy", "reason", "considered", "jobs")}
    carriers = list(dict.fromkeys(p for p in parents if p))
    if not carriers:
        span = trace.get_current_span()
        if span.is_recording():
            span.add_event("gpu_utilizer.placement", attributes=attributes)
        return
    propagator = import_module(
        "opentelemetry.trace.propagation.tracecontext"
    ).TraceContextTextMapPropagator()
    contexts = [
        propagator.extract({"traceparent": value.decode("ascii")}) for value in carriers
    ]
    links = [
        trace.Link(trace.get_current_span(ctx).get_span_context())
        for ctx in contexts[1:]
    ]
    with trace.get_tracer("gpu_utilizer.scheduler").start_as_current_span(
        "gpu_utilizer.placement",
        context=contexts[0],
        links=links,
        attributes=attributes,
    ):
        pass
