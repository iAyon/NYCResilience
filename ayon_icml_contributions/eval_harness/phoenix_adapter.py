"""Adapter for Arize Phoenix / OpenInference OpenTelemetry trace JSON exports."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from .schemas import AgentTrace, ToolCallRecord


def _parse_iso_ms(start_ts: str | None, end_ts: str | None) -> float:
    if not start_ts or not end_ts:
        return 0.0
    try:
        start = datetime.fromisoformat(start_ts.replace("Z", "+00:00"))
        end = datetime.fromisoformat(end_ts.replace("Z", "+00:00"))
        return max(0.0, (end - start).total_seconds() * 1000.0)
    except ValueError:
        return 0.0


def _maybe_json(val: Any) -> Any:
    if isinstance(val, str):
        stripped = val.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return val
    return val


def parse_phoenix_trace(trace_payload: dict[str, Any]) -> AgentTrace:
    """Convert an Arize Phoenix / OpenInference trace dictionary into an AgentTrace.

    Expected input supports Phoenix span exports containing a list of OpenInference spans
    with attributes such as ``openinference.span.kind``, ``tool.name``, ``tool.parameters``,
    ``llm.token_count.prompt``, ``llm.token_count.completion``, ``input.value``, and
    ``output.value``.
    """
    spans = trace_payload.get("spans", [])
    tool_calls: list[ToolCallRecord] = []
    prompt_tokens = 0
    completion_tokens = 0
    schema_tokens = int(trace_payload.get("schema_tokens", 0))
    root_prompt = trace_payload.get("prompt", "")
    final_response = trace_payload.get("final_response", "")
    model_id = trace_payload.get("model_id", "claude-haiku-4.5")
    root_latency_ms = float(trace_payload.get("total_latency_ms", 0.0))

    sorted_spans = sorted(spans, key=lambda s: s.get("start_time", ""))
    for span in sorted_spans:
        attrs = span.get("attributes", {})
        kind = attrs.get("openinference.span.kind") or span.get("span_kind", "")

        if kind in ("AGENT", "CHAIN") and not span.get("parent_id"):
            root_prompt = root_prompt or str(attrs.get("input.value", ""))
            final_response = final_response or str(attrs.get("output.value", ""))
            if root_latency_ms == 0.0:
                root_latency_ms = _parse_iso_ms(span.get("start_time"), span.get("end_time"))

        elif kind == "LLM":
            prompt_tokens += int(attrs.get("llm.token_count.prompt", 0))
            completion_tokens += int(attrs.get("llm.token_count.completion", 0))
            if attrs.get("llm.model_name"):
                model_id = str(attrs["llm.model_name"])
            if not final_response and attrs.get("output.value"):
                final_response = str(attrs["output.value"])

        elif kind == "TOOL":
            raw_name = str(attrs.get("tool.name") or span.get("name", ""))
            service = str(attrs.get("mcp.service", ""))
            if not service and "." in raw_name:
                service, tool_name = raw_name.split(".", 1)
            else:
                tool_name = raw_name
            raw_params = _maybe_json(attrs.get("tool.parameters", {}))
            params = raw_params if isinstance(raw_params, dict) else {"value": raw_params}
            output = _maybe_json(attrs.get("output.value"))
            latency_ms = _parse_iso_ms(span.get("start_time"), span.get("end_time"))
            status = span.get("status_code", "OK")
            tool_calls.append(
                ToolCallRecord(
                    tool_name=tool_name,
                    service=service,
                    parameters=params,
                    output=output,
                    status=status,
                    latency_ms=latency_ms,
                    step_index=len(tool_calls),
                )
            )

    return AgentTrace(
        task_id=str(trace_payload.get("task_id", "")),
        prompt=root_prompt,
        final_response=final_response,
        tool_calls=tool_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        schema_tokens=schema_tokens,
        total_latency_ms=root_latency_ms,
        abstained=bool(trace_payload.get("abstained", False)),
        model_id=model_id,
    )
