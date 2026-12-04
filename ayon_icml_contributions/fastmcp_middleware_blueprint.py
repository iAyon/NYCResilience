"""FastMCP 2.9+ / 3.0 Middleware Blueprint for Provenance & Bounded-Autonomy Caveats.

Addresses two gaps identified in the NYC Resilience ICLR-to-ICML audit:
1. MLflow <-> Arize Phoenix provenance disconnect: attaches weekly MLflow run ID and
   spatial support version to every MCP tool OpenTelemetry span.
2. Imputation & temporal-window ambiguity: attaches `imputation_status` (direct vs.
   cluster_imputed vs. cross_cluster_fallback) and `eval_window` (`24h_event` for GCN
   vs. `hourly` for Logistic Regression) directly to tool responses so the LLM synthesizes
   accurate caveats without guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ProvenanceContext:
    """Weekly MLOps metadata loaded from MLflow / spatial-support registry."""

    mlflow_run_id: str
    spatial_support_version: str
    imputed_grid_ids: frozenset[str]
    cross_cluster_fallback_grids: frozenset[str]
    gcn_grid_ids: frozenset[str]


def enrich_tool_result_with_provenance(
    tool_name: str,
    arguments: dict[str, Any],
    result: Any,
    ctx: ProvenanceContext,
) -> dict[str, Any]:
    """Attach deterministic MLOps provenance and caveats to MCP tool outputs."""
    payload = result if isinstance(result, dict) else {"value": result}
    grid_id = str(arguments.get("grid_id", ""))

    if grid_id in ctx.cross_cluster_fallback_grids:
        imputation_status = "cross_cluster_fallback"
    elif grid_id in ctx.imputed_grid_ids:
        imputation_status = "cluster_imputed"
    elif grid_id:
        imputation_status = "direct_sensor"
    else:
        imputation_status = "aggregate_or_na"

    eval_window = "24h_event_matching" if grid_id in ctx.gcn_grid_ids else "hourly_classification"

    return {
        **payload,
        "_provenance": {
            "tool": tool_name,
            "mlflow_run_id": ctx.mlflow_run_id,
            "spatial_support_version": ctx.spatial_support_version,
            "imputation_status": imputation_status,
            "model_eval_window": eval_window,
        },
    }


def make_otel_provenance_hook(
    ctx: ProvenanceContext,
    span_setter: Callable[[str, str], None] | None = None,
) -> Callable[[str, dict[str, Any], Callable[[], Any]], Any]:
    """Build a middleware wrapper compatible with FastMCP `call_next` semantics."""

    def middleware(tool_name: str, arguments: dict[str, Any], call_next: Callable[[], Any]) -> Any:
        if span_setter is not None:
            span_setter("mlops.mlflow_run_id", ctx.mlflow_run_id)
            span_setter("mlops.spatial_support_version", ctx.spatial_support_version)
        raw_output = call_next()
        enriched = enrich_tool_result_with_provenance(tool_name, arguments, raw_output, ctx)
        if span_setter is not None:
            span_setter("mlops.imputation_status", enriched["_provenance"]["imputation_status"])
            span_setter("mlops.model_eval_window", enriched["_provenance"]["model_eval_window"])
        return enriched

    return middleware
