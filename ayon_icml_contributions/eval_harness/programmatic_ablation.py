"""Constrained Programmatic Tool Calling (CodeAct) sandbox & multi-paradigm ablation (Task 2 + Task 4)."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from typing import Any, Callable


ALLOWED_AST_NODES = (
    ast.Module,
    ast.Assign,
    ast.AugAssign,
    ast.Expr,
    ast.For,
    ast.If,
    ast.Compare,
    ast.BoolOp,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.List,
    ast.Dict,
    ast.Tuple,
    ast.Set,
    ast.Subscript,
    ast.Slice,
    ast.ListComp,
    ast.comprehension,
    ast.Attribute,
    ast.Lambda,
    ast.arguments,
    ast.arg,
    ast.keyword,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.USub,
    ast.Gt,
    ast.GtE,
    ast.Lt,
    ast.LtE,
    ast.Eq,
    ast.NotEq,
    ast.And,
    ast.Or,
    ast.Not,
    ast.In,
    ast.NotIn,
)

SAFE_BUILTINS: dict[str, Any] = {
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "sorted": sorted,
    "round": round,
    "range": range,
    "enumerate": enumerate,
    "dict": dict,
    "list": list,
}


def validate_constrained_code(source: str, allowed_tools: set[str]) -> None:
    """Validate AST to preserve bounded autonomy: no imports, no file/network I/O, only whitelisted MCP calls."""
    tree = ast.parse(source, mode="exec")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed AST node in bounded-autonomy sandbox: {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Disallowed dunder attribute access: {node.attr}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn_name = node.func.id
            if fn_name not in allowed_tools and fn_name not in SAFE_BUILTINS:
                raise ValueError(f"Disallowed function call in sandbox: {fn_name}")


def execute_constrained_program(
    source: str,
    tool_registry: dict[str, Callable[..., Any]],
) -> dict[str, Any]:
    """Execute an AST-validated snippet invoking pre-validated deterministic MCP tools."""
    validate_constrained_code(source, set(tool_registry.keys()))
    sandbox_globals: dict[str, Any] = {"__builtins__": SAFE_BUILTINS, **tool_registry}
    local_ns: dict[str, Any] = {}
    exec(compile(tree := ast.parse(source, mode="exec"), "<constrained_codeact>", "exec"), sandbox_globals, local_ns)
    del tree
    if "result" not in local_ns:
        raise KeyError("Constrained programmatic script must assign a 'result' dictionary.")
    return dict(local_ns["result"])


@dataclass(frozen=True)
class OrchestrationParadigmStats:
    """Measured token & round-trip footprint across orchestration strategies."""

    paradigm: str
    llm_turns: int
    schema_tokens: int
    intermediate_payload_tokens: int
    total_context_tokens: int


def run_multi_grid_ablation(n_grids: int = 12, catalog_size: int = 50) -> list[dict[str, Any]]:
    """Compare Standard MCP vs. RAG-MCP vs. RAG-MCP + Constrained Programmatic Tool Calling.

    Simulates querying hourly flood forecasts and geospatial metadata across ``n_grids``
    grids (e.g., all high-risk grids in a borough or cluster) and ranking top candidates.
    """
    sample_grids = [f"G_{400 + i:04d}" for i in range(n_grids)]

    def get_grid_hour_forecast(grid_id: str, hour_est: int) -> dict[str, Any]:
        idx = int(grid_id.split("_")[1]) - 400
        return {
            "grid_id": grid_id,
            "hour_est": hour_est,
            "flood_probability": round(0.45 + 0.04 * (idx % 12), 3),
            "precip_mm": round(8.0 + 1.1 * (idx % 10), 2),
            "imputed": idx % 5 != 0,
        }

    def get_geospatial_grid_summary(grid_id: str) -> dict[str, Any]:
        idx = int(grid_id.split("_")[1]) - 400
        return {
            "grid_id": grid_id,
            "cluster_id": (idx % 5) + 1,
            "mean_slope_pct": round(1.2 + 0.3 * (idx % 6), 2),
            "building_density": round(0.32 + 0.03 * (idx % 8), 3),
        }

    registry = {
        "get_grid_hour_forecast": get_grid_hour_forecast,
        "get_geospatial_grid_summary": get_geospatial_grid_summary,
    }

    # Execute constrained programmatic join natively in sandbox.
    grid_list_literal = json.dumps(sample_grids)
    script = (
        f"grids = {grid_list_literal}\n"
        "rows = []\n"
        "for g in grids:\n"
        "    fc = get_grid_hour_forecast(g, 10)\n"
        "    geo = get_geospatial_grid_summary(g)\n"
        "    if fc['flood_probability'] >= 0.75:\n"
        "        rows.append({'grid_id': g, 'prob': fc['flood_probability'], 'cluster': geo['cluster_id'], 'imputed': fc['imputed']})\n"
        "top_rows = sorted(rows, key=lambda r: -r['prob'])[:3]\n"
        "result = {'count_high_risk': len(rows), 'top_3': top_rows}\n"
    )
    prog_output = execute_constrained_program(script, registry)

    # Approximate tokens (~4 chars/token) for each paradigm.
    per_tool_schema_toks = 122
    per_grid_payload_toks = len(json.dumps(get_grid_hour_forecast("G_0400", 10))) // 4 + len(
        json.dumps(get_geospatial_grid_summary("G_0400"))
    ) // 4
    full_payload_toks = n_grids * per_grid_payload_toks
    prog_payload_toks = max(1, len(json.dumps(prog_output)) // 4)

    stats = [
        OrchestrationParadigmStats(
            paradigm="Standard MCP (Full Catalog, Iterative JSON-RPC)",
            llm_turns=1 + n_grids * 2,
            schema_tokens=catalog_size * per_tool_schema_toks,
            intermediate_payload_tokens=full_payload_toks,
            total_context_tokens=catalog_size * per_tool_schema_toks + full_payload_toks,
        ),
        OrchestrationParadigmStats(
            paradigm="RAG-MCP (Top-5 Deferred Schemas, Iterative JSON-RPC)",
            llm_turns=1 + n_grids * 2,
            schema_tokens=80 + 5 * per_tool_schema_toks,
            intermediate_payload_tokens=full_payload_toks,
            total_context_tokens=(80 + 5 * per_tool_schema_toks) + full_payload_toks,
        ),
        OrchestrationParadigmStats(
            paradigm="RAG-MCP + Constrained Programmatic Tool Calling (Sandboxed)",
            llm_turns=2,
            schema_tokens=80 + 5 * per_tool_schema_toks,
            intermediate_payload_tokens=prog_payload_toks,
            total_context_tokens=(80 + 5 * per_tool_schema_toks) + prog_payload_toks,
        ),
    ]
    return [
        {
            "paradigm": s.paradigm,
            "llm_turns": s.llm_turns,
            "schema_tokens": s.schema_tokens,
            "intermediate_payload_tokens": s.intermediate_payload_tokens,
            "total_context_tokens": s.total_context_tokens,
        }
        for s in stats
    ]


if __name__ == "__main__":
    print(json.dumps(run_multi_grid_ablation(), indent=2))
