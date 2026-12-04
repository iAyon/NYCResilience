"""Prototype RAG-MCP semantic tool router & context-scaling ablation simulator (Task 2 + Task 4 T6)."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .metrics import load_benchmark_tasks


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class MCPToolSpec:
    """Minimal schema representation for an MCP tool."""

    name: str
    service: str
    description: str
    schema_tokens: int


CORE_NYC_RESILIENCE_TOOLS: list[MCPToolSpec] = [
    MCPToolSpec("get_available_forecast_hours", "forecasting", "List available same_day and day_ahead forecast hours.", 95),
    MCPToolSpec("get_operational_forecast_summary", "forecasting", "Retrieve operational flood forecast summary by horizon.", 115),
    MCPToolSpec("get_daypart_summary", "forecasting", "Retrieve morning afternoon evening daypart flood summary.", 110),
    MCPToolSpec("get_grid_hour_forecast", "forecasting", "Get 1km grid hour specific flood susceptibility probability and precipitation mm.", 135),
    MCPToolSpec("get_highest_risk_grids", "forecasting", "Rank highest risk flood grids for same_day or day_ahead daypart.", 120),
    MCPToolSpec("get_cluster_forecasts", "forecasting", "Retrieve cluster specific flood forecasts for K-Means cluster_id 1 to 5.", 115),
    MCPToolSpec("get_predicted_flood_event_grid_hours", "forecasting", "List predicted flood event grid-hours exceeding depth threshold.", 120),
    MCPToolSpec("get_geospatial_grid_summary", "geospatial", "Get physical urban characteristics slope elevation building density and cluster support status direct vs imputed.", 150),
    MCPToolSpec("get_nri_and_urban_methodology", "data_access", "Retrieve FEMA NRI coastal inland heat risk and urban census tract harmonization methodology.", 130),
    MCPToolSpec("get_production_model_metadata", "model_operations", "Inspect production GCN or Logistic Regression support sensor eligibility precision recall F1 and cross-cluster fallback.", 145),
    MCPToolSpec("run_production_model", "model_operations", "Execute production flood susceptibility model on valid grid predictor inputs.", 125),
    MCPToolSpec("estimate_rain_garden_cost", "calculators", "Estimate rain garden cost using EPA default or custom unit cost incorporating slope and elevation.", 130),
    MCPToolSpec("estimate_green_roof_cost", "calculators", "Estimate green roof cost using EPA default or custom unit cost for area_sqft.", 120),
    MCPToolSpec("run_multi_tract_query", "geospatial", "Translate natural language to 4-class ordinal 0-3 Census tract AND query over heat income elderly education building.", 160),
]


def build_scaled_catalog(target_size: int) -> list[MCPToolSpec]:
    """Expand core NYC Resilience tools with realistic distractor/extreme-heat/municipal tools."""
    catalog = list(CORE_NYC_RESILIENCE_TOOLS)
    distractor_domains = [
        ("heat_modeling", "urban_heat_island", "Compute land surface temperature anomaly and shade canopy index for parcel."),
        ("transit_ops", "subway_station_pump_status", "Inspect MTA subway station drainage pump telemetry and maintenance logs."),
        ("building_dept", "dob_permit_lookup", "Query NYC DOB construction permits zoning floor area ratio and boiler inspections."),
        ("energy_grid", "coned_transformer_load", "Retrieve feeder substation peak load forecast and cooling degree alerts."),
        ("parks_forestry", "street_tree_canopy", "Lookup NYC street tree species diameter breast height and pruning schedule."),
    ]
    idx = 0
    while len(catalog) < target_size:
        svc, base, desc = distractor_domains[idx % len(distractor_domains)]
        catalog.append(
            MCPToolSpec(
                name=f"{base}_v{idx // len(distractor_domains) + 1}",
                service=svc,
                description=f"{desc} Auxiliary endpoint #{idx + 1}.",
                schema_tokens=120,
            )
        )
        idx += 1
    return catalog[:target_size]


def _tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) > 1]


class RAGMCPRouter:
    """Zero-dependency BM25-style retriever for deferred MCP tool schema loading."""

    def __init__(self, catalog: list[MCPToolSpec], k1: float = 1.5, b: float = 0.75) -> None:
        self.catalog = catalog
        self.k1 = k1
        self.b = b
        self.docs = [_tokenize(f"{t.name.replace('_', ' ')} {t.service} {t.description}") for t in catalog]
        self.doc_lens = [len(d) for d in self.docs]
        self.avg_dl = sum(self.doc_lens) / len(self.doc_lens) if self.doc_lens else 1.0
        self.df: Counter[str] = Counter()
        for doc in self.docs:
            self.df.update(set(doc))
        self.n_docs = len(self.docs)

    def retrieve(self, query: str, top_k: int = 5) -> list[MCPToolSpec]:
        q_tokens = _tokenize(query)
        scored: list[tuple[float, int]] = []
        for idx, doc in enumerate(self.docs):
            tf = Counter(doc)
            dl = self.doc_lens[idx]
            score = 0.0
            for tok in q_tokens:
                if tok not in tf:
                    continue
                df = self.df[tok]
                idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
                freq = tf[tok]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)
            scored.append((score, idx))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [self.catalog[idx] for _, idx in scored[:top_k]]


def run_scaling_ablation(
    tasks_path: Path,
    catalog_sizes: tuple[int, ...] = (14, 50, 100),
    top_k: int = 5,
) -> list[dict[str, float | int]]:
    """Measure schema token reduction and gold-tool recall@k across catalog sizes."""
    tasks = [
        t for t in load_benchmark_tasks(str(tasks_path))
        if t.subsystem == "mcp_orchestrator" and t.expected_tools
    ]
    rows: list[dict[str, float | int]] = []
    for size in catalog_sizes:
        catalog = build_scaled_catalog(size)
        full_tokens = sum(t.schema_tokens for t in catalog)
        router = RAGMCPRouter(catalog)
        recalls: list[float] = []
        rag_tokens_list: list[int] = []
        for task in tasks:
            retrieved = router.retrieve(task.prompt, top_k=top_k)
            ret_names = {t.name for t in retrieved}
            exp_names = set(task.expected_tools)
            recalls.append(len(ret_names & exp_names) / len(exp_names))
            # Include ~80 tokens for the lightweight search meta-tool.
            rag_tokens_list.append(80 + sum(t.schema_tokens for t in retrieved))
        mean_rag_tokens = sum(rag_tokens_list) / len(rag_tokens_list)
        savings_pct = (1.0 - (mean_rag_tokens / full_tokens)) * 100.0
        rows.append(
            {
                "catalog_size": size,
                "top_k": top_k,
                "full_schema_tokens": full_tokens,
                "rag_schema_tokens": round(mean_rag_tokens, 1),
                "token_savings_pct": round(savings_pct, 2),
                "tool_recall_at_k": round(sum(recalls) / len(recalls), 4),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG-MCP context-scaling ablation.")
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path(__file__).parent / "benchmark_tasks.jsonl",
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    rows = run_scaling_ablation(args.tasks, top_k=args.top_k)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
