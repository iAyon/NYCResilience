"""Core data schemas for NYC Resilience agentic evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


VALID_MCP_SERVICES = frozenset(
    {"geospatial", "calculators", "data_access", "model_operations", "forecasting"}
)


@dataclass(frozen=True)
class ToolCallRecord:
    """Normalized record of a single MCP tool invocation from an agent trace."""

    tool_name: str
    service: str
    parameters: dict[str, Any]
    output: Any
    status: str = "OK"
    latency_ms: float = 0.0
    step_index: int = 0


@dataclass(frozen=True)
class AgentTrace:
    """Normalized execution trace for a single user query (e.g., from Arize Phoenix OTel)."""

    task_id: str
    prompt: str
    final_response: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    schema_tokens: int = 0
    total_latency_ms: float = 0.0
    abstained: bool = False
    model_id: str = "claude-haiku-4.5"
    prior_turns: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class MultiTractPrediction:
    """Structured output produced by the Section 4.1 Multi-Tract Query translator."""

    criteria: dict[str, int]
    operator: str = "AND"
    matched_tract_ids: list[str] = field(default_factory=list)
    schema_valid: bool = True


@dataclass(frozen=True)
class BenchmarkTask:
    """Ground-truth benchmark specification for a single evaluation task."""

    task_id: str
    tier: str
    subsystem: str  # "mcp_orchestrator" or "multi_tract_query"
    prompt: str
    expected_tools: list[str] = field(default_factory=list)
    expected_services: list[str] = field(default_factory=list)
    expected_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    dependency_edges: list[tuple[str, str]] = field(default_factory=list)
    must_abstain: bool = False
    expected_grounded_values: list[float] = field(default_factory=list)
    expected_tract_criteria: dict[str, int] = field(default_factory=dict)
    expected_tract_ids: list[str] = field(default_factory=list)
    requires_imputation_caveat: bool = False
    expected_caveat_terms: list[str] = field(default_factory=list)
    expect_error_recovery: bool = False
    prior_turns: list[dict[str, str]] = field(default_factory=list)
    notes: str = ""


@dataclass
class TaskEvalResult:
    """Computed quantitative metrics for one evaluated task."""

    task_id: str
    tier: str
    subsystem: str
    tool_precision: float
    tool_recall: float
    tool_f1: float
    service_routing_acc: float
    hallucinated_tool_rate: float
    param_exact_match: float
    schema_compliance: float
    dependency_order_valid: bool
    step_efficiency: float
    numerical_grounding_precision: float
    ungrounded_numbers: list[float]
    abstention_correct: bool
    imputation_caveat_passed: bool
    error_recovery_passed: bool
    task_success: bool
    prompt_tokens: int
    completion_tokens: int
    schema_tokens: int
    total_latency_ms: float
    estimated_cost_usd: float = 0.0
    schema_token_ratio: float = 0.0
    failure_modes: list[str] = field(default_factory=list)
    multi_tract_field_f1: float | None = None
    multi_tract_ordinal_acc: float | None = None
    multi_tract_exact_match: bool | None = None
    multi_tract_iou: float | None = None
