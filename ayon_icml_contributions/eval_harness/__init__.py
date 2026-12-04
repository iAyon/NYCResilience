"""Agentic evaluation harness for the NYC Resilience Application (ICML extension)."""

from .judge import (
    BedrockJudge,
    HeuristicBaselineJudge,
    JudgeScore,
    compute_cohens_kappa,
)
from .metrics import (
    aggregate_results,
    estimate_inference_cost_usd,
    evaluate_multi_tract_query,
    evaluate_task_trace,
    format_markdown_report,
)
from .phoenix_adapter import parse_phoenix_trace
from .schemas import (
    AgentTrace,
    BenchmarkTask,
    MultiTractPrediction,
    TaskEvalResult,
    ToolCallRecord,
)

__all__ = [
    "AgentTrace",
    "BedrockJudge",
    "BenchmarkTask",
    "HeuristicBaselineJudge",
    "JudgeScore",
    "MultiTractPrediction",
    "TaskEvalResult",
    "ToolCallRecord",
    "aggregate_results",
    "compute_cohens_kappa",
    "estimate_inference_cost_usd",
    "evaluate_multi_tract_query",
    "evaluate_task_trace",
    "format_markdown_report",
    "parse_phoenix_trace",
]
