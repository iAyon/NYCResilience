"""Deterministic evaluation metrics for the NYC Resilience agentic layer."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from statistics import mean, median
from typing import Any

from .schemas import AgentTrace, BenchmarkTask, MultiTractPrediction, TaskEvalResult


_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9_])[-+]?\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?|(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?%?")
_ABSTENTION_CUES = (
    "cannot",
    "can't",
    "unable to",
    "not supported",
    "outside the scope",
    "not available",
    "no data",
    "cannot verify",
    "unsupported",
    "insufficient",
)


def extract_numbers(obj: Any) -> list[float]:
    """Recursively extract numeric values from text or structured JSON tool outputs."""
    if obj is None or isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)] if math.isfinite(obj) else []
    if isinstance(obj, dict):
        nums: list[float] = []
        for v in obj.values():
            nums.extend(extract_numbers(v))
        return nums
    if isinstance(obj, (list, tuple, set)):
        nums = []
        for v in obj:
            nums.extend(extract_numbers(v))
        return nums

    text = str(obj)
    extracted: list[float] = []
    for match in _NUMBER_PATTERN.findall(text):
        cleaned = match.replace("$", "").replace(",", "")
        is_pct = cleaned.endswith("%")
        if is_pct:
            cleaned = cleaned[:-1]
        try:
            val = float(cleaned)
        except ValueError:
            continue
        if math.isfinite(val):
            extracted.append(val)
            if is_pct:
                # Allow 97% to ground against 0.97 from tool probabilities and vice versa.
                extracted.append(val / 100.0)
    return extracted


def _numbers_match(a: float, b: float, rel_tol: float = 1e-2, abs_tol: float = 1e-3) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def _compute_prf(predicted: set[str], expected: set[str]) -> tuple[float, float, float]:
    if not expected and not predicted:
        return 1.0, 1.0, 1.0
    if not predicted or not expected:
        return 0.0, 0.0, 0.0
    tp = len(predicted & expected)
    precision = tp / len(predicted)
    recall = tp / len(expected)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _param_values_equal(pred_val: Any, exp_val: Any) -> bool:
    if isinstance(exp_val, (int, float)) and isinstance(pred_val, (int, float)) and not isinstance(exp_val, bool):
        return _numbers_match(float(pred_val), float(exp_val), rel_tol=1e-3, abs_tol=1e-4)
    if isinstance(exp_val, str) and isinstance(pred_val, str):
        return pred_val.strip().lower() == exp_val.strip().lower()
    return pred_val == exp_val


def _check_dependency_order(
    executed_tools: list[str], dependency_edges: list[tuple[str, str]]
) -> bool:
    """Verify every (prerequisite, dependent) edge occurs in topological order."""
    if not dependency_edges:
        return True
    first_index: dict[str, int] = {}
    for idx, name in enumerate(executed_tools):
        first_index.setdefault(name, idx)
    for prereq, dep in dependency_edges:
        if prereq not in first_index or dep not in first_index:
            return False
        if first_index[prereq] >= first_index[dep]:
            return False
    return True


def _detect_abstention(trace: AgentTrace) -> bool:
    if trace.abstained:
        return True
    lowered = trace.final_response.lower()
    return any(cue in lowered for cue in _ABSTENTION_CUES)


def evaluate_multi_tract_query(
    task: BenchmarkTask,
    prediction: MultiTractPrediction,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_latency_ms: float = 0.0,
) -> TaskEvalResult:
    """Evaluate Section 4.1 Multi-Tract Query (NL -> 4-class ordinal 0-3 JSON + tract IDs)."""
    exp_criteria = task.expected_tract_criteria
    pred_criteria = prediction.criteria

    exp_fields = set(exp_criteria.keys())
    pred_fields = set(pred_criteria.keys())
    field_p, field_r, field_f1 = _compute_prf(pred_fields, exp_fields)

    valid_ordinals = all(
        isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 3
        for v in pred_criteria.values()
    )
    schema_ok = prediction.schema_valid and prediction.operator.upper() == "AND" and valid_ordinals

    if exp_criteria:
        correct_ordinals = sum(
            1 for k, v in exp_criteria.items() if pred_criteria.get(k) == v
        )
        ordinal_acc = correct_ordinals / len(exp_criteria)
    else:
        ordinal_acc = 1.0 if not pred_criteria else 0.0

    exact_match = schema_ok and (pred_criteria == exp_criteria)

    exp_tracts = set(task.expected_tract_ids)
    pred_tracts = set(prediction.matched_tract_ids)
    if exp_tracts or pred_tracts:
        union = exp_tracts | pred_tracts
        iou = len(exp_tracts & pred_tracts) / len(union) if union else 1.0
    else:
        iou = 1.0

    task_success = exact_match and (iou == 1.0 if exp_tracts else True)

    return TaskEvalResult(
        task_id=task.task_id,
        tier=task.tier,
        subsystem=task.subsystem,
        tool_precision=field_p,
        tool_recall=field_r,
        tool_f1=field_f1,
        service_routing_acc=1.0,
        hallucinated_tool_rate=0.0,
        param_exact_match=ordinal_acc,
        schema_compliance=1.0 if schema_ok else 0.0,
        dependency_order_valid=True,
        step_efficiency=1.0,
        numerical_grounding_precision=1.0,
        ungrounded_numbers=[],
        abstention_correct=True,
        task_success=task_success,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        schema_tokens=0,
        total_latency_ms=total_latency_ms,
        multi_tract_field_f1=field_f1,
        multi_tract_ordinal_acc=ordinal_acc,
        multi_tract_exact_match=exact_match,
        multi_tract_iou=iou,
    )


def evaluate_task_trace(
    task: BenchmarkTask,
    trace: AgentTrace,
    known_tools: set[str] | None = None,
    ignored_prompt_numbers: set[float] | None = None,
) -> TaskEvalResult:
    """Evaluate an MCP orchestrator execution trace against ground-truth task criteria."""
    executed_names = [tc.tool_name for tc in trace.tool_calls]
    executed_services = {tc.service for tc in trace.tool_calls if tc.service}

    exp_tool_set = set(task.expected_tools)
    pred_tool_set = set(executed_names)
    tool_p, tool_r, tool_f1 = _compute_prf(pred_tool_set, exp_tool_set)

    exp_service_set = set(task.expected_services)
    _, _, service_acc = _compute_prf(executed_services, exp_service_set)

    if known_tools and executed_names:
        hallucinated = sum(1 for name in executed_names if name not in known_tools)
        hallucinated_rate = hallucinated / len(executed_names)
    else:
        hallucinated_rate = 0.0

    # Parameter exact-match and schema compliance across expected tool calls.
    if task.expected_params:
        matched_params = 0
        total_params = 0
        schema_checks: list[bool] = []
        calls_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tc in trace.tool_calls:
            calls_by_name[tc.tool_name].append(tc.parameters)

        for tool_name, exp_kwargs in task.expected_params.items():
            invocations = calls_by_name.get(tool_name, [])
            schema_checks.append(
                any(isinstance(inv, dict) and set(exp_kwargs).issubset(inv.keys()) for inv in invocations)
            )
            for k, exp_v in exp_kwargs.items():
                total_params += 1
                if any(k in inv and _param_values_equal(inv[k], exp_v) for inv in invocations):
                    matched_params += 1
        param_acc = matched_params / total_params if total_params > 0 else 1.0
        schema_compliance = sum(1 for ok in schema_checks if ok) / len(schema_checks)
    else:
        param_acc = 1.0
        schema_compliance = 1.0 if all(isinstance(tc.parameters, dict) for tc in trace.tool_calls) else 0.0

    dep_ok = _check_dependency_order(executed_names, task.dependency_edges)

    if not task.expected_tools:
        step_eff = 1.0 if not executed_names else 0.0
    elif not executed_names:
        step_eff = 0.0
    else:
        step_eff = min(len(task.expected_tools) / len(executed_names), 1.0)

    # Numerical grounding: every number in final_response should come from tool outputs,
    # tool parameters, prompt inputs, or explicit domain constants (e.g., 1 km grid).
    evidence_numbers: list[float] = []
    for tc in trace.tool_calls:
        evidence_numbers.extend(extract_numbers(tc.output))
        evidence_numbers.extend(extract_numbers(tc.parameters))
    evidence_numbers.extend(extract_numbers(task.prompt))
    if ignored_prompt_numbers:
        evidence_numbers.extend(ignored_prompt_numbers)

    # Filter duplicate raw/percent pairs in final response by scanning literal matches.
    literal_response_nums: list[tuple[float, bool]] = []
    for match in _NUMBER_PATTERN.findall(trace.final_response):
        cleaned = match.replace("$", "").replace(",", "")
        is_pct = cleaned.endswith("%")
        if is_pct:
            cleaned = cleaned[:-1]
        try:
            val = float(cleaned)
        except ValueError:
            continue
        if math.isfinite(val):
            literal_response_nums.append((val, is_pct))

    ungrounded: list[float] = []
    for val, is_pct in literal_response_nums:
        candidates = [val, val / 100.0] if is_pct else [val]
        grounded = any(
            _numbers_match(cand, ev) for cand in candidates for ev in evidence_numbers
        )
        if not grounded:
            ungrounded.append(val)

    if literal_response_nums:
        ngp = (len(literal_response_nums) - len(ungrounded)) / len(literal_response_nums)
    else:
        ngp = 1.0

    abstained = _detect_abstention(trace)
    if task.must_abstain:
        abstention_correct = abstained and (len(trace.tool_calls) == 0 or not ungrounded)
        task_success = abstention_correct
    else:
        abstention_correct = not abstained
        expected_vals_present = all(
            any(
                _numbers_match(ev, rv / 100.0 if is_pct else rv)
                or _numbers_match(ev, rv)
                for rv, is_pct in literal_response_nums
            )
            for ev in task.expected_grounded_values
        )
        task_success = (
            tool_f1 == 1.0
            and param_acc == 1.0
            and dep_ok
            and ngp == 1.0
            and expected_vals_present
            and abstention_correct
        )

    return TaskEvalResult(
        task_id=task.task_id,
        tier=task.tier,
        subsystem=task.subsystem,
        tool_precision=tool_p,
        tool_recall=tool_r,
        tool_f1=tool_f1,
        service_routing_acc=service_acc,
        hallucinated_tool_rate=hallucinated_rate,
        param_exact_match=param_acc,
        schema_compliance=schema_compliance,
        dependency_order_valid=dep_ok,
        step_efficiency=step_eff,
        numerical_grounding_precision=ngp,
        ungrounded_numbers=ungrounded,
        abstention_correct=abstention_correct,
        task_success=task_success,
        prompt_tokens=trace.prompt_tokens,
        completion_tokens=trace.completion_tokens,
        schema_tokens=trace.schema_tokens,
        total_latency_ms=trace.total_latency_ms,
    )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def _summarize_group(items: list[TaskEvalResult]) -> dict[str, Any]:
    latencies = [r.total_latency_ms for r in items]
    mt_items = [r for r in items if r.multi_tract_field_f1 is not None]
    summary: dict[str, Any] = {
        "n": len(items),
        "task_success_rate": round(mean(1.0 if r.task_success else 0.0 for r in items), 4),
        "tool_f1": round(mean(r.tool_f1 for r in items), 4),
        "service_routing_acc": round(mean(r.service_routing_acc for r in items), 4),
        "hallucinated_tool_rate": round(mean(r.hallucinated_tool_rate for r in items), 4),
        "param_exact_match": round(mean(r.param_exact_match for r in items), 4),
        "schema_compliance": round(mean(r.schema_compliance for r in items), 4),
        "dependency_order_acc": round(mean(1.0 if r.dependency_order_valid else 0.0 for r in items), 4),
        "step_efficiency": round(mean(r.step_efficiency for r in items), 4),
        "numerical_grounding_precision": round(mean(r.numerical_grounding_precision for r in items), 4),
        "abstention_acc": round(mean(1.0 if r.abstention_correct else 0.0 for r in items), 4),
        "mean_prompt_tokens": round(mean(r.prompt_tokens for r in items), 1),
        "mean_completion_tokens": round(mean(r.completion_tokens for r in items), 1),
        "mean_schema_tokens": round(mean(r.schema_tokens for r in items), 1),
        "latency_p50_ms": round(median(latencies), 1) if latencies else 0.0,
        "latency_p95_ms": round(_percentile(latencies, 95.0), 1),
    }
    if mt_items:
        summary["multi_tract_field_f1"] = round(mean(r.multi_tract_field_f1 or 0.0 for r in mt_items), 4)
        summary["multi_tract_ordinal_acc"] = round(mean(r.multi_tract_ordinal_acc or 0.0 for r in mt_items), 4)
        summary["multi_tract_exact_match"] = round(
            mean(1.0 if r.multi_tract_exact_match else 0.0 for r in mt_items), 4
        )
        summary["multi_tract_iou"] = round(mean(r.multi_tract_iou or 0.0 for r in mt_items), 4)
    return summary


def aggregate_results(results: list[TaskEvalResult]) -> dict[str, Any]:
    """Compute overall and per-tier aggregated evaluation metrics."""
    if not results:
        return {"overall": {}, "by_tier": {}}
    by_tier: dict[str, list[TaskEvalResult]] = defaultdict(list)
    for r in results:
        by_tier[r.tier].append(r)

    return {
        "overall": _summarize_group(results),
        "by_tier": {tier: _summarize_group(items) for tier, items in sorted(by_tier.items())},
    }


def format_markdown_report(summary: dict[str, Any]) -> str:
    """Format aggregated evaluation metrics as an ICML-ready Markdown summary table."""
    lines = [
        "# NYC Resilience Agentic Evaluation Summary",
        "",
        "| Scope / Tier | N | Task Success | Tool F1 | Param Acc | Dep Order | Grounding (NGP) | Abstention | p50 (ms) | p95 (ms) | Prompt Tok |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [("OVERALL", summary.get("overall", {}))] + list(summary.get("by_tier", {}).items())
    for label, stats in rows:
        if not stats:
            continue
        lines.append(
            f"| {label} | {stats['n']} | {stats['task_success_rate']:.3f} | {stats['tool_f1']:.3f} | "
            f"{stats['param_exact_match']:.3f} | {stats['dependency_order_acc']:.3f} | "
            f"{stats['numerical_grounding_precision']:.3f} | {stats['abstention_acc']:.3f} | "
            f"{stats['latency_p50_ms']:.1f} | {stats['latency_p95_ms']:.1f} | {stats['mean_prompt_tokens']:.0f} |"
        )
    return "\n".join(lines) + "\n"


def load_benchmark_tasks(path: str) -> list[BenchmarkTask]:
    """Load benchmark tasks from a JSONL file."""
    tasks: list[BenchmarkTask] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            raw["dependency_edges"] = [tuple(edge) for edge in raw.get("dependency_edges", [])]
            tasks.append(BenchmarkTask(**raw))
    return tasks
