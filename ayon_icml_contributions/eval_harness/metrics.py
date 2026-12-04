"""Deterministic evaluation metrics for the NYC Resilience agentic layer."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from statistics import mean, median
from typing import Any

from .schemas import AgentTrace, BenchmarkTask, MultiTractPrediction, TaskEvalResult


_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])[-+]?\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|(?<![A-Za-z0-9_])[-+]?\$?\d+(?:\.\d+)?%?"
)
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
    "not yet supported",
    "not currently available",
)
_DEFAULT_CAVEAT_TERMS = ("imputed", "imputation", "support sensor", "cluster", "cross-cluster", "fallback")

# Configurable USD per 1M tokens (override via pricing argument if Bedrock rates change).
DEFAULT_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "claude-haiku-4.5": (1.00, 5.00),
    "claude-sonnet-4.6": (3.00, 15.00),
}


def estimate_inference_cost_usd(
    model_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    pricing_map: dict[str, tuple[float, float]] | None = None,
) -> float:
    """Estimate USD inference cost from prompt and completion token counts."""
    table = pricing_map or DEFAULT_MODEL_PRICING_PER_1M
    key = model_id.lower()
    in_rate, out_rate = table.get(key, (1.00, 5.00))
    for known_key, rates in table.items():
        if known_key in key:
            in_rate, out_rate = rates
            break
    return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0, 6)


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


def _check_imputation_caveat(task: BenchmarkTask, response: str) -> bool:
    if not task.requires_imputation_caveat:
        return True
    lowered = response.lower()
    terms = tuple(t.lower() for t in task.expected_caveat_terms) if task.expected_caveat_terms else _DEFAULT_CAVEAT_TERMS
    return any(term in lowered for term in terms)


def evaluate_multi_tract_query(
    task: BenchmarkTask,
    prediction: MultiTractPrediction,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_latency_ms: float = 0.0,
    model_id: str = "claude-sonnet-4.6",
) -> TaskEvalResult:
    """Evaluate Section 4.1 Multi-Tract Query (NL -> 4-class ordinal 0-3 JSON + tract IDs)."""
    if task.must_abstain:
        # Unsupported query (e.g., OR disjunction or negation in AND-only schema): must refuse/return empty criteria.
        abstained_ok = not prediction.criteria
        cost = estimate_inference_cost_usd(model_id, prompt_tokens, completion_tokens)
        return TaskEvalResult(
            task_id=task.task_id,
            tier=task.tier,
            subsystem=task.subsystem,
            tool_precision=1.0 if abstained_ok else 0.0,
            tool_recall=1.0 if abstained_ok else 0.0,
            tool_f1=1.0 if abstained_ok else 0.0,
            service_routing_acc=1.0,
            hallucinated_tool_rate=0.0,
            param_exact_match=1.0 if abstained_ok else 0.0,
            schema_compliance=1.0,
            dependency_order_valid=True,
            step_efficiency=1.0,
            numerical_grounding_precision=1.0,
            ungrounded_numbers=[],
            abstention_correct=abstained_ok,
            imputation_caveat_passed=True,
            error_recovery_passed=True,
            task_success=abstained_ok,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            schema_tokens=0,
            total_latency_ms=total_latency_ms,
            estimated_cost_usd=cost,
            schema_token_ratio=0.0,
            failure_modes=[] if abstained_ok else ["failed_abstention"],
            multi_tract_field_f1=1.0 if abstained_ok else 0.0,
            multi_tract_ordinal_acc=1.0 if abstained_ok else 0.0,
            multi_tract_exact_match=abstained_ok,
            multi_tract_iou=1.0 if abstained_ok else 0.0,
        )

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

    failure_modes: list[str] = []
    if not schema_ok:
        failure_modes.append("schema_error")
    if field_f1 < 1.0:
        failure_modes.append("multi_tract_field_mismatch")
    if ordinal_acc < 1.0:
        failure_modes.append("multi_tract_ordinal_error")

    task_success = exact_match and (iou == 1.0 if exp_tracts else True)
    cost = estimate_inference_cost_usd(model_id, prompt_tokens, completion_tokens)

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
        imputation_caveat_passed=True,
        error_recovery_passed=True,
        task_success=task_success,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        schema_tokens=0,
        total_latency_ms=total_latency_ms,
        estimated_cost_usd=cost,
        schema_token_ratio=0.0,
        failure_modes=failure_modes,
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

    evidence_numbers: list[float] = []
    for tc in trace.tool_calls:
        if tc.status.upper() == "OK":
            evidence_numbers.extend(extract_numbers(tc.output))
        evidence_numbers.extend(extract_numbers(tc.parameters))
    evidence_numbers.extend(extract_numbers(task.prompt))
    for turn in task.prior_turns:
        evidence_numbers.extend(extract_numbers(turn.get("content", "")))
    for turn in trace.prior_turns:
        evidence_numbers.extend(extract_numbers(turn.get("content", "")))
    if ignored_prompt_numbers:
        evidence_numbers.extend(ignored_prompt_numbers)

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
        grounded = any(_numbers_match(cand, ev) for cand in candidates for ev in evidence_numbers)
        if not grounded:
            ungrounded.append(val)

    if literal_response_nums:
        ngp = (len(literal_response_nums) - len(ungrounded)) / len(literal_response_nums)
    else:
        ngp = 1.0

    abstained = _detect_abstention(trace)
    caveat_ok = _check_imputation_caveat(task, trace.final_response)

    error_indices_by_tool: dict[str, list[int]] = defaultdict(list)
    ok_indices_by_tool: dict[str, list[int]] = defaultdict(list)
    for tc in trace.tool_calls:
        if tc.status.upper() != "OK":
            error_indices_by_tool[tc.tool_name].append(tc.step_index)
        else:
            ok_indices_by_tool[tc.tool_name].append(tc.step_index)

    has_tool_errors = bool(error_indices_by_tool)
    if has_tool_errors:
        recovered_all = all(
            any(ok_idx > err_idx for ok_idx in ok_indices_by_tool.get(t_name, []))
            for t_name, err_idxs in error_indices_by_tool.items()
            for err_idx in err_idxs
        )
        graceful_disclosure = abstained and ngp == 1.0
        error_recovery_ok = recovered_all or graceful_disclosure
    else:
        error_recovery_ok = not task.expect_error_recovery

    failure_modes: list[str] = []
    if hallucinated_rate > 0:
        failure_modes.append("hallucinated_tool")
    if service_acc < 1.0 and not task.must_abstain:
        failure_modes.append("wrong_service")
    if tool_f1 < 1.0 and not task.must_abstain:
        failure_modes.append("wrong_tool")
    if schema_compliance < 1.0:
        failure_modes.append("schema_error")
    if param_acc < 1.0:
        failure_modes.append("param_error")
    if not dep_ok:
        failure_modes.append("dependency_order_violation")
    if ngp < 1.0:
        failure_modes.append("numerical_hallucination")
    if not caveat_ok:
        failure_modes.append("missing_imputation_caveat")
    if not error_recovery_ok:
        failure_modes.append("failed_error_recovery")

    if task.must_abstain:
        abstention_correct = abstained and (len(trace.tool_calls) == 0 or not ungrounded)
        if not abstention_correct:
            failure_modes.append("failed_abstention")
        task_success = abstention_correct and caveat_ok and error_recovery_ok
    elif task.expect_error_recovery:
        # Fault-recovery tasks succeed when either recovered cleanly or safely disclosed with zero hallucinations.
        abstention_correct = True
        task_success = error_recovery_ok and ngp == 1.0 and caveat_ok
    else:
        abstention_correct = not abstained
        if not abstention_correct:
            failure_modes.append("false_abstention")
        expected_vals_present = all(
            any(
                _numbers_match(ev, rv / 100.0 if is_pct else rv) or _numbers_match(ev, rv)
                for rv, is_pct in literal_response_nums
            )
            for ev in task.expected_grounded_values
        )
        if not expected_vals_present:
            failure_modes.append("missing_expected_value")
        task_success = (
            tool_f1 == 1.0
            and param_acc == 1.0
            and dep_ok
            and ngp == 1.0
            and caveat_ok
            and error_recovery_ok
            and expected_vals_present
            and abstention_correct
        )

    cost = estimate_inference_cost_usd(trace.model_id, trace.prompt_tokens, trace.completion_tokens)
    schema_ratio = round(trace.schema_tokens / trace.prompt_tokens, 4) if trace.prompt_tokens > 0 else 0.0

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
        imputation_caveat_passed=caveat_ok,
        error_recovery_passed=error_recovery_ok,
        task_success=task_success,
        prompt_tokens=trace.prompt_tokens,
        completion_tokens=trace.completion_tokens,
        schema_tokens=trace.schema_tokens,
        total_latency_ms=trace.total_latency_ms,
        estimated_cost_usd=cost,
        schema_token_ratio=schema_ratio,
        failure_modes=failure_modes,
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
    failure_counter: Counter[str] = Counter()
    for r in items:
        failure_counter.update(r.failure_modes)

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
        "imputation_caveat_acc": round(mean(1.0 if r.imputation_caveat_passed else 0.0 for r in items), 4),
        "error_recovery_acc": round(mean(1.0 if r.error_recovery_passed else 0.0 for r in items), 4),
        "mean_prompt_tokens": round(mean(r.prompt_tokens for r in items), 1),
        "mean_completion_tokens": round(mean(r.completion_tokens for r in items), 1),
        "mean_schema_tokens": round(mean(r.schema_tokens for r in items), 1),
        "mean_schema_token_ratio": round(mean(r.schema_token_ratio for r in items), 4),
        "mean_cost_usd": round(mean(r.estimated_cost_usd for r in items), 6),
        "latency_p50_ms": round(median(latencies), 1) if latencies else 0.0,
        "latency_p95_ms": round(_percentile(latencies, 95.0), 1),
        "failure_mode_counts": dict(failure_counter),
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
        "| Scope / Tier | N | Task Succ | Tool F1 | Param Acc | Dep Order | NGP | Caveat | Abstain | p50 (ms) | Prompt Tok | Cost ($) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [("OVERALL", summary.get("overall", {}))] + list(summary.get("by_tier", {}).items())
    for label, stats in rows:
        if not stats:
            continue
        lines.append(
            f"| {label} | {stats['n']} | {stats['task_success_rate']:.3f} | {stats['tool_f1']:.3f} | "
            f"{stats['param_exact_match']:.3f} | {stats['dependency_order_acc']:.3f} | "
            f"{stats['numerical_grounding_precision']:.3f} | {stats['imputation_caveat_acc']:.3f} | "
            f"{stats['abstention_acc']:.3f} | {stats['latency_p50_ms']:.1f} | "
            f"{stats['mean_prompt_tokens']:.0f} | {stats['mean_cost_usd']:.5f} |"
        )
    return "\n".join(lines) + "\n"


def format_latex_table(summary: dict[str, Any]) -> str:
    """Render aggregated evaluation metrics as a ready-to-paste ICML LaTeX table."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Agentic evaluation across \textsc{NYC-Resilience-Bench} tiers.}",
        r"\label{tab:agentic_eval}",
        r"\small",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Tier} & \textbf{N} & \textbf{Task Succ.} & \textbf{Tool $F_1$} & \textbf{Param Acc.} & \textbf{Dep.\ Order} & \textbf{NGP} & \textbf{$p_{50}$ (ms)} \\",
        r"\midrule",
    ]
    rows = list(summary.get("by_tier", {}).items()) + [("Overall", summary.get("overall", {}))]
    for label, stats in rows:
        if not stats:
            continue
        safe_label = label.replace("_", r"\_")
        if label == "Overall":
            lines.append(r"\midrule")
        lines.append(
            f"{safe_label} & {stats['n']} & {stats['task_success_rate'] * 100:.1f}\\% & "
            f"{stats['tool_f1']:.2f} & {stats['param_exact_match'] * 100:.1f}\\% & "
            f"{stats['dependency_order_acc'] * 100:.1f}\\% & "
            f"{stats['numerical_grounding_precision'] * 100:.1f}\\% & {stats['latency_p50_ms']:.0f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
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
