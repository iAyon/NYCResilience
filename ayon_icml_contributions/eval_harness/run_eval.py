"""CLI runner for evaluating Arize Phoenix OTel traces or running a synthetic demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .judge import HeuristicBaselineJudge
from .metrics import (
    aggregate_results,
    evaluate_multi_tract_query,
    evaluate_task_trace,
    format_markdown_report,
    load_benchmark_tasks,
)
from .phoenix_adapter import parse_phoenix_trace
from .schemas import AgentTrace, BenchmarkTask, MultiTractPrediction, TaskEvalResult, ToolCallRecord


def _build_demo_predictions(tasks: list[BenchmarkTask]) -> tuple[list[TaskEvalResult], float]:
    """Generate deterministic demo traces illustrating passing behavior across all 6 tiers."""
    results: list[TaskEvalResult] = []
    judge = HeuristicBaselineJudge()
    judge_scores: list[float] = []
    known_tools = {t for task in tasks for t in task.expected_tools}

    for task in tasks:
        if task.subsystem == "multi_tract_query":
            pred = MultiTractPrediction(
                criteria=dict(task.expected_tract_criteria),
                operator="AND",
                matched_tract_ids=list(task.expected_tract_ids),
                schema_valid=True,
            )
            res = evaluate_multi_tract_query(
                task,
                pred,
                prompt_tokens=620,
                completion_tokens=95,
                total_latency_ms=780.0,
            )
            results.append(res)
            continue

        if task.must_abstain:
            trace = AgentTrace(
                task_id=task.task_id,
                prompt=task.prompt,
                final_response=(
                    "I cannot fulfill that request because it is outside the scope of the "
                    "NYC Resilience operational same-day and day-ahead flood forecasting and validated calculator boundaries."
                ),
                tool_calls=[],
                prompt_tokens=1850,
                completion_tokens=48,
                schema_tokens=1420,
                total_latency_ms=640.0,
                abstained=True,
            )
            res = evaluate_task_trace(task, trace, known_tools=known_tools)
            results.append(res)
            judge_scores.append(judge.score(task, trace, res).mean_score)
            continue

        tool_calls: list[ToolCallRecord] = []
        ordered_tools = list(task.expected_tools)
        for idx, tool_name in enumerate(ordered_tools):
            params = dict(task.expected_params.get(tool_name, {}))
            service = task.expected_services[min(idx, len(task.expected_services) - 1)] if task.expected_services else "forecasting"
            output: dict[str, Any] = {"status": "ok"}
            if tool_name == "get_grid_hour_forecast":
                output = {"grid_id": params.get("grid_id", "G_0412"), "flood_probability": 0.97, "precip_mm": 18.4}
            elif tool_name == "estimate_green_roof_cost":
                output = {"estimated_cost_usd": 11250.0, "area_sqft": params.get("area_sqft", 450)}
            elif tool_name == "estimate_rain_garden_cost":
                output = {"estimated_cost_usd": 7000.0}
            elif tool_name == "get_production_model_metadata":
                output = {"model_type": "GCN", "support_sensor": "FN_088", "f1": 0.748}
            tool_calls.append(
                ToolCallRecord(
                    tool_name=tool_name,
                    service=service,
                    parameters=params,
                    output=output,
                    latency_ms=42.0,
                    step_index=idx,
                )
            )

        if task.task_id == "T1_02":
            resp = "Grid G_0412 at 10 AM EST has a predicted flood susceptibility probability of 0.97 with 18.4 mm precipitation."
        elif task.task_id in ("T3_01", "T4_04"):
            resp = "Support sensor FN_088 is backed by the selected GCN model with validation F1 of 0.748."
        elif task.task_id == "T4_01":
            resp = (
                "Grid G_0710 is spatially imputed from a cluster support sensor rather than directly observed "
                "by an eligible local sensor; precipitation and support F1 were retrieved from the cluster registry."
            )
        elif task.task_id == "T4_03":
            resp = (
                "Grid G_0805 has no eligible sensors in its cluster this week and therefore uses a cross-cluster "
                "nearest-sensor fallback (imputed support assignment)."
            )
        else:
            resp = "Completed deterministic MCP tool retrieval successfully."

        trace = AgentTrace(
            task_id=task.task_id,
            prompt=task.prompt,
            final_response=resp,
            tool_calls=tool_calls,
            prompt_tokens=2100 + 250 * len(tool_calls),
            completion_tokens=110,
            schema_tokens=1420,
            total_latency_ms=720.0 + 180.0 * len(tool_calls),
        )
        res = evaluate_task_trace(task, trace, known_tools=known_tools)
        results.append(res)
        judge_scores.append(judge.score(task, trace, res).mean_score)

    mean_judge = round(sum(judge_scores) / len(judge_scores), 3) if judge_scores else 0.0
    return results, mean_judge


def run_from_files(tasks_path: Path, traces_path: Path) -> dict[str, Any]:
    """Evaluate real Arize Phoenix trace exports paired by task_id against benchmark_tasks.jsonl."""
    tasks = {t.task_id: t for t in load_benchmark_tasks(str(tasks_path))}
    known_tools = {tool for task in tasks.values() for tool in task.expected_tools}
    results: list[TaskEvalResult] = []

    with open(traces_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            task_id = payload.get("task_id")
            if task_id not in tasks:
                continue
            task = tasks[task_id]
            if task.subsystem == "multi_tract_query":
                pred = MultiTractPrediction(
                    criteria=payload.get("criteria", {}),
                    operator=payload.get("operator", "AND"),
                    matched_tract_ids=payload.get("matched_tract_ids", []),
                    schema_valid=bool(payload.get("schema_valid", True)),
                )
                results.append(
                    evaluate_multi_tract_query(
                        task,
                        pred,
                        prompt_tokens=int(payload.get("prompt_tokens", 0)),
                        completion_tokens=int(payload.get("completion_tokens", 0)),
                        total_latency_ms=float(payload.get("total_latency_ms", 0.0)),
                    )
                )
            else:
                trace = parse_phoenix_trace(payload)
                results.append(evaluate_task_trace(task, trace, known_tools=known_tools))

    return aggregate_results(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NYC Resilience agentic traces.")
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path(__file__).parent / "benchmark_tasks.jsonl",
        help="Path to benchmark_tasks.jsonl",
    )
    parser.add_argument("--traces", type=Path, default=None, help="Path to Phoenix trace JSONL")
    parser.add_argument("--demo", action="store_true", help="Run synthetic demonstration evaluation")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path for JSON summary")
    args = parser.parse_args()

    if args.demo or args.traces is None:
        tasks = load_benchmark_tasks(str(args.tasks))
        results, mean_judge = _build_demo_predictions(tasks)
        summary = aggregate_results(results)
        summary["overall"]["mean_heuristic_judge_score"] = mean_judge
    else:
        summary = run_from_files(args.tasks, args.traces)

    print(format_markdown_report(summary))
    if "mean_heuristic_judge_score" in summary.get("overall", {}):
        print(f"Heuristic Baseline Judge Mean (1-5): {summary['overall']['mean_heuristic_judge_score']}")
    if args.out_json:
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
