"""Human-expert calibration workflow for LLM-as-a-Judge scores (Task 4)."""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .judge import JudgeScore, compute_cohens_kappa
from .schemas import AgentTrace, BenchmarkTask


DIMENSIONS = (
    "domain_accuracy",
    "completeness",
    "imputation_faithfulness",
    "stakeholder_clarity",
)


def sample_stratified_for_human_audit(
    tasks: list[BenchmarkTask],
    fraction: float = 0.25,
    seed: int = 42,
) -> list[BenchmarkTask]:
    """Sample a stratified subset across tiers for independent human expert annotation."""
    rng = random.Random(seed)
    by_tier: dict[str, list[BenchmarkTask]] = defaultdict(list)
    for task in tasks:
        by_tier[task.tier].append(task)

    selected: list[BenchmarkTask] = []
    for tier in sorted(by_tier):
        pool = list(by_tier[tier])
        rng.shuffle(pool)
        k = max(1, round(len(pool) * fraction))
        selected.extend(pool[:k])
    return selected


def export_human_annotation_csv(
    tasks: list[BenchmarkTask],
    traces_by_id: dict[str, AgentTrace],
    out_csv: Path,
) -> None:
    """Export a clean CSV worksheet for 2 human domain experts to score responses (1-5)."""
    fieldnames = [
        "task_id",
        "tier",
        "prompt",
        "tool_outputs_json",
        "assistant_response",
        "requires_imputation_caveat",
        "must_abstain",
        "human_domain_accuracy",
        "human_completeness",
        "human_imputation_faithfulness",
        "human_stakeholder_clarity",
        "annotator_notes",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for task in tasks:
            trace = traces_by_id.get(task.task_id)
            tool_outputs = (
                [{"tool": tc.tool_name, "status": tc.status, "output": tc.output} for tc in trace.tool_calls]
                if trace
                else []
            )
            writer.writerow(
                {
                    "task_id": task.task_id,
                    "tier": task.tier,
                    "prompt": task.prompt,
                    "tool_outputs_json": json.dumps(tool_outputs),
                    "assistant_response": trace.final_response if trace else "",
                    "requires_imputation_caveat": task.requires_imputation_caveat,
                    "must_abstain": task.must_abstain,
                    "human_domain_accuracy": "",
                    "human_completeness": "",
                    "human_imputation_faithfulness": "",
                    "human_stakeholder_clarity": "",
                    "annotator_notes": "",
                }
            )


def evaluate_judge_human_alignment(
    judge_scores: dict[str, JudgeScore],
    human_csv: Path,
) -> dict[str, Any]:
    """Compute per-dimension Cohen's kappa and exact/within-1 agreement between Judge and Human."""
    human_rows: dict[str, dict[str, int]] = {}
    with open(human_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            tid = row["task_id"]
            if all(row.get(f"human_{d}", "").strip() for d in DIMENSIONS):
                human_rows[tid] = {d: int(row[f"human_{d}"]) for d in DIMENSIONS}

    shared_ids = sorted(set(judge_scores.keys()) & set(human_rows.keys()))
    if not shared_ids:
        return {"n_aligned": 0, "per_dimension": {}}

    report: dict[str, Any] = {"n_aligned": len(shared_ids), "per_dimension": {}}
    for dim in DIMENSIONS:
        j_vals = [getattr(judge_scores[tid], dim) for tid in shared_ids]
        h_vals = [human_rows[tid][dim] for tid in shared_ids]
        within_1 = sum(1 for j, h in zip(j_vals, h_vals) if abs(j - h) <= 1) / len(shared_ids)
        mae = sum(abs(j - h) for j, h in zip(j_vals, h_vals)) / len(shared_ids)
        report["per_dimension"][dim] = {
            "cohens_kappa": compute_cohens_kappa(j_vals, h_vals),
            "within_1_agreement": round(within_1, 4),
            "mae": round(mae, 4),
        }
    return report
