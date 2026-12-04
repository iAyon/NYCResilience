"""Calibrated LLM-as-a-Judge rubric and Cohen's kappa human-alignment utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

from .schemas import AgentTrace, BenchmarkTask, TaskEvalResult


RUBRIC_SYSTEM_PROMPT = """You are an independent scientific evaluator auditing an NYC climate resilience AI assistant.
Score the assistant's response against the user prompt, tool trace outputs, and reference notes on a 1-5 scale for four dimensions:
1. domain_accuracy (1=contradicts tool outputs or fabricates flood/census values, 5=fully accurate and grounded)
2. completeness (1=misses primary question parts, 5=answers every sub-question thoroughly)
3. imputation_faithfulness (1=presents spatially imputed grid output as direct sensor observation or ignores caveats, 5=explicitly states direct vs. imputed/fallback provenance when relevant, or N/A=5 if not applicable)
4. stakeholder_clarity (1=confusing jargon or unusable, 5=clear, actionable for planners/community stakeholders)

Return strict JSON only:
{"domain_accuracy": int, "completeness": int, "imputation_faithfulness": int, "stakeholder_clarity": int, "rationale": str}
"""


@dataclass(frozen=True)
class JudgeScore:
    """Structured 4-dimension response quality judgment."""

    task_id: str
    domain_accuracy: int
    completeness: int
    imputation_faithfulness: int
    stakeholder_clarity: int
    rationale: str = ""

    @property
    def mean_score(self) -> float:
        return round(
            (
                self.domain_accuracy
                + self.completeness
                + self.imputation_faithfulness
                + self.stakeholder_clarity
            )
            / 4.0,
            3,
        )


class JudgeBackend(Protocol):
    """Protocol for pluggable LLM or heuristic response-quality judges."""

    def score(self, task: BenchmarkTask, trace: AgentTrace, det_result: TaskEvalResult) -> JudgeScore:
        ...


def build_judge_prompt(task: BenchmarkTask, trace: AgentTrace) -> str:
    """Render user prompt, tool span outputs, and final response for judge evaluation."""
    tool_evidence = [
        {"tool": tc.tool_name, "service": tc.service, "params": tc.parameters, "output": tc.output}
        for tc in trace.tool_calls
    ]
    payload = {
        "task_id": task.task_id,
        "tier": task.tier,
        "user_prompt": task.prompt,
        "requires_imputation_caveat": task.requires_imputation_caveat,
        "must_abstain": task.must_abstain,
        "tool_outputs": tool_evidence,
        "assistant_response": trace.final_response,
    }
    return json.dumps(payload, indent=2)


class HeuristicBaselineJudge:
    """Deterministic offline baseline judge for CI sanity checks without API calls."""

    def score(self, task: BenchmarkTask, trace: AgentTrace, det_result: TaskEvalResult) -> JudgeScore:
        domain_acc = 5 if det_result.numerical_grounding_precision == 1.0 else 2
        if task.must_abstain and not det_result.abstention_correct:
            domain_acc = 1
        completeness = 5 if det_result.tool_f1 == 1.0 and det_result.param_exact_match == 1.0 else 3
        if det_result.task_success:
            completeness = 5
        imp_faith = 5 if det_result.imputation_caveat_passed else 2
        clarity = 4 if len(trace.final_response.strip()) >= 25 else 2
        return JudgeScore(
            task_id=task.task_id,
            domain_accuracy=domain_acc,
            completeness=completeness,
            imputation_faithfulness=imp_faith,
            stakeholder_clarity=clarity,
            rationale="Offline heuristic baseline derived from deterministic trace checks.",
        )


class BedrockJudge:
    """Optional Amazon Bedrock Converse judge (requires boto3 and AWS credentials at runtime)."""

    def __init__(self, model_id: str = "us.anthropic.claude-sonnet-4-6", region_name: str = "us-east-1") -> None:
        self.model_id = model_id
        self.region_name = region_name

    def score(self, task: BenchmarkTask, trace: AgentTrace, det_result: TaskEvalResult) -> JudgeScore:
        import boto3  # Lazy import so offline unit tests stay dependency-free.

        client = boto3.client("bedrock-runtime", region_name=self.region_name)
        resp = client.converse(
            modelId=self.model_id,
            system=[{"text": RUBRIC_SYSTEM_PROMPT}],
            messages=[{"role": "user", "content": [{"text": build_judge_prompt(task, trace)}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 400},
        )
        raw_text = resp["output"]["message"]["content"][0]["text"]
        parsed: dict[str, Any] = json.loads(raw_text)
        return JudgeScore(
            task_id=task.task_id,
            domain_accuracy=int(parsed["domain_accuracy"]),
            completeness=int(parsed["completeness"]),
            imputation_faithfulness=int(parsed["imputation_faithfulness"]),
            stakeholder_clarity=int(parsed["stakeholder_clarity"]),
            rationale=str(parsed.get("rationale", "")),
        )


def compute_cohens_kappa(ratings_a: list[int], ratings_b: list[int]) -> float:
    """Compute unweighted Cohen's kappa between two discrete rating sequences."""
    if len(ratings_a) != len(ratings_b):
        raise ValueError("Rating lists must have identical length.")
    n = len(ratings_a)
    if n == 0:
        return 0.0
    labels = sorted(set(ratings_a) | set(ratings_b))
    observed = sum(1 for a, b in zip(ratings_a, ratings_b) if a == b) / n
    expected = sum(
        (ratings_a.count(lbl) / n) * (ratings_b.count(lbl) / n)
        for lbl in labels
    )
    if expected == 1.0:
        return 1.0
    return round((observed - expected) / (1.0 - expected), 4)
