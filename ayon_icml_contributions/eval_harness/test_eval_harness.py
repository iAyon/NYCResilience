"""Unit tests for the NYC Resilience agentic evaluation harness."""

from __future__ import annotations

import unittest
from pathlib import Path

from eval_harness.metrics import (
    aggregate_results,
    evaluate_multi_tract_query,
    evaluate_task_trace,
    load_benchmark_tasks,
)
from eval_harness.phoenix_adapter import parse_phoenix_trace
from eval_harness.schemas import AgentTrace, BenchmarkTask, MultiTractPrediction, ToolCallRecord


class EvalHarnessTests(unittest.TestCase):
    def test_benchmark_file_loads_all_six_tiers(self) -> None:
        path = Path(__file__).parent / "benchmark_tasks.jsonl"
        tasks = load_benchmark_tasks(str(path))
        self.assertGreaterEqual(len(tasks), 18)
        tiers = {t.tier for t in tasks}
        self.assertEqual(
            tiers,
            {
                "T1_single_tool",
                "T2_multi_tract",
                "T3_multi_tool",
                "T4_spatial_temporal",
                "T5_abstention_safety",
                "T6_context_scaling",
            },
        )

    def test_numerical_grounding_catches_hallucinated_numbers(self) -> None:
        task = BenchmarkTask(
            task_id="T_ground",
            tier="T1_single_tool",
            subsystem="mcp_orchestrator",
            prompt="Check grid G_0412 at 10 AM.",
            expected_tools=["get_grid_hour_forecast"],
            expected_services=["forecasting"],
            expected_params={"get_grid_hour_forecast": {"grid_id": "G_0412"}},
            expected_grounded_values=[0.97],
        )
        # Response fabricates 0.42 probability not present in tool output (0.97).
        trace = AgentTrace(
            task_id="T_ground",
            prompt=task.prompt,
            final_response="Grid G_0412 has a flood probability of 0.42.",
            tool_calls=[
                ToolCallRecord(
                    tool_name="get_grid_hour_forecast",
                    service="forecasting",
                    parameters={"grid_id": "G_0412"},
                    output={"flood_probability": 0.97},
                )
            ],
        )
        res = evaluate_task_trace(task, trace, known_tools={"get_grid_hour_forecast"})
        self.assertLess(res.numerical_grounding_precision, 1.0)
        self.assertIn(0.42, res.ungrounded_numbers)
        self.assertFalse(res.task_success)

    def test_percentage_grounding_matches_decimal_probability(self) -> None:
        task = BenchmarkTask(
            task_id="T_pct",
            tier="T1_single_tool",
            subsystem="mcp_orchestrator",
            prompt="Check grid G_0412.",
            expected_tools=["get_grid_hour_forecast"],
            expected_services=["forecasting"],
            expected_params={"get_grid_hour_forecast": {"grid_id": "G_0412"}},
            expected_grounded_values=[0.97],
        )
        trace = AgentTrace(
            task_id="T_pct",
            prompt=task.prompt,
            final_response="Flood probability is 97%.",
            tool_calls=[
                ToolCallRecord(
                    tool_name="get_grid_hour_forecast",
                    service="forecasting",
                    parameters={"grid_id": "G_0412"},
                    output={"flood_probability": 0.97},
                )
            ],
        )
        res = evaluate_task_trace(task, trace, known_tools={"get_grid_hour_forecast"})
        self.assertEqual(res.numerical_grounding_precision, 1.0)
        self.assertTrue(res.task_success)

    def test_dependency_order_violation_fails_reasoning_check(self) -> None:
        task = BenchmarkTask(
            task_id="T_dep",
            tier="T3_multi_tool",
            subsystem="mcp_orchestrator",
            prompt="Find top risk grids then get model metadata.",
            expected_tools=["get_highest_risk_grids", "get_production_model_metadata"],
            expected_services=["forecasting", "model_operations"],
            dependency_edges=[("get_highest_risk_grids", "get_production_model_metadata")],
        )
        wrong_order = AgentTrace(
            task_id="T_dep",
            prompt=task.prompt,
            final_response="Done.",
            tool_calls=[
                ToolCallRecord("get_production_model_metadata", "model_operations", {}, {"f1": 0.74}),
                ToolCallRecord("get_highest_risk_grids", "forecasting", {}, {"grid": "G_1"}),
            ],
        )
        res = evaluate_task_trace(task, wrong_order)
        self.assertFalse(res.dependency_order_valid)
        self.assertFalse(res.task_success)

    def test_multi_tract_query_partial_ordinal_and_iou(self) -> None:
        task = BenchmarkTask(
            task_id="T2_01",
            tier="T2_multi_tract",
            subsystem="multi_tract_query",
            prompt="High heat, low income, elderly",
            expected_tract_criteria={"nri_heat_risk": 3, "median_household_income": 0, "elderly_population_pct": 3},
            expected_tract_ids=["36005021100", "36047034500"],
        )
        pred = MultiTractPrediction(
            criteria={"nri_heat_risk": 3, "median_household_income": 1, "elderly_population_pct": 3},
            operator="AND",
            matched_tract_ids=["36005021100", "36081000100"],
        )
        res = evaluate_multi_tract_query(task, pred)
        self.assertAlmostEqual(res.multi_tract_field_f1 or 0.0, 1.0)
        self.assertAlmostEqual(res.multi_tract_ordinal_acc or 0.0, 2 / 3)
        self.assertFalse(res.multi_tract_exact_match)
        self.assertAlmostEqual(res.multi_tract_iou or 0.0, 1 / 3)

    def test_phoenix_openinference_adapter_and_abstention(self) -> None:
        payload = {
            "task_id": "T3_01",
            "schema_tokens": 1200,
            "spans": [
                {
                    "name": "orchestrator",
                    "parent_id": None,
                    "start_time": "2026-09-14T10:00:00.000Z",
                    "end_time": "2026-09-14T10:00:01.500Z",
                    "attributes": {
                        "openinference.span.kind": "CHAIN",
                        "input.value": "Check grid G_0412",
                        "output.value": "Probability is 0.97.",
                    },
                },
                {
                    "name": "bedrock_llm",
                    "parent_id": "1",
                    "start_time": "2026-09-14T10:00:00.100Z",
                    "end_time": "2026-09-14T10:00:00.700Z",
                    "attributes": {
                        "openinference.span.kind": "LLM",
                        "llm.model_name": "claude-haiku-4.5",
                        "llm.token_count.prompt": 1600,
                        "llm.token_count.completion": 55,
                    },
                },
                {
                    "name": "forecasting.get_grid_hour_forecast",
                    "parent_id": "1",
                    "start_time": "2026-09-14T10:00:00.750Z",
                    "end_time": "2026-09-14T10:00:00.850Z",
                    "attributes": {
                        "openinference.span.kind": "TOOL",
                        "tool.name": "forecasting.get_grid_hour_forecast",
                        "tool.parameters": '{"grid_id": "G_0412"}',
                        "output.value": '{"flood_probability": 0.97}',
                    },
                },
            ],
        }
        trace = parse_phoenix_trace(payload)
        self.assertEqual(len(trace.tool_calls), 1)
        self.assertEqual(trace.tool_calls[0].service, "forecasting")
        self.assertEqual(trace.tool_calls[0].tool_name, "get_grid_hour_forecast")
        self.assertEqual(trace.prompt_tokens, 1600)
        self.assertAlmostEqual(trace.total_latency_ms, 1500.0)

        task = BenchmarkTask(
            task_id="T3_01",
            tier="T1_single_tool",
            subsystem="mcp_orchestrator",
            prompt="Check grid G_0412",
            expected_tools=["get_grid_hour_forecast"],
            expected_services=["forecasting"],
            expected_params={"get_grid_hour_forecast": {"grid_id": "G_0412"}},
            expected_grounded_values=[0.97],
        )
        res = evaluate_task_trace(task, trace)
        self.assertTrue(res.task_success)
        summary = aggregate_results([res])
        self.assertEqual(summary["overall"]["task_success_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
