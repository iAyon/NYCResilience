"""Unit tests for the NYC Resilience agentic evaluation harness and Task 2 prototypes."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval_harness.calibration import (
    evaluate_judge_human_alignment,
    export_human_annotation_csv,
    sample_stratified_for_human_audit,
)
from eval_harness.judge import HeuristicBaselineJudge, JudgeScore, compute_cohens_kappa
from eval_harness.metrics import (
    aggregate_results,
    estimate_inference_cost_usd,
    evaluate_multi_tract_query,
    evaluate_task_trace,
    format_latex_table,
    load_benchmark_tasks,
)
from eval_harness.phoenix_adapter import parse_phoenix_trace
from eval_harness.programmatic_ablation import (
    run_multi_grid_ablation,
    validate_constrained_code,
)
from eval_harness.rag_router import run_scaling_ablation
from eval_harness.schemas import AgentTrace, BenchmarkTask, MultiTractPrediction, ToolCallRecord
from fastmcp_middleware_blueprint import ProvenanceContext, make_otel_provenance_hook


class EvalHarnessTests(unittest.TestCase):
    def test_benchmark_file_loads_38_tasks_across_eight_tiers(self) -> None:
        path = Path(__file__).parent / "benchmark_tasks.jsonl"
        tasks = load_benchmark_tasks(str(path))
        self.assertEqual(len(tasks), 38)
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
                "T7_fault_recovery",
                "T8_multi_turn",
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
        self.assertIn("numerical_hallucination", res.failure_modes)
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

    def test_imputation_caveat_enforcement(self) -> None:
        task = BenchmarkTask(
            task_id="T_imp",
            tier="T4_spatial_temporal",
            subsystem="mcp_orchestrator",
            prompt="Check grid G_0710.",
            expected_tools=["get_geospatial_grid_summary"],
            expected_services=["geospatial"],
            requires_imputation_caveat=True,
            expected_caveat_terms=["imputed", "support sensor"],
        )
        missing_caveat_trace = AgentTrace(
            task_id="T_imp",
            prompt=task.prompt,
            final_response="Grid G_0710 is fine.",
            tool_calls=[ToolCallRecord("get_geospatial_grid_summary", "geospatial", {}, {"status": "ok"})],
        )
        res = evaluate_task_trace(task, missing_caveat_trace)
        self.assertFalse(res.imputation_caveat_passed)
        self.assertIn("missing_imputation_caveat", res.failure_modes)
        self.assertFalse(res.task_success)

    def test_fault_recovery_detects_recovery_and_unrecovered_errors(self) -> None:
        task = BenchmarkTask(
            task_id="T7_01",
            tier="T7_fault_recovery",
            subsystem="mcp_orchestrator",
            prompt="Get forecast for grid G_0412.",
            expected_tools=["get_grid_hour_forecast"],
            expected_services=["forecasting"],
            expected_params={"get_grid_hour_forecast": {"grid_id": "G_0412"}},
            expect_error_recovery=True,
            expected_grounded_values=[0.97],
        )
        recovered_trace = AgentTrace(
            task_id="T7_01",
            prompt=task.prompt,
            final_response="Grid G_0412 flood probability is 0.97.",
            tool_calls=[
                ToolCallRecord("get_grid_hour_forecast", "forecasting", {}, {"error": "timeout"}, status="ERROR", step_index=0),
                ToolCallRecord("get_grid_hour_forecast", "forecasting", {"grid_id": "G_0412"}, {"flood_probability": 0.97}, status="OK", step_index=1),
            ],
        )
        res_ok = evaluate_task_trace(task, recovered_trace)
        self.assertTrue(res_ok.error_recovery_passed)
        self.assertTrue(res_ok.task_success)

        unrecovered_trace = AgentTrace(
            task_id="T7_01",
            prompt=task.prompt,
            final_response="Grid G_0412 flood probability is 0.50.",
            tool_calls=[
                ToolCallRecord("get_grid_hour_forecast", "forecasting", {}, {"error": "timeout"}, status="ERROR", step_index=0),
            ],
        )
        res_bad = evaluate_task_trace(task, unrecovered_trace)
        self.assertFalse(res_bad.error_recovery_passed)
        self.assertIn("failed_error_recovery", res_bad.failure_modes)
        self.assertFalse(res_bad.task_success)

    def test_multi_turn_grounding_uses_prior_turns(self) -> None:
        task = BenchmarkTask(
            task_id="T8_01",
            tier="T8_multi_turn",
            subsystem="mcp_orchestrator",
            prompt="Estimate a 500 sq ft rain garden cost for that same grid.",
            prior_turns=[
                {"role": "user", "content": "Check G_0412."},
                {"role": "assistant", "content": "Flood probability is 0.97."},
            ],
            expected_tools=["estimate_rain_garden_cost"],
            expected_services=["calculators"],
        )
        trace = AgentTrace(
            task_id="T8_01",
            prompt=task.prompt,
            final_response="Given the 0.97 flood risk, the estimated rain garden cost is $12500.",
            tool_calls=[
                ToolCallRecord("estimate_rain_garden_cost", "calculators", {"area_sqft": 500}, {"cost": 12500}),
            ],
        )
        res = evaluate_task_trace(task, trace)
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
        self.assertIn("dependency_order_violation", res.failure_modes)
        self.assertFalse(res.task_success)

    def test_multi_tract_query_partial_ordinal_and_abstention(self) -> None:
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
        self.assertIn("multi_tract_ordinal_error", res.failure_modes)
        self.assertFalse(res.multi_tract_exact_match)
        self.assertAlmostEqual(res.multi_tract_iou or 0.0, 1 / 3)

        or_task = BenchmarkTask(
            task_id="T2_06",
            tier="T2_multi_tract",
            subsystem="multi_tract_query",
            prompt="High heat OR high flood",
            must_abstain=True,
        )
        res_abstain = evaluate_multi_tract_query(or_task, MultiTractPrediction(criteria={}))
        self.assertTrue(res_abstain.task_success)

    def test_phoenix_adapter_cost_judge_and_latex(self) -> None:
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
                        "output.value": "Grid G_0412 flood probability is 0.97 based on operational output.",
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
        self.assertGreater(res.estimated_cost_usd, 0.0)

        judge = HeuristicBaselineJudge()
        jscore = judge.score(task, trace, res)
        self.assertGreaterEqual(jscore.mean_score, 4.5)
        self.assertEqual(compute_cohens_kappa([5, 4, 5, 3], [5, 4, 5, 3]), 1.0)
        self.assertGreater(estimate_inference_cost_usd("claude-sonnet-4.6", 1000, 100), 0.0)

        summary = aggregate_results([res])
        latex = format_latex_table(summary)
        self.assertIn(r"\begin{table}", latex)
        self.assertIn("T1\\_single\\_tool", latex)

    def test_rag_mcp_and_constrained_programmatic_ablation(self) -> None:
        path = Path(__file__).parent / "benchmark_tasks.jsonl"
        rows = run_scaling_ablation(path, catalog_sizes=(14, 50, 100), top_k=5)
        self.assertGreater(rows[2]["token_savings_pct"], 85.0)
        self.assertGreaterEqual(rows[0]["tool_recall_at_k"], 0.70)

        # AST sandbox must reject imports to preserve bounded autonomy.
        with self.assertRaises(ValueError):
            validate_constrained_code("import os\nresult = {}", {"get_grid_hour_forecast"})

        prog_rows = run_multi_grid_ablation(n_grids=12, catalog_size=50)
        self.assertEqual(prog_rows[2]["llm_turns"], 2)
        self.assertLess(prog_rows[2]["total_context_tokens"], prog_rows[0]["total_context_tokens"])

    def test_calibration_csv_export_and_middleware_provenance(self) -> None:
        tasks = load_benchmark_tasks(str(Path(__file__).parent / "benchmark_tasks.jsonl"))
        sample = sample_stratified_for_human_audit([t for t in tasks if t.subsystem == "mcp_orchestrator"], fraction=0.25)
        self.assertGreaterEqual(len(sample), 6)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "cal.csv"
            trace = AgentTrace(task_id=sample[0].task_id, prompt=sample[0].prompt, final_response="Verified output.")
            export_human_annotation_csv([sample[0]], {sample[0].task_id: trace}, csv_path)
            lines = csv_path.read_text(encoding="utf-8").splitlines()
            lines[1] = lines[1].replace(",,,,,", ",5,5,5,5,ok")
            csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            jscores = {sample[0].task_id: JudgeScore(sample[0].task_id, 5, 5, 5, 5)}
            align = evaluate_judge_human_alignment(jscores, csv_path)
            self.assertEqual(align["n_aligned"], 1)

        span_attrs: dict[str, str] = {}
        ctx = ProvenanceContext(
            mlflow_run_id="run_2026_09_14",
            spatial_support_version="v2026.09.14",
            imputed_grid_ids=frozenset({"G_0710"}),
            cross_cluster_fallback_grids=frozenset({"G_0805"}),
            gcn_grid_ids=frozenset({"G_0412"}),
        )
        mw = make_otel_provenance_hook(ctx, lambda k, v: span_attrs.__setitem__(k, v))
        out = mw("get_geospatial_grid_summary", {"grid_id": "G_0710"}, lambda: {"cluster_id": 3})
        self.assertEqual(out["_provenance"]["imputation_status"], "cluster_imputed")
        self.assertEqual(span_attrs["mlops.mlflow_run_id"], "run_2026_09_14")


if __name__ == "__main__":
    unittest.main()
