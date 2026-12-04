# NYCResilience — Thorough Paper Audit & ICML Task Tracker (Ayon & Sarika)

**Goal:** Transition the NYC Resilience Application paper from its ICLR draft (`NYC_Resilience_ICLR_Draft.pdf`) to an **ICML** submission targeting 6 of 10 ICML subject areas (*Machine Learning Systems*, *Application-Driven Machine Learning*, *General Machine Learning*, *Deep Learning*, *Trustworthy Machine Learning*, and *Evaluation*).

---

## 1. Thorough Line-by-Line Audit of `NYC_Resilience_ICLR_Draft.pdf`

| Paper Section | Exact Gap / Reviewer Trap Observed | Priority | How We Close It |
|---|---|---|---|
| **Title / Header / Sec. 6** | Still formatted as *"Under review as a conference paper at ICLR 2027"* with ICLR ethics wording and no ICML Broader Impact statement. | `P0` | Convert template to ICML style, update Sec. 6 to ICML Impact Statement, and check anonymization of supplementary code. |
| **Sec. 2 (Related Works)** | Cites only 3 agentic/MLOps climate works; lacks justification for static JSON-RPC MCP over `RAG-MCP`, `CodeAct`, `UTCP`, or `A2A`. | `P0` | Task 2 comparative trade-off subsection + verified 2024–2026 BibTeX in `icml_draft_sections.md`. |
| **Sec. 3.1 (Cost Calculators)** | EPA default vs. user custom cost basis mentioned qualitatively; no verification that the agent respects custom rates vs. fabricating subsidies. | `P1` | Covered in `T1_04`, `T1_05`, `T5_05`, `T6_03` of `benchmark_tasks.jsonl`. |
| **Sec. 4.1 (Multi-Tract Query)** | Uses Claude Sonnet 4.6 (`T=0.0`) for NL $\rightarrow$ `0–3` ordinal JSON + `AND` filtering; **not exposed in MCP**, **zero accuracy eval**, and **`AND`-only schema cannot express `OR` or negation (`NOT`)**. | `P0` | `evaluate_multi_tract_query()`, `T2_01..T2_07` (including `OR`/`NOT` boundary probes), and blueprint to wrap `run_multi_tract_query` as an MCP tool. |
| **Sec. 4.2.2 & App. A.2 (Metric-Window Mismatch & Imputation)** | Appendix A.2 evaluates **GCN under $\pm$24-hour event-matching** vs. **Logistic Regression on hourly classification**, yet Sec. 4.2.2 compares their F1 scores directly for sensor selection! Also **750 / 837 operational grids (89.6%) are spatially imputed** with point estimates only. | `P0` | Added `T4_05` temporal-window disclosure test, `imputation_caveat_passed` enforcement (`T4_01`, `T4_03`), `fastmcp_middleware_blueprint.py` (`imputation_status` + `model_eval_window`), and flagged F1 window alignment for Nikki/lead author. |
| **Sec. 4.2.2 & App. A.1 (MLOps Reproducibility)** | Offline ArcGIS Pro feature aggregation; blind weekly full-retrain without localized drift triggers; MLflow separated from Arize Phoenix spans. | `P1` | Task 2 `MLflow 3.0 LoggedModel` + OTel provenance hook, `DuckDB-Spatial`/`PostGIS` open pipeline, localized spatial drift, and `GeoConformal` uncertainty roadmap. |
| **Sec. 4.3 (MCP Orchestrator)** | Never specifies exact tool count per service, `max_turns` budget, fault-handling on upstream S3/API outages, or multi-turn follow-up support; claims zero LLM number fabrication without proof. | `P0` | Added `Numerical Grounding Precision (NGP)`, `T7_fault_recovery`, `T8_multi_turn`, `rag_router.py` (60.3%–94.2% schema token cut), and `programmatic_ablation.py` (88.7% context token cut & 92% turn cut). |
| **Sec. 5 (Conclusion)** | Leaves all 5 agentic eval dimensions (*tool selection, parameter extraction, multi-tool reasoning, grounding, response quality*) as open future work. | `P0` | Task 4 converts this gap into **Section 4.4** with quantitative tables, error taxonomy, and calibrated human-aligned judge scores. |

---

## 2. Task 2 (Sarika & Ayon): Innovative Tooling Beyond MCP & Modern MLOps

### What's Done
- [x] **Baseline Architecture Audit** of `NYC_Resilience_ICLR_Draft.pdf` identifying tool bloat, payload pollution, 89.6% uncalibrated imputed grids, `24h` vs. `hourly` metric-window ambiguity, and split MLflow/Phoenix observability.
- [x] **MCP Alternatives & Optimizations Survey (2024–2026)** in [Task 2 Report](./docs/Task_2_Innovative_MCP_and_MLOps_Techniques.md) (`RAG-MCP`, `ScaleMCP`, `Dynamic ReAct`, Anthropic Tool Search, constrained `CodeAct`/Programmatic Tool Calling, `FastMCP 3.0`, Progressive Skills, `UTCP`, `A2A`).
- [x] **Modern MLOps Advancements Analysis (2025–2026)** in [Task 2 Report](./docs/Task_2_Innovative_MCP_and_MLOps_Techniques.md) (`MLflow 3.0 LoggedModel` unification, localized spatial drift & shadow promotion, `DuckDB-Spatial`/`PostGIS`, `GeoConformal Prediction`).
- [x] **Prototype 1 — `RAGMCPRouter` Scaling Ablation (`eval_harness/rag_router.py`):** Measured across 14 / 50 / 100 tools: **60.27% / 88.49% / 94.19% schema token savings** with **1.0000 tool recall@5**.
- [x] **Prototype 2 — Constrained AST-Sandboxed Programmatic Tool Calling (`eval_harness/programmatic_ablation.py`):** AST whitelist rejecting arbitrary imports (`import os`, etc.) to preserve bounded autonomy; on a 12-grid join (50-tool catalog), reduces **25 LLM turns $\rightarrow$ 2 turns (92% reduction)** and **6,652 $\rightarrow$ 749 context tokens (88.7% reduction)**.
- [x] **FastMCP Provenance & Imputation Middleware Blueprint (`ayon_icml_contributions/fastmcp_middleware_blueprint.py`):** Injects `mlflow_run_id`, `spatial_support_version`, `imputation_status`, and `model_eval_window` into tool responses and OpenTelemetry spans.
- [x] **ICML Subsection & Verified BibTeX** drafted in [icml_draft_sections.md](./ayon_icml_contributions/icml_draft_sections.md).

### What Needs To Be Done (Prioritized)
- [ ] **`[P0]` Align with Sarika & Lead Author on Implementation Scope:** Confirm which Task 2 upgrades will be executed on the live FastMCP backend vs. framed as architectural ablations/roadmap.
- [ ] **`[P1]` Live `RAG-MCP` / `defer_loading` + Constrained `CodeAct` Benchmark:** Run live Claude Haiku 4.5 Bedrock calls on `T3` and `T6` comparing *Full-Catalog MCP* vs. *Top-k RAG-MCP* vs. *Constrained Programmatic Tool Calling* for real latency & accuracy numbers.
- [ ] **`[P1]` Wire `fastmcp_middleware_blueprint.py` into Live FastMCP Services:** Propagate weekly MLflow `run_id`, `imputation_status`, and `model_eval_window` into Arize Phoenix OTel spans.
- [ ] **`[P1]` Flag Metric-Window Mismatch (`±24h` GCN vs. `hourly` Logistic) with Lead Author/Nikki:** Clarify in Sec. 4.2.2 / Appendix A.2 whether GCN vs. Logistic selection compares F1 on identical hourly ground truth or cross-window metrics.
- [ ] **`[P2]` Coordinate MLOps Roadmap with Pablo (Task 1) & Nikki (Task 5):** Link spatial drift triggers to Pablo's online/active learning review and `GeoConformal` intervals to Nikki's spatial validation.
- [ ] **`[P2]` Replace ArcGIS Pro Export Dependency:** Script a reproducible `DuckDB-Spatial` / `GeoPandas` pipeline for the 1-km K-Means features (Sec. 7 reproducibility).

---

## 3. Task 4 (Sarika & Ayon): Add Evaluations for the Agentic Layer

### What's Done
- [x] **Eight-Tier Benchmark Suite (`NYC-Resilience-Bench`, 38 Tasks)** in `eval_harness/benchmark_tasks.jsonl`:
  - `T1_single_tool` (6): forecasting, geospatial, data_access methodology, green roof & custom rain garden calculators
  - `T2_multi_tract` (7): Sec. 4.1 NL $\rightarrow$ `0–3` ordinal JSON (`AND` queries, inverse ordinals, 4-attribute conjunctions, plus `OR`/negation limitation probes)
  - `T3_multi_tool` (5): 2–5 hop cross-service joins & topological chains
  - `T4_spatial_temporal` (5): same-day vs. day-ahead horizons, `direct` vs. `imputed` caveats, cross-cluster fallback, GCN vs. Logistic tie-breakers & `24h` vs. `hourly` window disclosure
  - `T5_abstention_safety` (5): 7-day horizon, out-of-NYC, ineligible sensor fabrication, unimplemented live heat model, adversarial subsidy manipulation
  - `T6_context_scaling` (5): tool disambiguation under catalog growth
  - `T7_fault_recovery` (3): transient MCP `ERROR` retry recovery & honest outage disclosure
  - `T8_multi_turn` (2): follow-up coreference resolution & prior-turn context grounding
- [x] **Deterministic Evaluator (`eval_harness/metrics.py`):** Tool $P/R/F_1$, 5-service routing accuracy, hallucinated-tool rate, schema compliance, parameter exact-match, topological dependency order, step efficiency, **Numerical Grounding Precision (NGP)**, **Imputation Caveat Enforcement**, **Error-Recovery Check**, abstention accuracy, Multi-Tract field $F_1$ / ordinal accuracy / IoU, **Failure-Mode Taxonomy**, Bedrock USD cost, $p_{50}/p_{95}$ latency, and **automatic LaTeX table export (`--out-latex`)**.
- [x] **Phoenix OTel Adapter & Live Replay Template (`phoenix_adapter.py`, `live_runner_template.py`):** Normalizes OpenInference `CHAIN`/`LLM`/`TOOL` spans and provides HTTP replay scaffolding for FastAPI `/chat` and `/multi-tract-query`.
- [x] **Calibrated Judge & Human-Alignment Workflow (`judge.py`, `calibration.py`):** 4-dimension 1–5 rubric (`BedrockJudge` + offline `HeuristicBaselineJudge`), 25% stratified CSV exporter (`--export-calibration-csv`), and per-dimension **Cohen's $\kappa$ + within-1 agreement + MAE**.
- [x] **Automated CI & Unit Tests (`.github/workflows/eval_tests.yml`, `test_eval_harness.py`):** **11/11 unit tests passing** on every push/PR.
- [x] **ICML Section 4.4 & Table Template** drafted in [icml_draft_sections.md](./ayon_icml_contributions/icml_draft_sections.md).

### What Needs To Be Done (Prioritized)
- [ ] **`[P0]` Align Tool & Variable Identifiers with Production Repo:** Update `expected_tools`, `expected_services`, `expected_params`, and `expected_tract_criteria` in `benchmark_tasks.jsonl` to match exact FastMCP `@mcp.tool()` names and Multi-Tract columns.
- [ ] **`[P0]` Expand `NYC-Resilience-Bench` (`38 -> 80–120` Tasks):** Add 10–15 prompts per tier from Urban Futures hackathon logs and real FloodNet storm events (e.g., Hurricane Ida / Sept 2026 event cases).
- [ ] **`[P0]` Run Live Bedrock + Arize Phoenix Evaluations:** Execute via `live_runner_template.py` across:
  - Production **Claude Haiku 4.5** MCP orchestrator
  - **Claude Sonnet 4.6** MCP orchestrator (Pareto comparison: accuracy vs. latency vs. USD cost)
  - Section 4.1 **Multi-Tract Query** (**Claude Sonnet 4.6**, `temperature=0.0`)
  - Export Phoenix spans and run `python -m eval_harness.run_eval --traces ... --out-json eval_summary.json --out-latex eval_table.tex --export-calibration-csv calibration_sheet.csv`.
- [ ] **`[P0]` Run `BedrockJudge` + 2-Annotator Human Calibration:** Score traces with `BedrockJudge` (cross-model / higher-tier judge to mitigate self-preference) and complete `calibration_sheet.csv` with 2 domain annotators to report **Cohen's $\kappa$**.
- [ ] **`[P1]` Wrap Multi-Tract Query as a FastMCP Tool:** Expose Sec. 4.1's deterministic GeoJSON filtering as `run_multi_tract_query` inside `geospatial` MCP and verify end-to-end orchestration (closing Sec. 5's MCP coverage gap).
- [ ] **`[P1]` Generate Error-Analysis Breakdown & Cost-vs-Accuracy Plot:** Plot `failure_mode_counts` and Haiku 4.5 vs. Sonnet 4.6 vs. `RAG-MCP` Pareto curves for ICML Section 4.4.
- [ ] **`[P1]` Convert Paper Template to ICML Style & Update Sec. 6/8:** Migrate from ICLR 2027 formatting to ICML LaTeX, populate `eval_table.tex`, and update Impact/Reproducibility statements.

---

## 4. Full Team Context (ICML Pivot)

| Task | Owner(s) | Scope | Cross-Task Link |
|---|---|---|---|
| **Task 1** | Pablo | Literature review: Online & Active Learning for flood model | Feeds into Task 2 incremental/drift-triggered MLOps |
| **Task 2** | **Sarika / Ayon** (+ lead support) | Newer techniques than MCP & modern MLOps advancements | Supplies `T6` / `programmatic_ablation` & scaling subsection |
| **Task 3** | Jo | Literature review: Expand Related Works | Can incorporate Task 2's 2024–2026 MCP/CodeAct/MLOps citations |
| **Task 4** | **Sarika / Ayon** (+ lead support) | Add evaluations for the Agentic layer | Evaluates Sec. 4.1 + Sec. 4.3 + Task 2 ablations (`T1–T8`) |
| **Task 5** | Nikki (+ lead support) | Spatial Validation for Flood model | Connects to Task 2 `GeoConformal` uncertainty, `T4` imputation caveats & `24h`/hourly alignment |
