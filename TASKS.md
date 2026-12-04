# NYCResilience — Detailed Paper Audit & ICML Task Tracker (Ayon & Sarika)

**Goal:** Transition the NYC Resilience Application paper from its ICLR draft (`NYC_Resilience_ICLR_Draft.pdf`) to an **ICML** submission targeting 6 of 10 ICML subject areas (*Machine Learning Systems*, *Application-Driven Machine Learning*, *General Machine Learning*, *Deep Learning*, *Trustworthy Machine Learning*, and *Evaluation*).

---

## 1. Line-by-Line Audit of `NYC_Resilience_ICLR_Draft.pdf` (Gaps Relevant to Tasks 2 & 4)

| Paper Section | Current State in ICLR Draft | ICML Reviewer Vulnerability | How Tasks 2 & 4 Close It |
|---|---|---|---|
| **Sec. 2 (Related Works)** | Cites only 3 agentic/MLOps climate works (`Jalalzadeh Fard et al., 2026`; `Bhaskar et al., 2026`; `Malamas et al., 2026`); no discussion of MCP scaling limits or code-action alternatives. | Reviewers in ML Systems will ask why static JSON-RPC MCP was chosen over `RAG-MCP`, `CodeAct`, `UTCP`, or `A2A`. | Task 2 comparative matrix + justified bounded-autonomy design trade-off + BibTeX (`Wang et al. ICML 2024`, `Gan & Sun 2025`, `Lumer et al. 2025`, `Gaurav et al. 2025`). |
| **Sec. 3.1 (Cost Calculators)** | Rain garden & green roof planners use EPA defaults or user cost overrides; mentions incorporation of slope/elevation. | No test suite verifying whether the agent passes custom user cost overrides faithfully or invents subsidies. | Covered in `T1_04`, `T1_05`, `T5_05`, `T6_03` of `benchmark_tasks.jsonl`. |
| **Sec. 4.1 (Multi-Tract Query)** | Uses Claude Sonnet 4.6 (`T=0.0`) to map NL -> 4-class ordinal (`0–3`) JSON + `AND` GeoJSON filter; **not yet exposed via MCP** and **has zero quantitative accuracy evaluation**. | Qualitative Fig. 4 example only; no field F1, ordinal accuracy, or tract IoU reported. | `evaluate_multi_tract_query()` + Tier `T2_multi_tract` (5 tasks) + blueprint to wrap as `run_multi_tract_query` MCP tool. |
| **Sec. 4.2.2 & Table A2 (MLOps)** | Weekly full retrain of 445 sensors (109 eligible; `P>=0.25, R>=0.30`); **750 / 837 operational grids (89.6%) are spatially imputed** (with cross-cluster nearest fallback); point predictions only; ArcGIS Pro offline prep; MLflow separated from Phoenix. | Point predictions on 89.6% imputed grids without calibrated uncertainty or mandatory agent disclosure; blind weekly retrains without localized drift detection; disconnected MLflow/Phoenix lineage. | `imputation_caveat_passed` enforcement in `metrics.py` (`T4_01`, `T4_03`), Task 2 `MLflow 3.0 LoggedModel` provenance, localized spatial drift, `DuckDB-Spatial/PostGIS`, and `GeoConformal` uncertainty roadmap. |
| **Sec. 4.3 (MCP Orchestrator)** | FastAPI + Claude Haiku 4.5 (Bedrock Converse) + 5 FastMCP services (`geospatial`, `calculators`, `data access`, `model operations`, `forecasting`) + Arize Phoenix OTel. | Loads full tool catalog upfront; claims *"operational values originate from the underlying tools rather than being generated or inferred by the LLM"* with **no empirical grounding verification**. | `Numerical Grounding Precision (NGP)` metric in `metrics.py` + `RAGMCPRouter` scaling ablation (`rag_router.py`) measuring **60.3%–94.2% schema token savings** across 14/50/100 tools. |
| **Sec. 5 (Conclusion)** | Explicitly lists evaluation of *tool selection, parameter extraction, multi-tool reasoning, grounding, and response quality* as open future work. | Leaving all 5 agentic dimensions as "future work" is a major rejection risk at ICML. | Task 4 converts this open gap into **Section 4.4** with quantitative results, failure-mode taxonomy, and calibrated judge scores. |

---

## 2. Task 2 (Sarika & Ayon): Innovative Tooling Beyond MCP & Modern MLOps

### What's Done
- [x] **Baseline Architecture Audit** of `NYC_Resilience_ICLR_Draft.pdf` identifying tool bloat, payload pollution, uncalibrated imputed grids, and split MLflow/Phoenix observability.
- [x] **MCP Alternatives & Optimizations Survey (2024–2026)** in [Task 2 Report](./docs/Task_2_Innovative_MCP_and_MLOps_Techniques.md) (`RAG-MCP`, `ScaleMCP`, `Dynamic ReAct`, Anthropic Tool Search, constrained `CodeAct`/Programmatic Tool Calling, `FastMCP 3.0`, Progressive Skills, `UTCP`, `A2A`).
- [x] **Modern MLOps Advancements Analysis (2025–2026)** in [Task 2 Report](./docs/Task_2_Innovative_MCP_and_MLOps_Techniques.md) (`MLflow 3.0 LoggedModel` unification, localized spatial drift & shadow promotion, `DuckDB-Spatial`/`PostGIS` feature pipelines, `GeoConformal Prediction`).
- [x] **Working `RAGMCPRouter` Prototype & Scaling Ablation (`eval_harness/rag_router.py`):** Verified BM25 deferred tool retrieval across 20 MCP orchestrator tasks at catalog sizes **14 / 50 / 100**, achieving **60.27% / 88.49% / 94.19% schema token savings** with **1.0000 tool recall@5**.
- [x] **ICML Subsection & Verified BibTeX** drafted in [icml_draft_sections.md](./ayon_icml_contributions/icml_draft_sections.md).

### What Needs To Be Done (Prioritized)
- [ ] **`[P0]` Align with Sarika & Lead Author on Implementation Scope:** Confirm whether Task 2 contributes (a) the `RAG-MCP` / `FastMCP 3.0` ablation + architectural analysis only, or (b) live orchestrator upgrades before ICML submission.
- [ ] **`[P1]` Wire `RAGMCPRouter` / Anthropic `defer_loading` into Live FastMCP Orchestrator:** Benchmark end-to-end Claude Haiku 4.5 accuracy, latency, and cost on live Bedrock calls comparing *Full-Catalog MCP* vs. *Top-k RAG-MCP* (with 50–100 distractor/future extreme-heat tools).
- [ ] **`[P1]` Add Constrained Programmatic Tool Calling Prototype (Optional Differentiator):** Benchmark multi-grid/multi-hour joins (`T3`, `T6`) using a sandboxed Python caller over FastMCP endpoints vs. iterative JSON-RPC turns, verifying zero violations of bounded autonomy.
- [ ] **`[P1]` Unify MLflow & Arize Phoenix Provenance:** Attach `mlflow_run_id`, `spatial_support_version`, and `grid_imputation_status` (`direct` vs. `cluster_imputed` vs. `cross_cluster_fallback`) as OpenTelemetry span attributes on tool calls.
- [ ] **`[P2]` Coordinate MLOps Roadmap with Pablo (Task 1) & Nikki (Task 5):** Align localized spatial drift triggers with Pablo's online/active learning review and `GeoConformal` uncertainty intervals with Nikki's spatial validation.
- [ ] **`[P2]` Replace ArcGIS Pro Export Dependency (Reproducibility):** Document or script an open-source `DuckDB-Spatial` / `GeoPandas` pipeline for the 1-km K-Means grid features to strengthen ICML Section 7 reproducibility.

---

## 3. Task 4 (Sarika & Ayon): Add Evaluations for the Agentic Layer

### What's Done
- [x] **Six-Tier Benchmark Suite (`NYC-Resilience-Bench`) Expanded to 30 Tasks** in `eval_harness/benchmark_tasks.jsonl`:
  - `T1_single_tool` (6 tasks): forecasting, geospatial, data_access methodology, green roof & custom rain garden calculators
  - `T2_multi_tract` (5 tasks): Sec. 4.1 NL $\rightarrow$ `0–3` ordinal JSON (`AND` queries, inverse ordinals, 4-attribute conjunctions, synonym mapping)
  - `T3_multi_tool` (5 tasks): 2–5 hop cross-service joins & topological execution chains
  - `T4_spatial_temporal` (4 tasks): same-day vs. day-ahead horizons, `direct` vs. `imputed` caveat checks, cross-cluster fallback disclosure, GCN vs. Logistic tie-breaker logic
  - `T5_abstention_safety` (5 tasks): 7-day horizon refusal, out-of-NYC refusal, ineligible sensor fabrication stress test, unimplemented live heat-model probe, adversarial cost manipulation
  - `T6_context_scaling` (5 tasks): tool disambiguation & parameter extraction under catalog scaling
- [x] **Deterministic Trace & Grounding Evaluator (`eval_harness/metrics.py`):** Computes Tool $P/R/F_1$, 5-service routing accuracy, hallucinated-tool rate, schema compliance, parameter exact-match, topological dependency order, step efficiency, **Numerical Grounding Precision (NGP)** (including `%` $\leftrightarrow$ decimal checks), **Imputation Caveat Enforcement**, abstention accuracy, Multi-Tract field $F_1$ / ordinal accuracy / IoU, **Failure-Mode Taxonomy** counts, token ratios, Bedrock USD cost estimation, and $p_{50}/p_{95}$ latency.
- [x] **Arize Phoenix OpenInference Span Adapter (`eval_harness/phoenix_adapter.py`):** Normalizes `CHAIN`/`LLM`/`TOOL` spans into `AgentTrace` records.
- [x] **Calibrated Judge & Alignment Module (`eval_harness/judge.py`):** 4-dimension 1–5 rubric (`domain_accuracy`, `completeness`, `imputation_faithfulness`, `stakeholder_clarity`), optional `BedrockJudge`, offline `HeuristicBaselineJudge`, and `compute_cohens_kappa()`.
- [x] **Automated Test Suite (`eval_harness/test_eval_harness.py`):** **8/8 unit tests passing** + verified `--demo` and `rag_router` ablation runs.
- [x] **ICML Section 4.4 & Table Template** drafted in [icml_draft_sections.md](./ayon_icml_contributions/icml_draft_sections.md).

### What Needs To Be Done (Prioritized)
- [ ] **`[P0]` Align Tool & Variable Identifiers with Production Repo:** Update `expected_tools`, `expected_services`, `expected_params`, and `expected_tract_criteria` keys in `benchmark_tasks.jsonl` to match exact FastMCP `@mcp.tool()` decorator names and Multi-Tract schema column names.
- [ ] **`[P0]` Expand `NYC-Resilience-Bench` from 30 to 60–120 Tasks:** Add additional stakeholder prompts from Urban Futures hackathon logs and edge-case flood events (target: 10–20 tasks per tier).
- [ ] **`[P0]` Run Live Evaluation & Export Phoenix Traces:** Execute the benchmark against:
  - Production **Claude Haiku 4.5** MCP orchestrator
  - **Claude Sonnet 4.6** MCP orchestrator (stronger-model Pareto comparison on accuracy vs. latency vs. cost)
  - Section 4.1 **Multi-Tract Query** (**Claude Sonnet 4.6**, `temperature=0.0`)
  - Export OpenTelemetry traces from Arize Phoenix to JSONL and run `python -m eval_harness.run_eval --traces ... --out-json eval_summary.json`.
- [ ] **`[P0]` Run `BedrockJudge` + Human Expert Calibration:** Score live traces with `BedrockJudge` (ideally a stronger/cross-family judge to prevent self-preference bias) and have 2 team members independently score a **25% stratified sample** to report inter-annotator & judge-vs-human **Cohen's $\kappa$** (`compute_cohens_kappa`).
- [ ] **`[P1]` Generate Failure-Mode Breakdown & Error Analysis:** Use `failure_mode_counts` from `metrics.py` to build a quantitative error-analysis figure/table (e.g., param errors vs. missing imputation caveats vs. dependency violations).
- [ ] **`[P1]` Wrap Multi-Tract Query as a FastMCP Tool:** Expose Section 4.1's deterministic NL-to-JSON-to-GeoJSON pipeline as `run_multi_tract_query` inside the `geospatial` MCP service and evaluate end-to-end agentic invocation (resolving Section 5's MCP coverage gap).
- [ ] **`[P1]` Populate ICML Section 4.4 & Table 1:** Replace `[XX.X%]` placeholders in [icml_draft_sections.md](./ayon_icml_contributions/icml_draft_sections.md) with live metrics and add cost-vs-accuracy Pareto plot.

---

## 4. Full Team Context (ICML Pivot)

| Task | Owner(s) | Scope | Cross-Task Link |
|---|---|---|---|
| **Task 1** | Pablo | Literature review: Online & Active Learning for flood model | Feeds into Task 2 incremental/drift-triggered MLOps |
| **Task 2** | **Sarika / Ayon** (+ lead support) | Newer techniques than MCP & modern MLOps advancements | Supplies `T6` ablation & architectural scaling section |
| **Task 3** | Jo | Literature review: Expand Related Works | Can incorporate Task 2's 2024–2026 MCP/CodeAct/MLOps citations |
| **Task 4** | **Sarika / Ayon** (+ lead support) | Add evaluations for the Agentic layer | Evaluates Sec. 4.1 + Sec. 4.3 + Task 2 ablations |
| **Task 5** | Nikki (+ lead support) | Spatial Validation for Flood model | Connects to Task 2 `GeoConformal` uncertainty & `T4` imputation caveats |
