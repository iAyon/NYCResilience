# NYCResilience — ICML Task Tracker (Ayon & Sarika)

**Goal:** Strengthen the NYC Resilience Application paper for **ICML** (targeting *Machine Learning Systems*, *Application-Driven Machine Learning*, *General Machine Learning*, *Deep Learning*, *Trustworthy Machine Learning*, and *Evaluation* — 6 of 10 ICML subject areas).

---

## Task 2 (Sarika & Ayon): Innovative Techniques Beyond Standard MCP & Modern MLOps

> *Prompt scope:* Are there newer, more efficient techniques than MCP tooling that has come into use recently? Are there new advancements in MLOps implementations?

### What's Done
- [x] **Baseline Architecture Audit** of `NYC_Resilience_ICLR_Draft.pdf` (Sections 4.1, 4.2, 4.3, Appendix A.1–A.2), identifying concrete scaling bottlenecks: full-catalog FastMCP schema injection, multi-turn GeoJSON payload bloat, uncalibrated point predictions on 750/837 (89.6%) spatially imputed grids, disconnected MLflow vs. Arize Phoenix lineage, and offline ArcGIS Pro preprocessing.
- [x] **MCP Alternatives & Optimizations Literature Survey (2024–2026)** in [Task 2 Report](./docs/Task_2_Innovative_MCP_and_MLOps_Techniques.md):
  - Retrieval-augmented / deferred tool loading (`RAG-MCP`, `ScaleMCP`, `Dynamic ReAct`, Anthropic Tool Search)
  - Constrained Programmatic Tool Calling (`CodeAct`, ICML 2024; Anthropic Programmatic Tool Calling)
  - `FastMCP 3.0` (`Providers`, `ToolTransform`, `Middleware`)
  - Progressive Skills / CLI-first exposure vs. `UTCP` vs. `A2A` (Agent-to-Agent Protocol)
- [x] **Modern MLOps Advancements Analysis (2025–2026)** in [Task 2 Report](./docs/Task_2_Innovative_MCP_and_MLOps_Techniques.md):
  - `MLflow 3.0` (`LoggedModel` ontology unifying classical flood models, Prompt Registry, OTel spans, and GenAI scorers)
  - Localized spatial covariate/concept drift detection & shadow/canary promotion
  - Open-source spatial feature pipelines (`DuckDB-Spatial` / `PostGIS` + `H3`/`S2`) replacing manual ArcGIS Pro steps
  - Spatial uncertainty quantification (`GeoConformal Prediction`) for imputed 1-km grids
- [x] **ICML-Ready Subsection & Verified BibTeX** drafted in [icml_draft_sections.md](./ayon_icml_contributions/icml_draft_sections.md).

### What Needs To Be Done
- [ ] **Align with Sarika & Lead Author on Scope:** Decide whether Task 2 stays a rigorous architectural comparison + future roadmap in the ICML paper, or includes a live prototype ablation in the codebase.
- [ ] **Run Optional MCP Scaling Ablation (Recommended for ICML Systems Track):** Prototype deferred / `RAG-MCP` tool routing (or constrained Programmatic Tool Calling for multi-grid joins) on top of the 5 FastMCP servers and measure prompt-token reduction and tool-selection accuracy at 15 / 50 / 100 tools (Tier `T6_context_scaling`).
- [ ] **Wire Model-Version Provenance into Phoenix Spans:** Log the weekly MLflow `spatial_support_version` ID as an OpenTelemetry span attribute on FastMCP `forecasting` / `model_operations` calls.
- [ ] **Sync MLOps Recommendations with Pablo & Nikki:** Coordinate spatial drift triggers with Pablo (Task 1: Online/Active Learning) and GeoConformal uncertainty intervals with Nikki (Task 5: Spatial Validation).

---

## Task 4 (Sarika & Ayon): Add Evaluations for the Agentic Layer

> *Prompt scope / Section 5 gap:* Evaluate tool selection, parameter extraction, multi-tool reasoning, grounding, and response quality across the agentic interface (and Multi-Tract Query).

### What's Done
- [x] **Six-Tier Evaluation Protocol (`NYC-Resilience-Bench`) Designed** in [Task 4 Report](./docs/Task_4_Agentic_Evaluation_Suite_and_Protocol.md):
  - `T1_single_tool` (single-tool lookup across the 5 FastMCP services)
  - `T2_multi_tract` (Section 4.1 Claude Sonnet 4.6 NL $\rightarrow$ `0–3` ordinal JSON + `AND` tract filtering)
  - `T3_multi_tool` (2–5 hop cross-service trajectories & dependency chains)
  - `T4_spatial_temporal` (same-day vs. day-ahead horizons; direct vs. imputed grid caveats)
  - `T5_abstention_safety` (out-of-scope horizons, non-NYC locations, bounded-autonomy stress tests)
  - `T6_context_scaling` (tool-catalog bloat ablations)
- [x] **Deterministic Evaluation Harness Built & Verified** (`ayon_icml_contributions/eval_harness/`):
  - `schemas.py` & `phoenix_adapter.py` (parses Arize Phoenix / OpenInference `CHAIN`/`LLM`/`TOOL` spans)
  - `metrics.py` (Tool $P/R/F_1$, 5-service routing accuracy, hallucinated-tool rate, JSON schema & parameter match, topological dependency order, step efficiency, Numerical Grounding Precision with `%` $\leftrightarrow$ decimal handling, abstention accuracy, Multi-Tract field $F_1$ / `0–3` ordinal accuracy / Census-tract IoU, token & $p_{50}/p_{95}$ latency stats)
  - `benchmark_tasks.jsonl` (18 starter benchmark prompts grounded in the paper's tools & Fig. 4 / Fig. 7 examples)
  - `run_eval.py` (`--demo` and `--traces` CLI) & `test_eval_harness.py` (**6/6 unit tests passing**; `--demo` verified)
- [x] **ICML Section 4.4 & Table Template Drafted** in [icml_draft_sections.md](./ayon_icml_contributions/icml_draft_sections.md).

### What Needs To Be Done
- [ ] **Map Exact Production Tool Names:** Update `expected_tools`, `expected_services`, and `expected_params` in `benchmark_tasks.jsonl` to match the exact `@mcp.tool()` function names and parameter schemas in the live FastMCP codebase.
- [ ] **Expand Benchmark Dataset (`18 -> 60–120` Tasks):** Add ~10–20 curated prompts per tier (incorporating real Urban Futures hackathon user queries and Multi-Tract edge cases).
- [ ] **Execute Live Runs & Export Arize Phoenix Traces:** Run `NYC-Resilience-Bench` against:
  - Production **Claude Haiku 4.5** MCP orchestrator (and compare against **Claude Sonnet 4.6** as a stronger-model baseline)
  - Section 4.1 **Multi-Tract Query** (**Claude Sonnet 4.6**, `temperature=0.0`)
  - Export OpenTelemetry traces from Arize Phoenix and run `python -m eval_harness.run_eval --traces ...`.
- [ ] **Add LLM-as-a-Judge + Human Calibration:** Score response quality (domain accuracy, completeness, stakeholder clarity, imputation-caveat faithfulness) on a 1–5 rubric using a decoupled judge model, and validate on a ~25% human-annotated subset (reporting Cohen's $\kappa$).
- [ ] **Populate ICML Table 1 & Section 4.4:** Replace `[XX.X%]` placeholders in [icml_draft_sections.md](./ayon_icml_contributions/icml_draft_sections.md) with empirical results and failure-mode error analysis.

---

## Full Team Task Context (ICML Pivot)

| Task | Owner(s) | Scope | Interface with Ayon/Sarika |
|---|---|---|---|
| **Task 1** | Pablo | Literature review: Online & Active Learning for flood model | Connects to Task 2 spatial drift / incremental MLOps |
| **Task 2** | **Sarika / Ayon** (+ lead support) | Newer techniques than MCP & modern MLOps advancements | Provides T6 ablation & architectural framing |
| **Task 3** | Jo | Literature review: Expand Related Works with published works | Can incorporate Task 2's 2024–2026 MCP/CodeAct/MLOps citations |
| **Task 4** | **Sarika / Ayon** (+ lead support) | Add evaluations for the Agentic layer | Evaluates Sec. 4.1 + Sec. 4.3 + Task 2 scaling ablations |
| **Task 5** | Nikki (+ lead support) | Spatial Validation for Flood model | Connects to Task 2 GeoConformal uncertainty & imputed grid caveats |
