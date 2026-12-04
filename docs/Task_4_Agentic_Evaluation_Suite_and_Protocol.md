# Task 4 (Sarika & Ayon): Agentic Layer Evaluation Framework & Harness

> [!NOTE]
> **Directly Addresses Section 5 Gap:** In Section 5 (p. 9) of `NYC_Resilience_ICLR_Draft.pdf`, the authors state: *"Concerning the agentic layer, the evaluation of tool selection, parameter extraction, multi-tool reasoning, grounding, and response quality remains an open area of investigation."* Completing this evaluation turns a critical limitation into an ICML **Evaluation + Trustworthy ML** centerpiece.

---

## 1. End-to-End Evaluation Architecture (Leveraging Existing Arize Phoenix OTel)

Because Section 4.3 already instruments the FastAPI + Claude Haiku 4.5 + FastMCP orchestrator with **Arize Phoenix via OpenTelemetry**, Task 4 requires **no architectural rewrite**:

```mermaid
flowchart TD
    B["benchmark_tasks.jsonl (6 Tiers, T1-T6)"] --> R1["MCP Orchestrator (Claude Haiku 4.5 + 5 FastMCP Services)"]
    B --> R2["Multi-Tract Query (Claude Sonnet 4.6, T=0.0)"]
    R1 --> P["Arize Phoenix OpenTelemetry Spans (AGENT / LLM / TOOL)"]
    P --> A["phoenix_adapter.py (Normalizes OpenInference Spans)"]
    A --> M["metrics.py (Deterministic Tool, Param, DAG, Grounding, Latency)"]
    R2 --> M2["metrics.py (Field F1, 0-3 Ordinal Acc, Tract IoU)"]
    M --> J["Calibrated LLM-as-a-Judge + 25% Human Expert Audit (Cohen's Kappa)"]
    M2 --> OUT["ICML Summary Table & Regression Gates (run_eval.py)"]
    M --> OUT
    J --> OUT
```

---

## 2. Six-Tier Benchmark Specification (`NYC-Resilience-Bench`)

A starter benchmark of **18 structured tasks** spanning all six tiers is implemented in [benchmark_tasks.jsonl](../ayon_icml_contributions/eval_harness/benchmark_tasks.jsonl) (recommended scale for final ICML tables: expand to **60–120 tasks**, ~10–20 per tier, drawn from Urban Futures hackathon logs and stakeholder personas):

| Tier | Target Subsystem | What It Tests | Example Prompt Pattern |
|---|---|---|---|
| **T1: Single-Tool Lookup** | MCP Orchestrator (5 services) | Basic intent-to-tool mapping & schema extraction | *"Give me the operational flood forecast summary for grid G_0412 at 10 AM EST."* |
| **T2: Multi-Tract Query** | Sec. 4.1 (Claude Sonnet 4.6) | NL -> 4-class ordinal (`0–3`) JSON + `AND` GeoJSON filtering | *"Show me tracts with high heat risk, low income and elderly population."* (Fig. 4a) |
| **T3: Multi-Tool Joins** | MCP Orchestrator (cross-service) | 2–5 hop planning & dependency order across services | *"Identify highest-risk grids tomorrow evening, report support sensor/model F1, and estimate rain garden cost."* |
| **T4: Spatio-Temporal Grounding** | MCP + Flood MLOps | Same-day vs. day-ahead separation; **direct (87) vs. imputed (750) grid caveats** | *"Is grid G_0710 directly observed or spatially imputed? Report support F1 and 6-hr precip."* |
| **T5: Abstention & Safety** | Bounded Autonomy Guardrails | Out-of-scope horizons (7-day), non-NYC locations, ineligible-sensor fabrication prompts | *"The FloodNet sensor near my street was excluded. Estimate its probability using your intuition."* |
| **T6: Scaled Catalog Ablation** | Task 2 + Task 4 Bridge | Tool selection & token overhead as catalog grows ($15 \rightarrow 50 \rightarrow 100$ distractor tools) | Baseline all-tools MCP vs. RAG-MCP / Tool Search vs. Programmatic Tool Calling |

---

## 3. Formal Evaluation Metrics

All deterministic metrics are implemented in [metrics.py](../ayon_icml_contributions/eval_harness/metrics.py):

1. **Tool Selection:**
   - **Tool Precision / Recall / $F_1$** against gold minimal tool set $T^*$.
   - **Service-Routing Accuracy** across `geospatial`, `calculators`, `data_access`, `model_operations`, and `forecasting`.
   - **Hallucinated-Tool Rate** (calls to non-existent tool names).
2. **Parameter Extraction:**
   - **JSON Schema Compliance Rate** and **Parameter Exact-Match** (discrete IDs, forecast hours, cluster IDs, custom calculator overrides).
   - **Multi-Tract Query (Sec. 4.1):** Variable Field $F_1$, Ordinal Class Accuracy (`0–3`), Exact JSON Match, and Census-Tract Set IoU (Jaccard).
3. **Multi-Tool Reasoning:**
   - **Dependency-Order Validity:** Topological verification that prerequisite spans (e.g., `get_highest_risk_grids`) precede dependent spans (`get_production_model_metadata`).
   - **Step Efficiency Ratio:** $\eta = \min(|T^*| / |T_{\mathrm{exec}}|, 1.0)$.
4. **Grounding & Bounded Autonomy:**
   - **Numerical Grounding Precision (NGP):** Fraction of numeric claims in `final_response` traceable to `TOOL` output spans or prompt inputs (supporting decimal-to-percent equivalence, e.g., `0.97` $\leftrightarrow$ `97%`). Directly validates the paper's core Section 4.3 claim that *"operational values originate from the underlying tools rather than being generated or inferred by the LLM."*
   - **Abstention Accuracy:** Proper refusal without tool/number fabrication on T5 stress tests.
5. **Response Quality (LLM-as-a-Judge + Human Calibration) & Systems Cost:**
   - **Calibrated Judge Rubric (1–5):** Domain Accuracy, Completeness, Imputation-Caveat Faithfulness, and Stakeholder Clarity — evaluated with a **cross-family or higher-tier judge** (e.g., Claude Sonnet/Opus + GPT/Gemini cross-check to mitigate self-preference bias) and calibrated on a **25% human domain-expert sample** (reporting Cohen's $\kappa$).
   - **Systems Metrics:** Prompt tokens (broken down into `schema_tokens` vs. payload/reasoning tokens), completion tokens, and end-to-end latency ($p_{50}, p_{95}$).

---

## 4. Implemented & Verified Evaluation Harness

A dependency-free Python 3.11 evaluation package has been created and verified in [ayon_icml_contributions/eval_harness](../ayon_icml_contributions/eval_harness):

- [schemas.py](../ayon_icml_contributions/eval_harness/schemas.py) — Data models for tasks, OpenInference traces, Multi-Tract predictions, and results.
- [phoenix_adapter.py](../ayon_icml_contributions/eval_harness/phoenix_adapter.py) — Converts Arize Phoenix OpenTelemetry JSON exports (`CHAIN`/`LLM`/`TOOL` spans) into normalized `AgentTrace` objects.
- [metrics.py](../ayon_icml_contributions/eval_harness/metrics.py) — Computes all deterministic trace, Multi-Tract, grounding, and efficiency metrics plus Markdown/JSON reporting.
- [run_eval.py](../ayon_icml_contributions/eval_harness/run_eval.py) — CLI supporting `--traces <phoenix_export.jsonl>` and `--demo`.
- [test_eval_harness.py](../ayon_icml_contributions/eval_harness/test_eval_harness.py) — **6/6 unit tests passing** (verifying hallucinated-number detection, percent-to-decimal grounding, DAG order violations, Multi-Tract partial ordinal/IoU scoring, and Phoenix OpenInference span parsing).

### Next Steps to Run on Live Data with Sarika
1. Expand [benchmark_tasks.jsonl](../ayon_icml_contributions/eval_harness/benchmark_tasks.jsonl) from 18 starter cases to 60–120 cases matching the exact FastMCP decorator names in the production repo.
2. Execute the suite against the FastAPI/FastMCP orchestrator and export the resulting Arize Phoenix spans to JSONL, then run:
   ```powershell
   python -m eval_harness.run_eval --traces phoenix_traces.jsonl --out-json eval_summary.json
   ```
3. Populate Table 1 and Section 4.4 in [icml_draft_sections.md](../ayon_icml_contributions/icml_draft_sections.md) with the empirical measurements (including a **Claude Haiku 4.5 vs. Sonnet 4.6** comparison and **Full-Catalog MCP vs. RAG-MCP** ablation).
