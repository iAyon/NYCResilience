# Task 2 (Sarika & Ayon): Innovative Tooling Beyond Standard MCP & Modern MLOps Advancements

> [!IMPORTANT]
> **ICML Framing Goal:** Upgrading the architecture in `NYC_Resilience_ICLR_Draft.pdf` from an operational ICLR system description into a **Machine Learning Systems + Trustworthy ML + Application-Driven ML** contribution for ICML by addressing MCP scaling bottlenecks and unifying spatial MLOps with AgentOps.

---

## 1. Current Baseline in the ICLR Draft

From Sections 4.1–4.3 and Appendix A.1–A.2 of `NYC_Resilience_ICLR_Draft.pdf`, the system currently runs:

| Layer | Current Implementation | Observed Bottleneck / ICML Opportunity |
|---|---|---|
| **Multi-Tract Query (Sec. 4.1)** | Claude Sonnet 4.6 (`temp=0.0`) on Amazon Bedrock -> 4-class (`0–3`) JSON -> deterministic `AND` GeoJSON filter | Not yet exposed via MCP; static prompt embeds full variable schema (141 Census + urban + NRI variables). |
| **Agentic Tooling (Sec. 4.3)** | FastAPI + Claude Haiku 4.5 (Bedrock Converse API) + **FastMCP** across 5 servers (`geospatial`, `calculators`, `data access`, `model operations`, `forecasting`) | Loads **full tool catalog upfront**; sequential JSON-RPC round-trips dump raw grid arrays into context; struggles as heat/tract tools scale. |
| **Observability (Sec. 4.3)** | **Arize Phoenix** via OpenTelemetry | Traces LLM/tool spans locally, but is disconnected from MLflow model lineage and lacks automated continuous evaluation gates. |
| **Flood MLOps (Sec. 4.2.2, Table A2)** | Weekly full retrain on historical (Oct 2020+) + FloodNet/MRMS; binary eligibility (`P >= 0.25, R >= 0.30`); `K=5` K-Means support; MLflow run tracking; ArcGIS Pro offline features | 750/837 grids (89.6%) are spatially imputed with **point predictions only** (no calibrated spatial uncertainty); blind weekly full-retrain without localized drift triggers; manual ArcGIS Pro preprocessing. |

---

## 2. Are There Newer, More Efficient Techniques Than Standard MCP Tooling?

Yes. Standard JSON-RPC MCP suffers from two documented bottlenecks as applications grow past ~20 tools: **(1) Prompt/Schema Bloat ("Context Rot")**, where injecting all schemas degrades selection accuracy, and **(2) Multi-Turn Payload Pollution**, where iterative tool calls shuttle large intermediate JSON payloads through the LLM context.

### Comparative Evaluation for NYC Resilience

| Technique (2024–2026) | Core Mechanism | Measured Efficiency / Accuracy Gain | Fit for NYC Resilience Bounded Autonomy | Recommendation |
|---|---|---|---|---|
| **Retrieval-Augmented / Deferred Tool Loading** (`RAG-MCP`, `ScaleMCP`, `Dynamic ReAct`, Anthropic Tool Search) | Index MCP schemas externally or expose `search_tools` / `defer_loading: true`; load only top-$k$ tools per query | **>50% token cut & 3x selection accuracy** at scale (`RAG-MCP`); **96.4% baseline token drop** across 74 tools (`DynamicMCP`); **~85% initial token cut** (Anthropic Tool Search) | **Excellent** — preserves FastMCP servers and deterministic boundaries while scaling to 141-variable Multi-Tract Query & extreme heat | **Adopt Now (Primary)** |
| **Constrained Programmatic Tool Calling / CodeAct** (`CodeAct`, ICML 2024; Anthropic Programmatic Tool Calling) | LLM writes a single sandboxed Python script that loops/joins/aggregates MCP tool outputs before returning a summary | Eliminates multi-turn LLM round-trips; **up to +20% task success** on multi-step tool workflows (`CodeAct`) | **High (if constrained)** — must restrict execution to pre-validated FastMCP endpoints inside a read-only sandbox so LLM cannot invent scientific formulas | **Adopt for Multi-Grid Joins** |
| **FastMCP 3.0 Architecture** (Providers, `ToolTransform`, Middleware) | Upgrade from ad-hoc 2.x decorators to composable Providers (filesystem/OpenAPI/mounted), deferred `ToolTransform` pipelines, and MCP Middleware | Clean schema minification/namespacing without rewriting underlying scientific Python functions | **Excellent** — drops directly into existing FastMCP stack with zero protocol rewrite | **Adopt Now (Upgrade)** |
| **Progressive Skills / CLI-First Exposure** | Load Markdown domain methodologies & reference docs on-demand via filesystem/resources instead of active JSON tool schemas | Removes static `data_access` methodology tools from the active function-calling schema budget | **High** for reference methodologies (NRI/urban feature docs currently in `data access` MCP) | **Adopt for Docs/Methodologies** |
| **UTCP (Universal Tool Call Protocol)** | Minimalist, stateless HTTP/REST tool-calling layer skipping MCP's stateful JSON-RPC handshakes | Slightly lower wire overhead for simple REST microservices | **Low** — loses FastMCP middleware, session context, and unified OTel tracing ecosystem for negligible gain | **Skip (Discuss in Related Work)** |
| **A2A (Agent-to-Agent Protocol)** | Asynchronous peer-to-peer delegation among stateful autonomous agents | Ideal when external systems run independent reasoning loops | **Low now / High future** — conflicts with Sec. 2's centralized *bounded autonomy*; useful only for future federation with external NWS/NYC emergency agents | **Defer to Future Work** |

```mermaid
flowchart LR
    Q["Stakeholder Query"] --> R["Semantic Tool Router / RAG-MCP (Top-k Schemas)"]
    R --> O["Claude Haiku 4.5 Orchestrator (Bedrock Converse)"]
    O -->|"Simple Lookup"| D["Direct FastMCP 3.0 Call"]
    O -->|"Multi-Grid / Multi-Hour Join"| P["Sandboxed Programmatic Tool Calling (Python Loop over FastMCP)"]
    D --> S["5 FastMCP Services + Multi-Tract Service"]
    P --> S
    S --> G["Deterministic Outputs -> Synthesized Grounded Response"]
```

---

## 3. New Advancements in MLOps Implementations (2025–2026)

To elevate Section 4.2.2 and Appendix A.2 for ICML reviewers, four recent MLOps shifts directly solve limitations in the current NYC Resilience pipeline:

1. **Unified MLOps + AgentOps (`MLflow 3.0 LoggedModel` + Prompt Registry + OTel Lineage):**
   - *Gap:* Currently, MLflow logs weekly flood metrics (Table A2) in isolation from Arize Phoenix LLM traces.
   - *Advancement:* MLflow 3.0 centers tracking around a unified `LoggedModel` entity linking classical models, versioned system prompts (e.g., the Multi-Tract Query prompt), OpenTelemetry spans, and automated GenAI scorers. Recording the weekly `spatial_support_version` inside every Phoenix/MLflow trace provides end-to-end **data-to-model-to-agent provenance**.
2. **Localized Spatial Drift Detection & Shadow/Canary Promotion:**
   - *Gap:* The weekly pipeline blindly retrains all 445 FloodNet sensors on Oct 2020–present records and switches eligibility via fixed thresholds (`P >= 0.25, R >= 0.30`).
   - *Advancement:* Apply **localized spatial covariate/concept drift monitoring** (comparing HRRR forecast vs. MRMS radar residuals and sensor-level error distributions per K-Means cluster) to trigger targeted retraining, paired with automated **data contracts** (schema/freshness/missingness gates) and **shadow evaluation** before promoting a new weekly spatial-support registry. *(Pairs naturally with Pablo's Task 1 on Online/Active Learning.)*
3. **Open-Source Geospatial Feature Pipelines (Replacing Manual ArcGIS Pro Steps):**
   - *Gap:* Appendix A.1 relies on manual/proprietary ArcGIS Pro aggregation for physical/urban traits and 1-km K-Means grid features.
   - *Advancement:* Replace offline ArcGIS Pro steps with reproducible, versioned **DuckDB-Spatial / PostGIS + H3/S2 spatial indexing** backed by Parquet/Iceberg lakehouse tables—enabling ICML artifacts/code reproducibility and automated updates when NYC Open Data building footprints change.
4. **Spatial Uncertainty Quantification via GeoConformal Prediction (`GeoCP`):**
   - *Gap:* In Table A2, **750 of 837 operational grids (89.6%)** are spatially imputed from cluster support sensors, yet the dashboard/agent outputs deterministic point probabilities (e.g., `0.97` in Fig. 7).
   - *Advancement:* Wrapping GCN/Logistic outputs in **GeoConformal Prediction** yields distribution-free prediction intervals calibrated for spatial autocorrelation and sensor-to-grid imputation distance—allowing the agentic layer to communicate calibrated confidence bounds rather than overconfident point estimates.

---

## 4. Concrete ICML Action Plan for Task 2

- **Quick Wins for ICML Submission (High Impact, Low Refactor):**
  1. Run a controlled **Task 4 + Task 2 ablation** comparing *Baseline All-Tools MCP* vs. *Deferred/RAG-MCP Tool Discovery* (and optionally *Programmatic Tool Calling* on multi-grid queries) to report concrete **token savings (%) and selection accuracy gains** in the ICML paper.
  2. Link the weekly MLflow run/registry ID into Arize Phoenix span attributes so every agent trace is tied to exact flood-model versions.
  3. Add the ready-to-use subsection & verified BibTeX from [icml_draft_sections.md](../ayon_icml_contributions/icml_draft_sections.md) comparing MCP vs. RAG-MCP, CodeAct, UTCP, and A2A under bounded autonomy.
