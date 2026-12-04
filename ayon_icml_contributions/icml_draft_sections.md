# ICML Paper Extension Drafts (Ayon & Sarika — Tasks 2 & 4)

> **Usage Note:** These sections are drafted to integrate directly into the ICLR-to-ICML revision of *Modular Tooling and Adaptive Spatial MLOps: An MCP-Enabled Agentic Delivery of Natural Hazards Insights and Predictions to Multidisciplinary Stakeholders*. Where experimental results depend on executing `eval_harness` against live Bedrock/Phoenix traces (`NYC-Resilience-Bench`), placeholders (`[XX.X%]`) mark empirical values to be populated from Ayon/Sarika's live evaluation run.

---

## 1. Proposed Section 4.4: Evaluation of the Agentic and Natural-Language Layers (Task 4)

```latex
\subsection{Evaluation of the Agentic and Natural-Language Layers}
\label{sec:agentic_eval}

To empirically validate the bounded-autonomy design of the NYC Resilience Application, we evaluate both LLM-mediated subsystems: (i) the natural-language \emph{Multi-Tract Query} translator (Section~\ref{sec:multi_tract}; Claude Sonnet~4.6, $T{=}0.0$) and (ii) the \emph{MCP Agentic Orchestrator} (Section~\ref{sec:mcp_orchestration}; Claude Haiku~4.5 over five FastMCP services instrumented via Arize Phoenix OpenTelemetry traces).

\paragraph{Benchmark Suite (\textsc{NYC-Resilience-Bench}).}
We construct a stratified benchmark of $N$ stakeholder queries grounded in the Urban Futures hackathon workflows and operational flood-forecasting APIs across eight tiers:
(\textbf{T1}) single-tool lookup and schema extraction;
(\textbf{T2}) multi-tract natural-language-to-JSON translation across the four-class ordinal schema ($0$--$3$) with \texttt{AND} composition (including \texttt{OR}/negation boundary probes);
(\textbf{T3}) multi-hop cross-service reasoning (2--5 sequential calls across \texttt{forecasting}, \texttt{geospatial}, \texttt{model\_operations}, \texttt{data\_access}, and \texttt{calculators});
(\textbf{T4}) spatio-temporal grounding (distinguishing same-day vs.\ day-ahead horizons, direct vs.\ spatially imputed grids, and $\pm$24-hour vs.\ hourly model evaluation windows);
(\textbf{T5}) out-of-scope and bounded-autonomy stress tests (unsupported 7-day horizons, non-NYC locations, or LLM-fabricated estimates);
(\textbf{T6}) tool-catalog scaling ablations ($14 \rightarrow 50 \rightarrow 100$ tools with distractor schemas);
(\textbf{T7}) transient tool-fault recovery and graceful outage disclosure; and
(\textbf{T8}) multi-turn conversational coreference and context grounding.

\paragraph{Evaluation Metrics.}
Following recent MCP evaluation protocols \citep{wang2025mcpbench,guo2025mcpagentbench} and Arize Phoenix OpenInference trace auditing, we compute deterministic trace-level metrics paired with calibrated LLM-as-a-Judge scoring:
\begin{enumerate}
    \item \textbf{Tool Selection:} Tool-set $F_1$ against minimal gold tool sets $T^*$, five-service routing accuracy, and hallucinated-tool rate.
    \item \textbf{Parameter Extraction:} JSON schema compliance rate and argument exact-match accuracy (for grid identifiers, forecast hours, cluster IDs, and Multi-Tract $0$--$3$ ordinal levels, plus Census-tract IoU).
    \item \textbf{Multi-Tool Reasoning:} Dependency-order validity (verifying prerequisite calls precede dependent calls in the OpenTelemetry span sequence), step-efficiency ratio $\eta = \min(|T^*|/|T_{\mathrm{exec}}|, 1.0)$, and end-to-end task success.
    \item \textbf{Grounding \& Bounded Autonomy:} \emph{Numerical Grounding Precision} (NGP), defined as the fraction of numeric claims in the synthesized response that appear verbatim (or via verified percentage/unit conversion) in the corresponding \texttt{TOOL} output spans or user prompt, alongside \emph{Abstention Accuracy} on T5 impossible tasks and imputation-caveat faithfulness on the 750 spatially imputed grids.
    \item \textbf{Response Quality \& Systems Efficiency:} Expert-calibrated LLM-as-a-Judge scores (1--5 rubric on domain accuracy, completeness, and stakeholder clarity; validated on a 25\% human-annotated subset via Cohen's $\kappa$), end-to-end latency ($p_{50}, p_{95}$), and prompt/schema token overhead.
\end{enumerate}

% Auto-generated via: python -m eval_harness.run_eval --traces <file> --out-latex eval_table.tex
\begin{table}[t]
\centering
\caption{Agentic evaluation across \textsc{NYC-Resilience-Bench} tiers (Claude Haiku~4.5 orchestrator; Claude Sonnet~4.6 for T2 Multi-Tract Query).}
\label{tab:agentic_eval}
\small
\begin{tabular}{lcccccc}
\toprule
\textbf{Tier} & \textbf{Task Succ.} & \textbf{Tool $F_1$} & \textbf{Param Acc.} & \textbf{Dep.\ Order} & \textbf{Grounding (NGP)} & \textbf{Latency $p_{50}$ (ms)} \\
\midrule
T1: Single-Tool Lookup       & [XX.X\%] & [0.XX] & [XX.X\%] & ---      & [XX.X\%] & [XXX] \\
T2: Multi-Tract Query        & [XX.X\%] & [0.XX] & [XX.X\%] & ---      & ---      & [XXX] \\
T3: Multi-Tool Cross-Service & [XX.X\%] & [0.XX] & [XX.X\%] & [XX.X\%] & [XX.X\%] & [XXX] \\
T4: Spatio-Temporal Grounding& [XX.X\%] & [0.XX] & [XX.X\%] & [XX.X\%] & [XX.X\%] & [XXX] \\
T5: Out-of-Scope Abstention  & [XX.X\%] & ---    & ---      & ---      & [XX.X\%] & [XXX] \\
T6: Scaled Catalog Ablation  & [XX.X\%] & [0.XX] & [XX.X\%] & [XX.X\%] & [XX.X\%] & [XXX] \\
T7: Fault Recovery           & [XX.X\%] & [0.XX] & [XX.X\%] & ---      & [XX.X\%] & [XXX] \\
T8: Multi-Turn Context       & [XX.X\%] & [0.XX] & [XX.X\%] & [XX.X\%] & [XX.X\%] & [XXX] \\
\bottomrule
\end{tabular}
\end{table}
```

---

## 2. Proposed Subsection: Architectural Scaling & Emerging Tooling/MLOps Trade-offs (Task 2)

```latex
\subsection{Scaling Beyond Static MCP and Weekly Batch MLOps}
\label{sec:innovations}

While FastMCP and weekly MLflow retraining provide a clean operational baseline for five services and 837 flood-analysis grids, scaling to additional hazards (e.g., extreme heat) and integrating the 141-variable Multi-Tract Query exposes two architectural bottlenecks:

\paragraph{Tool-Catalog Bloat and Multi-Turn Payload Overhead.}
Injecting every MCP JSON schema into the orchestrator prompt degrades tool-selection precision and inflates latency as tool counts grow \citep{gan2025ragmcp,lumer2025scalemcp}. Rather than replacing MCP with lighter stateless protocols (e.g., UTCP) or decentralized peer-agent protocols (e.g., A2A)---which would forfeit FastMCP's unified OpenTelemetry instrumentation or weaken our bounded-autonomy guarantee---two backward-compatible upgrades directly address scaling:
(1) \emph{Retrieval-Augmented / Deferred Tool Discovery} (\textsc{RAG-MCP} \citep{gan2025ragmcp}, Dynamic ReAct \citep{gaurav2025dynamicreact}, and FastMCP~3.0 \texttt{ToolTransform}/provider namespaces), which retrieve only the top-$k$ relevant schemas per query; and
(2) \emph{Constrained Programmatic Tool Calling} \citep{wang2024codeact}, where the LLM emits sandboxed Python glue code invoking pre-validated MCP endpoints for multi-grid filtering and aggregation without polluting the context window with raw GeoJSON arrays.

\paragraph{Unified AgentOps and Uncertainty-Aware Spatial MLOps.}
Current monitoring separates weekly flood-model governance (MLflow) from LLM trace auditing (Arize Phoenix). Adopting unified model-centric lineage (e.g., MLflow~3.0 \texttt{LoggedModel} tracking alongside OpenInference spans) links every agentic response directly to the weekly flood-model version and spatial support registry that produced it. Furthermore, replacing blind weekly full-retrains and deterministic point outputs with localized spatial drift detection, open-source spatial feature pipelines (PostGIS/DuckDB-Spatial replacing manual ArcGIS Pro exports), and spatial conformal prediction provides statistically calibrated uncertainty bounds—critical for the 750 operational grids (89.6\%) relying on spatial cluster imputation.
```

---

## 3. Verified BibTeX Entries (2024–2026)

```bibtex
@inproceedings{wang2024codeact,
  title     = {Executable Code Actions Elicit Better {LLM} Agents},
  author    = {Wang, Xingyao and Chen, Yangyi and Yuan, Lifan and Zhang, Yizhe and Li, Yunzhu and Peng, Hao and Ji, Heng},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning (ICML)},
  year      = {2024},
  url       = {https://arxiv.org/abs/2402.01030}
}

@article{gan2025ragmcp,
  title   = {{RAG-MCP}: Mitigating Prompt Bloat in {LLM} Tool Selection via Retrieval-Augmented Generation},
  author  = {Gan, Tiantian and Sun, Qiyao},
  journal = {arXiv preprint arXiv:2505.03275},
  year    = {2025}
}

@article{lumer2025scalemcp,
  title   = {{ScaleMCP}: Dynamic and Auto-Synchronizing Model Context Protocol Tools for {LLM} Agents},
  author  = {Lumer, Elias and Gulati, Anmol and Subbiah, Vamse Kumar and Basavaraju, Pradeep Honaganahalli and Burke, James A.},
  journal = {arXiv preprint arXiv:2505.06416},
  year    = {2025}
}

@article{gaurav2025dynamicreact,
  title   = {Dynamic {ReAct}: Scalable Tool Selection for Large-Scale {MCP} Environments},
  author  = {Gaurav, Nishant and Akarsh, Adit and Ranjan, Ankit and Bajaj, Manoj},
  journal = {arXiv preprint arXiv:2509.20386},
  year    = {2025}
}

@article{wang2025mcpbench,
  title   = {{MCP-Bench}: Benchmarking Tool-Using {LLM} Agents with Complex Real-World Tasks via {MCP} Servers},
  author  = {Wang, Zhenting and Chang, Qi and Patel, Hemani and Biju, Shashank and Wu, Cheng-En and Liu, Quan and Ding, Aolin and Rezazadeh, Alireza and Shah, Ankit and Bao, Yujia and Siow, Eugene},
  journal = {arXiv preprint arXiv:2508.20453},
  year    = {2025}
}

@article{guo2025mcpagentbench,
  title   = {{MCP-AgentBench}: Evaluating Real-World Language Agent Performance with {MCP}-Mediated Tools},
  author  = {Guo, Zikang and Xu, Benfeng and Zhu, Chiwei and Hong, Wentao and Wang, Xiaorui and Mao, Zhendong},
  journal = {arXiv preprint arXiv:2509.09734},
  year    = {2025}
}

@article{liu2025mcpagentbench,
  title   = {{MCPAgentBench}: A Real-world Task Benchmark for Evaluating {LLM} Agent {MCP} Tool Use},
  author  = {Liu, Zixiang and Liu, Wenrui and Dai, Elsie and Yu, Wen-Han and Yu, Lei and Yang, Tong and Han, Jin-Jun and Gao, Hong},
  journal = {arXiv preprint arXiv:2512.24565},
  year    = {2025}
}
```
