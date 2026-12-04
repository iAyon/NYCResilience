# NYCResilience — ICML Prep (Tasks 2 & 4: Ayon & Sarika)

Working repository for transitioning the **NYC Resilience Application** (*Modular Tooling and Adaptive Spatial MLOps: An MCP-Enabled Agentic Delivery of Natural Hazards Insights and Predictions to Multidisciplinary Stakeholders*) from the ICLR draft to an **ICML** submission.

## Quick Links
- **[Detailed Task Tracker & Paper Audit (Done vs. To-Do)](./TASKS.md)**
- **[Task 2 Report — Innovative Tooling Beyond MCP & Modern MLOps](./docs/Task_2_Innovative_MCP_and_MLOps_Techniques.md)**
- **[Task 4 Report — Agentic Evaluation Framework & Protocol](./docs/Task_4_Agentic_Evaluation_Suite_and_Protocol.md)**
- **[ICML Paper Draft Sections & Verified BibTeX](./ayon_icml_contributions/icml_draft_sections.md)**
- **[FastMCP Provenance & Imputation Middleware Blueprint](./ayon_icml_contributions/fastmcp_middleware_blueprint.py)**
- **[Agentic Evaluation Harness](./ayon_icml_contributions/eval_harness/)**

## Repository Structure

```text
NYCResilience/
├── .github/workflows/eval_tests.yml          # CI running tests, 38-task demo & ablations
├── README.md
├── TASKS.md                                  # Thorough paper audit + prioritized Done/To-Do list
├── docs/
│   ├── Task_2_Innovative_MCP_and_MLOps_Techniques.md
│   └── Task_4_Agentic_Evaluation_Suite_and_Protocol.md
└── ayon_icml_contributions/
    ├── icml_draft_sections.md                # LaTeX Section 4.4, Sec 2/4 trade-offs, BibTeX
    ├── fastmcp_middleware_blueprint.py       # OTel provenance + 24h/hourly & imputation tagger
    └── eval_harness/                         # Dependency-free Python 3.11+ eval & ablation suite
        ├── __init__.py
        ├── schemas.py                        # Trace, task, Multi-Tract, recovery & result dataclasses
        ├── phoenix_adapter.py                # Arize Phoenix / OpenInference JSON trace adapter
        ├── metrics.py                        # Tool F1, DAG order, NGP, caveats, recovery, LaTeX/MD
        ├── judge.py                          # 4-dim LLM-as-a-Judge (Bedrock + offline) & Cohen's kappa
        ├── calibration.py                    # 25% stratified CSV sampler & Judge-vs-Human alignment
        ├── rag_router.py                     # BM25 RAG-MCP router & 14/50/100-tool scaling ablation
        ├── programmatic_ablation.py          # AST-sandboxed CodeAct vs Iterative MCP ablation
        ├── live_runner_template.py           # FastAPI / Multi-Tract HTTP replay template
        ├── benchmark_tasks.jsonl             # 38 curated tasks across Tiers T1–T8
        ├── run_eval.py                       # CLI runner (--demo, --traces, --out-latex, --export-calibration-csv)
        └── test_eval_harness.py              # Unit tests (11/11 passing)
```

## Running the Evaluation & Ablation Suite

From `ayon_icml_contributions/`:

```powershell
# Run unit tests (11 tests)
python -m unittest discover -s eval_harness -v

# Run synthetic demonstration across all 8 evaluation tiers (38 tasks)
python -m eval_harness.run_eval --demo

# Run RAG-MCP schema-token scaling ablation across 14 / 50 / 100 tools
python -m eval_harness.rag_router --top-k 5

# Run Constrained Programmatic Tool Calling vs. Iterative MCP multi-grid ablation
python -m eval_harness.programmatic_ablation

# Evaluate real Arize Phoenix traces + export LaTeX table + export 25% human calibration CSV
python -m eval_harness.run_eval --traces path/to/phoenix_traces.jsonl --out-json eval_summary.json --out-latex eval_table.tex --export-calibration-csv calibration_sheet.csv
```
