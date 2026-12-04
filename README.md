# NYCResilience — ICML Prep (Tasks 2 & 4: Ayon & Sarika)

Working repository for transitioning the **NYC Resilience Application** (*Modular Tooling and Adaptive Spatial MLOps: An MCP-Enabled Agentic Delivery of Natural Hazards Insights and Predictions to Multidisciplinary Stakeholders*) from the ICLR draft to an **ICML** submission.

## Quick Links
- **[Task Tracker (What's Done & What Needs To Be Done)](./TASKS.md)**
- **[Task 2 Report — Innovative Tooling Beyond MCP & Modern MLOps](./docs/Task_2_Innovative_MCP_and_MLOps_Techniques.md)**
- **[Task 4 Report — Agentic Evaluation Framework & Protocol](./docs/Task_4_Agentic_Evaluation_Suite_and_Protocol.md)**
- **[ICML Paper Draft Sections & Verified BibTeX](./ayon_icml_contributions/icml_draft_sections.md)**
- **[Agentic Evaluation Harness](./ayon_icml_contributions/eval_harness/)**

## Repository Structure

```text
NYCResilience/
├── README.md
├── TASKS.md                                  # Detailed task checklist (Done vs. To-Do)
├── docs/
│   ├── Task_2_Innovative_MCP_and_MLOps_Techniques.md
│   └── Task_4_Agentic_Evaluation_Suite_and_Protocol.md
└── ayon_icml_contributions/
    ├── icml_draft_sections.md                # LaTeX Section 4.4, Sec 2/4 trade-offs, BibTeX
    └── eval_harness/                         # Dependency-free Python 3.11+ eval suite
        ├── __init__.py
        ├── schemas.py                        # Trace, task, Multi-Tract, and result dataclasses
        ├── phoenix_adapter.py                # Arize Phoenix / OpenInference JSON trace adapter
        ├── metrics.py                        # Tool F1, param match, DAG order, NGP grounding, IoU
        ├── benchmark_tasks.jsonl             # 18 starter tasks across Tiers T1–T6
        ├── run_eval.py                       # CLI runner (--demo or --traces)
        └── test_eval_harness.py              # Unit tests (6/6 passing)
```

## Running the Agentic Evaluation Harness

From `ayon_icml_contributions/`:

```powershell
# Run unit tests
python -m unittest discover -s eval_harness -v

# Run synthetic demonstration across all 6 evaluation tiers
python -m eval_harness.run_eval --demo

# Evaluate real Arize Phoenix OpenTelemetry trace exports
python -m eval_harness.run_eval --traces path/to/phoenix_traces.jsonl --out-json eval_summary.json
```
