"""Live execution template connecting NYC-Resilience-Bench to FastAPI + Arize Phoenix.

Adapt the endpoint URLs and JSON field names below to match your production FastAPI
orchestration service (Section 4.3) and Multi-Tract Query endpoint (Section 4.1).
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

from .metrics import load_benchmark_tasks


def post_json(url: str, payload: dict[str, Any], timeout_s: float = 45.0) -> dict[str, Any]:
    """Send a JSON POST request using Python stdlib urllib."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_benchmark_against_live_api(
    tasks_path: Path,
    orchestrator_url: str = "http://localhost:8000/chat",
    multi_tract_url: str = "http://localhost:8000/multi-tract-query",
    out_raw_responses: Path = Path("live_responses.jsonl"),
) -> None:
    """Replay all NYC-Resilience-Bench prompts against local FastAPI endpoints."""
    tasks = load_benchmark_tasks(str(tasks_path))
    with open(out_raw_responses, "w", encoding="utf-8") as out_f:
        for task in tasks:
            if task.subsystem == "multi_tract_query":
                resp = post_json(multi_tract_url, {"prompt": task.prompt})
                record = {"task_id": task.task_id, "subsystem": task.subsystem, **resp}
            else:
                payload = {
                    "prompt": task.prompt,
                    "history": task.prior_turns,
                    "trace_metadata": {"benchmark_task_id": task.task_id, "tier": task.tier},
                }
                resp = post_json(orchestrator_url, payload)
                record = {"task_id": task.task_id, "subsystem": task.subsystem, **resp}
            out_f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    print(
        "Template script. Edit endpoint URLs in run_benchmark_against_live_api() "
        "and export matching Arize Phoenix OpenTelemetry traces to JSONL for run_eval.py."
    )
