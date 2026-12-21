"""Worker entry point executed inside a backend allocation (for example Slurm)."""

from __future__ import annotations

import argparse
import json
import os
import socket
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

from ..backends import CampaignControl
from ..core.orchestrator import RunFailed
from ..ui.progress import NullProgress
from .campaign import JsonlEventSink, StageProgress, _emit_event, _slugify, _summary_counts, read_events
from .loader import load_campaign
from .report import build_report

__all__ = ["finalize_campaign", "main", "run_worker"]


def run_worker(campaign_dir: Path | str, definition: Path | str, phase: str, experiment: str) -> int:
    """Run one selected experiment's orchestrator and write its JSONL events."""
    root = Path(campaign_dir)
    campaign = load_campaign(definition)
    selected = None
    for phase_obj in campaign.phases:
        if phase_obj.name != phase:
            continue
        for exp_obj in phase_obj.experiments:
            if exp_obj.name == experiment:
                selected = exp_obj
                break
    if selected is None:
        raise ValueError(f"experiment {phase}/{experiment} not found in {definition}")
    orchestrator = selected.build()
    decisions = orchestrator.plan()
    total = len(decisions)
    runs = sum(1 for decision in decisions if decision.runs)
    events_dir = root / "events"
    sink = JsonlEventSink(events_dir / f"{_slugify(phase)}--{_slugify(experiment)}.jsonl")
    campaign_id = root.name
    _emit_event(
        sink, campaign_id, "experiment_started", phase=phase, experiment=experiment, total_jobs=total, total_runs=runs
    )
    heartbeat_path = root / "heartbeats" / f"{_slugify(phase)}--{_slugify(experiment)}.json"
    env = os.environ
    context: dict[str, Any] = {"host": env.get("SLURMD_NODENAME") or socket.gethostname()}
    for event_key, env_key in (
        ("slurm_job_id", "SLURM_JOB_ID"),
        ("partition", "SLURM_JOB_PARTITION"),
        ("gpus", "CUDA_VISIBLE_DEVICES"),
    ):
        value = env.get(env_key)
        if value:
            context[event_key] = value
    stop_heartbeat = threading.Event()

    def heartbeat() -> None:
        while not stop_heartbeat.is_set():
            try:
                heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = heartbeat_path.with_suffix(".json.tmp")
                temporary.write_text(
                    json.dumps({
                        "campaign": campaign_id,
                        "phase": phase,
                        "experiment": experiment,
                        "pid": os.getpid(),
                        "updated": time.time(),
                        **context,
                    })
                    + "\n",
                    encoding="utf-8",
                )
                os.replace(temporary, heartbeat_path)
            except OSError:
                pass
            stop_heartbeat.wait(1.0)

    heartbeat_thread = threading.Thread(target=heartbeat, name="krum-worker-heartbeat", daemon=True)
    heartbeat_thread.start()
    started = perf_counter()
    ui = NullProgress()
    stage = StageProgress(
        ui, sink, campaign_id, phase, experiment, total, runs, None, None, 0, 1, event_context=context
    )

    def finish(status: str, *, summary: Any = None, error: str | None = None) -> None:
        data: dict[str, Any] = {"status": status, "seconds": perf_counter() - started}
        if summary is not None:
            data.update(_summary_counts(summary))
        if error is not None:
            data["error"] = error
        _emit_event(sink, campaign_id, "experiment_finished", phase=phase, experiment=experiment, **data)

    try:
        try:
            summary = orchestrator.drain(progress=stage)
        except RunFailed as error:
            finish("failed", summary=error.summary, error=str(error))
            return 1
        if summary.pending:
            finish("stopped", summary=summary)
            return 1
        if selected.finalize is not None:
            try:
                selected.finalize(orchestrator)
            except Exception as error:
                finish("failed", summary=summary, error=f"finalize failed: {error}")
                return 1
        finish("done", summary=summary)
        return 0
    except BaseException as error:
        finish("failed", error=f"{type(error).__name__}: {error}")
        return 1
    finally:
        stop_heartbeat.set()
        heartbeat_thread.join(timeout=1.5)
        sink.close()
        ui.close()


def finalize_campaign(campaign_dir: Path | str) -> int:
    """Emit ``campaign_finished`` for a submitted campaign once its jobs ran."""
    root = Path(campaign_dir)
    events_dir = root / "events"
    events = read_events(events_dir) if events_dir.is_dir() else []
    if any(event.kind == "campaign_finished" for event in events):
        return 0
    report = build_report(root)
    experiments = report.get("experiments") or []
    statuses = [str(item.get("status")) for item in experiments]
    if any(status == "failed" for status in statuses):
        status = "failed"
    elif experiments and all(status == "done" for status in statuses):
        status = "done"
    else:
        status = "stopped"
    started_at = next((event.timestamp for event in events if event.kind == "campaign_started"), None)
    seconds = max(0.0, time.time() - started_at) if started_at is not None else float(report.get("seconds") or 0.0)
    totals = report.get("totals") or {}
    campaign_sink = JsonlEventSink(events_dir / "campaign.jsonl")
    try:
        _emit_event(
            campaign_sink,
            str(report.get("campaign") or root.name),
            "campaign_finished",
            status=status,
            seconds=seconds,
            done=int(totals.get("done") or 0),
            skipped=int(totals.get("skipped") or 0),
            failed=int(totals.get("failed") or 0),
            pending=int(totals.get("pending") or 0),
        )
    finally:
        campaign_sink.close()
    control = CampaignControl(root)
    control.update(status=status, paused=False, seconds=round(seconds, 6))
    final_report = build_report(root)
    (root / "summary.json").write_text(json.dumps(final_report, indent=2, default=str) + "\n", encoding="utf-8")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m krum.orchestration.worker")
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--definition", type=Path)
    parser.add_argument("--phase")
    parser.add_argument("--experiment")
    parser.add_argument("--finalize", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for backend workers and finalizers."""
    args = _parser().parse_args(argv)
    if args.finalize:
        return finalize_campaign(args.campaign_dir)
    if args.definition is None or args.phase is None or args.experiment is None:
        raise SystemExit("--definition, --phase and --experiment are required unless --finalize is used")
    return run_worker(args.campaign_dir, args.definition, args.phase, args.experiment)


if __name__ == "__main__":
    raise SystemExit(main())
