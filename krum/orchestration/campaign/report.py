"""Human and machine reports built from a campaign's persisted events."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .campaign import CampaignEvent, read_events

__all__ = ["build_report", "render_html", "render_markdown", "report_json"]


def _root(directory: Path | str) -> Path:
    path = Path(directory)
    return path.parent if path.name == "events" else path


def build_report(directory: Path | str) -> dict[str, Any]:
    """Build a structured report from a campaign directory's manifest and events."""
    root = _root(directory)
    manifest_path = root / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    events: list[CampaignEvent] = []
    events_dir = root / "events"
    if events_dir.is_dir():
        events = read_events(events_dir)
    finished: dict[tuple[str, str], CampaignEvent] = {}
    failures: list[dict[str, Any]] = []
    finished_campaign: CampaignEvent | None = None
    started_campaign: CampaignEvent | None = None
    for event in events:
        if event.kind == "campaign_started":
            started_campaign = event
        elif event.kind == "campaign_finished":
            finished_campaign = event
        elif event.kind == "experiment_finished" and event.phase is not None and event.experiment is not None:
            finished[(event.phase, event.experiment)] = event
        elif event.kind == "job_failed":
            failures.append({
                "phase": event.phase,
                "experiment": event.experiment,
                "key": event.data.get("key"),
                "description": event.data.get("description"),
                "error": event.data.get("error"),
                "path": event.data.get("path"),
            })
    state: dict[str, Any] = {}
    state_path = root / "state.json"
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}
    status = finished_campaign.data.get("status") if finished_campaign is not None else state.get("status", "unknown")
    seconds = (
        finished_campaign.data.get("seconds")
        if finished_campaign is not None
        else state.get("seconds", state.get("elapsed"))
    )
    experiments: list[dict[str, Any]] = []
    phase_rows = manifest.get("phases") or []
    if phase_rows:
        for phase in phase_rows:
            for experiment in phase.get("experiments", []):
                phase_name = str(phase.get("name"))
                experiment_name = str(experiment.get("name"))
                event = finished.get((phase_name, experiment_name))
                data = dict(event.data) if event is not None else {}
                experiments.append({
                    "phase": phase_name,
                    "experiment": experiment_name,
                    "jobs": experiment.get("jobs"),
                    "runs": experiment.get("runs"),
                    "resources": experiment.get("resources") or {},
                    "status": data.get("status", "pending" if event is None else "unknown"),
                    "seconds": data.get("seconds"),
                    "done": data.get("done"),
                    "skipped": data.get("skipped"),
                    "failed": data.get("failed"),
                    "pending": data.get("pending"),
                    "error": data.get("error"),
                })
    else:
        for (phase_name, experiment_name), event in finished.items():
            data = dict(event.data)
            experiments.append({
                "phase": phase_name,
                "experiment": experiment_name,
                "status": data.get("status"),
                "seconds": data.get("seconds"),
                "done": data.get("done"),
                "skipped": data.get("skipped"),
                "failed": data.get("failed"),
                "pending": data.get("pending"),
                "error": data.get("error"),
            })
    return {
        "schema": 1,
        "campaign": manifest.get("campaign", root.name),
        "title": manifest.get("title"),
        "backend": manifest.get("backend"),
        "profile": manifest.get("profile"),
        "created": manifest.get("created"),
        "definition": manifest.get("definition"),
        "status": status,
        "seconds": seconds,
        "started": started_campaign.timestamp if started_campaign is not None else None,
        "finished": finished_campaign.timestamp if finished_campaign is not None else None,
        "totals": {
            "jobs": sum(item.get("jobs") or 0 for item in experiments),
            "done": sum(item.get("done") or 0 for item in experiments),
            "skipped": sum(item.get("skipped") or 0 for item in experiments),
            "failed": sum(item.get("failed") or 0 for item in experiments),
            "pending": sum(item.get("pending") or 0 for item in experiments),
        },
        "experiments": experiments,
        "failures": failures,
    }


def report_json(report: dict[str, Any]) -> str:
    """Render a report as indented JSON."""
    return json.dumps(report, indent=2, sort_keys=False, default=str)


def _seconds(value: Any) -> str:
    return "—" if value is None else f"{float(value):.3f} s"


def render_markdown(report: dict[str, Any]) -> str:
    """Render a campaign report as Markdown."""
    lines = [
        f"# Campaign {report.get('campaign')} · {report.get('title') or ''}".rstrip(" ·"),
        "",
        f"- **Status:** {report.get('status')}",
        f"- **Backend / profile:** {report.get('backend') or '—'} / {report.get('profile') or '—'}",
        f"- **Elapsed:** {_seconds(report.get('seconds'))}",
    ]
    if report.get("definition"):
        lines.append(f"- **Definition:** `{report['definition']}`")
    totals = report.get("totals") or {}
    lines.extend([
        f"- **Totals:** {totals.get('done', 0)} done · {totals.get('skipped', 0)} cached · "
        f"{totals.get('failed', 0)} failed · {totals.get('pending', 0)} pending",
        "",
        "## Experiments",
        "",
        "| Phase | Experiment | Status | Done | Cached | Failed | Pending | Time |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for item in report.get("experiments") or []:
        lines.append(
            f"| {item.get('phase')} | {item.get('experiment')} | {item.get('status')} | "
            f"{item.get('done') or 0} | {item.get('skipped') or 0} | {item.get('failed') or 0} | "
            f"{item.get('pending') or 0} | {_seconds(item.get('seconds'))} |"
        )
    failures = report.get("failures") or []
    if failures:
        lines.extend(["", "## Failures", ""])
        for failure in failures:
            lines.append(f"### {failure.get('phase')}/{failure.get('experiment')} · `{failure.get('key')}`")
            lines.append("")
            if failure.get("path"):
                lines.append(f"- **Folder:** `{failure['path']}`")
            if failure.get("description"):
                lines.append(f"- **Params:** `{failure['description']}`")
            lines.extend(["", "```text", str(failure.get("error") or "").rstrip(), "```", ""])
    return "\n".join(lines).rstrip() + "\n"


def render_html(report: dict[str, Any]) -> str:
    """Render a self-contained HTML campaign report."""
    title = html.escape(f"Campaign {report.get('campaign')} · {report.get('title') or ''}")
    rows = []
    for item in report.get("experiments") or []:
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('phase')))}</td>"
            f"<td>{html.escape(str(item.get('experiment')))}</td>"
            f"<td>{html.escape(str(item.get('status')))}</td>"
            f"<td>{item.get('done') or 0}</td>"
            f"<td>{item.get('skipped') or 0}</td>"
            f"<td>{item.get('failed') or 0}</td>"
            f"<td>{item.get('pending') or 0}</td>"
            f"<td>{html.escape(_seconds(item.get('seconds')))}</td>"
            "</tr>"
        )
    failures_html = ""
    if report.get("failures"):
        blocks = []
        for failure in report["failures"]:
            blocks.append(
                f"<h3>{html.escape(str(failure.get('phase')))} / {html.escape(str(failure.get('experiment')))}"
                f" · <code>{html.escape(str(failure.get('key')))}</code></h3>"
                f"<pre>{html.escape(str(failure.get('error') or ''))}</pre>"
            )
        failures_html = "<h2>Failures</h2>" + "".join(blocks)
    totals = report.get("totals") or {}
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #222; }}
h1 {{ margin-bottom: .25rem; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
th, td {{ border: 1px solid #ddd; padding: .45rem .6rem; text-align: left; }}
th {{ background: #f4f4f5; }}
pre {{ background: #f7f7f8; padding: 1rem; overflow-x: auto; }}
</style>
</head>
<body>
<h1>{title}</h1>
<p>Status: <strong>{html.escape(str(report.get("status")))}</strong> ·
Elapsed: {html.escape(_seconds(report.get("seconds")))} ·
Backend: {html.escape(str(report.get("backend") or "—"))} ·
Profile: {html.escape(str(report.get("profile") or "—"))}</p>
<p>Totals: {totals.get("done", 0)} done · {totals.get("skipped", 0)} cached ·
{totals.get("failed", 0)} failed · {totals.get("pending", 0)} pending</p>
<table>
<thead><tr><th>Phase</th><th>Experiment</th><th>Status</th><th>Done</th><th>Cached</th>
<th>Failed</th><th>Pending</th><th>Time</th></tr></thead>
<tbody>{"".join(rows)}</tbody>
</table>
{failures_html}
</body>
</html>
"""
