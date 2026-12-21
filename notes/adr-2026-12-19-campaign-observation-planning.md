# Campaign observation, planning, retry and reports

Date: 2026-12-19

Status: accepted; Lot 1 implemented

## Context

The campaign layer from
[adr-2026-12-19-campaign-events-and-backends.md] stores append-only JSONL
events and a manifest per campaign, and local controls (`pause`, `resume`,
`cancel`, `status`) use `state.json` plus control files. The next researcher
workflow gaps are before and after a drain:

- seeing what a campaign will execute, and why, before running it;
- following or replaying a campaign from another terminal without disturbing
  it;
- reading job logs in scripts and CI;
- retrying failed or unstarted work without rebuilding by hand;
- turning a completed or failed campaign into a durable report and machine
  summary.

The same constraints apply: independent orchestrators never share execution
state; the event stream remains the source of truth; commands must degrade on
non-interactive terminals; no backend-specific assumption is added.

## Decision

### 1. Dry-run plan (`krum plan`)

`build_plan(campaign, phases=..., experiments=..., force=...)` builds the
selected experiments' orchestrators just like a run would, calls
`orchestrator.plan(force)`, and does not drain anything.

For each experiment it reports:

- total jobs, jobs that would run, cached jobs;
- cache-miss reasons aggregated from `JobDecision.reasons` (for example
  `no recorded result`, `forced`, `packages changed`, or changed callees);
- an estimated duration: average duration of completed historical jobs in
  that orchestrator's own store, multiplied by the number of jobs to run. If
  no history exists and jobs would run, the estimate is unknown (`None`);
  fully cached experiments estimate `0`.

The CLI exposes `krum plan DEFINITION [--phase ...] [--experiment ...]
[--verbose] [--json]`. `--verbose` lists each job decision; plain output is
human-readable, JSON output is schema `1` for scripts/agents. Planning is the
explicit dry-run: it never creates a campaign directory, worker, or event log.

### 2. Read-only watch (`krum watch`)

`watch_campaign(directory, progress=..., poll_interval=...)` attaches to a
campaign directory by tailing all JSONL event files and feeds the same
`Progress` methods (`mark_running`, `mark_cached`, `advance`, `fail`,
`retry_job`, `log`) used by a live run.

- `EventTailer` keeps per-file byte offsets, reads only complete newline
  terminated lines (partial writes are retried), ignores malformed lines, and
  merges newly available events by wall-clock timestamp. This works for
  multiple event files and future remote writers using the same spool.
- Replayed events update the same global counters, bar, ETA and views; a
  completed campaign can be replayed from start to finish.
- The campaign directory's `manifest.json` gives planned totals/title; the
  `campaign_started` and `campaign_finished` timestamps/seconds align the
  displayed elapsed time.
- `watch` is strictly read-only: it never writes control files, changes
  `state.json`, or resubmits work. In the interactive panel `q` detaches and
  closes the display; the campaign keeps running. `--no-tui` falls back to
  the plain line.
- Existing event kinds are sufficient for v1; no schema change is required.
  Failed events are rendered through `Failure` and retries reset the failed
  count, matching live execution.

### 3. Logs and machine output (`krum logs`, `--summary-json`)

- `krum logs CAMPAIGN_ID [--phase ...] [--experiment ...] [--follow]
  [--no-prefix]` streams `log` events from the JSONL files, optionally
  following until `campaign_finished`. Default lines are prefixed
  `[phase/experiment]`; `--no-prefix` gives raw lines for redirection.
- `--summary-json` on `run` and `retry` prints one JSON report to stdout. Job
  stdout is redirected to stderr in this mode so the machine output stays
  valid JSON (matching normal progress/logging semantics).
- The campaign directory now also receives a `summary.json` on every run
  (including failures/interruptions): campaign id/title/backend/profile/
  definition, final status and seconds, aggregate counts, and per-experiment
  status/counts/error. `manifest.json` records the resolved definition path.

### 4. Retry (`krum retry`)

`krum retry CAMPAIGN_ID` loads the definition path recorded in the old
manifest, reconstructs the exact selected phase/experiment subset from the
old manifest, creates a new campaign id under the same campaign root, and
calls `Campaign.run` again.

- Completed jobs are skipped from cache; failed or unstarted jobs are
  re-executed by the orchestrator's normal `FAILED`/absence markers.
- A fresh campaign id is used so watch/report event logs stay unambiguous and
  append-only; the old campaign remains intact for comparison.
- Changing the experiment code after a failure legitimately changes the job
  key; the retry then runs the new job rather than reusing an invalid failed
  result. Other independent experiments keep their valid caches.
- Retry is valuable for transient/environmental failures (OOM, timeout,
  missing data temporarily, node failure) where the key is unchanged.
- Only local synchronous execution is accepted for retry in this slice; a
  future Slurm backend can implement resubmission under the same command.
- Manifests without a recorded definition path are rejected with a clear
  error.

### 5. Reports (`krum report`, shared builder)

`build_report(directory)` reads `manifest.json`, all event files and
`state.json` (fallback when the final event is missing) and returns one
structured schema-`1` document with:

- campaign/title/backend/profile/definition, final status and elapsed seconds;
- aggregate totals (`jobs`, `done`, `skipped`, `failed`, `pending`);
- per-experiment status, counts, seconds and error;
- failed job records (phase, experiment, key, parameters description, error,
  folder path).

`render_markdown`, `render_json` (`report_json`) and `render_html` share that
document. `krum report CAMPAIGN_ID [--format md|json|html] [--output PATH]`
prints or writes the chosen format. HTML is self-contained and escaped; no
extra dependency is required. `summary.json` and `watch` share the same event
data, so reports work for running, stopped, failed and cached campaigns.

## Alternatives considered

- **Re-run to answer "what would happen?"** Rejected; planning must have no
  job execution side effects.
- **Query `state.json` only for watch**: rejected because state is a single
  latest snapshot and loses logs, phase history and completed-job details;
  JSONL events remain the durable source.
- **Reuse the old campaign id on retry**: rejected because event logs are
  append-only and duplicated job lifecycle events would corrupt replay/watch
  counts; a new id preserves both attempts and the cache still deduplicates
  work at job level.
- **Force a retry after code changes to reuse failed results**: rejected;
  identity/provenance must stay conservative. Retry only helps unchanged
  transient failures.
- **Embed HTML/Markdown in the event stream**: rejected; reports are derived
  views and can evolve without changing the event schema.

## Current implementation and roadmap

Implemented in this lot:

- `krum.orchestration.plan`: `CampaignPlan`, `ExperimentPlan`, `build_plan`,
  `render_plan`, `plan_to_dict`;
- `krum.orchestration.watch`: `EventTailer`, `watch_campaign`,
  `iter_campaign_logs`;
- `krum.orchestration.report`: `build_report`, `render_markdown`,
  `render_html`, `report_json`;
- `Campaign.run`: manifest `definition`, persisted `summary.json`;
- CLI commands: `plan`, `watch`, `logs`, `retry`, `report`, plus
  `--summary-json` on `run`/`retry`;
- tests in `tests/orchestration/test_observation.py` covering plan
  cache/reasons/estimates, CLI JSON/text plans, summary/report formats,
  logs/filtering/following, failure reports, retry cache reuse and stale
  manifest rejection, and incremental tailing.

Next lots (not in this slice):

- TUI navigation (`j/k` selection, `/` log search), `space` pause/resume,
  `o` open folder, terminal title/bell;
- cache inspection/cleanup, profiles listing/doctor, phase/experiment
  metadata;
- generic execution backend contract with Slurm/Jean Zay as first backend,
  `submit`/worker/heartbeat/`sbatch --dry-run`;
- automatic intra-job metrics/progress via `Metric.push` and subprocess IPC;
- `--keep-going`/skip-failed option and attempt history.
