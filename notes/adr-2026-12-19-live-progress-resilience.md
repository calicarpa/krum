# Live metric progress, resilient failures and Slurm retry/status

Date: 2026-12-19

Status: accepted; live progress and resilience implemented

## Context

Lot 3 made Slurm a first-class backend, but long jobs were still opaque until
completion, failures aborted the whole campaign unless the user manually
restarted it, Slurm retry was local-only, and remote status lacked heartbeat
and `sacct` terminal-state context. This lot closes those gaps while keeping
the same event schema/backends and no mandatory API for researchers.

## Decision

### 1. Automatic intra-job metric progress

`Metric.push()` now forwards successful writes through a lightweight
`ContextVar` callback (`krum.orchestration.live`). Researchers do not call a
new API: existing simulations that push metrics get live progress for free.

- **Inline jobs**: `Orchestrator.drain` installs a callback that invokes
  `Progress.metric(name, step, value)` when the active renderer supports it.
- **Subprocess jobs**: `execute_job` in the child writes pushed metrics as
  JSONL to a sibling progress file of the staged job directory
  (`<staged>.progress.jsonl`). `SubprocessRunner` tails that file while
  waiting for the future, forwards items through the same callback, and
  removes the progress file after the job completes. No extra process or
  socket is required.
- **Campaigns/workers/watch**: `StageProgress.metric` emits a new
  `job_progress` event `{key, name, step, value, attempt}` and forwards to
  the shared panel. `watch` replays `job_progress` events. Existing event
  consumers ignore unknown kinds, so this is additive.
- The pinned panel appends the last metric to the current-job line
  (`loss=0.42 @ 120`); the plain fallback also includes it.
- Failure of a metric progress file write is swallowed (best effort); it never
  affects job execution or stored metrics.

### 2. Keep-going, interactive skip and attempt history

- `Campaign.run(keep_going=True)` (`krum run/retry --keep-going`) records a
  failed experiment and continues with remaining independent experiments. The
  campaign status becomes `failed`, the report preserves failed and successful
  stages, and CLI exits non-zero.
- While waiting on a failure interactively, pressing `s` requests skipping the
  failed experiment as well; `r` still retries the failed job and `q` quits.
  `StageProgress.failure_action` records `skip_requested` so the campaign can
  distinguish a skip from an abort.
- Code fixes still change job identity; retry/skip is for transient failures
  or continuing independent work. Other experiments' caches remain valid.
- Event attempt numbers are emitted (`job_started`, `job_done`, `job_failed`,
  `job_retry`, `job_progress` with `attempt`), failures in reports include
  attempt context from events, and the event log remains the attempt history.

### 3. Slurm retry and stronger status

- `krum retry` now supports Slurm campaigns: it reloads the recorded
  definition, keeps only experiments not in `done` state from the previous
  report, and resubmits that subset as a new campaign under the same root
  (new campaign id unless `--campaign-id` is given). Completed experiments
  are not resubmitted; their caches remain valid. `--detach` returns after
  submission; otherwise `watch` attaches as with `submit`.
- `SlurmBackend.status` first checks `squeue` and falls back to
  `sacct -n -P -j ... -o JobID,State,ExitCode` for jobs missing from the
  queue, exposing terminal states such as `TIMEOUT`, `OUT_OF_MEMORY` and
  `NODE_FAIL`.
- Workers write a heartbeat JSON (`heartbeats/<phase>--<experiment>.json`)
  every second with pid and wall-clock timestamp; `SlurmBackend.status`
  reports each heartbeat's age so a stalled allocation can be diagnosed.
- Existing phase `afterok` dependencies and finalizer (`afterany`) remain;
  status/report derive campaign status from events rather than assuming the
  queue state.

### 4. Compatibility and limits

- JSONL schema stays additive (`job_progress` event and optional `attempt`
  fields).
- Local progress callers without a `metric()` method still work.
- Subprocess progress file is removed after completion and never promoted as
  job output.
- Limits: metric progress is line-buffered per push and best effort; Slurm
  stall diagnostics are alerts driven by heartbeat age (``heartbeat_timeout``)
  rather than automatic killing/rescheduling; Slurm retry resubmits whole
  unfinished experiments (not sub-job shards), optionally automatically for
  attached timeout/OOM/node-failure runs via ``--auto-retry``; finalizer
  dependency still relies on all submitted experiment jobs reaching a terminal
  state.

## Alternatives considered

- **Require a new user progress API**: rejected; existing `Metric.push` calls
  already carry step/value and should be enough.
- **Use sockets/pipes for child progress**: rejected; files beside the staged
  directory work for both local subprocess and Slurm shared filesystems and
  need no platform-specific IPC setup.
- **Abort always on first failure**: rejected as the only mode; `--keep-going`
  and interactive `s` support independent experiments while preserving
  fail-fast default.
- **Use only `squeue` for status**: rejected; finished/failed jobs vanish
  from squeue; `sacct` fallback supplies terminal states.
- **Retry by editing the old campaign**: rejected; new campaign id preserves
  append-only event history and watch/report clarity.

## Implemented files and tests

- `krum/orchestration/live.py`;
- `Metric.push` forwarding, `execute_job` child file sink and
  `SubprocessRunner` tailing in `execution.py`;
- `Orchestrator` progress callback wiring; `_Tracker.metric`, panel/plain
  display;
- `StageProgress.metric`, attempts/skip, `Campaign.run(keep_going=...)`;
- `RichProgress` `s` skip + shortcut help; `watch` `job_progress` replay;
- `SlurmBackend` `sacct` fallback and heartbeat status; worker heartbeat;
- `krum retry` Slurm subset resubmission and `--detach`;
- `tests/orchestration/test_live_progress_resilience.py` covering inline/subprocess/campaign metric
  progress, keep-going, interactive skip, heartbeat/finalizer, sacct fallback
  and Slurm retry.

Next possible work: attempt-history UI view, sub-job sharding/multi-host
transport and parallel experiment scheduling.

## Addendum: parallel tournament TUI and worker context

The event stream from parallel Slurm jobs is interleaved. `_Tracker` in
`krum.orchestration.ui.progress` now resolves `mark_running`, `advance`,
`job_metric`, `mark_cached`, `fail` and `retry_job` by job key. Each job entry
keeps its latest metric and phase/experiment/host/Slurm/GPU metadata, while
global completed/run/cache/failure counters stay correct. Out-of-order
completion (A start, B start, B done, A done) updates only the matching job.

`watch_campaign` forwards keyed metadata and metrics to the tracker and falls
back cleanly for custom progress objects. Workers add event context (`host`
from `SLURMD_NODENAME`/hostname, `SLURM_JOB_ID`, `SLURM_JOB_PARTITION`,
`CUDA_VISIBLE_DEVICES`) and include it in heartbeat JSON. `SlurmBackend.status`
reads optional node/GRES from `squeue` (format `%i %T %N %b`, tolerant of
minimal two-column output) and reports heartbeat context alongside age.

The TUI status panel shows `N running` with the focused job's own metric;
the jobs view has a `where` column (host/GPU); the timeline shows scope and
Slurm/GPU details. Multi-GPU inside one experiment still needs a distributed
launcher and rank-aware worker, which is separate future work.

Log events are routed to bounded `<name>.logs.jsonl` files with automatic
rotation (10 MiB per file, 3 archives); status/control events stay in the
unrotated JSONL stream, and `watch` tails files by inode so rotation preserves
offsets without duplicates or drops.
