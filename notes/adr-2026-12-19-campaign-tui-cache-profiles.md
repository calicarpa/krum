# Campaign TUI navigation, cache tooling, profiles and doctor

Date: 2026-12-19

Status: accepted; TUI, cache and profile tooling implemented

## Context

After Lot 1 (`plan`, `watch`, `logs`, `retry`, reports), the campaign UI and
surrounding tools still needed researcher ergonomics:

- the full-height panel had no job selection or detail drill-down;
- logs could only be browsed, not searched or copied;
- pause/resume and folder opening were only available through external CLI
  commands or manually hunting paths;
- old cached job folders accumulated without an inspection/pruning tool;
- profiles could be selected but not inspected, and environment problems were
  diagnosed only indirectly;
- declaration metadata could not carry descriptions/tags/expected durations.

The constraints stay unchanged: no shared orchestrator state, the event log
and stores remain authoritative, and every feature must degrade cleanly
outside an interactive TTY.

## Decision

### 1. Full-height TUI navigation

- `p` jobs view supports `j` / `k` selection (highlighted line and `›`
  marker), with `Enter` opening the timeline of the selected job. `t` still
  opens the current/last timeline directly.
- `/` in the logs view enters a search prompt (printable characters,
  Backspace, Enter to apply, Esc to cancel) and filters log lines
  case-insensitively. The active filter is shown in the panel title.
- `y` copies the last visible/filtered log line using OSC 52.
- `space` pauses/resumes: with campaign control files it writes/removes the
  cooperative pause request (same semantics as `krum pause`/`resume` before
  the next job); a standalone interactive drain toggles an in-process pause
  hook checked by `Orchestrator.drain` between jobs.
- `o` opens the most relevant folder (failed job folder if any, else selected
  or focused job folder, else the campaign directory) using the platform file
  manager (`open`, `xdg-open`, Windows startfile).
- The terminal tab title is updated via OSC 0 to
  `Krum · phase · experiment · i/N`, and reset to `Krum · the Library` on
  close.
- The panel still uses the alternate screen and keeps the Rich status/command
  bar pinned at the bottom on every view.

### 2. Bell and color/fallback behavior

- `krum run --bell` and `krum retry --bell` ring the terminal bell (`\a`) when
  the command finishes.
- `PlainProgress` now respects `NO_COLOR` and dumb terminals by omitting ANSI
  color prefixes; it keeps the existing compact single-line fallback.
- Shortcuts wrap into additional footer lines based on terminal width; help
  and detail views remain bounded.

### 3. Cache inspection and pruning (`krum cache`)

- Campaign manifests now record each experiment's `store` path in addition to
  job/run counts and resources.
- `krum cache list <campaign-id> [--json]` lists every job folder across the
  campaign's independent stores with experiment, key, status, size and age.
- `krum cache clean <campaign-id>` requires at least one explicit selector:
  - `--older-than DAYS` by folder mtime age;
  - `--experiment NAME` (repeatable) by experiment name;
  - `--stale`: reload the campaign definition and keep only keys present in
    the current `orchestrator.plan()`; folders with obsolete keys are stale.
    If no definition is recorded this option fails cleanly.
  - `--dry-run` prints what would be removed without touching disk.
- Cleanup never touches non-store files, hidden staging directories, or
  stores outside the manifest's recorded experiment stores. Removed bytes and
  count are reported.

### 4. Profiles inspection and doctor

- `krum profiles list [--json]` lists loaded profile names, backends, options
  and config file paths; `krum profiles show NAME [--json]` shows one profile.
- `krum doctor [DEFINITION] [--config PATH] [--profile NAME]` checks Python,
  krum version, Rich availability, TTY/TERM/NO_COLOR state, config/profile
  resolution, backend registration, campaign dir, optional definition loading
  and `uv` presence. Missing/broken required pieces yield exit code 1; warn
  lines (dumb terminal, missing uv) remain advisory.

### 5. Declaration metadata and planning estimate fallback

- `Experiment` accepts optional `description`, `tags` and `expected_seconds`;
  `Phase` accepts optional `description`/`tags`. Metadata is persisted in the
  campaign manifest.
- `krum plan` still prefers historical completed-job durations; when no
  history exists and `expected_seconds` is set, it uses
  `expected_seconds × runs_to_execute` as fallback estimate.

## Alternatives considered

- **Let cache clean delete everything in a store by default**: rejected;
  explicit selector prevents accidental loss of expensive results.
- **Use only `du`/manual shell pruning**: rejected; the manifest knows the
  per-experiment stores and old folders need status/size/age reporting.
- **Implement pause as a separate signal only**: rejected; cooperative pause
  files keep Slurm/remote backends possible and avoid interrupting current
  jobs.
- **Block the UI on `o` or rely on macOS-only commands**: rejected; platform
  helper tries the standard opener and reports a notice on failure.
- **Store metadata only in Python objects**: rejected; manifest persistence
  lets `watch`, reports and future backends display the same context.

## Current implementation and roadmap

Implemented:

- `krum.orchestration.cache`: `CacheEntry`, `campaign_cache_entries`,
  `clean_cache`, `current_keys_from_campaign`;
- `krum cache list|clean`, `krum profiles list|show`, `krum doctor`;
- manifest `store`, metadata fields, `expected_seconds` planning fallback;
- TUI keys `j/k`, `Enter`, `/`, `y`, `space`, `o`; OSC title; `--bell`;
  `NO_COLOR`-aware plain fallback; compact help update;
- tests in `tests/orchestration/test_tui_cache_profiles.py`.

Next (Lot 3+):

- generic execution backend contract and Slurm/Jean Zay first backend
  (`submit`, worker, events on shared storage, `sbatch --dry-run`);
- automatic intra-job metric progress and subprocess IPC;
- `--keep-going`/skip-failed and attempt history;
- optional TUI selection/filter polish and wider pseudo-terminal tests.
