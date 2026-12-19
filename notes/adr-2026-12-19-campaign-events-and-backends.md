# Campaigns, event streams, and execution backends

Date: 2026-12-19

Status: accepted; local campaign slice implemented, remote parts planned

## Context

Today an empirical campaign is usually a `Makefile` chaining one Python
script per experiment. In `geogossip`, for example, `make theory` runs
`e1_exactness` through `e6_ablation` as separate processes, and `make applied`
runs `e7_fedfusion` and `e8_image_barycenter`. Each experiment constructs its
own `Orchestrator`, owns its own store, cache, queue, `owned` prefix and
environment fingerprint, and drains its jobs.

That keeps independent experiments genuinely independent, which must not
change. It has two costs:

- the live progress panel is scoped to one `Orchestrator.drain()`, so a
  campaign shows a fresh banner, panel and summary for each experiment and
  never has a global campaign progress or ETA;
- executing the same campaign on a cluster such as Jean Zay means maintaining
  hand-written site-specific Slurm scripts and Make targets, while the
  display still has no view of the campaign as a whole.

The desired model is closer to `nuxi dev`: a top-level command owns the
terminal and the campaign view, while user code only declares what to run.
Several axes must stay separate:

1. **experiments** remain independent orchestrators and never share execution
   state;
2. **campaign logic** owns phases, ordering, selection, finalization and the
   global view;
3. **the display** consumes events and knows nothing about how or where jobs
   execute;
4. **execution backends** (local now, Slurm next, other clusters or
   multi-host later) produce the same events.

## Decision

### 1. Campaign definition is declarative Python

A campaign file, for example `experiments/experiment.py`, defines a callable
`campaign()` returning a `Campaign`:

```python
from krum.orchestration import Campaign, Experiment, Phase

def campaign() -> Campaign:
    return Campaign(
        title="geogossip",
        root="results/campaigns",
        phases=[
            Phase("theory", [
                Experiment("e1 exactness", build=build_e1, finalize=finalize_e1),
                # ...
            ]),
            Phase("applied", [
                Experiment("e7 fedfusion", build=build_e7, finalize=finalize_e7),
                Experiment(
                    "e8 image barycenter",
                    build=build_e8,
                    finalize=finalize_e8,
                    resources={"partition": "gpu_p1", "gres": "gpu:1"},
                ),
            ]),
        ],
    )
```

Rules for the declaration:

- `Experiment.build()` returns a fresh `Orchestrator` with its jobs already
  enqueued and **does not drain it**;
- `Experiment.finalize(orchestrator)` is optional and runs only after that
  experiment's whole drain succeeds, which is where legacy result JSON or
  artifacts are exported;
- `resources` is optional backend metadata and is ignored by the local runner;
- the declaration itself contains no terminal code, no Rich calls, no
  `drain()`, and no shared state between experiments;
- the loader adds the declaration file's directory to `sys.path`, so existing
  sibling imports such as `from e1_exactness import build` work unchanged;
- standalone `python e1_exactness.py` remains possible for debugging.

### 2. Campaign store and append-only events

Each campaign gets a directory under `Campaign.root` (default
`.krum/campaigns`):

```
<root>/<campaign-id>/
    manifest.json
    events/
        campaign.jsonl
        <phase>--<experiment>.jsonl
```

`manifest.json` records schema version `1`, title, creation time and the
selected phases/experiments with their planned job/run counts and resources.

Every fact is one JSON object per line with a common envelope:

```json
{
  "kind": "job_done",
  "campaign": "geogossip-20261219-101500-ab12",
  "timestamp": 1766148900.25,
  "phase": "theory",
  "experiment": "e2 scaling",
  "data": {"key": "9c43...", "seconds": 12.4, "rerun": false}
}
```

The envelope is `CampaignEvent(kind, campaign, timestamp, phase, experiment,
data)`. Wall-clock timestamps allow merging files written by different
processes or hosts later. JSON-unsafe parameter values are converted to
strings before being written.

Initial event kinds:

- campaign lifecycle: `campaign_started`, `campaign_finished`;
- phase lifecycle: `phase_started`, `phase_finished`;
- experiment lifecycle: `experiment_started`, `experiment_finished`;
- job lifecycle: `job_started`, `job_cached`, `job_done`, `job_failed`,
  `job_retry`;
- job output: `log`.

Each writer appends to its own file and flushes after every event, avoiding
interleaving between workers. `read_events()` merges files in timestamp order
for replay and, later, for `krum watch`.

### 3. Events are the source of truth; the local UI is one consumer

`Orchestrator.drain(force=None, *, progress=None)` now accepts a per-drain
progress override. It changes no store, cache or queue state and is the only
hook the campaign layer needs on `Orchestrator`.

For each experiment, `Campaign` creates a `StageProgress` adapter that:

- implements the `Progress` callbacks the orchestrator already uses;
- writes the normalized campaign events to that experiment's JSONL file;
- forwards updates to one shared campaign display, prefixing current job
  labels with `phase/experiment`;
- captures `stdout`/`stderr` prints from running jobs into `log` events and,
  in an interactive panel, renders recent log lines inside the live region
  above the status panel; in non-interactive output lines are echoed to the
  original stream so logs are not lost;
- delegates `failure_action`, `retry_job` and `quit_requested` to the shared
  display so the existing interactive `r` retry / `q` quit behavior still
  works;
- makes `close()` a no-op because the campaign, not an individual
  orchestrator, owns the display lifecycle.

One shared display is created per campaign with global `total_jobs` and
`runs_total` computed from all selected experiments' `plan()`. The existing
`RichProgress`, `PlainProgress` and `NullProgress` remain the renderers:

- banner shown once per campaign;
- heading is the campaign title;
- global counters, bar, elapsed, global ETA and seconds/job;
- job labels include phase/experiment;
- the campaign closes the display once and prints one global summary, then the
  CLI prints the per-stage report from `CampaignResult.report()`.

Behavior decisions:

- **fail-fast**: the first failed experiment stops the campaign; the failure
  panel is still rendered once by the shared display, `RunFailed` is raised
  after the display and event sinks are closed, and later experiments and
  finalizers do not run;
- **clean stop (`q`)**: orchestrator stops after its current job, the
  experiment is reported `stopped`, no finalizer runs, later phases and
  experiments do not start, and `campaign_finished` records `stopped`;
- **cached jobs**: `job_cached` events are emitted with no execution, as
  before in the live display;
- **logging** is captured in events in every campaign mode; non-interactive
  runs echo captured lines, interactive runs display them above the panel;
- **custom renderers**: behavior is detected with `getattr` fallbacks, so a
  minimal `Progress` implementation still works.

### 4. CLI, profiles and campaign control

`krum` is a console script (`krum = krum.orchestration.cli:main`). The
implemented commands are:

```bash
krum run experiments/experiment.py \
  [--phase NAME ...] [--experiment NAME ...] \
  [--force] [--root DIR] [--campaign-id ID] \
  [--profile NAME] [--config PATH] \
  [--no-tui] [--no-progress]

krum pause  <campaign-id> [--root DIR] [--profile NAME] [--config PATH]
krum resume <campaign-id> [--root DIR] [--profile NAME] [--config PATH]
krum cancel <campaign-id> [--root DIR] [--profile NAME] [--config PATH] [--force]
krum status <campaign-id> [--root DIR] [--profile NAME] [--config PATH] [--json]
```

`krum run` loads the declaration file, calls `campaign()`, applies filters,
resolves the selected profile, runs the local campaign with one shared panel,
writes the event log and prints the campaign report. The manifest records the
resolved `backend` and `profile` names.

Control commands find the campaign directory from `--root`, the profile's
`campaign_dir`/`root` option, or the default `.krum/campaigns`. They load the
manifest and dispatch to the backend selected by the profile/manifest:

- `krum pause` and `krum resume` are cooperative: pause blocks before the next
  job, never killing a running job;
- `krum cancel` requests a clean stop after the current job; `--force` also
  sends SIGINT to a local controller;
- `krum status` returns the state snapshot, including phase, experiment,
  current job, completion counters, pid liveness, pending pause/cancel
  requests, and can emit JSON with `--json`;
- an unknown profile or backend gives an explicit error instead of falling
  back silently.

For the local backend, the controller writes an atomic `state.json` next to
`manifest.json` and reads request files under `control/` (`pause`, `cancel`).
The state file records controller pid, status, phase/experiment/job, counters
and timestamps so out-of-process commands work from another terminal or
script. A running campaign is `stale` if its pid is gone without a terminal
state.

Planned commands use the same event files and are not implemented yet:

- `krum watch <campaign-id>` attaches a read-only TUI to an existing campaign
  by tailing/merging its JSONL events; `q` detaches without stopping jobs;
- `krum submit experiment.py ... --profile NAME` submits jobs through a remote
  backend; by default it may attach the same monitor, `--detach` returns the
  campaign id;
- `krum retry <campaign-id>` re-submits failed/unstarted work; completed jobs
  are reused from each independent orchestrator's cache;
- `krum submit experiment.py ... --profile NAME` submits jobs through a remote
  backend; by default it may attach the same monitor, `--detach` returns the
  campaign id.

`watch` is not a second renderer: it consumes the same events and drives the
same panel logic, so local and remote views stay consistent.

### 5. Backends, profiles, and customization

"Backend" and "profile" are distinct concepts:

- **backend** = execution mechanism (`local`, `slurm`, later `ssh`,
  `kubernetes`, `pbs`, ...);
- **profile** = a named set of settings for one site/user, such as
  `jean-zay`, `gpu-lab`, `mon-cluster`.

Profiles are data, not code, loaded from `.toml`, `.json` or `.yaml`/`.yml`
(YAML only when PyYAML is installed). Recognised file names include `krum.*`,
`profile.*`, `profiles.*`. They live in:

- project-level: `krum.toml` at the project root, committed for reproducible
  site/partition defaults;
- user-level: `~/.config/krum/profiles.toml` for personal paths/accounts;
- explicit `--config PATH` for a one-off file;
- environment expansion (`$WORK`, `$USER`, ...) is supported;
- precedence for `run`: CLI `--root` and flags > experiment `resources` >
  profile > backend defaults. For control commands, the profile/manifest
  identifies the backend;
- secrets are not stored in profiles; credentials stay in environment or
  provider mechanisms.

Example:

```toml
[profiles.jean-zay]
backend = "slurm"
partition = "cpu_p1"
account = "my_project"
time = "02:00:00"
modules = ["python/3.14"]
work_dir = "$WORK/krum"
campaign_dir = "$WORK/krum-campaigns"
sbatch_options = ["--hint=nomultithread"]
setup = ["source $WORK/envs/krum/bin/activate"]
```

Precedence from lowest to highest:

1. backend defaults;
2. selected profile;
3. `resources` on the `Phase`/`Experiment` in `experiment.py`;
4. CLI flags (`--partition`, `--time`, `--account`, ...).

`jean-zay` is only a profile; the Slurm backend itself is generic and does not
hardcode CNRS paths. Other backends can be registered as Python entry points
under the `krum.backends` group, implementing the same contract as the
built-in runner (`prepare`, `submit`, `status`, `cancel`, event source).

### 6. Slurm / Jean Zay and multi-host path

The event schema and independence rules are deliberately host-agnostic.

For Jean Zay, the intended flow is:

1. run `krum submit` on the login node; the CLI owns the campaign and keeps
   the TUI local;
2. store campaign state/events/results on shared `$WORK`/`$SCRATCH`, never
   `$HOME`;
3. `submit` checks/prepares the environment on shared storage and submits one
   `sbatch` job per experiment through the generic Slurm backend;
4. each compute-node worker runs `krum worker` (no TUI), builds only its own
   independent `Orchestrator`, uses `uv run --offline --frozen` where needed,
   and emits the same JSONL events plus heartbeat/status files;
5. phase dependencies use Slurm `--dependency=afterok:<jobids>`; failure or
   timeout prevents dependents from starting;
6. the login-node CLI or `krum watch` reads events and Slurm state
   (`sacct`/`squeue`) to detect killed/OOM/timed-out jobs; because each
   orchestrator stages jobs before atomic promotion, a killed job leaves no
   false DONE marker and cache reuse resumes from completed jobs;
7. no inbound network port is required on compute nodes; shared filesystem is
   the transport.

Later multi-host execution reuses the same design:

- `ExperimentRunner`/backend adapters can submit to SSH hosts, an agent or a
  distributed scheduler;
- each host runs independent orchestrators/stores and reports events;
- the controller display aggregates lifetime, ETA, host, phase, experiment
  and job info;
- job identity must continue to record each host's environment fingerprint
  (platform, accelerator, lock/packages) so cache entries are only reused
  where valid.

The harder variant — one single experiment's job queue split across hosts —
is deferred; it will require distributed queue/cache coordination or explicit
queue sharding, not merely a new display adapter.

## Alternatives considered

- **Share one `Orchestrator` across experiments**: rejected; it couples stores,
  queues, provenance and cache invalidation, contradicting experiment
  independence.
- **Let each experiment keep printing its own Rich panel under a campaign
  wrapper**: rejected; banners reset, panels fight over the terminal, no
  global ETA, and make theory produces six disconnected summaries.
- **Put campaign display directly inside `Orchestrator`**: rejected; mixes
  execution state with presentation and prevents a later read-only watch or
  remote worker from reusing the view.
- **Use sockets/ports as the primary Slurm transport**: rejected for Jean Zay;
  compute nodes are batch nodes without inbound connectivity, while shared
  filesystem append-only JSONL works and is naturally inspectable.
- **Only improve `Makefile`s with a wrapper script**: rejected; the Makefile
  cannot expose job-level progress, cache counts, retries or a global panel
  without a proper event contract in krum.

## Current implementation and roadmap

Implemented in this slice:

- `krum.orchestration.campaign`: `Campaign`, `Phase`, `Experiment`,
  `CampaignEvent`, `JsonlEventSink`, `read_events`, `StageProgress`,
  `CampaignResult`, `StageResult`;
- `Orchestrator.drain(..., progress=...)` override;
- shared global UI through existing progress renderers with campaign heading
  and summary title;
- `krum run` CLI, filters, flags, manifest and per-experiment JSONL event
  logs;
- TOML/JSON profile loader (optional YAML) with project/user discovery,
  environment expansion and `--profile` / `--config` selection;
- backend protocol and registry, `LocalBackend`, custom backends through the
  `krum.backends` entry point group or `register_backend`;
- `krum pause`, `krum resume`, `krum cancel --force`, `krum status --json`
  for local campaigns via control files and atomic `state.json`;
- `krum plan` dry-run with cache reasons and duration estimates, `krum watch`
  read-only event replay/follow, `krum logs`, `krum retry`, `krum report`
  (Markdown/JSON/HTML) and per-campaign `summary.json` (see
  [adr-2026-12-19-campaign-observation-planning.md]);
- cooperative pause/cancel hooks before jobs in `Orchestrator.drain`, with
  clean `cancelled`/`stopped` statuses and preserved cached results;
- tests covering phase ordering, independent stores, cache events, filters,
  failure stop/events, log capture/restoration, CLI loading/filtering,
  profiles, live pause/resume/cancel, custom backend dispatch, plans, watch,
  logs, reports and retry.

Not yet implemented (next slices):

- TUI keyboard navigation/search, `space` control, open-folder, terminal
  title/bell, cache inspection/cleanup, profile/doctor tooling;
- generic remote backend contract and Slurm/Jean Zay `submit`/worker/events;
- `--keep-going`/skip-failed and attempt history;
- automatic intra-job metric progress (including subprocess IPC);
- live UI tests with pseudo-terminals;
- campaign-level parallel experiment scheduling and multi-host transport;
- event retention/rotation policy for very chatty jobs.

Known limits to keep in mind:

- subprocess-runner child prints that bypass Python's `sys.stdout` (native
  child descriptors) are not captured as log events yet;
- global ETA uses the planned run count from the initial `plan()`; retry
  attempts may make it slightly optimistic;
- event stores are append-only and currently unbounded per campaign.
