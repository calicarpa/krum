# Generic submission backends and first Slurm implementation

Date: 2026-12-19

Status: accepted; Lot 3 implemented

## Context

The local campaign runner and the event/control protocol are in place (previous
ADRs). Remote execution must stay backend-agnostic so other users can add
SSH/Kubernetes/PBS/etc. through plugins, while Slurm/Jean Zay is the first
concrete implementation. Requirements:

- independent experiments still own their stores and caches;
- CLI owns submission, monitoring and control; compute nodes do not run the
  TUI;
- no inbound network sockets on batch nodes: events and artifacts use the
  shared filesystem;
- profile settings select the backend and configure site-specific scheduler
  options;
- dry-run must let users inspect generated scripts before submitting.

## Decision

### 1. Generic submission contract

`krum.orchestration.backends` defines two protocols:

- `Backend`: control (`pause`, `resume`, `cancel`, `status`) — already used by
  local controls;
- `SubmitBackend`: optional `submit(SubmissionRequest) -> str` for backends
  that execute campaigns.

Data objects are backend-neutral:

- `SubmissionRequest(campaign_id, title, directory, root, definition, profile,
  phases, dry_run)`;
- `PhaseSubmission(name, experiments)`;
- `ExperimentSubmission(name, resources)`.

`submit_campaign(...)` prepares the campaign directory exactly like a local
run: manifest (including stores, metadata, resources, definition), atomic
`state.json`, `events/campaign.jsonl` with `campaign_started`, and then calls
`backend.submit(request)`. A backend that lacks `submit` fails with a clear
message. Third-party backends register through the `krum.backends` entry point
group as before; Slurm is lazily resolved when `get_backend("slurm")` is
called.

`krum submit DEFINITION [--phase ...] [--experiment ...] [--profile ...]
[--config ...] [--root ...] [--campaign-id ...] [--dry-run] [--detach]` uses
this contract. By default it attaches `krum watch` to the newly submitted
campaign; `--detach` prints the campaign id and returns; `--dry-run` invokes
the backend's script generation without scheduler calls.

### 2. Worker protocol

`python -m krum.orchestration.worker` (also used by generated scripts) has two
modes:

- experiment worker: `--campaign-dir DIR --definition FILE --phase P
  --experiment E` loads the declaration, selects that one experiment, builds
  its independent `Orchestrator`, drains with a `StageProgress` writing to
  `events/<phase>--<experiment>.jsonl`, captures logs, calls `finalize` only on
  full success, and emits `experiment_started` / `experiment_finished` with
  counts and error. Exit code is non-zero on failure/stop;
- finalizer: `--campaign-dir DIR --finalize` reads all events/report, derives
  `done` (all experiments done), `failed` (any failed) or `stopped` (otherwise),
  emits `campaign_finished` into `events/campaign.jsonl`, updates `state.json`
  through `CampaignControl`, and writes `summary.json`.

No TUI is created on compute nodes; `NullProgress` drives the existing
`StageProgress` adapter, so event/log semantics match local runs exactly.
On compute nodes the stdout/stderr lines are still emitted to the Slurm log
file while also being captured as `log` events.

### 3. Slurm backend

`SlurmBackend` is generic over clusters; nothing Jean-Zay-specific is
hardcoded. Profile options control:

- scheduler commands: `sbatch`, `squeue`, `scancel`, `scontrol` (defaults are
  the standard binary names);
- resources: `partition`, `account`, `qos`, `time`, `nodes`, `ntasks`,
  `cpus_per_task`, `mem`, `gres` or `gpus`;
- `sbatch_options` list (extra raw options), `modules` (module load lines),
  `setup` (shell lines), `work_dir` (cd before worker), `worker_command`
  override, or `python` (command prefix, default current `sys.executable`);
- campaign root is resolved from `--root`, profile `campaign_dir/root`, or
  the declaration root; shared `$WORK/$SCRATCH` paths are recommended.

Submission behavior:

1. One sbatch script per selected experiment in `DATADIR/slurm/` and log path
   in `DATADIR/logs/<phase>--<experiment>.out`.
2. Experiments in the same phase have no dependency among themselves; all
   experiments of phase N+1 get `#SBATCH --dependency=afterok:<ids of phase N>`
   so phases run sequentially while experiments within a phase can run in
   parallel.
3. One finalizer job is submitted with `#SBATCH --dependency=afterany:<all
   experiment ids>` and runs `worker --finalize`.
4. `--dry-run` writes the same scripts with readable placeholders
   (`afterok:<jobs-from-phase>`, `afterany:<all-experiment-jobs>`) and makes no
   scheduler command calls.
5. Submitted job ids/scripts/logs/dependencies are recorded in the existing
   manifest under `slurm_jobs`; control state is updated to `submitted`.

Control/status on Slurm:

- `cancel` runs `scancel` on all recorded job ids and updates state;
- `pause` runs `scontrol suspend` on job ids; `resume` runs
  `scontrol resume`;
- `status` merges `report.build_report` (events/state) with optional
  `squeue -h -j <ids> -o "%i %T"` output, exposing per-job
  `phase/experiment/role/job_id/state` (PENDING/RUNNING/etc);
- command failures raise clear `ValueError`s with stderr/stdout.

The generated worker runs in the project environment: users on Jean Zay can
set `python = "uv run --offline --frozen python"` in the profile (after
syncing the environment on shared storage), or load modules/setup lines in the
profile. No network is required on compute nodes.

Limitations of this first implementation:

- `krum retry` remains local synchronous; retrying a Slurm campaign requires
  resubmission (future backend retry support);
- dependent phases cancelled by Slurm dependencies may leave pending jobs;
  the finalizer runs after all submitted jobs and records what actually
  completed;
- batch-level timing/heartbeats and `sacct` fallback for requeued/killed jobs
  are future work.

### 4. Independence and shared storage

- Each Slurm experiment job builds its own orchestrator/store; no
  orchestrator or cache lock is shared between concurrent jobs.
- Stores and campaign roots must live on a shared filesystem accessible from
  login and compute nodes; events are per-experiment append-only files merged
  by timestamp just like local runs, so `watch`, `logs`, `report` and
  `status` work unchanged.
- Scripts use the declaration path recorded at submit; generated worker args
  are shell-quoted.

## Alternatives considered

- **One sbatch job per phase**: rejected; loses parallelism between
  independent experiments and makes one infrastructure failure hide all
  phase results.
- **One sbatch job for the whole campaign**: rejected; resource requests
  (CPU vs GPU) and failure containment differ per experiment.
- **Local sockets/ports for worker events**: rejected; batch nodes usually
  have no inbound connectivity; shared filesystem JSONL satisfies the existing
  event contract.
- **Hardcoded Jean-Zay profile in core**: rejected; profiles are data and
  backend is generic Slurm with configurable commands/options.
- **Run TUI on compute nodes**: rejected; batch nodes have no terminal; the
  controller remains on login node and attaches via `watch`.

## Current implementation and roadmap

Implemented:

- `SubmissionRequest` / phase / experiment descriptors and `SubmitBackend`;
- `krum.orchestration.submit`, `slurm` backend, worker/finalizer module;
- `krum submit ... [--dry-run] [--detach]` and lazy Slurm registration;
- manifest `slurm_jobs`, scheduler control/status, dry-run scripts;
- tests in `tests/orchestration/test_slurm.py` (script/dependency dry-run,
  fake sbatch/scancel/scontrol/squeue, real worker+finalizer event flow, CLI
  dry-run).

Next (Lot 4+):

- automatic intra-job metric progress via `Metric.push` and subprocess IPC;
- `--keep-going`/skip-failed and attempt history;
- Slurm retry/resubmit, heartbeat and `sacct` timeout/OOM detection;
- Slurm array/max-parallel scheduling and multi-host transport;
- richer TUI selection/filter polish.

## Addendum: per-experiment resources and parallel-job TUI

`Experiment.resources` is now applied by `SlurmBackend` as a per-experiment
overlay over the selected profile when generating `#SBATCH` options and script
setup (`partition`, `account`, `qos`, `time`, `nodes`, `ntasks`,
`cpus_per_task`, `mem`, `gres`/`gpus`, `sbatch_options`, `modules`, `setup`,
`work_dir`, `python`, `worker_command`). Overriding either `gres` or `gpus`
replaces the other. The request is recorded in manifest `slurm_jobs` entries,
so one campaign can run theory on CPU and applied experiments on GPUs.

`watch` and the TUI now track jobs by key instead of assuming a sequential
drain. Concurrent workers can emit interleaved `job_started`, `job_progress`,
`job_done` and `job_failed` events; each job keeps its own status, duration,
latest metric, phase/experiment, host, Slurm job id and visible GPUs. The
status panel shows `N running` when several jobs are active, the jobs view
includes a host/GPU column, and the timeline shows per-job context and metric.
Worker events and heartbeat files include host, Slurm job id, partition and
`CUDA_VISIBLE_DEVICES` when available; `SlurmBackend.status` parses
`squeue -o "%i %T %N %b"` for node/GRES details while remaining tolerant of
two-column output, and exposes heartbeat host/GPU context.

Multi-GPU *within a single experiment* remains unsupported: one worker runs one
experiment process with a sequential orchestrator, without torchrun/DDP rank
awareness or cross-rank aggregation. An experiment may request `gres=gpu:N`
and use the devices itself, or independent experiments can each request one
GPU in parallel. First-class multi-GPU needs a rank-aware launcher/worker
protocol and per-rank event/metric handling.
