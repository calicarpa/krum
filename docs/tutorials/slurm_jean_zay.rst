Slurm and Jean Zay runbook
==========================

The Slurm backend is generic: it reads scheduler commands, resources and setup
from a profile. Nothing Jean-Zay-specific is built into krum; the profile below
is an example starting point for the CNRS Jean Zay cluster.

1. Prepare the project on shared storage
----------------------------------------

Put the repository, datasets, stores, campaign root and event logs on shared
storage visible from both the login node and compute nodes: ``$WORK`` or
``$SCRATCH``, **not** ``$HOME``. Sync the project environment on the login
node first, including krum and your project dependencies, so compute nodes can
run offline:

.. code-block:: bash

   cd "$WORK/my-study"
   uv sync --frozen --group campaigns

Example ``krum.toml`` in the project:

.. code-block:: toml

   default_profile = "local"

   [profiles.local]
   backend = "local"
   campaign_dir = "$WORK/my-study/results/campaigns"

   [profiles.jean-zay]
   backend = "slurm"
   partition = "cpu_p1"
   account = "my_project"
   time = "02:00:00"
   cpus_per_task = 4
   modules = ["python/3.14"]
   setup = ["cd $WORK/my-study"]
   work_dir = "$WORK/my-study"
   campaign_dir = "$WORK/my-study/results/campaigns"
   # Use the already-synced project environment; no network on compute nodes:
   python = "uv run --offline --frozen python"
   sbatch_options = ["--hint=nomultithread"]

For GPU experiments, create another profile with ``gres = "gpu:1"``,
``partition = "gpu_p1"`` and a longer ``time``. A single campaign can also mix
CPU and GPU experiments: each experiment's ``resources`` mapping overrides the
selected profile for that experiment only (partition, account, qos, time,
nodes, ntasks, cpus_per_task, mem, gres/gpus, sbatch_options, modules, setup,
work_dir, python and worker_command). ``gres`` and ``gpus`` replace each other
when overridden. For example, keeping theory on CPU and running applied work on
a GPU in the same campaign:

.. code-block:: python

   def campaign() -> Campaign:
       return Campaign(
           "cpu-gpu-study",
           [
               Phase(
                   "theory",
                   [
                       Experiment(
                           "e1 exactness",
                           build=build_e1,
                           resources={"partition": "cpu_p1", "cpus_per_task": 4},
                       ),
                       Experiment(
                           "e2 scaling",
                           build=build_e2,
                           resources={"partition": "cpu_p1", "time": "04:00:00"},
                       ),
                   ],
               ),
               Phase(
                   "applied",
                   [
                       Experiment(
                           "e8 image barycenter",
                           build=build_e8,
                           finalize=finalize_e8,
                           resources={
                               "partition": "gpu_p1",
                               "gres": "gpu:1",
                               "cpus_per_task": 8,
                               "time": "04:00:00",
                           },
                       ),
                   ],
               ),
           ],
       )

Experiments within a phase are submitted as independent jobs with their own
sbatch options and can run concurrently. The generated script for each
experiment reflects its overrides; inspect them with ``--dry-run``.

Multi-GPU inside one experiment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The worker executes one process per experiment and has no ``torchrun``/DDP
rank launcher. A single experiment can request several GPUs with
``resources={"partition": "gpu_p1", "gres": "gpu:2"}`` (or ``gpus=2``) and
use the visible devices in its own code, but krum will not shard the job across
ranks or aggregate per-rank metrics automatically. To run independent GPU
experiments in parallel, keep them as separate experiments in the same phase
with ``gres="gpu:1"`` each. True multi-GPU-per-experiment support requires a
rank-aware launcher/worker protocol and remains on the roadmap.

2. Dry-run and inspect the sbatch scripts
-----------------------------------------

.. code-block:: bash

   uv run krum submit campaign.py --profile jean-zay --phase theory --dry-run

Dry-run writes scripts under ``<campaign-root>/<campaign-id>/slurm/`` and logs
paths under ``logs/`` without calling ``sbatch``. Open one script to verify:

.. code-block:: bash

   #SBATCH --job-name=krum-theory--e1
   #SBATCH --output=.../logs/theory--e1.out
   #SBATCH --partition=cpu_p1
   #SBATCH --account=my_project
   #SBATCH --time=02:00:00
   #SBATCH --cpus-per-task=4
   #SBATCH --dependency=afterok:<previous-phase-job-ids>
   set -euo pipefail
   module load python/3.14
   cd $WORK/my-study
   uv run --offline --frozen python -m krum.orchestration.worker \
     --campaign-dir <campaign-dir> \
     --definition <definition-path> \
     --phase theory --experiment e1

The actual job id values appear in scripts only on real submission; dry-run
uses readable placeholders such as ``afterok:<jobs-from-theory>`` and
``afterany:<all-experiment-jobs>``.

3. Submit and monitor
---------------------

.. code-block:: bash

   # Submit and attach the same panel locally on the login node
   uv run krum submit campaign.py --profile jean-zay --phase theory

   # Or submit and detach, returning the campaign id
   uv run krum submit campaign.py --profile jean-zay --detach --campaign-id study-1

   # Attach later from any machine with access to the shared campaign root
   uv run krum watch study-1 --root "$WORK/my-study/results/campaigns"
   uv run krum status study-1 --root "$WORK/my-study/results/campaigns" --json

Submission creates:

- one ``sbatch`` job per selected experiment;
- experiments in the same phase can run in parallel;
- later phases have ``afterok`` dependencies on every job of the previous
  phase;
- a finalizer job with ``afterany`` dependency on all submitted jobs, which
  runs ``python -m krum.orchestration.worker --finalize`` to emit
  ``campaign_finished``, update ``state.json`` and write ``summary.json``;
- ``heartbeats/<phase>--<experiment>.json`` while each experiment worker runs.

Compute nodes never run the TUI. Workers build one independent orchestrator,
write JSONL events and logs to shared storage; the login node reads them and
renders the same panels/views. No inbound sockets are needed.

4. Control and diagnose
-----------------------

.. code-block:: bash

   uv run krum status study-1 --root ... --json
   uv run krum pause study-1 --root ...     # scontrol suspend on job ids
   uv run krum resume study-1 --root ...    # scontrol resume
   uv run krum cancel study-1 --root ...    # scancel on job ids

``status`` merges event state with
``squeue -h -j <ids> -o "%i %T %N %b"`` and falls back to
``sacct -n -P -j <ids> -o JobID,State,ExitCode`` for terminal states missing
from the queue. Each job reporting includes its scheduler state, node and
requested GRES/GPU (from ``squeue`` or the experiment resources) plus its
heartbeat. Heartbeat files record host, Slurm job id, partition and visible
GPUs when available, in addition to pid and timestamp. Each job also reports
``heartbeat_age_seconds``, ``retryable`` and ``stalled``; the top-level
``alerts`` list contains ``stalled_worker`` entries when a ``RUNNING`` job's
heartbeat is older than the profile's ``heartbeat_timeout`` option (default
300 seconds; set ``0`` to disable). Typical states to watch for:

- ``PENDING`` / ``RUNNING``: normal scheduling;
- ``COMPLETED``: job finished (check event ``experiment_finished`` status);
- ``TIMEOUT`` / ``OUT_OF_MEMORY`` / ``NODE_FAIL``: terminal failures visible
  even when the job died without emitting an event (``retryable: true``);
- ``stale``/heartbeat age: a worker stopped updating
  ``heartbeats/<phase>--<experiment>.json``; inspect ``logs/<phase>--<exp>.out``.

5. Retry after transient failures
---------------------------------

.. code-block:: bash

   uv run krum retry study-1 --root ... --detach --campaign-id study-1-retry

   # Attached submit/retry can resubmit TIMEOUT/OOM/NODE_FAIL work automatically
   uv run krum submit campaign.py --profile jean-zay --auto-retry 1

``retry`` on a Slurm campaign reloads the definition recorded in the manifest,
keeps only experiments whose last status is not ``done``, and submits them as
a new campaign under the same root (a new id unless ``--campaign-id`` is
passed). Already completed experiments are not resubmitted; their caches stay
valid. Fixing a code bug changes job keys, which is expected and prevents
reusing stale/invalid results; retry is most useful for transient
environmental failures (timeout, OOM, node failure, missing file).

While attached (without ``--detach``), ``submit --auto-retry [N]`` and
``retry --auto-retry [N]`` (default count 1 when the value is omitted) inspect
the scheduler terminal states after each monitor ends. If unfinished
experiments ended in ``TIMEOUT``, ``OUT_OF_MEMORY`` or ``NODE_FAIL``, krum
resubmits the unfinished subset as a new campaign id and continues watching,
up to ``N`` times. Completed experiments stay cached; application failures and
cancelled/stopped campaigns are not auto-retried. Each automatic resubmission
keeps the same resource request.

6. Jean Zay checklist
---------------------

- Never run heavy compute or the Rich TUI on login nodes; run only the CLI
  observer/control there and experiments inside Slurm allocations.
- Keep stores and campaigns on ``$WORK``/``$SCRATCH``; reserve ``$HOME`` for
  tiny config files.
- Pre-sync ``uv`` environments on shared storage; use
  ``python = "uv run --offline --frozen python"`` or an explicit activated
  environment in ``setup``.
- Verify accounts/partitions/time limits with ``--dry-run`` before submitting
  a large sweep.
- Check generated logs for module/env problems before launching many jobs.
- Current backend submits one job per experiment (not a Slurm array); phases
  are ordered, experiments within a phase may run concurrently. ``watch`` and
  the TUI track concurrent jobs by key (running count, per-job timeline,
  metrics and host/GPU details). Multi-host transport, rank-aware
  multi-GPU-per-experiment launch and job-level sharding remain future work.
