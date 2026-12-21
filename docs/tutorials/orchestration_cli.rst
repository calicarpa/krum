Orchestration CLI, campaigns and backends
=========================================

This tutorial covers the ``krum`` command line: defining a campaign of
independent experiments, running it locally with a live panel, inspecting and
pruning caches, controlling execution, using profiles and submitting the same
declaration to Slurm.

Installation
------------

The library and CLI are installed from the project or from PyPI:

.. code-block:: bash

   uv add krum              # inside a project (recommended for running experiments)
   uv run krum --help
   # or, for the standalone CLI tool:
   uv tool install krum

.. note::

   ``krum run`` imports your declaration and experiment modules in the
   interpreter running the command. With a project virtual environment use
   ``uv run krum ...`` so your project dependencies are available. A global
   ``uv tool install`` is convenient for commands that only read campaign
   metadata (``status``, ``report``, ``logs``, ``watch``, ``cache``).

The ``krum`` command groups:

.. list-table::
   :widths: 22 78

   * - ``krum run``
     - Run a declared campaign locally with the interactive panel.
   * - ``krum plan``
     - Dry-run: cache decisions, reasons and duration estimates.
   * - ``krum watch`` / ``logs`` / ``report``
     - Replay or inspect a campaign from its persisted JSONL events.
   * - ``krum pause`` / ``resume`` / ``cancel`` / ``status``
     - Control a campaign through its backend.
   * - ``krum retry``
     - Re-run failed or unfinished work using the cache.
   * - ``krum submit``
     - Submit a campaign to a remote backend (Slurm first).
   * - ``krum cache`` / ``profiles`` / ``doctor`` / ``completion``
     - Maintenance, diagnostics and shell completion.

Output style
------------

Human-readable outputs share one Rich layout: rounded tables with left-aligned
titles, colored statuses and lowercase headers. ``krum status`` renders
``Status`` plus optional ``Jobs``, ``Heartbeats`` and ``Alerts`` tables;
``krum doctor`` shows ``✓ ok``/``! warn``/``✗ fail`` rows; ``krum campaign
list``, ``krum profiles list|show``, ``krum cache list`` and ``krum plan``
render tables, and ``krum run``/local ``krum retry`` finish with a stage result
table. Errors are red ``✗ Error · <command>`` panels with a clear message and a
next-step hint (for example selectors for ``cache clean``), still on stderr
with exit code 2. ``--json``, ``krum logs`` and ``krum watch --logs`` stay
machine/pipeline friendly.

Shell completion
----------------

``krum completion SHELL`` prints a completion script for ``zsh``, ``bash`` or
``fish``. It completes commands/options, campaign ids and titles, profile
names, ``--phase``/``--experiment`` values and local declaration/config paths.

For ``zsh`` (macOS default):

.. code-block:: bash

   mkdir -p ~/.zfunc
   uv run krum completion zsh > ~/.zfunc/_krum
   # Add once to ~/.zshrc:
   fpath=(~/.zfunc $fpath)
   autoload -Uz compinit && compinit

For ``bash``:

.. code-block:: bash

   eval "$(uv run krum completion bash)"

For ``fish``:

.. code-block:: fish

   uv run krum completion fish | source

The generated script embeds the current executable path; regenerate it if
the project virtualenv moves. From the repository root in ``zsh``, completion
finishes campaign ids/titles such as ``demo-study``, the ``local`` profile and
``--phase``/``--experiment`` values after ``uv run krum ...``.

Declaring a campaign
--------------------

Create a ``campaign.py`` that returns a :class:`~krum.orchestration.Campaign`.
The filename is only a convention: the CLI accepts any Python file defining a
callable ``campaign()``. A campaign contains phases; each phase contains
independent experiments.
Each experiment's ``build`` returns its own
:class:`~krum.orchestration.Orchestrator` with jobs already enqueued and does
**not** drain it itself. The optional ``finalize`` runs only after that
experiment succeeds completely.

.. code-block:: python

   from pathlib import Path

   from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase


   def train(seed: int, rounds: int = 4) -> None:
       loss = Metric("loss", dtype=float)
       for step in range(rounds):
           loss.push(step, 1.0 / (step + seed + 1))


   def build_e1() -> Orchestrator:
       orch = Orchestrator(Path("results/e1"), progress=False)
       for seed in (1, 2, 3):
           orch.run(train, seed=seed)
       return orch


   def finalize_e1(orch: Orchestrator) -> None:
       # Called only when every job of the experiment succeeded.
       orch.get("loss").to_csv("results/e1/loss.csv")


   def campaign() -> Campaign:
       return Campaign(
           title="my-study",
           root="results/campaigns",
           phases=[
               Phase(
                   "theory",
                   [
                       Experiment(
                           "e1",
                           build=build_e1,
                           finalize=finalize_e1,
                           description="baseline sweep",
                           tags=("theory",),
                           expected_seconds=12.0,
                       ),
                   ],
               ),
           ],
       )

``Experiment`` accepts optional ``resources`` metadata for remote backends
(partition, GPU count, etc.), ``description``, ``tags`` and
``expected_seconds`` (used by ``krum plan`` when no historical durations
exist). Every experiment keeps its own store, cache and queue: campaigns only
share the display and event log.

Running locally
---------------

.. code-block:: bash

   uv run krum run campaign.py
   uv run krum run campaign.py --phase theory
   uv run krum run campaign.py --experiment e1 --force
   uv run krum run campaign.py --keep-going

``krum run`` writes a manifest, ``state.json``, ``summary.json`` and
``events/*.jsonl`` under ``results/campaigns/<campaign-id>/`` and prints the
campaign id and report. Useful flags:

- ``--phase NAME`` / ``--experiment NAME`` (repeatable) select subsets;
- ``--force`` ignores valid cache entries;
- ``--keep-going`` continues with later experiments after a failure;
- ``--bell`` rings the terminal bell at the end;
- ``--summary-json`` prints one machine-readable report to stdout;
- ``--no-tui`` forces the plain single-line fallback;
- ``--no-progress`` disables the live display while still writing events.

Interactive panel
^^^^^^^^^^^^^^^^^

On a wide interactive terminal, the panel takes the full terminal height with
logs above and a pinned status/command panel at the bottom. Job logs and live
metrics pushed through ``Metric.push()`` appear automatically; no extra API is
required in experiment code.

.. code-block:: text

   ┌──────────────────────────────────────────────────────────────────────┐
   │ ◈ Krum 0.10.1 · the Library · my-study                               │
   │   running seed=1                                                     │
   │   loss=0.42 @ 30                                                     │
   │                                                                      │
   ├──────────────────────────────────────────────────────────────────────┤
   │ ◈ Krum 0.10.1 · running                                              │
   │ sweep · 6 jobs · 0 cached                                            │
   │ ━━━━━━━━━━━━━━━━━━━━━━ 3/6 · 3 run · 1 cached                       │
   │ elapsed 14.000 s · ETA 2.000 s · 314.0 ms/job                        │
   │ ▶ theory · e1 · seed=2 · loss=0.42 @ 30                             │
   │ q quit  p jobs  l logs  t timeline  e error  space pause  o open     │
   └──────────────────────────────────────────────────────────────────────┘

.. list-table::
   :widths: 16 84

   * - ``q``
     - Stop the campaign after the current job.
   * - ``p``
     - Open the jobs list; ``j``/``k`` or Up/Down select a job and ``Enter`` opens its
       timeline.
   * - ``l``
     - Browse captured logs; ``/`` searches, ``y`` copies the last matching
       line.
   * - ``t`` / ``e``
     - Timeline of the current/last job / last failure.
   * - ``r``
     - Retry the failed job while waiting on an error.
   * - ``s``
     - Skip the failed experiment and continue with later ones (while waiting).
   * - ``c`` / ``C``
     - ``c`` cycles failure copy formats: Markdown → agent prompt → JSON;
       ``C`` copies JSON directly. Uses OSC 52 clipboard sequences.
   * - ``space``
     - Cooperative pause/resume before the next job.
   * - ``o``
     - Open the failed/selected job folder.
   * - ``?`` / ``Esc``
     - Toggle help / leave the current view.

On a non-TTY, ``--no-tui``, a dumb terminal (``TERM=dumb``), or narrow stream,
the panel falls back to a plain line with no banner. ``NO_COLOR`` disables
ANSI colors without affecting layout; prefix ``TERM=xterm-256color`` in a
terminal that reports ``dumb`` to see the full panel.

Dry-run planning
----------------

Before running an expensive sweep, ask what would happen without executing
anything:

.. code-block:: bash

   uv run krum plan campaign.py
   uv run krum plan campaign.py --phase theory --verbose
   uv run krum plan campaign.py --json

``plan`` reports for every phase/experiment:

- total jobs, jobs that would run and jobs already cached;
- aggregated cache-miss reasons (``no recorded result``, ``forced``,
  ``packages changed``, changed callee, etc.);
- an estimated duration from completed historical jobs in that experiment's
  store, falling back to ``expected_seconds × runs`` when available.

Profiles and configuration
---------------------------

Profiles separate site/user configuration from experiment declarations. A
profile is a named mapping whose ``backend`` key selects the execution backend
(``local`` or ``slurm``; custom backends register through the
``krum.backends`` entry point group).

Profiles are read from TOML, JSON, or YAML (YAML requires PyYAML installed).
Recognised filenames are ``krum.toml``, ``profile.toml``, ``profiles.toml``
(and JSON/YAML variants). Discovery order is:

1. project ``krum.toml``/``profile.toml`` from the working directory;
2. user config in ``~/.config/krum/`` (overrides matching project fields);
3. explicit ``--config PATH`` (only that file).

Select a profile with ``--profile NAME``, the ``KRUM_PROFILE`` environment
variable, or ``default_profile = "..."`` in the config. ``$VAR`` environment
variables inside profile values are expanded. Secrets should stay in the
environment or provider credentials, not in config files.

Example ``krum.toml`` for a generic Slurm cluster:

.. code-block:: toml

   default_profile = "local"

   [profiles.local]
   backend = "local"

   [profiles.jean-zay]
   backend = "slurm"
   partition = "cpu_p1"
   account = "my_project"
   time = "02:00:00"
   modules = ["python/3.14"]
   setup = ["source $WORK/envs/krum/bin/activate"]
   work_dir = "$WORK/my-study"
   campaign_dir = "$WORK/krum-campaigns"
   # Use the project environment on compute nodes without network access:
   python = "uv run --offline --frozen python"
   sbatch_options = ["--hint=nomultithread"]

Profile precedence for a run: CLI flags (``--root`` etc.) > experiment
``resources``/optional fields > profile values > backend defaults. Control
commands resolve the backend recorded in the campaign manifest, using the
profile name to recover backend options.

Inspect and validate profiles:

.. code-block:: bash

   uv run krum profiles list
   uv run krum profiles show jean-zay --json
   uv run krum doctor campaign.py --profile jean-zay
   uv run krum doctor --config ./krum.toml

``krum doctor`` checks Python/krum/Rich, TTY/TERM/NO_COLOR, configuration and
profile resolution, backend registration, optional declaration loading and
``uv``.

Observation, logs and reports
-----------------------------

Every campaign persists append-only JSONL events (one file per experiment plus
``campaign.jsonl``) and a ``summary.json``:

.. code-block:: bash

   uv run krum watch <campaign-id>
   uv run krum campaign list --root results/campaigns
   uv run krum campaign list --root results/campaigns --json
   uv run krum watch <campaign-id> --no-tui
   uv run krum watch <campaign-id> --summary-json

   uv run krum logs <campaign-id>
   uv run krum watch <campaign-id> --logs
   uv run krum logs <campaign-id> --experiment e1 --follow
   uv run krum logs <campaign-id> --no-prefix > logs.txt

   uv run krum report <campaign-id>
   uv run krum report <campaign-id> --format md|json|html --output report.html

``watch`` is read-only: ``q`` detaches without stopping the campaign. In an
interactive terminal a completed campaign stays open after replay so you can
browse logs, jobs and timelines until ``q``; non-interactive output replays
and exits. ``campaign list`` finds campaign ids and
their status under a root. ``watch --logs`` (and its alias ``krum logs``)
filters by phase/experiment and can follow until ``campaign_finished``.
``report`` builds a Markdown, JSON or self-contained HTML summary from the
manifest, events and ``state.json``, including failed job details.

Controlling a campaign
----------------------

Control commands locate the campaign via ``--root``, profile
``campaign_dir`` or ``.krum/campaigns``:

.. code-block:: bash

   uv run krum status <campaign-id> --json
   uv run krum pause <campaign-id>
   uv run krum resume <campaign-id>
   uv run krum cancel <campaign-id>
   uv run krum cancel <campaign-id> --force

For the local backend, the controller reads cooperative control files
(``control/pause``, ``control/cancel``) and writes atomic ``state.json``.
Pause and cancel take effect before the next job; the currently running job
always finishes. ``cancel --force`` also sends SIGINT to a local controller.
Status reports phase/experiment/current job, counters, pid liveness,
pause/cancel requests; a dead pid with a running state is reported as
``stale``.

Retry and cache
---------------

.. code-block:: bash

   uv run krum retry <campaign-id>
   uv run krum retry <campaign-id> --campaign-id retry-2 --summary-json
   uv run krum retry <slurm-campaign-id> --detach

``retry`` reloads the definition recorded in the manifest and re-runs only
work that did not finish successfully. Local retries create a new campaign id
under the same root and skip completed jobs from cache. For Slurm campaigns,
only experiments not in ``done`` state are submitted again as a new campaign.

Cache inspection and pruning:

.. code-block:: bash

   uv run krum cache list <campaign-id>
   uv run krum cache list <campaign-id> --phase theory --experiment e1
   uv run krum cache list tui-cache --key 4ec6d2f4
   uv run krum cache list <campaign-id> --json
   uv run krum cache clean <campaign-id> --dry-run --older-than 30
   uv run krum cache clean <campaign-id> --phase theory --experiment e1 --dry-run
   uv run krum cache clean <campaign-id> --stale --dry-run

``cache list`` shows every job folder across all phases and experiments of
the campaign, with phase, experiment, status, size and age; filter with
``--phase``, ``--experiment`` or ``--key`` prefix. The campaign argument can
also be an id prefix or campaign title; when several campaigns match, the
most recently created one is used. ``cache clean`` requires an explicit
selector (``--older-than DAYS``, ``--phase NAME``, ``--experiment NAME`` or
``--stale``), supports ``--dry-run``, and only removes folders inside the
stores recorded in the manifest. ``--stale`` reloads the definition and
removes keys no longer present in the current plan.

Slurm and Jean Zay
------------------

``krum submit`` uses the same experiment declaration as a local run, but
submits through the selected backend profile:

.. code-block:: bash

   # Inspect generated scripts without submitting anything
   uv run krum submit campaign.py --profile jean-zay --phase theory --dry-run

   # Submit and attach the monitor; or return immediately with --detach
   uv run krum submit campaign.py --profile jean-zay
   uv run krum submit campaign.py --profile jean-zay --detach --campaign-id study-1

   # Observe and control later, from any machine with access to shared storage
   uv run krum watch study-1
   uv run krum status study-1 --json
   uv run krum pause study-1
   uv run krum resume study-1
   uv run krum cancel study-1

For every selected experiment the Slurm backend writes
``<campaign>/slurm/<phase>--<experiment>.sh`` and a log path under
``<campaign>/logs``. Scripts include ``#SBATCH`` options from the profile and
experiment ``resources``, module/setup lines, optional ``work_dir``, and run:

.. code-block:: bash

   python -m krum.orchestration.worker \
     --campaign-dir <campaign-dir> \
     --definition <definition> \
     --phase <phase> --experiment <experiment>

Experiments in the same phase can run in parallel; later phases depend on the
previous phase with ``afterok`` job ids. A finalizer job with ``afterany`` on
all experiment jobs runs ``worker --finalize``, writes ``campaign_finished``
and updates ``state.json``/``summary.json``. Workers are independent
orchestrators writing the same JSONL events on shared storage, so ``watch``
and ``logs`` work unchanged. Each worker writes a heartbeat under
``heartbeats/``; ``status`` merges event state with ``squeue`` and falls back
to ``sacct`` for terminal states such as ``TIMEOUT``, ``OUT_OF_MEMORY`` and
``NODE_FAIL``, and reports ``alerts`` for stalled worker heartbeats
(``heartbeat_timeout`` profile option, default 300 seconds). Attached
``submit``/``retry`` accept ``--auto-retry [N]`` to resubmit unfinished work
after scheduler timeout/OOM/node-failure states.

Practical Jean Zay checklist:

- put the project/code, stores, campaign root and event log on shared
  ``$WORK`` or ``$SCRATCH`` (not ``$HOME``);
- pre-sync the project's ``uv`` environment offline-ready beforehand, then
  use a profile ``python = "uv run --offline --frozen python"`` or a
  ``setup`` line loading your environment;
- never open inbound sockets or run the Rich TUI on compute nodes; the CLI
  stays on the login node and reads the shared JSONL stream;
- inspect ``--dry-run`` scripts first and adjust ``partition``, ``account``,
  ``time``, ``cpus_per_task`` and ``gres``/``gpus`` in ``krum.toml``;
- use ``--campaign-id`` to make names memorable and ``--bell`` when attached
  for long runs.

Troubleshooting
---------------

- ``TERM=dumb`` or ``CI`` falls back to the plain progress line and skips the
  banner/panel; set ``TERM=xterm-256color`` in a real terminal.
- ``NO_COLOR=1`` removes colors while preserving the panel layout; use
  ``env -u NO_COLOR`` to restore colors.
- ``status`` shows ``stale`` when the recorded local pid no longer exists.
- A failed report includes the job key, parameters, folder and traceback;
  in the interactive panel ``c`` cycles MARKDOWN / agent prompt / JSON copy
  formats and ``r``/``s`` retry or skip the failed experiment.
- ``doctor`` reports configuration and backend problems with exit code 1 for
  failures.
