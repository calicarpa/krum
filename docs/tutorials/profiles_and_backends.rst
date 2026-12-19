Profiles and backends
=====================

A profile is a named bundle of settings for an execution backend. Backends
implement execution/control; profiles are data. ``local`` runs campaigns in
the current process; ``slurm`` submits sbatch jobs. Custom backends can be
provided by third-party packages.

Where profiles are loaded from
------------------------------

Recognised filenames are ``krum.toml``, ``profile.toml`` and
``profiles.toml``, with JSON variants, and YAML variants when PyYAML is
installed.

1. project file in the working directory (for example ``krum.toml``);
2. user file in ``~/.config/krum/`` (fields override a same-named project
   profile);
3. explicit ``--config PATH`` (only that file is read).

Select a profile with ``--profile NAME``, ``KRUM_PROFILE=NAME`` or top-level
``default_profile = "NAME"``. If no profile is selected and none exists, the
built-in ``local`` profile is used. Environment variables in values (``$WORK``,
``$USER``) are expanded. Secrets belong in environment variables or provider
mechanisms, not in profiles.

TOML example
------------

.. code-block:: toml

   default_profile = "local"

   [profiles.local]
   backend = "local"

   [profiles.jean-zay]
   backend = "slurm"
   partition = "cpu_p1"
   account = "my_project"
   qos = "normal"
   time = "02:00:00"
   nodes = 1
   ntasks = 1
   cpus_per_task = 4
   mem = "16G"
   gres = "gpu:1"            # or gpus = 1
   modules = ["python/3.14"]
   setup = ["source $WORK/envs/krum/bin/activate"]
   work_dir = "$WORK/my-study"
   campaign_dir = "$WORK/krum-campaigns"
   python = "uv run --offline --frozen python"
   sbatch = "sbatch"
   squeue = "squeue"
   sacct = "sacct"
   scancel = "scancel"
   scontrol = "scontrol"
   sbatch_options = ["--hint=nomultithread"]

JSON and YAML use the same structure:

.. code-block:: json

   {
     "default_profile": "work",
     "profiles": {
       "work": {"backend": "local", "campaign_dir": "/data/campaigns"}
     }
   }

.. code-block:: yaml

   profiles:
     work:
       backend: local
       campaign_dir: /data/campaigns

A flat TOML/JSON/YAML mapping whose top-level keys are mappings is also
accepted as profile entries.

Profile keys
------------

.. list-table::
   :widths: 24 76

   * - ``backend``
     - Backend name: ``local``, ``slurm`` or a plugin entry point.
   * - ``campaign_dir`` / ``root``
     - Campaign root directory used by ``run``/``submit``/control commands
       when ``--root`` is not passed.
   * - ``partition``, ``account``, ``qos``, ``time``
     - Slurm scheduling options mapped to ``#SBATCH`` lines.
   * - ``nodes``, ``ntasks``, ``cpus_per_task``, ``mem``
     - Slurm resource options.
   * - ``gres`` / ``gpus``
     - GPU request; ``gres`` is passed as-is, ``gpus`` becomes
       ``--gres=gpu:N``.
   * - ``modules``
     - List of ``module load`` lines in generated scripts.
   * - ``setup``
     - Shell lines run before the worker (activation, environment, etc.).
   * - ``work_dir``
     - Directory ``cd``'d into before launching the worker.
   * - ``sbatch_options``
     - Extra raw ``#SBATCH`` options.
   * - ``python``
     - Command prefix used to launch the worker (default ``sys.executable``);
       e.g. ``uv run --offline --frozen python``.
   * - ``worker_command``
     - Full override for the worker argv (takes precedence over ``python``).
   * - ``sbatch``, ``squeue``, ``sacct``, ``scancel``, ``scontrol``
     - Scheduler command names/paths (default standard names).
   * - ``heartbeat_timeout``
     - Seconds of missing/stale worker heartbeat before ``krum status`` emits
       a ``stalled_worker`` alert for a ``RUNNING`` job (default ``300``;
       ``0`` disables stall alerts).

Precedence
^^^^^^^^^^

For a run: CLI flags (``--root`` etc.) > experiment ``resources``/metadata >
selected profile > backend defaults. Control commands use the backend recorded
in the campaign manifest and recover backend options from the profile name in
configuration. Experiment ``resources`` are stored in the manifest and applied
by the Slurm backend as a per-experiment overlay on the profile (for example
CPU partition for theory and GPU partition/GRES for applied experiments in the
same campaign). Other backends may ignore them.

The repository root ships a default ``krum.toml`` with a ``local`` profile
whose ``campaign_dir`` points to ``results/demo/campaigns``, so from the
repository root campaign, cache and watch commands find the demo without
``--root``. Human CLI outputs are Rich tables; errors are red panels on stderr
with hints (``--json`` and ``logs`` stay machine friendly).

Inspecting and validating
-------------------------

.. code-block:: bash

   uv run krum profiles list
   uv run krum profiles list --json
   uv run krum profiles show jean-zay --json
   uv run krum doctor campaign.py --profile jean-zay --config ./krum.toml

Environment variables
---------------------

- ``KRUM_PROFILE``: default profile name when ``--profile`` is omitted.
- ``KRUM_NO_TUI=1`` or ``KRUM_TUI=plain``: disable the full-screen panel.
- ``NO_COLOR``: disable ANSI colors.
- ``TERM=xterm-256color``: needed when a terminal reports ``dumb``.
- ``$WORK``/``$SCRATCH`` etc. can be referenced inside profile values.

Writing a custom backend
------------------------

A control backend implements ``name`` plus ``pause``, ``resume``, ``cancel``
and ``status``. A backend that submits campaigns also implements
``submit(SubmissionRequest) -> str``. Register it with an entry point in your
package:

.. code-block:: toml

   [project.entry-points."krum.backends"]
   example = "my_backend:ExampleBackend"

Or at runtime with ``register_backend(ExampleBackend())``. A minimal skeleton
is provided in ``examples/custom_backend_skeleton.py``. A profile then selects
it:

.. code-block:: toml

   [profiles.example]
   backend = "example"

Testing a backend without a real cluster: implement ``submit`` with a dry-run
path that writes the generated scripts/manifest and test control commands with
fake scheduler binaries on ``PATH`` or by monkeypatching ``_run_command``.
