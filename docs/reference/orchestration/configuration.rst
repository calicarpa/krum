Configuration and profiles
==========================

Profiles are named dictionaries stored in TOML, JSON, or YAML (PyYAML needed
for YAML). Recognised names: ``krum.toml``/``profile.toml``/``profiles.toml``
(and JSON/YAML variants).

Loading order and selection
---------------------------

1. Project directory (current working directory) config file, if present.
2. User config in ``~/.config/krum/`` (or ``$XDG_CONFIG_HOME/krum/``),
   overriding same-named field values.
3. Explicit ``--config PATH`` replaces discovery (only that file is read).

Select by ``--profile NAME``, ``KRUM_PROFILE``, or top-level
``default_profile``. Without any selection, the built-in local profile is used.
Values expand ``$ENV`` variables. Profiles must be a mapping (either under a
``profiles`` key or a flat mapping of profile names to mappings).

The repository root ships a ``krum.toml`` with a ``local`` default profile
whose ``campaign_dir`` is ``results/demo/campaigns``: from the repository root,
``krum campaign list``, ``krum cache list``, ``krum watch`` and related
commands find the demo campaigns without ``--root``.

Profile fields
--------------

Common control:

.. list-table::
   :widths: 26 74

   * - ``backend``
     - Backend name: ``local``, ``slurm``, or a registered ``krum.backends``
       entry point.
   * - ``campaign_dir`` / ``root``
     - Default campaign root for ``run``/``submit`` and control lookup.
   * - ``worker_command``
     - Full worker argv override (list or shell-quoted string).
   * - ``python``
     - Worker command prefix (default current Python executable). Use e.g.
       ``"uv run --offline --frozen python"`` on shared cluster storage.
   * - ``sbatch`` / ``squeue`` / ``sacct`` / ``scancel`` / ``scontrol``
     - Scheduler command names/paths.
   * - ``heartbeat_timeout``
     - Seconds of missing/stale worker heartbeat before ``status`` reports a
       ``stalled_worker`` alert for a ``RUNNING`` experiment job (default
       ``300``; ``0`` disables stall alerts).

Slurm resources and setup:

.. list-table::
   :widths: 26 74

   * - ``partition``, ``account``, ``qos``, ``time``
     - Mapped to ``#SBATCH`` options.
   * - ``nodes``, ``ntasks``, ``cpus_per_task``, ``mem``
     - Mapped to ``#SBATCH`` resource options.
   * - ``gres`` / ``gpus``
     - GPU request (``gres`` verbatim; ``gpus`` becomes ``--gres=gpu:N``).
   * - ``modules``
     - List of modules loaded via ``module load``.
   * - ``setup``
     - List of shell lines run before the worker.
   * - ``work_dir``
     - Directory to ``cd`` into before running the worker.
   * - ``sbatch_options``
     - Extra raw scheduler options.

Precedence for execution: CLI flags > experiment ``resources`` > selected
profile > backend defaults. The Slurm backend applies ``Experiment.resources``
as a per-experiment overlay on the profile when generating that experiment's
sbatch script (and records the request in ``manifest.json`` / ``slurm_jobs``).
Control commands use the backend recorded in ``manifest.json`` and recover
options from the named profile if available.

Environment variables
---------------------

.. list-table::
   :widths: 24 76

   * - ``KRUM_PROFILE``
     - Default profile when ``--profile`` is omitted.
   * - ``KRUM_NO_TUI=1``
     - Disable full-screen panel; use plain progress line.
   * - ``KRUM_TUI=plain|0|false|off``
     - Alternative way to disable the panel.
   * - ``NO_COLOR``
     - Disable ANSI colors while preserving layout.
   * - ``TERM=xterm-256color``
     - Needed when the terminal reports ``dumb`` to enable Rich Live.
   * - ``$WORK``, ``$SCRATCH``, ``$USER``, ...
     - Expanded when written inside profile values (paths on shared storage).

Security
--------

Do not put tokens/passwords in project profiles. Keep credentials in the
environment or the provider's credential store. Project ``krum.toml`` is safe
to commit for reproducible partition/account/resource defaults; personal paths
and overrides belong in ``~/.config/krum/``.

Validation
----------

.. code-block:: bash

   krum profiles list --json
   krum profiles show jean-zay --config ./krum.toml
   krum doctor campaign.py --profile jean-zay --config ./krum.toml

API reference
-------------

.. automodule:: krum.orchestration.config
   :members:
   :undoc-members:
   :show-inheritance:
