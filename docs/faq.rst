FAQ and troubleshooting
=======================

``krum: command not found`` after ``uv tool install krum``
-----------------------------------------------------------

The tool bin directory may not be on ``PATH``. Run ``uv tool update-shell``
and restart the shell, or invoke via ``uv tool run --from krum krum``. For
project experiments prefer ``uv add krum`` + ``uv run krum ...`` anyway.

Why ``uv add krum`` instead of ``uv add --dev krum``?
-----------------------------------------------------

``--dev`` is only appropriate when krum is purely a developer tool and the
project does not implement code importing ``krum`` at runtime (for example a
CLI used only by humans). Experiments that import ``krum.orchestration`` in
their code should list ``krum`` as a normal project dependency. Both install it
for local work; dependency semantics differ for packaging/deployment.

``krum run`` cannot import my project dependencies with a global tool
---------------------------------------------------------------------

``uv tool install krum`` creates an isolated virtual environment. ``krum run``
imports your ``campaign.py`` and experiment modules in that environment, so
project packages (numpy, torch, your package) may be missing. Use
``uv add krum`` and ``uv run krum ...`` inside the project, or configure a
profile ``python``/``worker_command`` for the project environment on compute
nodes. ``status``, ``report``, ``logs``, ``watch``, ``cache``, ``profiles`` and
control commands only need campaign files and work from a global tool.

Panel is repeated/missing or looks wrong
----------------------------------------

- ``TERM=dumb`` or ``NO_COLOR=1`` disables the full-screen panel and colors in
  Rich-aware terminals. In a real terminal try:

  .. code-block:: bash

     env -u NO_COLOR TERM=xterm-256color uv run krum run campaign.py

- Output redirected/non-TTY, CI, or narrow terminals fall back to the plain
  line; ``--no-tui`` forces it, ``--no-progress`` disables live output.
- In ``watch`` the panel stays open until the campaign finishes or you press
  ``q``; ``q`` detaches without affecting the campaign.
- OSC 52 copy (``c``/``C``/``y``) needs terminal clipboard support; the failure
  still prints normally and the report remains in JSONL events.

No colors
---------

``NO_COLOR`` is set in the environment (common in some terminals/CI).
Unsetting it restores colors; use ``env -u NO_COLOR`` for one command. Layout
and shortcuts work without colors.

Unknown profile or backend
--------------------------

``unknown profile``: check ``krum profiles list --config PATH`` and use an
existing name or add ``[profiles.NAME]`` in project ``krum.toml`` /
``~/.config/krum/profiles.toml``. ``unknown backend``: for ``slurm`` ensure
krum is recent enough; for a custom backend verify the ``krum.backends`` entry
point is installed and returns a valid backend instance. ``krum doctor``
reports both.

Campaign not found by status/pause/watch/report
-----------------------------------------------

Commands search the explicit ``--root``, the profile's ``campaign_dir/root``,
or ``.krum/campaigns``. If you ran with a custom ``--root`` or profile
campaign_dir, pass the same ``--root``/``--profile``/``--config``. The campaign
directory must contain ``manifest.json``.

Campaign status is ``stale``
----------------------------

The recorded controller pid no longer exists while state says running/paused.
The process was killed or finished unexpectedly; inspect ``events/`` and job
folders, then rerun/retry. ``stale`` does not delete results.

Why did ``--dry-run`` not submit anything?
------------------------------------------

``krum submit --dry-run`` intentionally writes scripts under
``<campaign>/slurm`` and returns without calling ``sbatch``. Inspect them,
then re-run without ``--dry-run``. For Slurm-dependent phases, dry-run
dependency lines contain readable placeholders because job ids do not exist
yet.

Why does ``krum retry`` rerun a job after I fixed the code?
-----------------------------------------------------------

Job identity includes the code it executes. Editing the failing function
changes its key, so a new job runs; this is required for correctness. Caches of
other independent experiments remain valid. Retry is for unchanged-code
transient failures; use ``--keep-going``/``s`` if one failing experiment should
not block others.

Slurm jobs stay pending, time out, or fail without events
----------------------------------------------------------

Use ``krum status <id> --json``: it merges events with ``squeue`` and falls
back to ``sacct`` for states such as ``TIMEOUT``, ``OUT_OF_MEMORY``,
``NODE_FAIL``. Check ``logs/*.out`` and ``heartbeats/*.json``; a missing/stale
heartbeat suggests the worker stopped, and ``status`` raises a
``stalled_worker`` alert once it exceeds the profile's ``heartbeat_timeout``
(default 300 seconds). Attached ``krum submit/retry --auto-retry [N]`` can
resubmit unfinished work automatically after scheduler timeout/OOM/node
failure. For persistent phase dependencies, a
failed earlier phase keeps later jobs from starting; fix/retry the failed
experiment and resubmit unfinished work with ``krum retry``.
