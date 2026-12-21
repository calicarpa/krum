Command-line interface
======================

Entry point: ``krum = krum.orchestration.cli:main``. Run ``krum --help`` or
``krum COMMAND --help`` for argparse help.

Exit codes
----------

- ``0``: success (including ``status``/``report``/``logs``; ``watch`` returns
  0 after detach/replay unless an error occurs).
- ``1``: a campaign failed via ``RunFailed`` or a ``run``/``retry`` finished
  with status ``failed`` (for example with ``--keep-going``); ``doctor``
  returns 1 when a required check fails.
- ``2``: usage/configuration/lookup error (unknown profile/phase/experiment,
  missing campaign, invalid manifest, unknown backend, etc.).

Streams
-------

- ``--summary-json`` and report/plan/status JSON go to **stdout**; job stdout
  is redirected to **stderr** in ``--summary-json`` mode so stdout is clean
  JSON.
- Interactive panel/plain progress and logs go to the progress stream
  (standard error by default), preserving stdout for reports.
- Errors are printed to stderr as a red Rich panel ``✗ Error · <command>``
  with the message and a next-step hint. Usage errors translate argparse
  wording into ``Missing required argument(s)``, ``Unknown command`` or
  ``Unknown argument(s)`` and exit with code 2.

Output style
------------

Human-readable commands use the same Rich visual language: rounded tables with
left-aligned titles, lowercase headers and colored statuses. ``status`` shows
campaign fields plus optional ``Jobs``/``Heartbeats``/``Alerts`` tables,
``doctor`` shows ``✓ ok``/``! warn``/``✗ fail`` rows, ``campaign list`` levels
campaigns, ``cache list`` lists phase/experiment entries and ``plan`` prints a
table plus a ``Decisions`` table with ``--verbose``. ``run`` and local
``retry`` finish with a stage result table. ``--json``, ``logs`` and
``watch --logs`` keep machine-friendly raw output.

Commands
--------

``krum run DEFINITION``
^^^^^^^^^^^^^^^^^^^^^^^

Run a campaign declaration locally. Human output finishes with a Rich stage
result table; the interactive TUI remains available for live progress.

Flags: ``--phase NAME`` and ``--experiment NAME`` (repeatable),
``--root DIR``, ``--campaign-id ID``, ``--force``, ``--keep-going``,
``--bell``, ``--profile NAME``, ``--config PATH``, ``--no-tui``,
``--no-progress``, ``--summary-json``. ``--dry-run``-style inspection is done
with ``krum plan``.

``krum plan DEFINITION``
^^^^^^^^^^^^^^^^^^^^^^^^

Dry-run cache decisions, reasons and duration estimates. Flags: ``--phase``,
``--experiment`` (repeatable), ``--verbose`` (each job decision), ``--json``,
``--profile``, ``--config``. Text output is a Rich plan table with phase,
experiment, job counts, estimate and miss reasons; ``--verbose`` adds a
``Decisions`` table. Never executes jobs or creates a campaign.

``krum watch CAMPAIGN_ID``
^^^^^^^^^^^^^^^^^^^^^^^^^^

Attach/replay a campaign from ``events/``. Flags: ``--root DIR``,
``--profile NAME``, ``--config PATH``, ``--no-tui``, ``--summary-json``.
``--logs`` switches to plain job-log output and accepts ``--phase``,
``--experiment`` (repeatable), ``--follow``/``-f`` and ``--no-prefix``.
Read-only: ``q`` detaches; it never changes control files or submits jobs.
On an interactive terminal, replaying a finished campaign keeps the TUI open
for log/job/timeline browsing until ``q``.

``krum logs CAMPAIGN_ID``
^^^^^^^^^^^^^^^^^^^^^^^^^

Thin alias for ``krum watch CAMPAIGN_ID --logs``. Accepts ``--root``,
``--profile``, ``--config``, ``--phase``/``--experiment`` (repeatable),
``--follow``/``-f`` and ``--no-prefix`` (raw lines). Default prefix is
``[phase/experiment]``.

``krum campaign list``
^^^^^^^^^^^^^^^^^^^^^^

List campaigns discovered under ``--root``, the selected profile's
``campaign_dir`` or the default ``.krum/campaigns``. Flags: ``--root DIR``,
``--profile NAME``, ``--config PATH``, ``--json``. Text output is a Rich
table with campaign id, status, title, backend and profile; malformed
manifests are skipped.

``krum retry CAMPAIGN_ID``
^^^^^^^^^^^^^^^^^^^^^^^^^^

Reload the definition from the manifest and rerun unfinished work under a new
campaign id. Flags: ``--root``, ``--profile``, ``--config``, ``--campaign-id
NEW_ID``, ``--no-progress``, ``--keep-going``, ``--detach`` (remote),
``--auto-retry [N]`` (while attached for Slurm, resubmit unfinished work after
``TIMEOUT``/``OUT_OF_MEMORY``/``NODE_FAIL`` up to N times), ``--summary-json``,
``--bell``. For Slurm campaigns only experiments not ``done`` are resubmitted.

``krum report CAMPAIGN_ID``
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Render a report from manifest/events/state. Flags: ``--root``, ``--profile``,
``--config``, ``--format md|json|html`` (default ``md``), ``--output PATH``.

``krum submit DEFINITION``
^^^^^^^^^^^^^^^^^^^^^^^^^^

Submit a campaign to the profile's backend (currently ``slurm``). Flags:
``--phase``, ``--experiment``, ``--root``, ``--campaign-id``,
``--profile``, ``--config``, ``--dry-run``, ``--detach``, ``--auto-retry [N]``
(while attached for Slurm, resubmit unfinished work after
``TIMEOUT``/``OUT_OF_MEMORY``/``NODE_FAIL`` up to N times), ``--no-tui``,
``--summary-json``, ``--bell``. Without ``--detach`` it attaches ``watch``;
``--dry-run`` writes scripts and returns without ``sbatch``.

``krum pause|resume|cancel|status CAMPAIGN_ID``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Control through the campaign backend. Flags: ``--root``, ``--profile``,
``--config``. ``cancel`` accepts ``--force``; ``status`` accepts ``--json``.
Human ``status`` output is a Rich field/value table (``yes``/``no`` booleans,
seconds for elapsed). For Slurm, ``status`` includes per-job
``retryable``/``stalled`` flags, ``heartbeat_age_seconds`` and top-level
``alerts`` for stale worker heartbeats (profile ``heartbeat_timeout``, default
300 seconds), rendered as additional ``Jobs``/``Heartbeats``/``Alerts`` tables.
Local pause/cancel are cooperative before the next job.

``krum cache list|clean CAMPAIGN_ID``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``list`` prints every cached folder across all phases and experiments as a
Rich table with phase, experiment, status, size, age and path. Filter with
``--phase NAME``, ``--experiment NAME`` (repeatable) or ``--key PREFIX``;
``--json`` for machine output. ``clean`` requires at least one of
``--older-than DAYS``, ``--phase NAME``, ``--experiment NAME`` (repeatable) or
``--stale``; add ``--dry-run`` to preview a table. Only folders inside stores
recorded in the manifest are considered. Campaign commands accepting
``CAMPAIGN_ID`` also resolve an id prefix or manifest title; when several
campaigns match, the most recently created one is used (pass the exact id to
target another).

``krum profiles list|show``
^^^^^^^^^^^^^^^^^^^^^^^^^^^

``list [--config PATH] [--json]`` shows default/names/backends/files;
``show NAME [--config PATH] [--json]`` shows one profile.

``krum doctor [DEFINITION]``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Checks Python, krum, Rich, TTY/TERM/NO_COLOR, profile config/backend,
optional declaration/plan and ``uv``. Flags ``--profile``, ``--config``.
Text output is a Rich table with ``✓ ok``/``! warn``/``✗ fail`` rows.
Exit code 1 if any required check fails.

``krum completion SHELL``
^^^^^^^^^^^^^^^^^^^^^^^^^

Print a completion script for ``zsh``, ``bash`` or ``fish``. The completion
endpoint dynamically suggests commands, options, campaign ids and titles,
profile names, ``--phase``/``--experiment`` names and local definition/config
paths. The generated script embeds the current ``krum`` executable path; if
that environment moves, regenerate the script.

Example ``--summary-json`` output
---------------------------------

.. code-block:: json

   {
     "schema": 1,
     "campaign": "first-study-20261219-101500-ab12",
     "title": "first-study",
     "status": "done",
     "seconds": 2.7,
     "totals": {"jobs": 5, "done": 5, "skipped": 0, "failed": 0, "pending": 0},
     "experiments": [
       {"phase": "theory", "experiment": "e1", "status": "done", "seconds": 1.4,
        "done": 3, "skipped": 0, "failed": 0, "pending": 0, "error": null}
     ],
     "failures": []
   }

Automation tips
---------------

Use ``krum plan --json`` before running, ``krum run --summary-json`` in CI,
``krum watch --no-tui``/``krum watch --logs --follow`` (or the ``krum logs``
alias) for logs, and ``krum status --json`` for polling remote state. See
:doc:`/tutorials/recipes` for complete examples.

API
---

.. automodule:: krum.orchestration.cli
   :members: load_campaign, main
