Cache, reproducibility and debugging
====================================

How job identity and caching work
---------------------------------

Each job has a **key** derived from its function, bound parameters and the code
it depends on (and ownership rules decide which modules are hashed). The job
is stored under ``<store>/<key>/``. A later run skips it when:

- its folder has a valid ``DONE`` marker;
- its environment fingerprint still matches (lock/packages/platform);
- recorded callees and owned functions it exercised still match.

A run executes again when the folder is absent, the previous attempt is
``FAILED``, the environment changed, code it depends on changed, a callee
changed, or ``--force`` is used.

Reading cache decisions with ``krum plan``
------------------------------------------

``krum plan`` performs the same decisions as a real run without executing any
job or creating a campaign. It prints jobs/runs/cached counts, aggregate miss
reasons and duration estimates from completed historical jobs in each
experiment store (or ``expected_seconds`` fallback):

.. code-block:: bash

   uv run krum plan campaign.py --verbose
   uv run krum plan campaign.py --json

Typical reasons are ``no recorded result``, ``previous attempt failed``,
``forced``, ``packages changed (...)``, ``uv_lock changed (...)`` and
``<callable> changed``. If the estimated time is ``unknown``, no completed
history exists yet and ``expected_seconds`` is unset.

What is stored in a job folder
------------------------------

.. code-block:: text

   <store>/<job_key>/
     manifest.json    bound params, callable, status, timings, metrics, metadata
     deps.json        environment witnesses and called-function fingerprints
     DONE | FAILED    completion/failure marker; FAILED contains the traceback
     metrics/*.csv    append-only (step, value) tables

Staging happens in ``<store>/.staging`` and is atomically promoted only after
the marker is written. A job killed mid-flight leaves no final folder and is
simply treated as not done on the next pass, so a crash cannot produce a false
``DONE``.

Inspect a failure directly with ``krum report <id> --format json`` or
``krum report <id> --format md``; the report lists failed jobs with key,
params description, folder and error. ``krum logs <id> --follow`` prints
captured job logs.

Reproducibility rules of thumb
------------------------------

- Pass data *descriptors* (dataset name, split, seed) rather than large loaded
  tensors as parameters; build datasets inside the job from those descriptors.
- Keep seeds and config values inside the function's module/config that is
  hashed; changing config changes identity.
- Use ``isolate=True`` for jobs that mutate global/process state (RNG,
  imported mutable state, accelerator context) between runs.
- Use ``clear``/cache cleanup only when you do not need old results; old
  folders are kept for traceability and debugging.

Cleaning the cache safely
-------------------------

Manifests record each phase's experiments and their store paths. ``krum cache
list`` reports all job folders across those stores, with phase, experiment,
status, size and age. The campaign argument can be an exact campaign id, an id
prefix or a campaign title; when several campaigns match, the most recently
created one is used:

.. code-block:: bash

   uv run krum cache list <campaign-id>
   uv run krum cache list <campaign-id> --phase theory --experiment e1
   uv run krum cache list <campaign-id> --key 4ec6d2f4
   uv run krum cache list <campaign-id> --json

``clean`` requires an explicit selector and never deletes outside the
recorded stores:

.. code-block:: bash

   # Inspect first
   uv run krum cache clean <campaign-id> --older-than 30 --dry-run
   uv run krum cache clean <campaign-id> --phase theory --experiment e1 --dry-run

   # Only stale keys: reload definition and compare with current plan
   uv run krum cache clean <campaign-id> --stale --dry-run
   uv run krum cache clean <campaign-id> --stale

Removed folders are gone; a later run recomputes them. Hidden staging folders
are skipped.

Retry versus code fixes
-----------------------

- ``r``/``krum retry`` is for transient/environmental failures where the code
  and parameters stay identical: completed jobs are reused from cache, failed
  or unstarted jobs rerun.
- After editing the failing code, the key changes; the edited job must run
  again and cannot validly reuse a result computed with broken code. Other
  independent experiments keep their caches.
- ``--keep-going`` or interactive ``s`` is useful when one experiment should
  not block others; the final campaign status remains ``failed`` and reports
  preserve which stage failed.

Reproducing and debugging a run
--------------------------------

- Use ``krum run campaign.py --experiment e1 --force`` to rerun one experiment.
- Use ``krum plan campaign.py --verbose`` to see keys and reasons.
- Use ``krum watch <id>`` on a finished or running campaign to inspect events,
  timeline and failed request details without touching the run.
- Use ``krum report <id> --format md`` (or ``json``/``html``) to archive a snapshot;
  ``events/*.jsonl`` and ``manifest.json`` are the raw source of truth.
- If a job fails, check ``manifest.json``/``FAILED`` in its folder, its
  ``metrics/`` partial files, and the captured ``log`` events.
