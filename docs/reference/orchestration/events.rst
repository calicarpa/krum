Events and persisted schemas
============================

Campaign state is stored as append-only JSONL event files plus a few JSON
documents. Events are written per experiment under
``<campaign-dir>/events/<phase>--<experiment>.jsonl`` and campaign lifecycle
events under ``events/campaign.jsonl``. All files are merged by wall-clock
``timestamp`` when read.

Chatty ``log`` events are written to sibling ``<name>.logs.jsonl`` files that
rotate automatically at 10 MiB, keeping the newest three archives
(``<name>.logs.1.jsonl`` through ``.3.jsonl``). Control/status events never
rotate, so reports, watch replay and attempt history stay intact; ``watch``
and ``logs`` read the active log file and retained archives transparently.

Event envelope
--------------

Every line has the shape:

.. code-block:: json

   {
     "kind": "job_done",
     "campaign": "first-study-20261219-101500-ab12",
     "timestamp": 1766148900.25,
     "phase": "theory",
     "experiment": "e1",
     "data": {"key": "9c43...", "seconds": 1.2, "rerun": false, "attempt": 1}
   }

``phase`` and ``experiment`` are omitted on campaign-level events. ``data`` is
JSON-safe (non-JSON values are stringified).

Event kinds
-----------

.. list-table::
   :widths: 24 76

   * - ``campaign_started``
     - ``data``: ``title``, ``total_jobs``, ``total_runs``, ``phases`` (names).
   * - ``phase_started``
     - ``data``: optional metadata from the runner. Scope ``phase`` set.
   * - ``phase_finished``
     - ``data``: ``status``, ``seconds``, ``completed``.
   * - ``experiment_started``
     - ``data``: ``total_jobs``, ``total_runs``, ``index``, ``resources``.
   * - ``experiment_finished``
     - ``data``: ``status`` (``done``/``failed``/``stopped``/``cancelled``),
       ``seconds``, ``done``, ``skipped``, ``failed``, ``pending``, optional
       ``error``.
   * - ``job_started``
     - ``data``: ``key``, ``description``, ``path`` (folder), ``attempt``.
   * - ``job_cached``
     - ``data``: ``key``, ``description``.
   * - ``job_done``
     - ``data``: ``key``, ``description``, ``seconds``, ``rerun``,
       ``attempt``.
   * - ``job_failed``
     - ``data``: ``key``, ``description``, ``params``, ``error``, ``path``,
       ``attempt``.
   * - ``job_retry``
     - ``data``: ``key``, ``attempt``.
   * - ``job_progress``
     - ``data``: ``key``, ``name``, ``step``, ``value``, ``attempt``. Emitted
       automatically from ``Metric.push``.
   * - ``log``
     - ``data``: ``line``. Captured job stdout/stderr lines.
   * - ``campaign_paused`` / ``campaign_resumed``
     - ``data``: campaign/control context; pause is cooperative between jobs.
   * - ``campaign_finished``
     - ``data``: ``status`` (``done``/``failed``/``stopped``/``cancelled``/
       ``interrupted``), ``seconds``, ``done``, ``skipped``, ``failed``,
       ``pending``.

Campaign manifest (``manifest.json``)
-------------------------------------

Schema version 1:

.. code-block:: json

   {
     "schema": 1,
     "campaign": "first-study-...",
     "title": "first-study",
     "backend": "local",
     "profile": "local",
     "definition": "/abs/path/to/campaign.py",
     "created": "2026-12-19T10:15:00+00:00",
     "phases": [
       {
         "name": "theory",
         "experiments": [
           {
             "name": "e1",
             "description": "...",
             "tags": ["demo"],
             "expected_seconds": 2.0,
             "store": "/abs/path/to/store",
             "jobs": 10,
             "runs": 6,
             "resources": {}
           }
         ]
       }
     ],
     "slurm_jobs": [
       {"phase": "theory", "experiment": "e1", "role": "experiment",
        "job_id": "12345", "script": "...", "log": "...", "dependency": null}
     ],
     "slurm_scripts": ["..."]
   }

``slurm_jobs``/``slurm_scripts`` are added by the Slurm backend.

Control state (``state.json``)
------------------------------

Atomic snapshot maintained by the local controller or finalizer. Fields include
``campaign``, ``title``, ``backend``, ``profile``, ``status``, ``paused``,
``pid``, ``phase``, ``experiment``, ``current_job``, ``completed``,
``total_jobs``, ``runs_done``, ``cached``, ``failed``, ``elapsed``, ``started``,
``seconds`` and ``updated``. External control commands read this file and write
``control/pause`` / ``control/cancel`` for local campaigns.

Summary (``summary.json``)
--------------------------

Written at the end of every run (including failures/interruptions):

.. code-block:: json

   {
     "schema": 1,
     "campaign": "...",
     "title": "...",
     "backend": "local",
     "profile": "local",
     "definition": "/.../campaign.py",
     "status": "done",
     "seconds": 13.2,
     "totals": {"done": 4, "skipped": 1, "failed": 0, "pending": 0},
     "experiments": [
       {"phase": "theory", "experiment": "e1", "status": "done",
        "seconds": 13.1, "counts": {"done": 4, "skipped": 1, "failed": 0, "pending": 0},
        "error": null}
     ]
   }

Report document (``krum report --format json`` and ``build_report``)
--------------------------------------------------------------------

Adds ``created``, ``started``/``finished`` timestamps, ``totals`` with
``jobs`` and sums, per-experiment ``jobs``/``runs``/``resources``/counts, and a
``failures`` list with phase, experiment, key, description/params, error and
folder path. Markdown and HTML reports are rendered from this same document.

Event delivery guarantees
-------------------------

- Each writer appends to its own JSONL file and flushes per line; files can be
  merged by timestamp from multiple workers.
- Events are additive; unknown kinds can be ignored by consumers.
- Slurm workers also write ``heartbeats/<phase>--<experiment>.json`` with
  ``campaign``, ``phase``, ``experiment``, ``pid`` and ``updated``.
