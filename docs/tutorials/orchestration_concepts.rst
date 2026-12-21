Orchestration concepts
======================

This page explains the vocabulary used by ``krum.orchestration`` and how the
pieces fit together. The most important rule is that **experiments stay
independent**: they never share stores, caches, queues or provenance. A
campaign only adds a shared view, event log and control plane on top.

The object model
----------------

.. code-block:: text

   Campaign
   ├── Phase "theory"
   │   ├── Experiment "e1 exactness"
   │   │   └── Orchestrator e1
   │   │       ├── Store e1/store        (independent cache)
   │   │       └── Queue of jobs
   │   └── Experiment "e2 scaling"
   │       └── Orchestrator e2
   │           ├── Store e2/store
   │           └── Queue of jobs
   └── Phase "applied"
       └── Experiment "e7 fedfusion"
           └── Orchestrator e7

- A **job** is one call to a user function with one parameter set (for
  example ``train(seed=3, lr=0.01)``). It is identified by a ``job_key``
  derived from its parameters and the code it depends on.
- A **sweep** or **drain** is one execution pass over an orchestrator's queue.
  An ``Orchestrator`` owns exactly one store and one queue.
- A **campaign** is a declaration of phases and experiments, each experiment
  building its own independent ``Orchestrator``. Campaigns share display,
  events and control, never job state.
- A **phase** groups experiments and orders phases; experiments within one
  phase are independent from each other.
- An **experiment** is one independent orchestrator plus optional
  ``finalize`` callback, resources and metadata.
- A **backend** is the execution mechanism (``local`` or ``slurm`` today).
- A **profile** is a named set of settings for a backend (for example
  ``jean-zay`` or ``work``), stored in configuration files.
- A **store** is the directory holding job folders for one experiment. Each
  job folder contains ``manifest.json``, ``DONE``/``FAILED``, ``deps.json``
  and ``metrics/*.csv``.
- A **cache hit** means the matching job folder has a valid recorded result;
  the job is skipped and no computation is run.
- A **fingerprint** records the environment and called functions that make a
  stored result valid. Editing a dependency changes the key or fingerprint and
  causes a rerun rather than returning a stale result.
- An **event** is one immutable JSON line describing something that happened
  in a campaign (``job_started``, ``job_done``, ``job_failed``,
  ``job_progress``, ``log``, ``experiment_finished``, ``campaign_finished``,
  ...). Events are the durable source used by ``watch``, ``logs`` and reports.
- A **profile** is data; a **backend plugin** is code. Custom backends register
  through the ``krum.backends`` entry-point group; a profile selects one by
  name.

What is shared between experiments?
-----------------------------------

Only the campaign host:

- the terminal progress panel (one panel for the whole campaign);
- the append-only campaign event log;
- cooperative control files for local campaigns (pause/resume/cancel);
- report/summary generation and the definition file.

Each experiment keeps its own store, cache, queue, environment fingerprint,
dependency tracing and jobs. A failure or code change in one experiment does
not invalidate the caches of independent experiments.

Local vs remote flow
--------------------

Local:

.. code-block:: text

   krum run campaign.py
     -> builds each experiment's Orchestrator independently
     -> drains one experiment at a time in this process
     -> writes events/*.jsonl, manifest.json, state.json, summary.json
     -> shared panel shows phase/experiment/job progress

Slurm:

.. code-block:: text

   login node: krum submit campaign.py --profile jean-zay
     -> writes one sbatch script per experiment + a finalizer
     -> submits jobs; phases depend with afterok
     -> shared filesystem holds stores and events
   compute node: python -m krum.orchestration.worker ...
     -> builds ONE experiment's independent Orchestrator
     -> drains without TUI, writes events + heartbeat
   login node: krum watch / status / report
     -> reads the same JSONL events; no network socket required

Where files live
----------------

Under ``<campaign-root>/<campaign-id>/``:

- ``manifest.json``: campaign id/title, backend, profile, definition path,
  selected phases/experiments, jobs/runs counts, stores and metadata;
- ``events/campaign.jsonl`` and ``events/<phase>--<experiment>.jsonl``:
  append-only event stream;
- ``events/<name>.logs.jsonl`` and numbered ``.logs.N.jsonl`` archives:
  automatically bounded rotation for chatty log events (10 MiB, 3 archives);
- ``state.json``: latest controller/control snapshot;
- ``summary.json``: machine-readable final summary;
- ``slurm/`` and ``logs/`` for Slurm submissions;
- ``heartbeats/`` for worker liveness.

The campaign root is chosen by precedence: CLI ``--root``, profile
``campaign_dir``/``root``, then the declaration ``Campaign.root`` (default
``.krum/campaigns``).

Two layers of API
-----------------

:class:`~krum.orchestration.Orchestrator` is the library-level sweep runner:
enqueue jobs with ``run``, inspect with ``plan``, execute with ``drain`` or
``get``. :class:`~krum.orchestration.Campaign` is the campaign declaration
layer used by the ``krum`` CLI and by remote backends. You can use the
``Orchestrator`` API without ever creating a ``Campaign``.

Next steps
----------

Continue with :doc:`first_campaign`, :doc:`tui_guide`,
:doc:`profiles_and_backends`, :doc:`cache_and_reproducibility` and
:doc:`orchestration_cli`.
