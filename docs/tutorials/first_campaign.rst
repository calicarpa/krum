Your first campaign
===================

This short tutorial runs a complete local campaign, observes it, reuses its
cache, inspects a report and handles a simulated failure. It needs no GPU and
no machine-learning framework beyond the installed krum package.

1. Install in a project
-----------------------

Inside your project (with ``pyproject.toml``):

.. code-block:: bash

   uv add krum
   uv run krum --help

``uv add krum`` records krum as a normal project dependency, which is right
when experiments import ``krum.orchestration``. Use ``--dev`` only if krum is
purely a local developer tool and the project does not need it at runtime.
``uv tool install krum`` installs a standalone CLI for commands that read
campaign files; see :doc:`orchestration_cli` for the environment caveat.

2. Write ``campaign.py``
------------------------

Create a file named ``campaign.py`` (the filename is a convention; any Python
file defining ``campaign()`` works):

.. code-block:: python

   from pathlib import Path
   import time

   from krum.orchestration import Campaign, Experiment, Metric, Orchestrator, Phase


   def work(seed: int, seconds: float = 0.15) -> None:
       loss = Metric("loss", dtype=float)
       for step in range(4):
           time.sleep(seconds)
           loss.push(step, 1.0 / (step + seed + 1))
       print(f"done seed={seed}", flush=True)


   def build_e1() -> Orchestrator:
       orch = Orchestrator(Path("results/e1"), progress=False)
       for seed in (1, 2, 3):
           orch.run(work, seed=seed)
       return orch


   def build_e2() -> Orchestrator:
       orch = Orchestrator(Path("results/e2"), progress=False)
       for seed in (1, 2):
           orch.run(work, seed=seed)
       return orch


   def campaign() -> Campaign:
       return Campaign(
           title="first-study",
           root="results/campaigns",
           phases=[
               Phase("theory", [
                   Experiment(
                       "e1",
                       build=build_e1,
                       description="first small sweep",
                       tags=("demo",),
                       expected_seconds=2.0,
                   ),
                   Experiment("e2", build=build_e2),
               ]),
           ],
       )

Notice that each builder returns its own orchestrator and never calls
``drain()``; the campaign runner does that and shares only the display/events.

3. Run it
---------

.. code-block:: bash

   uv run krum run campaign.py

In a wide terminal you get the full-height panel with a wordmark, recent logs,
live metrics and a pinned command footer. Try:

- ``?`` for the shortcut help and ``Esc`` to return;
- ``p`` for the jobs view, ``j``/``k`` or Up/Down to select, ``Enter`` for its timeline;
- ``l`` for logs, ``/`` to search, ``y`` to copy the last matching line;
- ``q`` to stop after the current job (remaining work stays unstarted).

Without an interactive terminal (or with ``--no-tui``) the display falls back
to a plain single line. ``--no-progress`` disables the live display but still
writes events.

4. Inspect what happened
------------------------

.. code-block:: bash

   ls results/campaigns
   uv run krum logs <campaign-id>
   uv run krum report <campaign-id> --format md
   uv run krum watch <campaign-id>

``watch`` replays or follows events read-only; ``q`` only detaches. Each
campaign directory contains ``manifest.json``, ``state.json``,
``summary.json``, ``events/`` and ``results/e1`` / ``results/e2`` stores.

5. Re-run and see the cache
---------------------------

Run the same command again; jobs are skipped from cache and the panel shows
``cached`` counts. Preview decisions without executing:

.. code-block:: bash

   uv run krum plan campaign.py --verbose
   uv run krum plan campaign.py --json

To force recomputation:

.. code-block:: bash

   uv run krum run campaign.py --force
   uv run krum cache list <campaign-id>

6. Trigger a simulated failure
------------------------------

The repository ships one runnable demo with 10-second jobs and one transient
failure. Its root `krum.toml` defines a default local profile pointing at
`results/demo/campaigns`, so demo commands do not need `--root`:

.. code-block:: bash

   uv run krum run examples/campaign_demo.py --force
   uv run krum campaign list
   uv run krum cache list <campaign-id>

The first job crashes once after about 5 seconds; retrying it runs for the
full 10 seconds and succeeds. The next two jobs of `e1` also take 10 seconds
each, while the two `e2` jobs are quick 2-second fillers. The whole demo lasts
about 39 seconds including the failed attempt. While the failure panel waits:

- ``c`` cycles copy formats: Markdown → agent prompt → JSON;
- ``r`` retries the failed job in place;
- ``s`` skips the experiment and continues;
- ``q`` stops and exits with a failure.

After ``q``, retry from the shell in a new campaign while reusing successful
jobs from cache:

.. code-block:: bash

   uv run krum retry <campaign-id>

If you modify the experiment code, the job key changes and the modified job
legitimately reruns; this is expected and protects reproducibility.

7. Read an event or build a report
----------------------------------

Every event is one JSON line in ``events/``. You can inspect a campaign report
in Markdown, JSON or HTML:

.. code-block:: bash

   uv run krum report <campaign-id> --format json
   uv run krum report <campaign-id> --format html --output report.html

Next
----

- :doc:`orchestration_concepts` for the object model and shared files;
- :doc:`tui_guide` for every shortcut and terminal fallback;
- :doc:`profiles_and_backends` and :doc:`slurm_jean_zay` for remote runs;
- :doc:`cache_and_reproducibility` and :doc:`recipes` for daily workflows.
