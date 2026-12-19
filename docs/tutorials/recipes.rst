Recipes
=======

Short task-oriented examples that combine the CLI, campaigns and backends.

Run only one experiment or one phase
------------------------------------

.. code-block:: bash

   uv run krum run campaign.py --experiment e1 --force
   uv run krum run campaign.py --phase theory --keep-going
   uv run krum plan campaign.py --phase theory --verbose

Retry only transient failures and keep caches
---------------------------------------------

.. code-block:: bash

   # Local campaign: rerun failed/unstarted work in a new campaign
   uv run krum retry <campaign-id>

   # Slurm campaign: resubmit only experiments not done
   uv run krum retry <campaign-id> --root "$WORK/.../campaigns" --detach

Do not retry after fixing the code expecting old results to be reused: fixing
code changes the job key and that job must rerun.

Run a grid and export a CSV, Markdown or HTML report
----------------------------------------------------

.. code-block:: bash

   uv run krum run campaign.py --phase sweep --force --summary-json > summary.json
   uv run krum report <campaign-id> --format md --output report.md
   uv run krum report <campaign-id> --format html --output report.html

Inside Python, read metrics from a store or an orchestrator and convert to
CSV/dataframe as shown in :doc:`structured_experiments`.

Watch a campaign from another terminal or a CI log
--------------------------------------------------

.. code-block:: bash

   # Interactive observer; q detaches without stopping the campaign
   uv run krum watch <campaign-id>

   # Plain output for automatic logs
   uv run krum watch <campaign-id> --no-tui
   uv run krum logs <campaign-id> --follow --no-prefix > campaign.log

Pause before a long tail, inspect, then resume
----------------------------------------------

.. code-block:: bash

   uv run krum run campaign.py --campaign-id long-study
   # from another terminal while jobs run:
   uv run krum pause long-study
   uv run krum status long-study --json
   uv run krum resume long-study
   # or stop everything:
   uv run krum cancel long-study

Pause/resume are cooperative: the current job finishes first.

Clean old cache without touching active experiments
---------------------------------------------------

.. code-block:: bash

   uv run krum cache list <campaign-id> --json
   uv run krum cache clean <campaign-id> --older-than 30 --dry-run
   uv run krum cache clean <campaign-id> --experiment "e1 exactness" --older-than 7
   uv run krum cache clean <campaign-id> --stale --dry-run

Submit a Slurm phase after a dry-run check
------------------------------------------

.. code-block:: bash

   export KRUM_ROOT="$WORK/my-study/results/campaigns"
   uv run krum submit campaign.py --profile jean-zay --phase theory --dry-run
   uv run krum submit campaign.py --profile jean-zay --phase theory --detach \
     --campaign-id study-theory-1
   uv run krum watch study-theory-1 --root "$KRUM_ROOT"
   uv run krum report study-theory-1 --root "$KRUM_ROOT" --format md

Use a custom backend
--------------------

Implement ``Backend``/``SubmitBackend`` (see ``examples/custom_backend_skeleton.py``),
register it under the ``krum.backends`` entry-point group, then reference it
from a profile:

.. code-block:: toml

   [profiles.example]
   backend = "example"

Then validate and use it:

.. code-block:: bash

   uv run krum doctor --profile example

Automation contract
-------------------

- Machine-readable: ``--summary-json`` on ``run``/``retry``, ``plan --json``,
  ``status --json``, ``report --format json``, ``cache list --json``,
  ``profiles list/show --json``.
- Progress/logging goes to stderr (or the TTY panel), JSON/report results to
  stdout; job output is redirected to stderr when ``--summary-json`` is used.
- Exit codes: ``0`` success, ``1`` failure (campaign failed/RunFailed), ``2``
  usage/configuration/lookup error.
