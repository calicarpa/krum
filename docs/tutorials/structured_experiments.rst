Structured experiments
======================

**Problem:** Running a single simulation is fine for quick tests, but
research requires comparing configurations, collecting metrics at every
step, analysing results across seeds, and producing tables for papers.
And once a sweep takes an hour, you do not want a one-line change to
repeat the runs that were already fine. How do you go from a one-off run
to a reproducible, structured experiment?

Krum provides the building blocks for this:

* :class:`~krum.orchestration.core.metrics.Metric`: a named channel you push
  ``(step, value)`` samples into during a run.
* :class:`~krum.orchestration.Orchestrator`: drives multiple runs, keeps
  each one's output in a folder of its own, and skips the runs it has
  already recorded.
* :class:`~krum.orchestration.core.metrics.MetricTable`: what a metric reads back
  as. Deliberately not a dataframe — it holds plain Python lists, so krum
  needs no dataframe library of its own, and hands the analysis to whichever
  one you prefer.
* :class:`~krum.orchestration.Campaign`, :class:`~krum.orchestration.Phase` and
  :class:`~krum.orchestration.Experiment`: optional declarations that group
  independent orchestrators into one campaign with a shared live CLI display,
  event log, planning, reports and (optionally) Slurm submission.

The Metric object
-----------------

A :class:`~krum.orchestration.core.metrics.Metric` is created inside an
experiment function with a name and a value type:

.. code-block:: python

   from krum.orchestration import Metric

   loss = Metric("test_loss", dtype=float)
   accuracy = Metric("test_accuracy", dtype=float)

.. warning::

   :class:`~krum.orchestration.core.metrics.Metric` can only be created
   **inside** a run driven by
   :meth:`~krum.orchestration.Orchestrator.run`. Creating one outside an
   active job raises :exc:`~krum.orchestration.core.metrics.NoActiveJob`. The
   metric finds the running job through a context variable, so you never
   pass the orchestrator to it.

Each call to :meth:`~krum.orchestration.core.metrics.Metric.push` appends one
sample to that job's own file:

.. code-block:: python

   loss.push(step=10, value=0.1523)
   accuracy.push(step=10, value=0.9531)

Rows are flushed as they are pushed, so a run you interrupt leaves its
partial output readable on disk.

The Orchestrator
-----------------

An :class:`~krum.orchestration.Orchestrator` runs a function many times
with different parameters:

.. code-block:: python

   from krum.orchestration import Orchestrator

   orchestrator = Orchestrator("results/my_campaign")

   for lr in [0.01, 0.001]:
       orchestrator.run(my_experiment, lr=lr, label=f"lr_{lr}")

   frame = orchestrator.get("test_loss")
   print(frame)

Two things differ from a plain loop:

* :meth:`~krum.orchestration.Orchestrator.run` only **enqueues**. The
  queue is drained by :meth:`~krum.orchestration.Orchestrator.drain`, by
  the first :meth:`~krum.orchestration.Orchestrator.get`, or on leaving a
  ``with Orchestrator(...)`` block. Nothing runs before that.
* Each run gets a folder under the campaign directory, named by a key
  derived from its parameters *and* from the code it executes. **A run
  already recorded there is skipped**, so re-running the sweep only
  computes what actually changed.

:meth:`~krum.orchestration.Orchestrator.get` returns a
:class:`~krum.orchestration.core.metrics.MetricTable` with one row per recorded
step, columns for every run parameter, and the ``step``, ``value`` and
``job_key`` of the sample:

.. code-block:: python

   table = orchestrator.get("test_accuracy")

   table.columns            # ('step', 'value', 'label', 'f', 'seed', 'job_key')
   table["value"]           # one column, as a list
   len(table)               # the number of rows
   for row in table:        # one dict per row
       ...

   frame = table.to_pandas()        # needs pandas installed
   table.to_csv("accuracy.csv")     # needs nothing

For anything else, hand :meth:`~krum.orchestration.core.metrics.MetricTable.to_dict`
to the library you use. The shipped ``to_pandas`` is written against
``to_dict`` alone, so a converter you write yourself is in no way
second-class:

.. code-block:: python

   import polars
   polars.DataFrame(table.to_dict())

   import pyarrow
   pyarrow.table(table.to_dict())

   import numpy
   {name: numpy.asarray(values) for name, values in table.to_dict().items()}

How it fits together
--------------------

.. code-block:: text

   Orchestrator.run(fn, aggregator=MultiKrum, f=2, seed=42)   → enqueued
            │
            ▼   drained on the first get(), or on leaving the with block
   ┌──────────────────────────────────────────────────────┐
   │ key = hash(fn's code + its bound parameters)         │
   │                                                      │
   │ results/campaign/<key>/ already marked DONE?         │
   │     yes ──► skip, the recorded answer stands         │
   │     no  ──► fn(**params)                             │
   │               Metric("test_accuracy").push(0, 0.92)  │
   │                     │  context variable              │
   │                     ▼                                │
   │               <key>/metrics/test_accuracy.csv        │
   └──────────────────────────────────────────────────────┘
            │
            ▼
   Orchestrator.get("test_accuracy")    reads this sweep's folders
            │
            ▼
   MetricTable  ──►  .to_pandas() / .to_dict() / .to_csv()
   ┌──────┬───────┬────────────┬───┬──────┬──────────────┐
   │ step │ value │ aggregator │ f │ seed │ job_key      │
   ├──────┼───────┼────────────┼───┼──────┼──────────────┤
   │   0  │ 0.92  │ MultiKrum  │ 2 │  42  │ 3ca7515b…    │
   │  10  │ 0.95  │ MultiKrum  │ 2 │  42  │ 3ca7515b…    │
   └──────┴───────┴────────────┴───┴──────┴──────────────┘

Key design decisions:

- **A job's folder is named by its identity.** The identity covers the
  parameters and the code the run reaches, so asking the same question
  twice finds the answer already there.
- **Metric finds the job, not the other way round.** It resolves a context
  variable, so an experiment never threads a handle through its own call
  stack.
- **Reading is scoped to the sweep.** A campaign directory accumulates one
  folder per version of the code; :meth:`~krum.orchestration.Orchestrator.get`
  reads the runs *this* orchestrator enqueued, so two code versions are not
  mixed into one plot.

Parameters identify the run
---------------------------

Because the parameters are hashed into the job's identity, they should
*describe* the run rather than *be* its materials.

.. code-block:: python

   # Don't: the dataset is hashed into the key on every enqueue, and the
   # key then depends on the data's contents rather than on its name.
   train_datasets = IidPartitioner.partition(load_mnist(), n=10, seed=42)

   def run_experiment(aggregator, f):
       sim = KrumSimulation(train_datasets=train_datasets, ...)

   # Do: pass what names the data, and build it inside the function.
   def run_experiment(dataset, n, aggregator, f, seed):
       train_set, test_set = make_datasets(dataset)
       train_datasets = IidPartitioner.partition(train_set, n=n, seed=seed)
       sim = KrumSimulation(train_datasets=train_datasets, ...)

.. note::

   ``step``, ``value`` and ``job_key`` are the frame's own columns, so a
   parameter of one of those names is refused when the run is enqueued.

A complete example
------------------

The following experiment runs a Krum simulation twice: once with a robust
aggregator and once with the Average baseline, collecting the results as
structured metrics.

Experiment function
^^^^^^^^^^^^^^^^^^^

It builds its own data and simulation from plain parameters, loops over
rounds, and pushes metrics:

.. code-block:: python

   from krum.orchestration import Metric, Orchestrator
   from krum.primitives.aggregators.average import Average
   from krum.primitives.aggregators.multikrum import MultiKrum
   from krum.primitives.attacks.sign_flip import SignFlipAttack
   from krum.primitives.data_partitioners.iid import IidPartitioner
   from krum.primitives.models.mlp import Krum2017MLPMnist
   from krum.simulations.centralised.krum_nips_2017 import KrumSimulation

   from torchvision import datasets, transforms

   def make_datasets(root="./data"):
       transform = transforms.Compose([
           transforms.ToTensor(),
           transforms.Normalize((0.1307,), (0.3081,)),
       ])
       return (
           datasets.MNIST(root=root, train=True, download=True, transform=transform),
           datasets.MNIST(root=root, train=False, download=True, transform=transform),
       )

   def run_experiment(
       *,
       label: str,
       aggregator,
       attack,
       f: int,
       n: int = 10,
       lr: float = 0.01,
       seed: int = 42,
       attack_kwargs: dict | None = None,
       rounds: int = 50,
       batch_size: int = 64,
       eval_every: int = 10,
   ) -> None:
       train_set, test_set = make_datasets()
       train_datasets = IidPartitioner.partition(train_set, n=n, seed=seed)

       sim = KrumSimulation(
           model_cls=Krum2017MLPMnist,
           train_datasets=train_datasets, test_set=test_set,
           aggregator=aggregator, attack=attack,
           attack_kwargs=attack_kwargs,
           n=n, f=f, rounds=rounds,
           batch_size=batch_size, lr=lr, seed=seed,
       )
       sim.setup()

       test_loss = Metric("test_loss", float)
       test_accuracy = Metric("test_accuracy", float)
       train_loss = Metric("train_loss", float)

       for step in range(rounds):
           sim.step()
           if step % eval_every == 0 or step == rounds - 1:
               loss_val, acc_val = sim.evaluate()
               test_loss.push(step, loss_val)
               test_accuracy.push(step, acc_val)
               train_loss.push(step, sim.evaluate_train())

       print(f"  {label}: final accuracy {acc_val:.2%}")

Run the two configurations
^^^^^^^^^^^^^^^^^^^^^^^^^^

Every parameter is recorded, so the data is self-describing:

.. code-block:: python

   orchestrator = Orchestrator("results/mnist_comparison")

   orchestrator.run(
       run_experiment,
       label="MultiKrum (robust)",
       aggregator=MultiKrum,
       attack=SignFlipAttack,
       attack_kwargs={"scale": 1.5},
       f=2,
   )
   orchestrator.run(
       run_experiment,
       label="Average (non-robust)",
       aggregator=Average,
       attack=SignFlipAttack,
       attack_kwargs={"scale": 1.5},
       f=2,
   )

   print(orchestrator.drain().report())

:meth:`~krum.orchestration.Orchestrator.drain` returns a summary saying
which runs executed, which were skipped, and why each one ran:

.. code-block:: text

   2 done
     done     3ca7515b22969224     7.102s  (no recorded result)
     done     ad74a48355e052fc     4.416s  (no recorded result)

Inspect the results
^^^^^^^^^^^^^^^^^^^

.. code-block:: python

   accuracy = orchestrator.get("test_accuracy")

   print("\nAll results (last 5 rows):")
   for row in list(accuracy)[-5:]:
       print(row)

   print("\nMultiKrum only:")
   print([row for row in accuracy if row["label"] == "MultiKrum (robust)"])

Analysing results
-----------------

Convert once, then use your usual toolkit. The examples below use pandas,
which the ``experiments`` extra installs:

.. code-block:: python

   import matplotlib.pyplot as plt
   import seaborn as sns

   df = orchestrator.get("test_accuracy").to_pandas()

   # Filter to one configuration, get the final value
   final = df[df["step"] == 49]
   best = final.loc[final["value"].idxmax()]
   print(f"{best['label']}: {best['value']:.2%}")

   # Compare curves across labels
   sns.lineplot(data=df, x="step", y="value", hue="label")
   plt.title("Test accuracy per configuration")
   plt.show()

   # Pivot so each run is a column
   pivoted = df.pivot_table(index="step", columns="label", values="value")
   pivoted.to_csv("accuracy.csv")

See the :doc:`/reference/orchestration/index` for the full API.

Running it again
----------------

Run the same script a second time and nothing is recomputed:

.. code-block:: text

   2 skipped

A run is repeated when there is no recorded result for it, when its last
attempt failed, when the environment it was recorded in has changed, or
when a function it called has since been edited.
:meth:`~krum.orchestration.Orchestrator.plan` reports what a sweep would
do without running any of it:

.. code-block:: python

   for decision in orchestrator.plan():
       print(decision)

   # or from the CLI:
   # uv run krum plan campaign.py --verbose --json

.. code-block:: text

   skip 3ca7515b22969224
   run ad74a48355e052fc (uv_lock changed (651669ac047d… -> 81583a2f1641…))

Editing an aggregator changes the identity of the runs that use it, and
leaves the others alone — so a change to ``MultiKrum`` recomputes the
MultiKrum configurations and skips the Average ones. Pass ``force=True``
to the orchestrator to recompute regardless.

Watching a drain
----------------

On a wide interactive terminal ``drain()`` uses a full-height alternate-screen
panel: the ``Krum · the Library`` wordmark is printed before entering the
panel, recent job logs and live metrics fill the main area, and a status panel
with the Rich progress bar and commands stays pinned at the bottom:

.. code-block:: text

   ┌──────────────────────────────────────────────────────────────────────┐
   │ ◈ Krum 0.10.1 · the Library · my_campaign                            │
   │   running seed=1                                                     │
   │   loss=0.42 @ 30                                                     │
   │                                                                      │
   │ ╭─ ◈ Krum 0.10.1 · running ─────────────────────────────────────────╮ │
   │ │ my_campaign · 24 jobs · 10 cached                                 │ │
   │ │ ━━━━━━━━━━━━━━━━━━━━━━━━━ 12/24 · 5 run · 4 cached · 3 failed     │ │
   │ │ elapsed 14.000 s · ETA 2.000 s · 314.0 ms/job                     │ │
   │ │ ▶ aggregator=MultiKrum · f=1 · seed=9 · loss=0.42 @ 30            │ │
   │ │ q quit  p jobs  l logs  t timeline  e error  space pause  o open  │ │
   │ │ r retry  c copy cycle  C JSON  ? help                             │ │
   │ ╰───────────────────────────────────────────────────────────────────╯ │
   └──────────────────────────────────────────────────────────────────────┘

The panel shows the current phase/experiment/job, counters, Rich progress
bar, elapsed time, ETA computed from jobs that actually executed, average time
per job, and the latest metric pushed through
:meth:`~krum.orchestration.core.metrics.Metric.push`. Its title also shows the
Krum mark, installed version and current state (``starting``, ``running``,
``pausing``, ``paused``, ``failed``, ``stopping`` or ``done``). Existing
metric pushes feed ``job_progress`` events automatically (inline and through
subprocess workers); no extra progress API is required. The terminal tab title
also shows ``Krum · phase · experiment · i/N``.

Interactive shortcuts:

* ``q`` stops the campaign after the current job.
* ``p`` lists jobs; ``j``/``k`` or Up/Down select one and ``Enter`` opens its timeline.
* ``l`` browses captured logs; ``/`` searches, ``y`` copies the last matching
  line.
* ``t`` / ``e`` open the current/last timeline / last failure.
* ``r`` retries the failed job while waiting on an error; ``s`` skips the
  failed experiment and continues the campaign; ``q`` quits.
* ``space`` pauses/resumes before the next job; ``o`` opens the job/campaign
  folder.
* ``c`` cycles failure copy formats: Markdown → agent prompt → JSON;
  ``C`` copies JSON directly (OSC 52 clipboard).
* ``?`` toggles shortcut help; ``Esc`` closes the current detail view.

When the drain ends, the terminal is restored and a summary table is printed:

.. code-block:: text

   Sweep complete
   ┌────────────┬──────────────┐
   │ Run        │           10 │
   │ Cached     │           10 │
   │ Failed     │            0 │
   │ Elapsed    │     14.000 s │
   │ ETA        │      2.000 s │
   │ Throughput │ 314.0 ms/job │
   └────────────┴──────────────┘

``Rerun`` is listed when a job is retried after a failed attempt. A drain is
fail-fast by default: the job that raises stops it, and the console names that
job before printing the summary — campaign/phase/experiment context, full key,
parameters, clickable folder and folded traceback with the final exception
line highlighted. In an interactive terminal the drain waits on that panel so
``r`` can retry the job, ``s`` can skip the experiment or ``q`` can quit. The
same details appear in the message of the
:class:`~krum.orchestration.RunFailed` raised by ``drain()``; ``--keep-going``
(or ``s``) lets later independent experiments continue when appropriate.

The interactive panel comes from ``rich``, which ships with krum and is
imported lazily when a drain needs it. On a narrow or dumb terminal, in CI, or
when ``KRUM_NO_TUI=1`` / ``KRUM_TUI=plain`` is set, the display falls back to a
plain single line with the same counters and timing. Output is silent when
standard error is not a terminal, so redirected sweeps get no escape codes,
and ``progress=False`` turns it off entirely:

.. code-block:: python

   orchestrator = Orchestrator(..., progress=False)

Passing a stream instead of ``True`` draws the plain line there, which is how
a sweep is watched from a file, a socket or a notebook cell:

.. code-block:: python

   with open("sweep.log", "a") as log:
       Orchestrator(..., progress=log).drain()

Passing a :class:`~krum.orchestration.ui.progress.Progress` brings your own
display. It is driven exactly as the built-in ones are, and it owns its own
totals, so a custom renderer does not need to be told how many jobs are
queued:

.. code-block:: python

   from krum.orchestration.ui.progress import NullProgress

   orchestrator = Orchestrator(..., progress=NullProgress())

The renderer is chosen once per drain: no stream means
:class:`~krum.orchestration.ui.progress.NullProgress`, an interactive terminal
wide enough for the panel means
:class:`~krum.orchestration.ui.progress.RichProgress`, and anything else means
:class:`~krum.orchestration.ui.progress.PlainProgress`. ``NO_COLOR`` disables
colors cleanly without changing the layout. The number of jobs that will
actually run is only counted when something is going to draw it.

Campaigns, profiles and the krum CLI
------------------------------------

For multi-experiment research, declare a campaign in a Python file (convention:
``campaign.py``) whose ``campaign()`` function returns a
:class:`~krum.orchestration.Campaign`. Each experiment's builder returns its
own independent :class:`~krum.orchestration.Orchestrator` with jobs already
enqueued and must not drain it; its optional ``finalize`` callback runs only
after the whole experiment succeeded:

.. code-block:: python

   from krum.orchestration import Campaign, Experiment, Phase

   def campaign() -> Campaign:
       return Campaign(
           title="geogossip",
           root="results/campaigns",
           phases=[
               Phase("theory", [Experiment("e1 exactness", build=build_e1, finalize=finalize_e1)]),
               Phase("applied", [Experiment("e7 fedfusion", build=build_e7, finalize=finalize_e7)]),
           ],
       )

Experiments can also declare ``description``, ``tags``, ``expected_seconds``
and backend ``resources``. The campaign runner shares only the display and the
append-only JSONL event log; every experiment keeps its own store, cache, queue
and provenance.

.. code-block:: bash

   # Local execution with the shared full-height panel
   uv run krum run campaign.py --phase theory
   uv run krum run campaign.py --keep-going --bell

   # Dry-run cache decisions, estimated time and miss reasons
   uv run krum plan campaign.py --phase theory --verbose

   # Observe, inspect and control any campaign from its persisted events
   uv run krum watch <campaign-id>
   uv run krum logs <campaign-id> --experiment "e1 exactness" --follow
   uv run krum status <campaign-id> --json
   uv run krum pause|resume|cancel <campaign-id>
   uv run krum report <campaign-id> --format md|json|html
   uv run krum retry <campaign-id>

   # Cache maintenance and diagnostics
   uv run krum cache list <campaign-id>
   uv run krum cache clean <campaign-id> --stale --dry-run
   uv run krum profiles list
   uv run krum doctor campaign.py --profile jean-zay

Profiles in ``krum.toml`` / ``profile.toml`` / ``profiles.toml`` (TOML, JSON,
or YAML with PyYAML) select the backend (``local`` by default, or ``slurm`` for
the generic Slurm backend). A minimal Slurm profile looks like:

.. code-block:: toml

   [profiles.jean-zay]
   backend = "slurm"
   partition = "cpu_p1"
   account = "my_project"
   time = "02:00:00"
   modules = ["python/3.14"]
   setup = ["source $WORK/envs/krum/bin/activate"]
   work_dir = "$WORK/my-study"
   campaign_dir = "$WORK/krum-campaigns"
   python = "uv run --offline --frozen python"

Submit the same declaration to Slurm, inspect the generated scripts first, and
attach or detach the monitor:

.. code-block:: bash

   uv run krum submit campaign.py --profile jean-zay --dry-run
   uv run krum submit campaign.py --profile jean-zay
   uv run krum submit campaign.py --profile jean-zay --detach --campaign-id study-1
   uv run krum retry <slurm-campaign-id> --detach
   uv run krum status <slurm-campaign-id> --json

Slurm submission creates one ``sbatch`` script per experiment in
``<campaign>/slurm``, orders phases with ``afterok`` dependencies, adds a
``afterany`` finalizer job, records worker heartbeats and merges status with
``squeue`` plus an ``sacct`` fallback for terminal states such as ``TIMEOUT`` or
``OUT_OF_MEMORY``. Compute nodes run ``python -m krum.orchestration.worker``
without a TUI and write the same JSONL events on shared storage. Each campaign
also writes ``manifest.json``, ``state.json``, ``summary.json`` and JSONL
events under ``<root>/<campaign-id>/``.

For the complete command reference, profile precedence, Slurm/Jean Zay
checklist and troubleshooting, see :doc:`orchestration_cli`. The module layout
is documented in :doc:`/reference/orchestration/index`.

Systematic benchmark
--------------------

Byzantine-robust research typically compares multiple aggregation rules
against multiple attacks on a shared dataset. This section shows how to
run such a benchmark and produce a comparison table.

Running the grid
^^^^^^^^^^^^^^^^

Loop over every aggregator-attack-seed combination:

.. code-block:: python

   from krum.primitives.aggregators.average import Average
   from krum.primitives.aggregators.median import Median
   from krum.primitives.aggregators.trimmed_mean import TrimmedMean
   from krum.primitives.aggregators.multikrum import MultiKrum
   from krum.primitives.attacks.sign_flip import SignFlipAttack
   from krum.primitives.attacks.alie import ALIEAttack
   from krum.primitives.attacks.gaussian import GaussianAttack

   N, F, ROUNDS = 15, 3, 50
   SEEDS = [42, 43, 44]

   with Orchestrator("results/mnist_benchmark") as orch:
       for agg in [Average, Median, TrimmedMean, MultiKrum]:
           for atk in [None, SignFlipAttack, ALIEAttack, GaussianAttack]:
               atk_label = atk.__name__ if atk else "NoAttack"
               for seed in SEEDS:
                   orch.run(
                       run_experiment,
                       label=f"{agg.__name__} + {atk_label}",
                       aggregator=agg, attack=atk,
                       f=F, n=N, lr=0.1, seed=seed, rounds=ROUNDS,
                   )

Adding a fifth aggregator later re-runs only its twelve new combinations;
the forty-eight already recorded are skipped.

Building the comparison table
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A class passed as a parameter reads back as its short name, so group on
the column directly:

.. code-block:: python

   df = orch.get("test_accuracy").to_pandas()
   final = df[df["step"] == ROUNDS - 1]

   stats = (
       final.groupby(["aggregator", "attack"], dropna=False)["value"]
       .agg(["mean", "std"])
       .reset_index()
   )

   table = stats.pivot_table(
       index="attack", columns="aggregator", values="mean", dropna=False,
   )
   print(table.round(2))

.. warning::

   ``attack=None`` reads back as a missing value, and ``groupby`` drops
   rows with missing keys unless you pass ``dropna=False``. Without it the
   no-attack baseline disappears from the table without a word. Passing a
   sentinel aggregator-free label instead of ``None`` avoids the question
   entirely.

The output is a matrix where each cell is the mean accuracy for one
aggregator-attack pair, averaged across seeds. Use ``std`` for error
bars in follow-up plots.

As a rule of thumb, robust aggregators (MultiKrum, TrimmedMean) maintain
high accuracy across attack types, while non-robust baselines (Average)
collapse. Results vary with ``n``, ``f``, model size, and dataset; real
papers report ``mean ± std`` over 5–10 seeds. See the aggregator and
attack docstrings for configuration-specific constraints
(e.g., minimum ``n`` for Bulyan, extra kwargs for attacks like
SmallPerturbation).

Next steps
----------

* :doc:`implement_aggregator`: write your own aggregation rule and
  benchmark it with the patterns from this tutorial.
* :doc:`implement_attack`: write your own Byzantine attack and
  benchmark it.
* :doc:`/reference/orchestration/index`: the full orchestration API.
