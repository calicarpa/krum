# Orchestration in depth

Module `krum.orchestration`. API reference:
https://calicarpa.github.io/krum/reference/orchestration/index.html

## `Orchestrator(root, *, ...)`

| Argument | Default | Meaning |
|---|---|---|
| `root` | — | directory holding one folder per job (created if missing) |
| `force` | `False` | re-run every job regardless of what is recorded |
| `isolate` | `False` | run each job in a fresh interpreter (see below) |
| `trace` | `True` | record which of your functions each job entered, and re-check them later |
| `progress` | `True` | live progress on a terminal's stderr; `False` = silent; a stream = draw there |
| `owned` | guessed | module prefixes whose code is part of a job's identity |
| `lock`, `source` | discovered from the current directory | lock file and git checkout recorded with each job |

Methods: `run(fn, **params) -> key` (enqueue), `plan(force=None)` (what a
drain would do, executing nothing), `drain(force=None) -> RunSummary`,
`get(metric) -> MetricTable` (drains first), `metrics()` (names recorded),
`store` (the underlying `JobStore`), `enqueued` (this sweep's job keys).

## What decides whether a job runs

A job's **key** is a hash of:
- its parameters, bound to the function's signature (defaults included, so
  passing a default explicitly or omitting it gives the same key);
- the code reachable from the function, transitively, for **owned** modules:
  the function's own package, `__main__`, `krum`, and any module loaded from
  outside site-packages (e.g. a `helpers.py` next to the sweep script), plus
  the module-level values that code reads. Comments, whitespace and moving
  a function within its file don't change it. Installed third-party packages
  are tracked by version in the environment fingerprint instead.

Module-level values are re-read when the sweep starts, so a config set after
`run()` but before `drain()` counts.

At drain time, each job is decided:

| Reason shown by `plan()` | Meaning |
|---|---|
| `no recorded result` | no folder for this key: new parameters or changed code |
| `previous attempt failed` | the folder is marked failed; retried automatically |
| `forced` | `force=True` |
| `<witness> changed (a… -> b…)` | the environment differs from when the job ran: Python major.minor version, installed package versions, the `uv.lock` hash |
| `<function> changed` / `is no longer there` | `trace` saw that a function the job entered at run time (e.g. one imported inside the body) was edited or removed |
| *(none)*, action `skip` | recorded result stands |

```py
for decision in orch.plan():
    print(decision)          # e.g. "skip 3ca7515b22969224" or "run ad74a48355e052fc (no recorded result)"
```

Changed code produces a **new key, hence a new folder**. Old folders are
never deleted or overwritten, and `get()` ignores them because it reads only
the keys enqueued in this sweep.

## Failures

`drain()` is fail-fast: the first failing job raises `RunFailed`, and the
remaining jobs are not started.

```py
from krum.orchestration import RunFailed

try:
    orch.drain()
except RunFailed as err:
    print(err)               # key, folder, params, traceback, summary
    err.summary.failed       # JobOutcome objects (key, path, error)
```

The traceback is also saved in `<root>/<key>/FAILED`. Metrics pushed before the
exception are kept in its `metrics/` folder. Re-running the sweep retries the
failed job and skips the completed ones. Ctrl-C discards the job in flight,
so it counts as not run.

## `isolate=True`

Each job runs in a fresh child process, so seeded generators, CUDA contexts
and module state can't leak between jobs, and results don't depend on job
order. Requirements:
- the experiment function and every parameter must be picklable: defined at
  module level, so no lambdas and no functions nested in another function;
- the sweep script's top level must be under `if __name__ == "__main__":`.

Otherwise the drain raises `RuntimeError: could not send this job to a child process`.
Jobs still run one at a time.

## Folder layout

```text
<root>/<key>/
    DONE | FAILED        status marker (FAILED holds the traceback)
    manifest.json        params, callable, git commit, environment, timings, metric dtypes
    deps.json            functions the job entered (tracing)
    metrics/<name>.csv   "step,value" rows, flushed on every push
```

A job in flight is built in `<root>/.staging/<key>.<pid>/` and moved into
place only once its marker is written, so a folder under `<root>` is always
complete. To watch a running job, read its CSVs in `.staging/` (rows are
flushed on every push). A process killed outright leaves its staging folder
behind; `orch.store.prune_staging()` removes those (run it only when no sweep
is writing to the same root, since it removes in-flight jobs' folders too).

## `Metric(name, dtype=float)`

- `push(step, value)` appends one row; values are coerced to `dtype` (`float`,
  `int`, `bool`, `str`, or a torch dtype). Pass Python numbers (`tensor.item()`).
- Creating the same name twice in one job reuses the same file.
- Pushing the same `step` twice writes two rows; pass `skip_if_exists=True`
  to keep the first.
- A step can be any int (round index, epoch, samples seen).

## Analysing a `MetricTable`

A `MetricTable` holds plain Python lists. Its columns are `step`, `value`,
one column per parameter, and `job_key`.

```py
table = orch.get("test_accuracy")
table.columns                      # ('step', 'value', 'aggregator', ..., 'job_key')
table["value"]                     # one column as a list
for row in table: ...              # one dict per row
table.to_csv("accuracy.csv")       # no dependency
table.to_pandas()                  # needs pandas
polars.DataFrame(table.to_dict())  # any other library
```

Typical pandas recipes:

```py
df = orch.get("test_accuracy").to_pandas()

# final value per configuration, mean ± std over seeds
last = df[df["step"] == df["step"].max()]
summary = (last.groupby(["aggregator", "attack"], dropna=False)["value"]
               .agg(["mean", "std", "count"]).reset_index())

# aggregator × attack matrix
matrix = summary.pivot_table(index="attack", columns="aggregator", values="mean", dropna=False)

# learning curves with a confidence band
import seaborn as sns
sns.lineplot(data=df, x="step", y="value", hue="aggregator", style="attack")
```

Notes:
- Dict parameters (e.g. `attack_kwargs`) read back as JSON strings; use
  `json.loads` to unpack them, or promote the interesting field to its own
  parameter (`scale=2.0`) so it gets a column.
- `None` reads back as `None` (NaN in pandas): use `dropna=False`.
- Group on everything except `seed` (and `job_key`) to aggregate over seeds.

## Reading results without re-declaring the sweep

```py
from krum.orchestration import Orchestrator
from krum.orchestration.metrics import collect

store = Orchestrator("results/robustness").store
everything = collect(store, "test_accuracy")    # every job ever recorded, all code versions
```

Use this for inspection only. To get a clean table for one code version,
re-declare the sweep and call `get()`: the jobs are skipped, so it is cheap.
