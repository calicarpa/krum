# Orchestration package layout

Date: 2026-12-19

Status: accepted; restructure implemented

## Context

`krum.orchestration` grew from a job runner into a full campaign, UI, backend
and CLI subsystem (~8,800 lines across 20 flat modules). The flat layout mixed
unrelated responsibilities:

- `progress.py` combined terminal protocol, Rich/plain renderers, key input,
  error formatting and copy formats;
- `campaign.py` combined event persistence, campaign models, execution loop,
  stage progress adapter and results;
- `__init__.py` held the whole `Orchestrator` engine plus the public facade and
  late imports to avoid cycles;
- `cli.py` held command parsing and business logic for run/plan/submit/watch/
  logs/retry/report/cache/profiles/doctor/control.

## Decision

Split into layered subpackages with a small public facade:

```text
krum/orchestration/
├── __init__.py          # stable public facade only
├── config.py            # Profile, ProfileConfig, load_config, resolve_profile
├── core/                # job engine, no UI/campaign/CLI knowledge
│   ├── orchestrator.py  # Orchestrator, decisions, outcomes, RunFailed
│   ├── execution.py, hashing.py, storage.py, metrics.py
│   ├── tracing.py, live.py
├── ui/                  # terminal presentation
│   └── progress.py      # Progress protocol, Rich/plain renderers, failure copy
├── campaign/            # campaign declaration and workflows
│   ├── campaign.py      # event model, Campaign, StageProgress, run loop
│   ├── plan.py, loader.py, submit.py, worker.py
│   ├── report.py, watch.py, cache.py
├── backends/            # execution/control backends
│   ├── __init__.py      # protocols, registry, control files, LocalBackend
│   └── slurm.py
└── cli/
    └── main.py          # command parsing and dispatch
```

Rules:

- `core.orchestrator` imports only `core.*` and `ui.progress` protocol helpers
  needed by `drain` (the progress interface is passed in dynamically); no
  campaign/CLI/backend imports.
- `ui` has no campaign/backend/CLI imports.
- `campaign` builds on `core`/`ui`/`backends`, and `backends.slurm` imports
  only `campaign.report` for status.
- `cli` is the only layer that composes commands across all subpackages.
- `backends.get_backend` lazily imports Slurm to avoid import cycles.
- `core.hashing` excludes the root `krum.orchestration` prefix when computing
  local ownership, not just the directory of the hashing module.

Backward compatibility:

- `krum.orchestration.__init__` exports the full public API (`__all__`).
- Old module paths remain importable through shims:
  `krum.orchestration.progress`, `.campaign`, `.plan`, `.report`, `.watch`,
  `.loader`, `.submit`, `.worker`, `.cache`, `.slurm`, `.profiles`, and
  `.execution`/`.hashing`/`.storage`/`.metrics`/`.tracing`/`.live`.
  `slurm.py` is a module alias to `backends.slurm` so monkeypatching its
  scheduler runner affects backend calls.
- Existing tests and docs imports keep working; reference docs point at the
  new canonical modules. Every compatibility shim carries a deprecation
  notice in its module docstring (`.. deprecated:: 0.11.0`) naming the
  replacement module; no runtime `DeprecationWarning` is emitted yet to avoid
  noisy test/application output.

## Consequences

- Smaller, focused modules and a clear dependency direction; new backends/UI
  code have obvious locations.
- Compatibility shims are temporary; they can be deprecated in a later minor
  release.
- Documentation now has a dedicated CLI/campaign/profile/Slurm tutorial and
  reference pages for `campaign`, `backends`, `config`, and `cli`.
