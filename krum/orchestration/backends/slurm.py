"""Generic Slurm backend: one sbatch job per experiment plus a finalizer job."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..campaign.campaign import _slugify
from ..campaign.report import build_report
from ..config import Profile
from . import CampaignControl, CampaignHandle, SubmissionRequest

__all__ = ["SlurmBackend"]

DEFAULT_HEARTBEAT_TIMEOUT = 300.0
RETRYABLE_TERMINAL_STATES = frozenset({"TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"})


def _run_command(arguments: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run one scheduler command, capturing output for error reporting."""
    return subprocess.run(list(arguments), capture_output=True, text=True, check=False)


def _state_word(state: str) -> str:
    """Return the scheduler state without sacct qualifiers or flags."""
    return state.strip().split()[0].split("+")[0].upper() if state.strip() else "UNKNOWN"


class SlurmBackend:
    """Submit and control campaigns on any Slurm cluster via a profile."""

    name = "slurm"

    def _worker_argv(self, profile: Profile) -> list[str]:
        override = profile.option("worker_command")
        if override is not None:
            if isinstance(override, str):
                return shlex.split(override)
            return [str(item) for item in override]
        python_option = profile.option("python")
        prefix = shlex.split(str(python_option)) if python_option else [sys.executable]
        return [*prefix, "-m", "krum.orchestration.worker"]

    def _option(self, profile: Any, name: str, default: Any = None) -> Any:
        value = profile.option(name)
        return default if value is None else value

    def _experiment_profile(self, profile: Profile, resources: Mapping[str, Any]) -> Profile:
        """Overlay one experiment's resource request over the campaign profile."""
        if not resources:
            return profile
        options = dict(profile.options)
        options.update(resources)
        if "gres" in resources and "gpus" not in resources:
            options.pop("gpus", None)
        elif "gpus" in resources and "gres" not in resources:
            options.pop("gres", None)
        return Profile(name=profile.name, backend=profile.backend, options=options)

    def _sbatch_lines(self, profile: Any, *, job_name: str, log_file: Path, dependency: str | None) -> list[str]:
        options: list[tuple[str, Any]] = [
            ("partition", "--partition"),
            ("account", "--account"),
            ("qos", "--qos"),
            ("time", "--time"),
            ("nodes", "--nodes"),
            ("ntasks", "--ntasks"),
            ("cpus_per_task", "--cpus-per-task"),
            ("mem", "--mem"),
        ]
        lines = [f"#SBATCH --job-name={job_name}", f"#SBATCH --output={log_file}"]
        for key, flag in options:
            value = profile.option(key)
            if value is not None:
                lines.append(f"#SBATCH {flag}={value}")
        gres = profile.option("gres")
        gpus = profile.option("gpus")
        if gres is not None:
            lines.append(f"#SBATCH --gres={gres}")
        elif gpus is not None:
            lines.append(f"#SBATCH --gres=gpu:{gpus}")
        if dependency:
            lines.append(f"#SBATCH --dependency={dependency}")
        extra = profile.option("sbatch_options") or []
        if isinstance(extra, str):
            extra = shlex.split(extra)
        for item in extra:
            text = str(item)
            lines.append(text if text.startswith("#SBATCH") else f"#SBATCH {text}")
        return lines

    def _script(
        self,
        profile: Profile,
        *,
        job_name: str,
        log_file: Path,
        dependency: str | None,
        worker_args: Sequence[str],
    ) -> str:
        lines = [
            "#!/bin/bash",
            *self._sbatch_lines(profile, job_name=job_name, log_file=log_file, dependency=dependency),
        ]
        lines.append("set -euo pipefail")
        modules = profile.option("modules") or []
        if isinstance(modules, str):
            modules = [modules]
        for module in modules:
            lines.append(f"module load {shlex.quote(str(module))}")
        setup = profile.option("setup") or []
        if isinstance(setup, str):
            setup = [setup]
        for step in setup:
            lines.append(str(step))
        work_dir = profile.option("work_dir")
        if work_dir is not None:
            lines.append(f"cd {shlex.quote(str(work_dir))}")
        argv = [*self._worker_argv(profile), *[str(item) for item in worker_args]]
        lines.append(" ".join(shlex.quote(item) for item in argv))
        return "\n".join(lines) + "\n"

    def _write_script(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)

    def _write_manifest(self, directory: Path, manifest: Mapping[str, Any]) -> None:
        (directory / "manifest.json").write_text(json.dumps(dict(manifest), indent=2) + "\n", encoding="utf-8")

    def _read_manifest(self, directory: Path) -> dict[str, Any]:
        value = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        return dict(value) if isinstance(value, Mapping) else {}

    def submit(self, request: SubmissionRequest) -> str:
        """Generate sbatch scripts and submit jobs with phase dependencies."""
        directory = request.directory
        slurm_cmd = str(self._option(request.profile, "sbatch", "sbatch"))
        scripts_dir = directory / "slurm"
        logs_dir = directory / "logs"
        scripts_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        previous_ids: list[str] = []
        previous_phase: str | None = None
        all_ids: list[str] = []
        scripts: list[Path] = []
        for phase in request.phases:
            phase_ids: list[str] = []
            if previous_ids:
                dependency: str | None = f"afterok:{':'.join(previous_ids)}"
            elif previous_phase is not None and request.dry_run:
                dependency = f"afterok:<jobs-from-{_slugify(previous_phase)}>"
            else:
                dependency = None
            for experiment in phase.experiments:
                name = f"{_slugify(phase.name)}--{_slugify(experiment.name)}"
                script_path = scripts_dir / f"{name}.sh"
                log_file = logs_dir / f"{name}.out"
                worker_args = [
                    "--campaign-dir",
                    str(directory),
                    "--definition",
                    str(request.definition),
                    "--phase",
                    phase.name,
                    "--experiment",
                    experiment.name,
                ]
                experiment_profile = self._experiment_profile(request.profile, experiment.resources)
                script = self._script(
                    experiment_profile,
                    job_name=f"krum-{name}",
                    log_file=log_file,
                    dependency=dependency,
                    worker_args=worker_args,
                )
                self._write_script(script_path, script)
                scripts.append(script_path)
                record: dict[str, Any] = {
                    "phase": phase.name,
                    "experiment": experiment.name,
                    "role": "experiment",
                    "resources": dict(experiment.resources),
                    "script": str(script_path),
                    "log": str(log_file),
                    "job_id": None,
                    "dependency": dependency,
                }
                if not request.dry_run:
                    result = _run_command([slurm_cmd, "--parsable", str(script_path)])
                    if result.returncode != 0:
                        raise ValueError(
                            f"sbatch failed for {script_path}: {result.stderr.strip() or result.stdout.strip()}"
                        )
                    job_id = result.stdout.strip().split(";", 1)[0].split()[0] if result.stdout.strip() else ""
                    if not job_id:
                        raise ValueError(f"sbatch returned no job id for {script_path}")
                    record["job_id"] = job_id
                    phase_ids.append(job_id)
                    all_ids.append(job_id)
                records.append(record)
            previous_ids = phase_ids
            previous_phase = phase.name
        finalizer_script = scripts_dir / "finalize.sh"
        finalizer_log = logs_dir / "finalize.out"
        if all_ids:
            finalizer_dependency: str | None = f"afterany:{':'.join(all_ids)}"
        elif request.dry_run:
            finalizer_dependency = "afterany:<all-experiment-jobs>"
        else:
            finalizer_dependency = None
        finalizer = self._script(
            request.profile,
            job_name="krum-finalize",
            log_file=finalizer_log,
            dependency=finalizer_dependency,
            worker_args=["--campaign-dir", str(directory), "--finalize"],
        )
        self._write_script(finalizer_script, finalizer)
        scripts.append(finalizer_script)
        final_record: dict[str, Any] = {
            "phase": None,
            "experiment": None,
            "role": "finalize",
            "script": str(finalizer_script),
            "log": str(finalizer_log),
            "job_id": None,
            "dependency": finalizer_dependency,
        }
        if not request.dry_run:
            result = _run_command([slurm_cmd, "--parsable", str(finalizer_script)])
            if result.returncode != 0:
                raise ValueError(
                    f"sbatch failed for {finalizer_script}: {result.stderr.strip() or result.stdout.strip()}"
                )
            job_id = result.stdout.strip().split(";", 1)[0].split()[0] if result.stdout.strip() else ""
            if not job_id:
                raise ValueError(f"sbatch returned no job id for {finalizer_script}")
            final_record["job_id"] = job_id
        records.append(final_record)
        manifest = self._read_manifest(directory)
        manifest["slurm_jobs"] = records
        manifest["slurm_scripts"] = [str(path) for path in scripts]
        self._write_manifest(directory, manifest)
        control = CampaignControl(directory)
        if request.dry_run:
            return f"dry run: wrote {len(scripts)} Slurm script(s) under {scripts_dir}"
        control.update(status="submitted", slurm_jobs=len([record for record in records if record["job_id"]]))
        return f"submitted {len(all_ids)} experiment job(s) and 1 finalizer under {directory}"

    def _jobs(self, directory: Path) -> list[dict[str, Any]]:
        manifest = self._read_manifest(directory)
        jobs = manifest.get("slurm_jobs")
        return [dict(job) for job in jobs if isinstance(job, Mapping)] if isinstance(jobs, list) else []

    def _job_ids(self, handle: CampaignHandle) -> list[str]:
        return [str(job["job_id"]) for job in self._jobs(handle.directory) if job.get("job_id")]

    def _update_scheduler(
        self, handle: CampaignHandle, command: str, args: Sequence[str]
    ) -> subprocess.CompletedProcess[str]:
        result = _run_command([command, *args])
        if result.returncode != 0:
            raise ValueError(f"{command} failed: {result.stderr.strip() or result.stdout.strip()}")
        return result

    def cancel(self, handle: CampaignHandle, *, force: bool = False) -> str:
        """Cancel all Slurm jobs of the campaign with ``scancel``."""
        ids = self._job_ids(handle)
        if not ids:
            campaign = build_report(handle.directory).get("campaign") or handle.campaign_id
            return f"campaign {campaign} has no submitted Slurm jobs"
        scancel = str(self._option(handle.profile, "scancel", "scancel"))
        self._update_scheduler(handle, scancel, ids)
        CampaignControl(handle.directory).update(status="cancelled")
        return f"cancelled {len(ids)} Slurm job(s) for campaign {handle.campaign_id}"

    def pause(self, handle: CampaignHandle) -> str:
        """Suspend running Slurm jobs via ``scontrol suspend``."""
        ids = self._job_ids(handle)
        if not ids:
            return f"campaign {handle.campaign_id} has no submitted Slurm jobs"
        scontrol = str(self._option(handle.profile, "scontrol", "scontrol"))
        self._update_scheduler(handle, scontrol, ["suspend", *ids])
        CampaignControl(handle.directory).update(status="paused", paused=True)
        return f"suspended {len(ids)} Slurm job(s) for campaign {handle.campaign_id}"

    def resume(self, handle: CampaignHandle) -> str:
        """Resume suspended Slurm jobs via ``scontrol resume``."""
        ids = self._job_ids(handle)
        if not ids:
            return f"campaign {handle.campaign_id} has no submitted Slurm jobs"
        scontrol = str(self._option(handle.profile, "scontrol", "scontrol"))
        self._update_scheduler(handle, scontrol, ["resume", *ids])
        CampaignControl(handle.directory).update(status="running", paused=False)
        return f"resumed {len(ids)} Slurm job(s) for campaign {handle.campaign_id}"

    def status(self, handle: CampaignHandle) -> Mapping[str, Any]:
        """Merge persisted campaign events with optional ``squeue`` job states."""
        jobs = self._jobs(handle.directory)
        report = build_report(handle.directory)
        state = CampaignControl(handle.directory).read_state()
        status = report.get("status")
        if status in {None, "unknown"}:
            status = state.get("status", "submitted")
        ids = [str(job["job_id"]) for job in jobs if job.get("job_id")]
        scheduler_states: dict[str, str] = {}
        scheduler_details: dict[str, dict[str, Any]] = {}
        if ids:
            squeue = str(self._option(handle.profile, "squeue", "squeue"))
            result = _run_command([squeue, "-h", "-j", ",".join(ids), "-o", "%i %T %N %b"])
            if result.returncode == 0:
                for line in result.stdout.splitlines():
                    parts = line.split()
                    if len(parts) >= 2:
                        job_id = parts[0]
                        scheduler_states[job_id] = parts[1]
                        details: dict[str, Any] = {}
                        if len(parts) >= 3 and parts[2] != "N/A":
                            details["node"] = parts[2]
                        if len(parts) >= 4 and parts[3] != "N/A":
                            details["gres"] = " ".join(parts[3:])
                        scheduler_details[job_id] = details
            missing = [job_id for job_id in ids if job_id not in scheduler_states]
            if missing:
                sacct = str(self._option(handle.profile, "sacct", "sacct"))
                result = _run_command([sacct, "-n", "-P", "-j", ",".join(missing), "-o", "JobID,State,ExitCode"])
                if result.returncode == 0:
                    for line in result.stdout.splitlines():
                        parts = line.split("|")
                        if len(parts) < 2:
                            continue
                        job_id = parts[0].split(".", 1)[0].strip()
                        sacct_state = parts[1].strip().split()[0] if parts[1].strip() else ""
                        if job_id and sacct_state:
                            scheduler_states[job_id] = sacct_state
        heartbeats: dict[str, Any] = {}
        heartbeat_dir = handle.directory / "heartbeats"
        if heartbeat_dir.is_dir():
            now = time.time()
            for path in sorted(heartbeat_dir.glob("*.json")):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    updated = float(payload.get("updated", 0.0))
                    heartbeat: dict[str, Any] = {
                        "age_seconds": max(0.0, now - updated) if updated else None,
                        "pid": payload.get("pid"),
                    }
                    for key in ("phase", "experiment", "host", "partition", "slurm_job_id", "gpus"):
                        if payload.get(key) is not None:
                            heartbeat[key] = payload[key]
                    heartbeats[path.stem] = heartbeat
                except (OSError, json.JSONDecodeError, TypeError, ValueError):
                    continue
        rendered_jobs = []
        raw_timeout = handle.profile.option("heartbeat_timeout")
        try:
            heartbeat_timeout = DEFAULT_HEARTBEAT_TIMEOUT if raw_timeout is None else float(raw_timeout)
        except (TypeError, ValueError):
            heartbeat_timeout = DEFAULT_HEARTBEAT_TIMEOUT
        alerts: list[dict[str, Any]] = []
        for job in jobs:
            job_id = str(job.get("job_id") or "")
            raw_resources = job.get("resources")
            resources: Mapping[str, Any] = raw_resources if isinstance(raw_resources, Mapping) else {}
            details: Mapping[str, Any] = scheduler_details.get(job_id, {})
            scheduler_state = scheduler_states.get(job_id, "UNKNOWN")
            state_word = _state_word(scheduler_state)
            heartbeat_key = f"{_slugify(str(job.get('phase') or ''))}--{_slugify(str(job.get('experiment') or ''))}"
            job_heartbeat = heartbeats.get(heartbeat_key) if job.get("role") == "experiment" else None
            heartbeat_age = job_heartbeat.get("age_seconds") if isinstance(job_heartbeat, Mapping) else None
            stalled = bool(
                heartbeat_timeout > 0
                and state_word == "RUNNING"
                and isinstance(heartbeat_age, (int, float))
                and float(heartbeat_age) > heartbeat_timeout
            )
            if stalled:
                alerts.append({
                    "kind": "stalled_worker",
                    "phase": job.get("phase"),
                    "experiment": job.get("experiment"),
                    "job_id": job_id or None,
                    "age_seconds": heartbeat_age,
                    "timeout_seconds": heartbeat_timeout,
                })
            rendered_jobs.append({
                "phase": job.get("phase"),
                "experiment": job.get("experiment"),
                "role": job.get("role"),
                "job_id": job_id or None,
                "state": scheduler_state,
                "retryable": state_word in RETRYABLE_TERMINAL_STATES,
                "stalled": stalled,
                "heartbeat_age_seconds": heartbeat_age,
                "node": details.get("node"),
                "gres": details.get("gres") or resources.get("gres") or resources.get("gpus"),
                "resources": dict(resources),
                "script": job.get("script"),
                "log": job.get("log"),
            })
        totals = report.get("totals") or {}
        return {
            "campaign": handle.campaign_id,
            "title": handle.manifest.get("title"),
            "backend": "slurm",
            "profile": handle.manifest.get("profile") or handle.profile.name,
            "status": status,
            "jobs": rendered_jobs,
            "heartbeats": heartbeats,
            "alerts": alerts,
            "heartbeat_timeout": heartbeat_timeout,
            "totals": totals,
            "pause_requested": state.get("paused", False),
            "cancel_requested": status == "cancelled",
            "updated": state.get("updated"),
        }
