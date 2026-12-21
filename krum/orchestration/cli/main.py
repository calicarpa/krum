"""Command-line entry point for krum campaigns and their control backends."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from glob import glob
from pathlib import Path
from typing import Any, NoReturn

from krum import __version__

from ..backends import CampaignHandle, get_backend
from ..campaign import Campaign, Phase
from ..campaign.cache import campaign_cache_entries, clean_cache, current_keys_from_campaign
from ..campaign.loader import load_campaign
from ..campaign.plan import build_plan, plan_to_dict
from ..campaign.report import build_report, render_html, render_markdown, report_json
from ..campaign.submit import submit_campaign
from ..campaign.watch import iter_campaign_logs, watch_campaign
from ..config import Profile, ProfileConfig, load_config, resolve_profile
from ..core.orchestrator import RunFailed

__all__ = ["load_campaign", "main"]


def _add_campaign_config_options(parser: argparse.ArgumentParser) -> None:
    """Add profile and config selection shared by campaign commands."""
    parser.add_argument(
        "--profile",
        metavar="NAME",
        help="profile to select from the loaded configuration (default: local or configured default)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        metavar="PATH",
        help="read profiles only from this TOML, JSON or YAML file",
    )


def _add_campaign_lookup_options(parser: argparse.ArgumentParser) -> None:
    """Add root/profile/config options shared by commands taking a campaign id."""
    parser.add_argument("campaign_id", help="campaign id, id prefix or title (latest match if several)")
    parser.add_argument("--root", type=Path, help="directory containing campaign folders")
    _add_campaign_config_options(parser)


def _add_log_stream_options(parser: argparse.ArgumentParser) -> None:
    """Add plain log stream filters shared by ``watch --logs`` and ``logs``."""
    parser.add_argument(
        "--phase",
        dest="phases",
        action="append",
        metavar="NAME",
        help="only print logs from this phase (repeatable)",
    )
    parser.add_argument(
        "--experiment",
        dest="experiments",
        action="append",
        metavar="NAME",
        help="only print logs from this experiment (repeatable)",
    )
    parser.add_argument("--follow", "-f", action="store_true", help="keep following until campaign_finished")
    parser.add_argument("--no-prefix", action="store_true", help="omit the [phase/experiment] line prefix")


class _CliUsageError(Exception):
    """An argparse usage error carrying the failing command path."""

    def __init__(self, prog: str, message: str) -> None:
        super().__init__(message)
        self.prog = prog
        self.message = message


class _ArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises a styled, friendly CLI error instead of exiting."""

    def error(self, message: str) -> NoReturn:
        raise _CliUsageError(self.prog, message)


def _friendly_usage_message(message: str) -> str:
    """Translate common argparse messages into plain user-facing wording."""
    text = message.strip()
    required = "the following arguments are required: "
    if required in text:
        return f"Missing required argument(s): {text.split(required, 1)[1]}"
    unknown = "unrecognized arguments: "
    if text.startswith(unknown):
        return f"Unknown argument(s): {text[len(unknown) :]}"
    expected = ": expected one argument"
    if text.startswith("argument ") and expected in text:
        option = text.split(expected, 1)[0].removeprefix("argument ")
        return f"Option {option} requires a value"
    if "invalid choice:" in text:
        before, after = text.split("invalid choice:", 1)
        subject = before.removeprefix("argument ").rstrip(": ").strip()
        if subject.upper() == "COMMAND":
            return f"Unknown command: {after.strip()}"
        return f"Unknown value for {subject}: {after.strip()}"
    return text


def _format_plan_seconds(seconds: float | None) -> str:
    """Format a plan duration compactly."""
    if seconds is None:
        return "unknown"
    if seconds < 60:
        return f"{seconds:.2f} s"
    minutes, rest = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {rest:04.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes):02d}m {rest:02.0f}s"


def _print_plan_table(plan: Any, *, verbose: bool) -> None:
    """Render a dry-run campaign plan as Rich tables."""
    from rich.console import Console
    from rich.text import Text

    console = Console()
    table = _new_table(f"Campaign plan · {plan.title}", expand=True)
    table.add_column("phase", no_wrap=True, overflow="ellipsis")
    table.add_column("experiment", no_wrap=True, overflow="ellipsis")
    table.add_column("jobs", justify="right", no_wrap=True)
    table.add_column("to run", justify="right", no_wrap=True)
    table.add_column("cached", justify="right", no_wrap=True)
    table.add_column("estimate", justify="right", no_wrap=True)
    table.add_column("reasons", overflow="ellipsis", ratio=1)
    for phase_name, experiments in plan.phases:
        for item in experiments:
            reasons = " · ".join(f"{reason} ({count})" for reason, count in sorted(item.reasons.items()))
            table.add_row(
                str(phase_name),
                str(item.experiment),
                str(item.total_jobs),
                Text(str(item.runs), style="cyan" if item.runs else "dim"),
                str(item.cached),
                _format_plan_seconds(item.estimated_seconds),
                Text(reasons or "—", style="" if reasons else "dim"),
            )
    console.print(table)
    if verbose:
        decisions = _new_table("Decisions", expand=True)
        decisions.add_column("phase", no_wrap=True, overflow="ellipsis")
        decisions.add_column("experiment", no_wrap=True, overflow="ellipsis")
        decisions.add_column("action", no_wrap=True)
        decisions.add_column("key", no_wrap=True)
        decisions.add_column("reasons", overflow="ellipsis", ratio=1)
        for phase_name, experiments in plan.phases:
            for item in experiments:
                for decision in item.decisions:
                    reasons = "; ".join(getattr(decision, "reasons", ())) or "—"
                    action = str(getattr(decision, "action", decision))
                    decisions.add_row(
                        str(phase_name),
                        str(item.experiment),
                        Text(action, style="cyan" if action == "run" else "dim"),
                        str(getattr(decision, "key", ""))[:16],
                        Text(reasons, style="dim" if reasons == "—" else ""),
                    )
        console.print(decisions)
    console.print(
        f"[bold]Total:[/] {plan.total_jobs} jobs · {plan.runs} to run · "
        f"{plan.cached} cached · estimate {_format_plan_seconds(plan.estimated_seconds)}"
    )


def _print_campaign_result(result: Any) -> None:
    """Render the end-of-run campaign result as a Rich table."""
    from rich.console import Console
    from rich.text import Text

    table = _new_table(f"Campaign {result.campaign_id} · {result.status} · {result.seconds:.3f} s", expand=True)
    table.add_column("status", no_wrap=True)
    table.add_column("phase / experiment", no_wrap=True, overflow="ellipsis")
    table.add_column("time", justify="right", no_wrap=True)
    table.add_column("detail", overflow="fold", ratio=1)
    for stage in result.stages:
        detail = "—"
        if stage.summary is not None:
            detail = str(stage.summary)
        if stage.error:
            detail = str(stage.error).splitlines()[0]
        table.add_row(
            _status_cell(stage.status),
            f"{stage.phase}/{stage.experiment}",
            f"{stage.seconds:.3f} s",
            Text(detail),
        )
    Console().print(table)


def _print_error(title: str, message: str, *, hint: str | None = None) -> None:
    """Print a consistent error panel to stderr."""
    from rich.console import Console, Group
    from rich.panel import Panel
    from rich.text import Text

    lines = [Text(message)]
    if hint:
        lines.extend([Text(""), Text(hint, style="dim")])
    panel = Panel(
        Group(*lines),
        title=f"[bold red]✗ Error[/] · {title}",
        title_align="left",
        border_style="red",
        padding=(0, 1),
    )
    Console(file=sys.stderr).print(panel)


def _command_path(args: argparse.Namespace) -> str:
    """Build the invoked command path for headers and help hints."""
    parts = ["krum", str(getattr(args, "command", ""))]
    dest = {"campaign": "campaign_command", "cache": "cache_command", "profiles": "profiles_command"}.get(parts[1])
    if dest and getattr(args, dest, None):
        parts.append(str(getattr(args, dest)))
    return " ".join(part for part in parts if part)


def _error_hint(command: str, message: str) -> str:
    """Return a short actionable hint for a command error."""
    if "cache clean requires at least one" in message:
        return (
            "Choose --older-than, --phase, --experiment or --stale.\n"
            "Example: krum cache clean <campaign-id> --stale --dry-run"
        )
    if "not found" in message and "campaign" in message:
        return "List available campaigns with `krum campaign list` (add --root if needed)."
    if "unknown profile" in message:
        return "List profiles with `krum profiles list`; inspect one with `krum profiles show NAME`."
    return f"Run `{command} --help` for usage and examples."


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Nuxt-like help layout with uppercase sections and one line per command."""

    def _format_usage(self, usage: Any, actions: Any, groups: Any, prefix: Any) -> str:
        if prefix is None or str(prefix).strip().lower().startswith("usage"):
            prefix = "USAGE "
        return super()._format_usage(usage, actions, groups, prefix)

    def format_help(self) -> str:
        text = super().format_help()
        for heading in ("ARGUMENTS", "OPTIONS", "COMMANDS"):
            text = text.replace(f"\n{heading}:\n", f"\n{heading}\n")
        return text

    def _format_action(self, action: argparse.Action) -> str:
        if isinstance(action, argparse._SubParsersAction):
            visible = [
                subaction
                for subaction in action._get_subactions()
                if getattr(subaction, "help", None) is not argparse.SUPPRESS
            ]
            return self._join_parts([self._format_action(subaction) for subaction in visible])
        return super()._format_action(action)


def _style_parser(parser: argparse.ArgumentParser) -> None:
    """Use uppercase Nuxt-like section titles for a parser."""
    parser._optionals.title = "OPTIONS"
    parser._positionals.title = "ARGUMENTS"


def _add_parser(
    subcommands: Any,
    name: str,
    *,
    help: str,
    description: str,
    examples: Sequence[str],
) -> argparse.ArgumentParser:
    """Create a subcommand parser with a description and copy-paste examples."""
    epilog = "Examples:\n" + "\n".join(f"  {example}" for example in examples)
    parser = subcommands.add_parser(
        name,
        help=help[:1].upper() + help[1:],
        description=description,
        epilog=epilog,
        formatter_class=_HelpFormatter,
    )
    _style_parser(parser)
    return parser


def _subparser_for(parser: argparse.ArgumentParser, name: str) -> argparse.ArgumentParser | None:
    """Find a direct child parser by command name."""
    for action in parser._actions:
        choices = getattr(action, "choices", None)
        if isinstance(choices, Mapping) and name in choices:
            child = choices[name]
            if isinstance(child, argparse.ArgumentParser):
                return child
    return None


def _parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog="krum",
        description=(
            "Run, observe and control krum campaigns of independent experiments.\n\n"
            "A campaign file defines campaign() returning a Campaign with phases and\n"
            "independent experiments. Krum records JSONL events, caches results per\n"
            "job key and shows an interactive TUI on a suitable terminal."
        ),
        epilog=(
            "Examples:\n"
            "  krum plan campaign.py --verbose\n"
            "  krum run campaign.py\n"
            "  krum campaign list\n"
            "  krum watch <campaign-id>\n"
            "  krum logs <campaign-id> --follow\n"
            "  krum report <campaign-id> --format html -o report.html\n"
            "  krum submit campaign.py --profile jean-zay --dry-run\n\n"
            "Environment:\n"
            "  KRUM_PROFILE=NAME      default profile name\n"
            "  KRUM_NO_TUI=1          disable the interactive TUI\n"
            "  NO_COLOR=1             disable ANSI colors\n"
            "  TERM=xterm-256color    enable the Rich TUI when TERM is dumb\n\n"
            "Use krum <command> --help for more information about a command."
        ),
        formatter_class=_HelpFormatter,
    )
    _style_parser(parser)
    subcommands = parser.add_subparsers(
        dest="command", title="COMMANDS", metavar="COMMAND", parser_class=_ArgumentParser
    )

    run = _add_parser(
        subcommands,
        "run",
        help="run a campaign declaration file locally",
        description=(
            "Run a campaign declaration file locally.\n\n"
            "Executes selected phases and experiments in order, reuses valid cached\n"
            "jobs unless --force is given, and writes events under\n"
            "<root>/<campaign-id>/events. On a suitable terminal the interactive\n"
            "TUI is shown; use --no-tui or --no-progress for plain/quiet output."
        ),
        examples=(
            "krum run campaign.py",
            "krum run campaign.py --force",
            "krum run campaign.py --phase theory --experiment e1",
            "krum run campaign.py --no-tui --summary-json",
        ),
    )
    run.add_argument("definition", type=Path, help="Python file defining campaign()")
    run.add_argument("--phase", dest="phases", action="append", metavar="NAME", help="run only this phase (repeatable)")
    run.add_argument(
        "--experiment",
        dest="experiments",
        action="append",
        metavar="NAME",
        help="run only this experiment (repeatable)",
    )
    run.add_argument("--root", type=Path, help="campaign root directory (default: profile or .krum/campaigns)")
    run.add_argument("--campaign-id", dest="campaign_id", help="explicit campaign identifier")
    run.add_argument("--force", action="store_true", help="re-run jobs even when a cached result is valid")
    run.add_argument(
        "--no-tui", action="store_true", help="use the plain progress line instead of the interactive panel"
    )
    run.add_argument(
        "--no-progress", action="store_true", help="disable the live display; event logs are still written"
    )
    run.add_argument("--summary-json", action="store_true", help="print the final report as JSON on stdout")
    run.add_argument("--bell", action="store_true", help="ring the terminal bell when the campaign finishes")
    run.add_argument("--keep-going", action="store_true", help="continue with later experiments after a failure")
    _add_campaign_config_options(run)

    plan = _add_parser(
        subcommands,
        "plan",
        help="show what a campaign would run, without executing it",
        description=(
            "Dry-run a campaign: show cache decisions, run counts, reasons and\n"
            "duration estimates without executing jobs or creating a campaign."
        ),
        examples=(
            "krum plan campaign.py",
            "krum plan campaign.py --verbose",
            "krum plan campaign.py --phase theory --experiment e1 --json",
        ),
    )
    plan.add_argument("definition", type=Path, help="Python file defining campaign()")
    plan.add_argument(
        "--phase", dest="phases", action="append", metavar="NAME", help="plan only this phase (repeatable)"
    )
    plan.add_argument(
        "--experiment",
        dest="experiments",
        action="append",
        metavar="NAME",
        help="plan only this experiment (repeatable)",
    )
    plan.add_argument("--verbose", action="store_true", help="show every job decision and cache reason")
    plan.add_argument("--json", action="store_true", dest="as_json", help="print the plan as JSON")
    _add_campaign_config_options(plan)

    submit = _add_parser(
        subcommands,
        "submit",
        help="submit a campaign to an execution backend",
        description=(
            "Submit a campaign to the profile's backend (currently Slurm).\n\n"
            "Generates one sbatch script per selected experiment plus a finalizer.\n"
            "Without --detach, attaches watch on the submitted campaign. Use\n"
            "--dry-run to inspect generated scripts without calling sbatch."
        ),
        examples=(
            "krum submit campaign.py --profile jean-zay --dry-run",
            "krum submit campaign.py --profile jean-zay",
            "krum submit campaign.py --profile jean-zay --detach --campaign-id study-1",
            "krum submit campaign.py --profile jean-zay --auto-retry 2",
        ),
    )
    submit.add_argument("definition", type=Path, help="Python file defining campaign()")
    submit.add_argument(
        "--phase", dest="phases", action="append", metavar="NAME", help="submit only this phase (repeatable)"
    )
    submit.add_argument(
        "--experiment",
        dest="experiments",
        action="append",
        metavar="NAME",
        help="submit only this experiment (repeatable)",
    )
    submit.add_argument("--root", type=Path, help="campaign root directory")
    submit.add_argument("--campaign-id", dest="campaign_id", help="explicit campaign identifier")
    submit.add_argument("--dry-run", action="store_true", help="write backend scripts and manifest without submitting")
    submit.add_argument("--detach", action="store_true", help="return after submitting without attaching the monitor")
    submit.add_argument(
        "--auto-retry",
        type=int,
        nargs="?",
        const=1,
        default=0,
        metavar="N",
        help="while attached, resubmit TIMEOUT/OUT_OF_MEMORY/NODE_FAIL work up to N times (default 1)",
    )
    submit.add_argument("--no-tui", action="store_true", help="use the plain progress line when attached")
    submit.add_argument("--summary-json", action="store_true", help="print the final report as JSON when attached")
    submit.add_argument("--bell", action="store_true", help="ring the terminal bell when the attached run finishes")
    _add_campaign_config_options(submit)

    watch = _add_parser(
        subcommands,
        "watch",
        help="attach or replay a campaign's event stream",
        description=(
            "Attach to a running campaign or replay a completed one from its JSONL\n"
            "event stream. The watch is read-only: q detaches and never changes\n"
            "control files or submits jobs. Use --logs for plain log output. In an\n"
            "interactive terminal a finished campaign stays open for browsing logs,\n"
            "jobs and timelines until q."
        ),
        examples=(
            "krum watch study-1 --root results/campaigns",
            "krum watch study-1 --no-tui",
            "krum watch study-1 --summary-json",
            "krum watch study-1 --logs --follow --experiment e1",
        ),
    )
    _add_campaign_lookup_options(watch)
    watch.add_argument(
        "--logs",
        action="store_true",
        help="print retained job logs as plain lines instead of the live/TUI view",
    )
    watch.add_argument(
        "--no-tui", action="store_true", help="use the plain progress line instead of the interactive panel"
    )
    watch.add_argument("--summary-json", action="store_true", help="print the report as JSON on exit")
    _add_log_stream_options(watch)

    logs = _add_parser(
        subcommands,
        "logs",
        help="print job logs (alias for krum watch --logs)",
        description=(
            "Print retained job stdout/stderr log events as plain text.\n"
            "This is a shortcut for 'krum watch CAMPAIGN_ID --logs'."
        ),
        examples=(
            "krum logs study-1 --root results/campaigns",
            "krum logs study-1 --experiment e1 --follow",
            "krum logs study-1 --no-prefix > campaign.log",
        ),
    )
    _add_campaign_lookup_options(logs)
    _add_log_stream_options(logs)

    campaign = _add_parser(
        subcommands,
        "campaign",
        help="inspect campaigns under a campaign root",
        description="Inspect campaigns stored under a campaign root.",
        examples=(
            "krum campaign list",
            "krum campaign list --root results/campaigns --json",
        ),
    )
    campaign_sub = campaign.add_subparsers(
        dest="campaign_command", title="COMMANDS", metavar="SUBCOMMAND", parser_class=_ArgumentParser
    )
    campaign_list = _add_parser(
        campaign_sub,
        "list",
        help="list campaigns under a campaign root",
        description=(
            "List campaigns discovered under --root, the selected profile's\n"
            "campaign_dir or the default .krum/campaigns directory."
        ),
        examples=(
            "krum campaign list",
            "krum campaign list --root results/campaigns",
            "krum campaign list --root results/campaigns --json",
        ),
    )
    campaign_list.add_argument("--root", type=Path, help="campaign root directory")
    campaign_list.add_argument("--json", action="store_true", dest="as_json", help="print campaigns as JSON")
    _add_campaign_config_options(campaign_list)

    retry = _add_parser(
        subcommands,
        "retry",
        help="rerun failed/unstarted work of a campaign definition",
        description=(
            "Reload the definition recorded in the manifest and rerun unfinished\n"
            "work under a new campaign id. Completed jobs stay cached. For Slurm,\n"
            "only experiments not in done state are resubmitted; --auto-retry can\n"
            "resubmit TIMEOUT/OUT_OF_MEMORY/NODE_FAIL work while attached."
        ),
        examples=(
            "krum retry study-1 --root results/campaigns",
            "krum retry study-1 --campaign-id study-1-retry --detach",
            "krum retry study-1 --auto-retry 1 --summary-json",
        ),
    )
    _add_campaign_lookup_options(retry)
    retry.add_argument("--campaign-id", dest="new_campaign_id", help="identifier for the new retry campaign")
    retry.add_argument(
        "--no-tui", action="store_true", help="use the plain progress line instead of the interactive panel"
    )
    retry.add_argument("--no-progress", action="store_true", help="disable the live display; still write events")
    retry.add_argument("--summary-json", action="store_true", help="print the final report as JSON")
    retry.add_argument("--bell", action="store_true", help="ring the terminal bell when the retry finishes")
    retry.add_argument("--keep-going", action="store_true", help="continue with later experiments after a failure")
    retry.add_argument("--detach", action="store_true", help="return after resubmitting a remote campaign")
    retry.add_argument(
        "--auto-retry",
        type=int,
        nargs="?",
        const=1,
        default=0,
        metavar="N",
        help="while attached, resubmit TIMEOUT/OUT_OF_MEMORY/NODE_FAIL work up to N times (default 1)",
    )

    cache = _add_parser(
        subcommands,
        "cache",
        help="inspect or prune cached job folders",
        description=(
            "Inspect and prune cached job folders for a campaign's independent\n"
            "stores across all phases and experiments. Cache cleanup is separate\n"
            "from event/log retention."
        ),
        examples=(
            "krum cache list study-1 --root results/campaigns",
            "krum cache list study-1 --phase theory --experiment e1",
            "krum cache clean study-1 --older-than 30 --dry-run",
            "krum cache clean study-1 --stale --dry-run",
        ),
    )
    cache_sub = cache.add_subparsers(
        dest="cache_command", title="COMMANDS", metavar="SUBCOMMAND", parser_class=_ArgumentParser
    )
    cache_list = _add_parser(
        cache_sub,
        "list",
        help="list cached job folders",
        description=(
            "List cached job folders across every phase and experiment with phase,\n"
            "experiment, status, size and age. Filter with --phase, --experiment or\n"
            "--key; campaign_id may be an exact id, id prefix or title (latest match\n"
            "when several campaigns share it)."
        ),
        examples=(
            "krum cache list study-1 --root results/campaigns",
            "krum cache list study-1 --phase theory --experiment e1",
            "krum cache list study-1 --key 4ec6d2f4",
            "krum cache list study-1 --json",
        ),
    )
    _add_campaign_lookup_options(cache_list)
    cache_list.add_argument(
        "--phase", dest="phases", action="append", metavar="NAME", help="only entries from this phase (repeatable)"
    )
    cache_list.add_argument(
        "--experiment",
        dest="experiments",
        action="append",
        metavar="NAME",
        help="only entries from this experiment (repeatable)",
    )
    cache_list.add_argument("--key", metavar="KEY", help="only entries whose job key starts with KEY")
    cache_list.add_argument("--json", action="store_true", dest="as_json", help="print entries as JSON")
    cache_clean = _add_parser(
        cache_sub,
        "clean",
        help="prune cached job folders",
        description=(
            "Remove cached job folders selected by age, phase, experiment or stale\n"
            "keys. At least one selector is required; use --dry-run to preview.\n"
            "Only folders inside stores recorded in the manifest are considered."
        ),
        examples=(
            "krum cache clean study-1 --older-than 30 --dry-run",
            "krum cache clean study-1 --phase theory --experiment e1 --dry-run",
            "krum cache clean study-1 --stale --dry-run",
        ),
    )
    _add_campaign_lookup_options(cache_clean)
    cache_clean.add_argument("--older-than", type=float, metavar="DAYS", help="only folders older than DAYS")
    cache_clean.add_argument(
        "--phase", dest="phases", action="append", metavar="NAME", help="only folders from this phase (repeatable)"
    )
    cache_clean.add_argument(
        "--experiment",
        dest="experiments",
        action="append",
        metavar="NAME",
        help="only folders for this experiment (repeatable)",
    )
    cache_clean.add_argument("--stale", action="store_true", help="only folders whose job key is no longer planned")
    cache_clean.add_argument("--dry-run", action="store_true", help="show what would be removed without deleting")

    profiles = _add_parser(
        subcommands,
        "profiles",
        help="list or show configured profiles",
        description=("List or show profiles loaded from project/user config files and\noptional --config files."),
        examples=(
            "krum profiles list",
            "krum profiles list --json",
            "krum profiles show jean-zay --config ./krum.toml",
        ),
    )
    profiles_sub = profiles.add_subparsers(
        dest="profiles_command", title="COMMANDS", metavar="SUBCOMMAND", parser_class=_ArgumentParser
    )
    profiles_list = _add_parser(
        profiles_sub,
        "list",
        help="list profile names",
        description="List loaded profiles, their backends and whether one is the default.",
        examples=("krum profiles list", "krum profiles list --json"),
    )
    profiles_list.add_argument(
        "--config", type=Path, metavar="PATH", help="read profiles only from this TOML, JSON or YAML file"
    )
    profiles_list.add_argument("--json", action="store_true", dest="as_json", help="print as JSON")
    profiles_show = _add_parser(
        profiles_sub,
        "show",
        help="show one profile",
        description="Show one profile's backend and resolved option values.",
        examples=(
            "krum profiles show jean-zay",
            "krum profiles show local --json",
        ),
    )
    profiles_show.add_argument("name", help="profile name")
    profiles_show.add_argument(
        "--config", type=Path, metavar="PATH", help="read profiles only from this TOML, JSON or YAML file"
    )
    profiles_show.add_argument("--json", action="store_true", dest="as_json", help="print as JSON")

    doctor = _add_parser(
        subcommands,
        "doctor",
        help="check krum's environment and configuration",
        description=(
            "Check Python, krum, Rich, terminal/color settings, profile resolution,\n"
            "backend availability and optionally a campaign definition and its plan."
        ),
        examples=(
            "krum doctor",
            "krum doctor campaign.py --profile jean-zay --config ./krum.toml",
        ),
    )
    doctor.add_argument("definition", nargs="?", type=Path, help="optional campaign definition to validate")
    doctor.add_argument("--profile", metavar="NAME", help="profile to validate")
    doctor.add_argument(
        "--config", type=Path, metavar="PATH", help="read profiles only from this TOML, JSON or YAML file"
    )

    report = _add_parser(
        subcommands,
        "report",
        help="render a campaign report from its persisted events",
        description=(
            "Render a report from the manifest, JSONL events and state snapshot.\n"
            "Outputs Markdown, JSON or a self-contained HTML document."
        ),
        examples=(
            "krum report study-1",
            "krum report study-1 --format json",
            "krum report study-1 --format html --output report.html",
        ),
    )
    _add_campaign_lookup_options(report)
    report.add_argument("--format", choices=("md", "json", "html"), default="md", help="report format (default: md)")
    report.add_argument("--output", "-o", type=Path, help="write the report to this file instead of stdout")

    control_commands = {
        "pause": (
            "pause a campaign before its next job",
            "Ask a campaign to pause before its next job. Local pause is cooperative;\n"
            "the currently running job always finishes.",
            ("krum pause study-1 --root results/campaigns",),
        ),
        "resume": (
            "resume a paused campaign",
            "Remove a pending pause request from a campaign.",
            ("krum resume study-1 --root results/campaigns",),
        ),
        "cancel": (
            "cancel a campaign",
            "Ask a campaign to stop after its current job. --force also interrupts\n"
            "a running local controller; Slurm cancel calls scancel for all jobs.",
            (
                "krum cancel study-1",
                "krum cancel study-1 --force",
            ),
        ),
        "status": (
            "show a campaign snapshot",
            "Show a campaign snapshot from state, events and its backend. For Slurm,\n"
            "includes scheduler states, heartbeat ages and stall/retryable flags.",
            (
                "krum status study-1",
                "krum status study-1 --json",
            ),
        ),
    }
    for name, (help_text, description, examples) in control_commands.items():
        control = _add_parser(
            subcommands,
            name,
            help=help_text,
            description=description,
            examples=examples,
        )
        _add_campaign_lookup_options(control)
        if name == "cancel":
            control.add_argument(
                "--force", action="store_true", help="also interrupt the running local controller process"
            )
        if name == "status":
            control.add_argument("--json", action="store_true", dest="as_json", help="print the snapshot as JSON")

    completion = _add_parser(
        subcommands,
        "completion",
        help="print shell completion script",
        description=(
            "Print a shell completion script for krum. Completion suggests commands,\n"
            "options, campaign ids/titles, profile names, phase/experiment names and\n"
            "definitions/paths when relevant."
        ),
        examples=(
            "krum completion zsh > ~/.zfunc/_krum",
            'eval "$(krum completion bash)"',
            "krum completion fish | source",
        ),
    )
    completion.add_argument("shell", choices=("zsh", "bash", "fish"), help="target shell")
    complete = subcommands.add_parser("__complete", help=argparse.SUPPRESS)
    complete.add_argument("words", nargs=argparse.REMAINDER)
    return parser


def _candidate_roots(args: argparse.Namespace, loaded: ProfileConfig) -> list[Path]:
    """Build campaign root candidates from CLI, profile config and default."""
    if args.root is not None:
        return [Path(args.root)]
    roots: list[Path] = []
    if args.profile:
        profile = loaded.profiles.get(args.profile)
        if profile is not None and profile.campaign_dir is not None:
            roots.append(profile.campaign_dir)
    else:
        names: list[str] = []
        if loaded.default_profile:
            names.append(loaded.default_profile)
        names.extend(name for name in loaded.profiles if name not in names)
        for name in names:
            profile = loaded.profiles.get(name)
            if profile is not None and profile.campaign_dir is not None:
                roots.append(profile.campaign_dir)
    roots.append(Path(".krum/campaigns"))
    unique: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root not in seen:
            seen.add(root)
            unique.append(root)
    return unique


def _profile_for_control(args: argparse.Namespace, manifest: dict[str, Any], loaded: ProfileConfig) -> Profile:
    """Resolve the profile and backend that should handle a campaign command."""
    manifest_backend = manifest.get("backend")
    manifest_profile = manifest.get("profile") or args.profile
    if args.profile is not None:
        if args.profile in loaded.profiles:
            return loaded.profiles[args.profile]
        if args.profile == "local":
            return Profile(name="local", backend="local")
        available = ", ".join(sorted(loaded.profiles)) or "(none)"
        raise ValueError(f"unknown profile {args.profile!r}; available profiles: {available}")
    profile_name = str(manifest_profile) if manifest_profile is not None else "local"
    loaded_profile = loaded.profiles.get(profile_name)
    if loaded_profile is not None:
        backend = str(manifest_backend or loaded_profile.backend)
        return Profile(name=loaded_profile.name, backend=backend, options=loaded_profile.options)
    return Profile(name=profile_name, backend=str(manifest_backend or "local"))


def _resolve_campaign_directory(reference: str, roots: Sequence[Path]) -> Path:
    """Resolve an exact campaign id, id prefix or title, preferring the latest match."""
    for root in roots:
        candidate = root / reference
        if (candidate / "manifest.json").is_file():
            return candidate
    matches: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for candidate in sorted(root.iterdir()):
            if not candidate.is_dir() or not (candidate / "manifest.json").is_file():
                continue
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            matched = candidate.name.startswith(reference)
            if not matched:
                try:
                    manifest = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                matched = isinstance(manifest, Mapping) and str(manifest.get("title") or "") == reference
            if matched:
                matches.append(candidate)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:

        def created(path: Path) -> str:
            try:
                manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return ""
            return str(manifest.get("created") or "") if isinstance(manifest, Mapping) else ""

        matches.sort(key=lambda path: (created(path), path.name))
        return matches[-1]
    searched = ", ".join(str(root / reference) for root in roots)
    raise FileNotFoundError(f"campaign {reference!r} not found (searched: {searched})")


def _load_handle(args: argparse.Namespace) -> CampaignHandle:
    """Find a campaign directory and resolve its control backend and profile."""
    loaded = load_config(args.config)
    if args.profile is not None and args.profile not in loaded.profiles and args.profile != "local":
        available = ", ".join(sorted(loaded.profiles)) or "(none)"
        raise ValueError(f"unknown profile {args.profile!r}; available profiles: {available}")
    roots = _candidate_roots(args, loaded)
    directory = _resolve_campaign_directory(args.campaign_id, roots)
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid campaign manifest in {directory}: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"invalid campaign manifest in {directory}: expected a JSON object")
    profile = _profile_for_control(args, manifest, loaded)
    return CampaignHandle(campaign_id=directory.name, directory=directory, manifest=manifest, profile=profile)


def _with_no_tui(args: argparse.Namespace) -> tuple[bool, str | None]:
    """Enter --no-tui mode by setting the environment flag; return previous value."""
    previous = os.environ.get("KRUM_NO_TUI")
    if getattr(args, "no_tui", False):
        os.environ["KRUM_NO_TUI"] = "1"
    return previous is not None, previous


def _restore_no_tui(state: tuple[bool, str | None]) -> None:
    had_value, previous = state
    if had_value:
        os.environ["KRUM_NO_TUI"] = previous or ""
    else:
        os.environ.pop("KRUM_NO_TUI", None)


def _retry_campaign_from_report(campaign: Campaign, report: Mapping[str, Any]) -> Campaign | None:
    """Select the experiments not marked done in a report, preserving declaration order."""
    unfinished = {
        (str(item.get("phase")), str(item.get("experiment")))
        for item in report.get("experiments") or []
        if isinstance(item, Mapping) and item.get("status") != "done"
    }
    phases: list[Phase] = []
    for phase in campaign.phases:
        experiments = [experiment for experiment in phase.experiments if (phase.name, experiment.name) in unfinished]
        if experiments:
            phases.append(Phase(phase.name, experiments))
    return Campaign(campaign.title, phases) if phases else None


def _watch_with_slurm_auto_retry(
    campaign: Campaign,
    definition: Path,
    campaign_id: str,
    directory: Path,
    *,
    profile: Profile,
    profile_name: str,
    config: Path | None,
    max_retries: int,
    progress: bool | Any = True,
) -> tuple[str, Path, dict[str, Any]]:
    """Watch a submitted campaign, automatically retrying scheduler timeout/OOM failures."""
    if max_retries < 0:
        raise ValueError("--auto-retry must be zero or positive")
    attempt = 0
    while True:
        report = watch_campaign(directory, progress=progress)
        if report.get("status") in {"done", "failed", "cancelled"} or attempt >= max_retries:
            return campaign_id, directory, report
        backend = get_backend(profile.backend)
        if str(getattr(backend, "name", "")) != "slurm":
            return campaign_id, directory, report
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        snapshot = dict(backend.status(CampaignHandle(campaign_id, directory, manifest, profile)))
        states = sorted({
            str(job.get("state"))
            for job in snapshot.get("jobs") or []
            if job.get("role") == "experiment" and job.get("retryable")
        })
        if not states:
            return campaign_id, directory, report
        retry_campaign = _retry_campaign_from_report(campaign, report)
        if retry_campaign is None:
            return campaign_id, directory, report
        attempt += 1
        print(f"auto-retry {attempt}/{max_retries}: {', '.join(states)}")
        campaign_id, directory, message = submit_campaign(
            retry_campaign,
            definition,
            root=directory.parent,
            profile_name=profile_name,
            config=config,
        )
        print(message)
        print(f"campaign: {campaign_id}")
        print(f"directory: {directory}")


def _cmd_run(args: argparse.Namespace) -> int:
    campaign = load_campaign(args.definition)
    profile = resolve_profile(args.profile, config=args.config)
    if profile.backend.lower() != "local":
        raise ValueError(
            f"profile {profile.name!r} selects backend {profile.backend!r}; "
            "only the local backend can run synchronously in this version"
        )
    if args.root is not None:
        campaign.root = args.root
    elif campaign.root == Path(".krum/campaigns") and profile.campaign_dir is not None:
        campaign.root = profile.campaign_dir
    env_state = _with_no_tui(args)
    try:
        redirect = contextlib.redirect_stdout(sys.stderr) if args.summary_json else contextlib.nullcontext()
        with redirect:
            result = campaign.run(
                phases=args.phases,
                experiments=args.experiments,
                force=True if args.force else None,
                progress=False if args.no_progress else True,
                campaign_id=args.campaign_id,
                backend=profile.backend,
                profile=profile.name,
                definition=args.definition,
                keep_going=bool(args.keep_going),
            )
    finally:
        _restore_no_tui(env_state)
    if args.summary_json:
        print(report_json(build_report(result.directory)))
    else:
        _print_campaign_result(result)
    if args.bell:
        sys.stderr.write("\a")
        sys.stderr.flush()
    return 1 if result.status == "failed" else 0


def _cmd_plan(args: argparse.Namespace) -> int:
    campaign = load_campaign(args.definition)
    if args.profile is not None or args.config is not None:
        resolve_profile(args.profile, config=args.config)
    plan = build_plan(campaign, phases=args.phases, experiments=args.experiments)
    if args.as_json:
        print(json.dumps(plan_to_dict(plan), indent=2, default=str))
    else:
        _print_plan_table(plan, verbose=args.verbose)
    return 0


def _cmd_submit(args: argparse.Namespace) -> int:
    campaign = load_campaign(args.definition)
    profile = resolve_profile(args.profile, config=args.config)
    if args.auto_retry and (args.dry_run or args.detach):
        raise ValueError("--auto-retry requires attached monitoring (drop --dry-run and --detach)")
    env_state = _with_no_tui(args)
    try:
        campaign_id, directory, message = submit_campaign(
            campaign,
            args.definition,
            phases=args.phases,
            experiments=args.experiments,
            root=args.root,
            campaign_id=args.campaign_id,
            profile_name=args.profile,
            config=args.config,
            dry_run=args.dry_run,
        )
        if args.dry_run or args.detach:
            print(message)
            print(f"campaign: {campaign_id}")
            print(f"directory: {directory}")
            return 0
        campaign_id, directory, report = _watch_with_slurm_auto_retry(
            campaign,
            args.definition,
            campaign_id,
            directory,
            profile=profile,
            profile_name=profile.name,
            config=args.config,
            max_retries=args.auto_retry,
            progress=True,
        )
    finally:
        _restore_no_tui(env_state)
    if args.summary_json:
        print(report_json(report))
    else:
        print(f"campaign: {campaign_id} · {report.get('status')}")
    if args.bell:
        sys.stderr.write("\a")
        sys.stderr.flush()
    return 0


def _print_campaign_logs(args: argparse.Namespace) -> int:
    """Print retained log events using the shared plain stream options."""
    handle = _load_handle(args)
    for line in iter_campaign_logs(
        handle.directory,
        phases=args.phases,
        experiments=args.experiments,
        follow=args.follow,
        prefix=not args.no_prefix,
    ):
        print(line)
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    if args.logs:
        if args.summary_json:
            raise ValueError("--logs cannot be combined with --summary-json")
        return _print_campaign_logs(args)
    handle = _load_handle(args)
    env_state = _with_no_tui(args)
    try:
        report = watch_campaign(handle.directory, progress=True)
    finally:
        _restore_no_tui(env_state)
    if args.summary_json:
        print(report_json(report))
    return 0


def _cmd_logs(args: argparse.Namespace) -> int:
    return _print_campaign_logs(args)


def _cmd_retry(args: argparse.Namespace) -> int:
    handle = _load_handle(args)
    manifest = handle.manifest
    definition_value = manifest.get("definition")
    if not definition_value:
        raise ValueError(f"campaign {handle.campaign_id!r} has no definition path; cannot retry")
    definition = Path(str(definition_value))
    campaign = load_campaign(definition)
    backend = str(manifest.get("backend") or handle.profile.backend)
    profile_name = str(manifest.get("profile") or "local")
    manifest_phases = manifest.get("phases") or []
    wanted = {
        str(phase.get("name")): {str(experiment.get("name")) for experiment in phase.get("experiments", [])}
        for phase in manifest_phases
        if isinstance(phase, dict)
    }
    if backend.lower() != "local":
        report = build_report(handle.directory)
        failed = [
            (str(item.get("phase")), str(item.get("experiment")))
            for item in report.get("experiments", [])
            if item.get("status") != "done"
        ]
        if not failed:
            print("nothing to retry: every experiment is already done")
            return 0
        retry_campaign = _retry_campaign_from_report(campaign, report)
        if retry_campaign is None:
            raise ValueError(f"campaign {handle.campaign_id!r} has no failed experiments to retry")
        if args.auto_retry and args.detach:
            raise ValueError("--auto-retry requires attached monitoring (drop --detach)")
        env_state = _with_no_tui(args)
        try:
            campaign_id, directory, message = submit_campaign(
                retry_campaign,
                definition,
                root=handle.directory.parent,
                campaign_id=args.new_campaign_id,
                profile_name=profile_name,
                config=args.config,
            )
            print(message)
            print(f"campaign: {campaign_id}")
            print(f"directory: {directory}")
            if args.detach:
                return 0
            campaign_id, directory, report = _watch_with_slurm_auto_retry(
                campaign,
                definition,
                campaign_id,
                directory,
                profile=handle.profile,
                profile_name=profile_name,
                config=args.config,
                max_retries=args.auto_retry,
                progress=not args.no_progress,
            )
        finally:
            _restore_no_tui(env_state)
        if args.summary_json:
            print(report_json(report))
        if args.bell:
            sys.stderr.write("\a")
            sys.stderr.flush()
        return 1 if report.get("status") == "failed" else 0
    filtered: list[Phase] = []
    for phase in campaign.phases:
        if phase.name not in wanted:
            continue
        selected_experiments = [experiment for experiment in phase.experiments if experiment.name in wanted[phase.name]]
        if selected_experiments:
            filtered.append(Phase(phase.name, selected_experiments))
    if not filtered:
        raise ValueError(f"campaign {handle.campaign_id!r} has no selected experiments in its manifest")
    campaign.phases = tuple(filtered)
    campaign.root = handle.directory.parent
    env_state = _with_no_tui(args)
    try:
        redirect = contextlib.redirect_stdout(sys.stderr) if args.summary_json else contextlib.nullcontext()
        with redirect:
            result = campaign.run(
                progress=False if args.no_progress else True,
                campaign_id=args.new_campaign_id,
                backend=backend,
                profile=profile_name,
                definition=definition,
                keep_going=bool(args.keep_going),
            )
    finally:
        _restore_no_tui(env_state)
    if args.summary_json:
        print(report_json(build_report(result.directory)))
    else:
        _print_campaign_result(result)
    if args.bell:
        sys.stderr.write("\a")
        sys.stderr.flush()
    return 1 if result.status == "failed" else 0


def _cmd_campaign(args: argparse.Namespace) -> int:
    loaded = load_config(args.config)
    entries: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for root in _candidate_roots(args, loaded):
        if not root.is_dir():
            continue
        for directory in sorted(root.iterdir()):
            if directory in seen or not (directory / "manifest.json").is_file():
                continue
            seen.add(directory)
            try:
                manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(manifest, Mapping):
                continue
            state: dict[str, Any] = {}
            summary: dict[str, Any] = {}
            for name, target in (("state.json", state), ("summary.json", summary)):
                path = directory / name
                if path.is_file():
                    try:
                        payload = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        payload = {}
                    if isinstance(payload, Mapping):
                        target.update(payload)
            status = str(summary.get("status") or state.get("status") or "unknown")
            entries.append({
                "campaign": str(manifest.get("campaign") or directory.name),
                "title": manifest.get("title"),
                "status": status,
                "backend": manifest.get("backend"),
                "profile": manifest.get("profile"),
                "created": manifest.get("created"),
                "updated": state.get("updated"),
                "directory": str(directory),
            })
    if args.as_json:
        print(json.dumps(entries, indent=2, sort_keys=True, default=str))
        return 0
    if not entries:
        print("no campaigns found")
        return 0
    from rich.console import Console
    from rich.text import Text

    table = _new_table(f"Campaigns · {len(entries)}")
    table.add_column("campaign", no_wrap=True, overflow="ellipsis")
    table.add_column("status", no_wrap=True)
    table.add_column("title", no_wrap=True, overflow="ellipsis")
    table.add_column("backend", no_wrap=True)
    table.add_column("profile", no_wrap=True)
    for item in entries:
        table.add_row(
            item["campaign"],
            _status_cell(item["status"]),
            Text(str(item["title"] or "—")),
            Text(str(item["backend"] or "—")),
            Text(str(item["profile"] or "—")),
        )
    Console().print(table)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    handle = _load_handle(args)
    report = build_report(handle.directory)
    if args.format == "json":
        text = report_json(report) + "\n"
    elif args.format == "html":
        text = render_html(report)
    else:
        text = render_markdown(report)
    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(text, end="")
    return 0


def _new_table(title: str, *, expand: bool = False) -> Any:
    """Create a consistent Rich table used by CLI human-readable output."""
    from rich import box
    from rich.table import Table

    return Table(
        title=title,
        title_justify="left",
        header_style="bold dim",
        border_style="dim",
        box=box.ROUNDED,
        padding=(0, 1),
        expand=expand,
    )


_STATUS_STYLES = {
    "starting": "yellow",
    "pausing": "yellow",
    "paused": "yellow",
    "running": "cyan",
    "submitted": "cyan",
    "done": "green",
    "completed": "green",
    "cached": "dim",
    "stopped": "yellow",
    "stale": "yellow",
    "interrupted": "yellow",
    "cancelled": "red",
    "failed": "red",
    "unknown": "dim",
}


def _status_cell(value: Any) -> Any:
    from rich.text import Text

    if isinstance(value, bool):
        return Text("yes" if value else "no", style="green" if value else "dim")
    if value is None:
        return Text("—", style="dim")
    text = str(value)
    return Text(text, style=_STATUS_STYLES.get(text.lower(), ""))


def _print_status(snapshot: Mapping[str, Any]) -> None:
    """Print a local/Slurm status snapshot as readable Rich tables."""
    from rich.console import Console
    from rich.text import Text

    console = Console()
    campaign = str(snapshot.get("campaign") or snapshot.get("title") or "campaign")
    table = _new_table(f"Status · {campaign}")
    table.add_column("field", style="dim", no_wrap=True)
    table.add_column("value", overflow="fold")
    for key, value in snapshot.items():
        if key in {"jobs", "heartbeats", "alerts"}:
            continue
        if isinstance(value, Mapping):
            cell: Any = Text(" · ".join(f"{name}={item}" for name, item in value.items()))
        elif key == "elapsed" and isinstance(value, (int, float)):
            cell = Text(f"{float(value):.3f} s")
        else:
            cell = _status_cell(value)
        table.add_row(str(key), cell)
    console.print(table)
    jobs = snapshot.get("jobs")
    if isinstance(jobs, list) and jobs:
        jobs_table = _new_table(f"Jobs · {campaign}", expand=True)
        columns = ("phase", "experiment", "role", "job_id", "state", "retryable", "stalled", "node", "gres")
        for column in columns:
            jobs_table.add_column(column, no_wrap=True, overflow="ellipsis")
        for job in jobs:
            if not isinstance(job, Mapping):
                continue
            cells = []
            for column in columns:
                value = job.get(column)
                if column == "state":
                    cells.append(_status_cell(value))
                elif isinstance(value, bool):
                    cells.append(Text("yes" if value else "no", style="green" if value else "dim"))
                else:
                    cells.append(Text("—" if value is None else str(value), style="dim" if value is None else ""))
            jobs_table.add_row(*cells)
        console.print(jobs_table)
    heartbeats = snapshot.get("heartbeats")
    if isinstance(heartbeats, Mapping) and heartbeats:
        heartbeat_table = _new_table(f"Heartbeats · {campaign}", expand=True)
        columns = ("heartbeat", "age", "pid", "host", "partition", "slurm_job_id", "gpus")
        for column in columns:
            heartbeat_table.add_column(column, no_wrap=True, overflow="ellipsis")
        for name, payload in heartbeats.items():
            if not isinstance(payload, Mapping):
                continue
            age = payload.get("age_seconds")
            age_text = f"{float(age):.1f} s" if isinstance(age, (int, float)) else "—"
            heartbeat_table.add_row(
                str(name),
                age_text,
                *[
                    "—" if payload.get(field) is None else str(payload.get(field))
                    for field in ("pid", "host", "partition", "slurm_job_id", "gpus")
                ],
            )
        console.print(heartbeat_table)
    alerts = snapshot.get("alerts")
    if isinstance(alerts, list) and alerts:
        alert_table = _new_table(f"Alerts · {campaign}", expand=True)
        columns = ("kind", "phase", "experiment", "job_id", "age_seconds", "timeout_seconds")
        for column in columns:
            alert_table.add_column(column, no_wrap=True, overflow="ellipsis")
        for alert in alerts:
            if isinstance(alert, Mapping):
                alert_table.add_row(*[
                    "—" if alert.get(column) is None else str(alert.get(column)) for column in columns
                ])
        console.print(alert_table)


def _print_profile_table(name: str, backend: str, options: Mapping[str, Any], *, title: str) -> None:
    """Print one profile as a field/value table."""
    from rich.console import Console

    table = _new_table(title)
    table.add_column("field", style="dim", no_wrap=True)
    table.add_column("value", overflow="fold")
    table.add_row("name", name)
    table.add_row("backend", backend)
    for key, value in options.items():
        table.add_row(str(key), str(value))
    Console().print(table)


def _print_cache_table(entries: Sequence[Any], *, title: str) -> None:
    """Render cache entries as a Rich table resembling the TUI/summary panels."""
    from rich.console import Console
    from rich.text import Text

    table = _new_table(title, expand=True)
    table.add_column("phase", no_wrap=True, overflow="ellipsis")
    table.add_column("experiment", no_wrap=True, overflow="ellipsis")
    table.add_column("status", no_wrap=True)
    table.add_column("key", no_wrap=True)
    table.add_column("size", justify="right", no_wrap=True)
    table.add_column("age", justify="right", no_wrap=True)
    table.add_column("path", no_wrap=True, overflow="ellipsis", ratio=1)
    for entry in entries:
        table.add_row(
            entry.phase,
            entry.experiment,
            Text(entry.status, style=_STATUS_STYLES.get(entry.status, "")),
            entry.key[:16],
            _format_cache_size(entry.bytes),
            f"{entry.age_seconds / 86400.0:.1f}d",
            str(entry.path),
        )
    Console().print(table)


def _format_cache_size(size: int) -> str:
    """Format a byte count for the cache table."""
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{size} B"


def _cmd_cache(args: argparse.Namespace) -> int:
    handle = _load_handle(args)
    entries = campaign_cache_entries(handle.directory, handle.manifest)
    if args.cache_command == "list":
        phase_names = set(args.phases) if args.phases else None
        experiments = set(args.experiments) if args.experiments else None
        key = args.key
        entries = [
            entry
            for entry in entries
            if (phase_names is None or entry.phase in phase_names)
            and (experiments is None or entry.experiment in experiments)
            and (not key or entry.key.startswith(key))
        ]
        if args.as_json:
            print(
                json.dumps(
                    [
                        {
                            "phase": entry.phase,
                            "experiment": entry.experiment,
                            "key": entry.key,
                            "path": str(entry.path),
                            "status": entry.status,
                            "bytes": entry.bytes,
                            "age_seconds": entry.age_seconds,
                        }
                        for entry in entries
                    ],
                    indent=2,
                )
            )
        else:
            _print_cache_table(entries, title=f"Cache · {handle.campaign_id}")
            total = sum(entry.bytes for entry in entries)
            print(f"{len(entries)} cached job(s) · {total / 1024 / 1024:.2f} MB (raw {total} bytes)")
        return 0
    if not args.older_than and not args.phases and not args.experiments and not args.stale:
        raise ValueError("cache clean requires at least one of --older-than, --phase, --experiment or --stale")
    stale: dict[str, set[str]] | None = None
    if args.stale:
        definition = handle.manifest.get("definition")
        if not definition:
            raise ValueError("--stale needs a campaign manifest with a recorded definition path")
        campaign = load_campaign(str(definition))
        stale = current_keys_from_campaign(campaign, handle.manifest)
    selected, removed_bytes = clean_cache(
        entries,
        older_than_days=args.older_than,
        phases=args.phases,
        experiments=args.experiments,
        stale_keys=stale,
        dry_run=args.dry_run,
    )
    from rich.console import Console

    if args.dry_run:
        Console().print(
            f"[yellow]… would remove {len(selected)} cached job(s) ({removed_bytes / 1024 / 1024:.2f} MB)[/]"
        )
        _print_cache_table(selected, title=f"Cache removal preview · {handle.campaign_id}")
    else:
        Console().print(f"[green]✓ removed {len(selected)} cached job(s) ({removed_bytes / 1024 / 1024:.2f} MB)[/]")
    return 0


def _cmd_profiles(args: argparse.Namespace) -> int:
    loaded = load_config(args.config)
    if args.profiles_command == "list":
        if args.as_json:
            print(
                json.dumps(
                    {
                        "default_profile": loaded.default_profile,
                        "files": [str(path) for path in loaded.files],
                        "profiles": {
                            name: {"backend": profile.backend, "options": dict(profile.options)}
                            for name, profile in sorted(loaded.profiles.items())
                        },
                    },
                    indent=2,
                    default=str,
                )
            )
        else:
            from rich.console import Console
            from rich.text import Text

            table = _new_table(f"Profiles · {len(loaded.profiles)}", expand=True)
            table.add_column("profile", no_wrap=True)
            table.add_column("default", no_wrap=True)
            table.add_column("backend", no_wrap=True)
            table.add_column("options", overflow="ellipsis", ratio=1)
            for name, profile in sorted(loaded.profiles.items()):
                options_text = " · ".join(f"{key}={value}" for key, value in profile.options.items())
                table.add_row(
                    name,
                    Text("yes", style="green") if name == loaded.default_profile else Text("no", style="dim"),
                    profile.backend,
                    Text(options_text or "—"),
                )
            Console().print(table)
            if loaded.files:
                Console().print("[dim]config files: " + ", ".join(str(path) for path in loaded.files) + "[/]")
        return 0
    name = args.name
    if name not in loaded.profiles:
        available = ", ".join(sorted(loaded.profiles)) or "(none)"
        raise ValueError(f"unknown profile {name!r}; available profiles: {available}")
    profile = loaded.profiles[name]
    if args.as_json:
        print(
            json.dumps(
                {"name": profile.name, "backend": profile.backend, "options": dict(profile.options)},
                indent=2,
                default=str,
            )
        )
    else:
        _print_profile_table(profile.name, profile.backend, profile.options, title=f"Profile · {profile.name}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    import platform
    import shutil as _shutil
    import sys as _sys

    failures = 0
    rows: list[tuple[str, str, str]] = []

    def report(status: str, label: str, detail: str = "") -> None:
        nonlocal failures
        if status == "fail":
            failures += 1
        rows.append((status, label, detail))

    report("ok", "python", platform.python_version())
    report("ok", "krum", __version__)
    try:
        import rich

        report("ok", "rich", getattr(rich, "__version__", "installed"))
    except ImportError as error:
        report("fail", "rich", str(error))
    term = os.environ.get("TERM", "")
    color_state = "NO_COLOR" if os.environ.get("NO_COLOR") else "colors enabled"
    report(
        "ok",
        "stdout/stderr tty",
        f"stdout={_sys.stdout.isatty()} stderr={_sys.stderr.isatty()} TERM={term or '?'} ({color_state})",
    )
    if term.lower() in {"dumb", "unknown"}:
        report("warn", "terminal", "TERM is dumb; the plain progress fallback will be used")
    try:
        loaded = load_config(args.config)
        files = ", ".join(str(path) for path in loaded.files) or "no config files"
        report("ok", "profile config", files)
        profile = resolve_profile(args.profile, config=args.config)
        report("ok", "profile", f"{profile.name} → backend={profile.backend}")
        try:
            backend = get_backend(profile.backend)
            report("ok", "backend", type(backend).__name__)
        except ValueError as error:
            report("fail", "backend", str(error))
        if profile.campaign_dir is not None:
            report("ok", "campaign_dir", str(profile.campaign_dir))
    except (FileNotFoundError, ValueError) as error:
        report("fail", "profiles", str(error))
    if args.definition is not None:
        try:
            campaign = load_campaign(args.definition)
            plan = build_plan(campaign)
            report(
                "ok", "definition", f"{args.definition} ({len(plan.experiments)} experiment(s), {plan.total_jobs} jobs)"
            )
        except Exception as error:
            report("fail", "definition", str(error))
    if _shutil.which("uv") is None:
        report("warn", "uv", "uv not found on PATH")
    else:
        report("ok", "uv", _shutil.which("uv") or "")
    from rich.console import Console
    from rich.text import Text

    table = _new_table(f"Doctor · Krum {__version__}", expand=True)
    table.add_column("status", no_wrap=True)
    table.add_column("check", no_wrap=True)
    table.add_column("detail", overflow="fold", ratio=1)
    status_cells = {
        "ok": Text("✓ ok", style="green"),
        "warn": Text("! warn", style="yellow"),
        "fail": Text("✗ fail", style="red"),
    }
    for status, label, detail in rows:
        table.add_row(status_cells.get(status, Text(status)), label, detail or "—")
    Console().print(table)
    return 1 if failures else 0


_COMPLETION_COMMANDS = (
    "run",
    "plan",
    "submit",
    "watch",
    "logs",
    "campaign",
    "retry",
    "cache",
    "profiles",
    "doctor",
    "report",
    "pause",
    "resume",
    "cancel",
    "status",
    "completion",
)
_COMPLETION_GROUPS = {"campaign": ("list",), "cache": ("list", "clean"), "profiles": ("list", "show")}
_COMPLETION_CAMPAIGN_COMMANDS = {"watch", "logs", "retry", "report", "pause", "resume", "cancel", "status"}
_COMPLETION_DEFINITION_COMMANDS = {"run", "plan", "submit"}
_COMPLETION_VALUE_OPTIONS = {
    "--phase",
    "--experiment",
    "--root",
    "--profile",
    "--config",
    "--campaign-id",
    "--format",
    "--output",
    "-o",
    "--older-than",
    "--key",
}


def _completion_option(tokens: Sequence[str], *names: str) -> str | None:
    """Read an option value from raw CLI tokens during shell completion."""
    for index, token in enumerate(tokens):
        for name in names:
            if token == name and index + 1 < len(tokens):
                return str(tokens[index + 1])
            if token.startswith(f"{name}="):
                return token.split("=", 1)[1]
    return None


def _completion_context(tokens: Sequence[str]) -> tuple[str | None, str | None, list[str]]:
    """Extract command, subcommand and positional tokens from completion words."""
    command: str | None = None
    subcommand: str | None = None
    positionals: list[str] = []
    index = 0
    while index < len(tokens):
        token = str(tokens[index])
        if token.startswith("-"):
            if token in _COMPLETION_VALUE_OPTIONS:
                index += 2
                continue
            index += 1
            continue
        if command is None:
            command = token
        elif command in _COMPLETION_GROUPS and subcommand is None and token in _COMPLETION_GROUPS[command]:
            subcommand = token
        else:
            positionals.append(token)
        index += 1
    return command, subcommand, positionals


def _completion_roots(tokens: Sequence[str]) -> list[Path]:
    """Resolve campaign roots from --root/--profile/--config completion tokens."""
    config = _completion_option(tokens, "--config")
    root = _completion_option(tokens, "--root")
    profile = _completion_option(tokens, "--profile")
    loaded = load_config(config)
    args = argparse.Namespace(root=Path(root) if root else None, profile=profile, config=config)
    return _candidate_roots(args, loaded)


def _completion_campaigns(prefix: str, tokens: Sequence[str]) -> list[str]:
    """Return matching campaign ids and titles for positional campaign completion."""
    try:
        roots = _completion_roots(tokens)
    except Exception:
        return []
    candidates: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for directory in sorted(root.iterdir()):
            manifest_path = directory / "manifest.json"
            if not directory.is_dir() or not manifest_path.is_file():
                continue
            if directory.name.startswith(prefix):
                candidates.add(directory.name)
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(manifest, Mapping):
                title = str(manifest.get("title") or "")
                if title and title.startswith(prefix):
                    candidates.add(title)
    return sorted(candidates)


def _completion_profiles(prefix: str, tokens: Sequence[str]) -> list[str]:
    """Return profile names for --profile/profile show completion."""
    config = _completion_option(tokens, "--config")
    try:
        loaded = load_config(config)
        names = set(loaded.profiles)
    except Exception:
        names = set()
    names.add("local")
    return sorted(name for name in names if name.startswith(prefix))


def _completion_manifest(tokens: Sequence[str]) -> Mapping[str, Any] | None:
    """Load the manifest of the campaign referenced in completion tokens."""
    _, _, positionals = _completion_context(tokens)
    if not positionals:
        return None
    try:
        roots = _completion_roots(tokens)
        directory = _resolve_campaign_directory(positionals[0], roots)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    return manifest if isinstance(manifest, Mapping) else None


def _completion_phase_or_experiment(option: str, prefix: str, tokens: Sequence[str]) -> list[str]:
    """Complete --phase/--experiment from a declaration or existing campaign."""
    command, _, positionals = _completion_context(tokens)
    values: set[str] = set()
    if command in _COMPLETION_DEFINITION_COMMANDS and positionals:
        try:
            campaign = load_campaign(positionals[0])
        except Exception:
            campaign = None
        if campaign is not None:
            for phase in campaign.phases:
                if option == "--phase":
                    values.add(phase.name)
                else:
                    values.update(experiment.name for experiment in phase.experiments)
    else:
        manifest = _completion_manifest(tokens)
        if manifest is not None:
            for phase in manifest.get("phases") or []:
                if not isinstance(phase, Mapping):
                    continue
                if option == "--phase" and phase.get("name"):
                    values.add(str(phase["name"]))
                if option == "--experiment":
                    for experiment in phase.get("experiments") or []:
                        if isinstance(experiment, Mapping) and experiment.get("name"):
                            values.add(str(experiment["name"]))
    return sorted(value for value in values if value.startswith(prefix))


def _completion_paths(
    prefix: str,
    *,
    suffixes: Sequence[str] | None = None,
    dirs_only: bool = False,
) -> list[str]:
    """Complete local paths for definition/config/output arguments."""
    matches = sorted(glob(f"{prefix}*" if prefix else "*"))
    results: list[str] = []
    for match in matches[:200]:
        path = Path(match)
        if path.is_dir():
            results.append(match if match.endswith("/") else f"{match}/")
        elif not dirs_only and (suffixes is None or match.endswith(tuple(suffixes))):
            results.append(match)
    return results


def _completion_option_values(option: str, prefix: str, tokens: Sequence[str]) -> list[str]:
    """Return value candidates for an option expecting a value."""
    if option == "--profile":
        return _completion_profiles(prefix, tokens)
    if option == "--config":
        return _completion_paths(prefix, suffixes=(".toml", ".json", ".yaml", ".yml"))
    if option == "--root":
        return _completion_paths(prefix, dirs_only=True)
    if option in {"--phase", "--experiment"}:
        return _completion_phase_or_experiment(option, prefix, tokens)
    if option == "--format":
        return [value for value in ("md", "json", "html") if value.startswith(prefix)]
    if option in {"--output", "-o"}:
        return _completion_paths(prefix)
    return []


def _completion_parser_for(command: str | None, subcommand: str | None) -> argparse.ArgumentParser:
    """Find the argparse parser for the current completion context."""
    parser = _parser()
    if command:
        child = _subparser_for(parser, command)
        if child is not None:
            parser = child
            if command in _COMPLETION_GROUPS and subcommand:
                nested = _subparser_for(parser, subcommand)
                if nested is not None:
                    parser = nested
    return parser


def _completion_options(command: str | None, subcommand: str | None, prefix: str) -> list[str]:
    """Return option names for the current command matching prefix."""
    try:
        parser = _completion_parser_for(command, subcommand)
    except Exception:
        return []
    options: set[str] = set()
    for action in parser._actions:
        options.update(action.option_strings)
    return sorted(option for option in options if option.startswith(prefix))


def _completion_candidates(words: Sequence[str]) -> list[str]:
    """Compute shell completion candidates from the words after ``krum``."""
    cleaned = list(words)
    if cleaned and cleaned[0] == "--":
        cleaned = cleaned[1:]
    if not cleaned:
        cleaned = [""]
    prefix = str(cleaned[-1])
    tokens = [str(token) for token in cleaned[:-1]]
    if tokens and tokens[-1] in _COMPLETION_VALUE_OPTIONS:
        return _completion_option_values(tokens[-1], prefix, tokens[:-1])
    if prefix.startswith("-") and "=" in prefix:
        option, value = prefix.split("=", 1)
        if option in _COMPLETION_VALUE_OPTIONS:
            return [f"{option}={candidate}" for candidate in _completion_option_values(option, value, tokens)]
    command, subcommand, positionals = _completion_context(tokens)
    if prefix.startswith("-"):
        return _completion_options(command, subcommand, prefix)
    if command is None:
        return [name for name in _COMPLETION_COMMANDS if name.startswith(prefix)]
    if command in _COMPLETION_GROUPS and subcommand is None:
        return [name for name in _COMPLETION_GROUPS[command] if name.startswith(prefix)]
    if command == "completion" and not positionals:
        return [shell for shell in ("zsh", "bash", "fish") if shell.startswith(prefix)]
    if command in _COMPLETION_DEFINITION_COMMANDS and not positionals:
        return _completion_paths(prefix, suffixes=(".py",))
    if (
        command in _COMPLETION_CAMPAIGN_COMMANDS or (command == "cache" and subcommand in {"list", "clean"})
    ) and not positionals:
        return _completion_campaigns(prefix, tokens)
    if command == "profiles" and subcommand == "show" and not positionals:
        return _completion_profiles(prefix, tokens)
    if command == "doctor" and not positionals:
        paths = _completion_paths(prefix, suffixes=(".py",))
        if paths:
            return paths
    if not prefix:
        return _completion_options(command, subcommand, prefix)
    return []


def _completion_binary() -> str:
    """Return the command path the generated completion script should call."""
    candidate = Path(sys.argv[0])
    if candidate.name.lower() in {"krum", "krum.exe"} and candidate.is_file():
        return str(candidate.resolve())
    return "krum"


def _cmd_complete(args: argparse.Namespace) -> int:
    """Print shell completion candidates for a partial command line."""
    try:
        candidates = _completion_candidates(list(args.words or []))
    except Exception:
        candidates = []
    for candidate in candidates:
        print(candidate)
    return 0


def _cmd_completion(args: argparse.Namespace) -> int:
    """Print a shell completion script for zsh, bash or fish."""
    binary = shlex.quote(_completion_binary())
    if args.shell == "zsh":
        script = f"""#compdef krum

_krum_complete() {{
    local -a suggestions
    local out
    out=$({binary} __complete -- "${{words[@]:1}}" 2>/dev/null)
    if [[ -n "$out" ]]; then
        suggestions=("${{(@f)out}}")
        compadd -a suggestions
    else
        _files
    fi
}}
compdef _krum_complete krum
"""
    elif args.shell == "bash":
        script = f"""_krum_complete() {{
    local out line
    COMPREPLY=()
    out=$({binary} __complete -- "${{COMP_WORDS[@]:1}}" 2>/dev/null)
    if [[ -n "$out" ]]; then
        while IFS= read -r line; do
            [[ -n "$line" ]] && COMPREPLY+=("$line")
        done <<< "$out"
    else
        COMPREPLY=( $(compgen -f -- "${{COMP_WORDS[COMP_CWORD]}}") )
    fi
}}
complete -o default -F _krum_complete krum
"""
    else:
        script = f"""function __krum_complete
    set -l tokens (commandline -opc)
    set -l current (commandline -ct)
    if test (count $tokens) -gt 0
        set -e tokens[1]
    end
    {binary} __complete -- $tokens $current 2>/dev/null
end
complete -c krum -f -a '(__krum_complete)'
"""
    print(script, end="")
    return 0


def _cmd_control(args: argparse.Namespace) -> int:
    handle = _load_handle(args)
    backend = get_backend(handle.profile.backend)
    command = str(args.command)
    if command == "pause":
        print(backend.pause(handle))
        return 0
    if command == "resume":
        print(backend.resume(handle))
        return 0
    if command == "cancel":
        print(backend.cancel(handle, force=bool(args.force)))
        return 0
    if command == "status":
        snapshot = dict(backend.status(handle))
        if args.as_json:
            print(json.dumps(snapshot, indent=2, sort_keys=True, default=str))
        else:
            _print_status(snapshot)
        return 0
    raise ValueError(f"unknown control command: {command}")


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and run or control the requested campaign."""
    parser = _parser()
    try:
        args = parser.parse_args(argv)
    except _CliUsageError as error:
        _print_error(
            error.prog,
            _friendly_usage_message(error.message),
            hint=f"Run `{error.prog} --help` for usage and examples.",
        )
        return 2
    if args.command is None:
        parser.print_help()
        return 0
    group_dest = {"campaign": "campaign_command", "cache": "cache_command", "profiles": "profiles_command"}
    subcommand = group_dest.get(str(args.command))
    if subcommand is not None and getattr(args, subcommand, None) is None:
        group_parser = _subparser_for(parser, str(args.command))
        if group_parser is not None:
            group_parser.print_help()
        return 0
    dispatch: dict[str, Any] = {
        "run": _cmd_run,
        "plan": _cmd_plan,
        "submit": _cmd_submit,
        "watch": _cmd_watch,
        "logs": _cmd_logs,
        "campaign": _cmd_campaign,
        "retry": _cmd_retry,
        "report": _cmd_report,
        "cache": _cmd_cache,
        "profiles": _cmd_profiles,
        "doctor": _cmd_doctor,
        "completion": _cmd_completion,
        "__complete": _cmd_complete,
        "pause": _cmd_control,
        "resume": _cmd_control,
        "cancel": _cmd_control,
        "status": _cmd_control,
    }
    try:
        return dispatch[str(args.command)](args)
    except RunFailed as failure:
        print(str(failure), file=sys.stderr)
        return 1
    except (FileNotFoundError, ImportError, ValueError, OSError) as error:
        command = _command_path(args)
        _print_error(command, str(error), hint=_error_hint(command, str(error)))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
