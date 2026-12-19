"""Compatibility shim for the pre-0.11 flat module layout.

.. deprecated:: 0.11.0
   Import from :mod:`krum.orchestration.ui.progress` instead. This module is kept only so existing
   imports keep working and may be removed in a future release.
"""

from .ui.progress import (
    Failure,
    NullProgress,
    PlainProgress,
    Progress,
    RichProgress,
    _banner_lines,
    _bar,
    _fmt_duration,
    _fmt_per_job,
    _fold_error,
    capture_job_output,
    describe_params,
    failure_json,
    failure_markdown,
    failure_prompt,
    make_progress,
    progress_stream,
)

__all__ = [
    "Failure",
    "NullProgress",
    "PlainProgress",
    "Progress",
    "RichProgress",
    "_banner_lines",
    "_bar",
    "_fold_error",
    "_fmt_duration",
    "_fmt_per_job",
    "capture_job_output",
    "describe_params",
    "failure_json",
    "failure_markdown",
    "failure_prompt",
    "make_progress",
    "progress_stream",
]
