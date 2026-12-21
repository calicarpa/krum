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
    capture_job_output,
    describe_params,
    make_progress,
    progress_stream,
)

__all__ = [
    "Failure",
    "NullProgress",
    "PlainProgress",
    "Progress",
    "RichProgress",
    "capture_job_output",
    "describe_params",
    "make_progress",
    "progress_stream",
]
