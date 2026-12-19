"""Compatibility shim for the pre-0.11 flat module layout.

.. deprecated:: 0.11.0
   Import from :mod:`krum.orchestration.backends.slurm` instead. This module is kept only so existing
   imports keep working and may be removed in a future release.
"""

import sys

from .backends import slurm as _impl
from .backends.slurm import SlurmBackend

__all__ = ["SlurmBackend"]

sys.modules[__name__] = _impl
