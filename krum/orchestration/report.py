"""Compatibility shim for the pre-0.11 flat module layout.

.. deprecated:: 0.11.0
   Import from :mod:`krum.orchestration.campaign.report` instead. This module is kept only so existing
   imports keep working and may be removed in a future release.
"""

from .campaign.report import *  # noqa: F403
from .campaign.report import __dict__ as _module_dict

globals().update({key: value for key, value in _module_dict.items() if not key.startswith("__")})
