"""MPRIS support, which comes with the optional ``mpris`` extra."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aiosendspin_mpris import SendspinMpris

logger = logging.getLogger(__name__)


def load_mpris() -> type[SendspinMpris] | None:
    """Return the MPRIS integration, or None when it isn't installed or can't run here."""
    try:
        from aiosendspin_mpris import MPRIS_AVAILABLE, SendspinMpris
    except ModuleNotFoundError as exc:
        if exc.name != "aiosendspin_mpris":
            raise
        logger.debug("MPRIS is off: the optional 'mpris' extra is not installed")
        return None
    return SendspinMpris if MPRIS_AVAILABLE else None
