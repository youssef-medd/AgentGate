"""Lazy, offline-safe access to litellm.

litellm is large (slow to import), so only code that really calls an LLM or
needs prices imports it, through :func:`import_litellm`.

By default litellm downloads its model price table from the internet at import
time. We make it use the table bundled with the *locked* litellm version instead:
costs are then reproducible (same lockfile = same prices), and tests and the
offline tier never touch the network. Set ``LITELLM_LOCAL_MODEL_COST_MAP=False``
to opt back into live prices.
"""

from __future__ import annotations

import os
from types import ModuleType


def import_litellm() -> ModuleType:
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm

    litellm.telemetry = False
    return litellm
