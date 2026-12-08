"""
Model pricing for the services: a re-export of ``dunetrace.pricing``.

The table itself lives in the SDK (packages/sdk-py/dunetrace/pricing.py) so the
in-process ``cost_usd`` policy trigger and every server-side cost rollup price
from the same numbers. This module keeps the import path the services already
use. Edit prices there, never here.
"""

from __future__ import annotations

from dunetrace.pricing import (  # noqa: F401  (re-exported)
    DEFAULT_PRICE as _DEFAULT,
    PRICES as _PRICES,
    estimate_cost,
    normalise_model as _normalise,
    price_per_million,
)

__all__ = ["estimate_cost", "price_per_million"]
