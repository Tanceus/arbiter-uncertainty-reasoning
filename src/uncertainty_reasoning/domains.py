"""The six risk domains, in the fixed order used everywhere in the package.

The order matters: it fixes the order in which elevated domains seed cascades (and so the
order of random draws) and the order of floating-point sums in the composite.
"""

from __future__ import annotations

from enum import StrEnum


class Domain(StrEnum):
    FINANCIAL = "financial"
    CYBER = "cyber"
    OPERATIONAL = "operational"
    REGULATORY = "regulatory"
    STRATEGIC = "strategic"
    AI_SPECIFIC = "ai_specific"


DOMAIN_ORDER: tuple[Domain, ...] = tuple(Domain)
