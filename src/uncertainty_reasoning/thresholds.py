"""Decision thresholds and band constants.

author-chosen before evaluation; not tuned; sensitivity reported in results/sensitivity.json

Every threshold used by the package is defined here and nowhere else. Functions that use a
threshold take a ``Thresholds`` value so that the sensitivity experiment can vary them
without global state.
"""

from __future__ import annotations

from dataclasses import dataclass

# A domain whose posterior mean is at or above this value is "elevated": it is flagged and it
# seeds cascade simulation.
DOMAIN_ELEVATED_THRESHOLD: float = 0.45

# A domain whose posterior mean is at or above this value is "critical" (widens the composite).
DOMAIN_CRITICAL_THRESHOLD: float = 0.70

# A simulated cascade chain is "active" if its lower probability bound is at or above this ...
ACTIVE_CASCADE_PROBABILITY_LOW: float = 0.08

# ... or if the fraction of trials in which every hop fired is at or above this.
ACTIVE_CASCADE_FIRE_RATE: float = 0.05

# An observed outcome at or above this severity counts as "materialized" (a positive).
MATERIALIZED_SEVERITY_THRESHOLD: float = 0.60

# Minimum composite band width after compounding.
COMPOSITE_MIN_BAND_WIDTH: float = 0.08

# Width added to the composite band per elevated domain beyond the first (and once more when
# two or more domains are critical).
COMPOSITE_COMPOUNDING_MARGIN_PER_DOMAIN: float = 0.04


@dataclass(frozen=True)
class Thresholds:
    domain_elevated: float = DOMAIN_ELEVATED_THRESHOLD
    domain_critical: float = DOMAIN_CRITICAL_THRESHOLD
    active_probability_low: float = ACTIVE_CASCADE_PROBABILITY_LOW
    active_fire_rate: float = ACTIVE_CASCADE_FIRE_RATE
    materialized_severity: float = MATERIALIZED_SEVERITY_THRESHOLD
    composite_min_band_width: float = COMPOSITE_MIN_BAND_WIDTH
    composite_margin_per_domain: float = COMPOSITE_COMPOUNDING_MARGIN_PER_DOMAIN


DEFAULT_THRESHOLDS = Thresholds()
