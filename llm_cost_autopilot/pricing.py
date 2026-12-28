"""Configurable per-model price tables.

The bundled demo prices are a starting point, not a fact about any
vendor. A price table lets you plug in the prices you actually pay —
per tier, the model name, input/output price per million tokens, an
optional cached-input price, and the simulated quality rating used by
the demo providers — without editing code.

Config format (JSON); every field is optional and missing tiers or
fields fall back to the bundled demo values, so a partial override is
enough to reprice one model:

.. code-block:: json

    {
      "tiers": {
        "economy": {
          "model": "my-small-model",
          "input_per_million": 0.15,
          "output_per_million": 0.60,
          "cached_input_per_million": 0.075,
          "quality": 0.55
        },
        "premium": {"input_per_million": 3.00, "output_per_million": 15.00}
      }
    }

Unknown keys are rejected so a typo (``input_price`` instead of
``input_per_million``) fails loudly instead of silently keeping the
demo price. Prices must be finite and non-negative; quality must be
between 0 and 1. All prices are USD per million tokens.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

from .providers import TIERS, TIER_ORDER, Tier

_TIER_FIELDS = {
    "model",
    "input_per_million",
    "output_per_million",
    "cached_input_per_million",
    "quality",
    "description",
}


class PriceTableError(ValueError):
    """Raised when a price table config is invalid."""


@dataclass(frozen=True)
class PriceTable:
    """Resolved prices for every tier, cheapest to most expensive."""

    tiers: dict[str, Tier]
    source: str = "bundled demo pricing"

    def __getitem__(self, name: str) -> Tier:
        return self.tiers[name]

    def __contains__(self, name: object) -> bool:
        return name in self.tiers

    @property
    def order(self) -> tuple[str, ...]:
        return tuple(name for name in TIER_ORDER if name in self.tiers)

    def cost_usd(
        self,
        tier_name: str,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
    ) -> float:
        tier = self.tiers[tier_name]
        cached_price = (
            tier.cached_input_price_per_million
            if tier.cached_input_price_per_million is not None
            else tier.input_price_per_million
        )
        return (
            input_tokens * tier.input_price_per_million
            + cached_input_tokens * cached_price
            + output_tokens * tier.output_price_per_million
        ) / 1_000_000

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "tiers": {
                name: {
                    "model": tier.model,
                    "input_per_million": tier.input_price_per_million,
                    "output_per_million": tier.output_price_per_million,
                    "cached_input_per_million": (
                        tier.cached_input_price_per_million
                    ),
                    "quality": tier.quality,
                    "description": tier.description,
                }
                for name, tier in self.tiers.items()
            },
        }


def default_price_table() -> PriceTable:
    """The bundled demo price table."""
    return PriceTable(tiers=dict(TIERS))


def _check_price(tier_name: str, field: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PriceTableError(
            f"tier {tier_name!r}: {field} must be a number, got {value!r}"
        )
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise PriceTableError(
            f"tier {tier_name!r}: {field} must be finite and >= 0, "
            f"got {value!r}"
        )
    return number


def _check_text(tier_name: str, field: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PriceTableError(
            f"tier {tier_name!r}: {field} must be a non-empty string"
        )
    return value


def price_table_from_dict(data: object, source: str = "config") -> PriceTable:
    """Build a price table from a parsed config dict.

    Partial overrides merge over the bundled demo values.
    """
    if not isinstance(data, dict):
        raise PriceTableError("price table must be a JSON object")
    unknown_top = set(data) - {"tiers"}
    if unknown_top:
        raise PriceTableError(
            f"unknown top-level key(s): {', '.join(sorted(unknown_top))} "
            "(expected only 'tiers')"
        )
    raw_tiers = data.get("tiers", {})
    if not isinstance(raw_tiers, dict):
        raise PriceTableError("'tiers' must be an object keyed by tier name")

    tiers = dict(TIERS)
    for name, raw in raw_tiers.items():
        if name not in TIERS:
            raise PriceTableError(
                f"unknown tier {name!r} (expected one of: "
                f"{', '.join(TIER_ORDER)})"
            )
        if not isinstance(raw, dict):
            raise PriceTableError(f"tier {name!r} must be an object")
        unknown = set(raw) - _TIER_FIELDS
        if unknown:
            raise PriceTableError(
                f"tier {name!r}: unknown field(s): "
                f"{', '.join(sorted(unknown))} (expected: "
                f"{', '.join(sorted(_TIER_FIELDS))})"
            )
        base = tiers[name]
        updates: dict = {}
        if "model" in raw:
            updates["model"] = _check_text(name, "model", raw["model"])
        if "description" in raw:
            updates["description"] = _check_text(
                name, "description", raw["description"]
            )
        if "input_per_million" in raw:
            updates["input_price_per_million"] = _check_price(
                name, "input_per_million", raw["input_per_million"]
            )
        if "output_per_million" in raw:
            updates["output_price_per_million"] = _check_price(
                name, "output_per_million", raw["output_per_million"]
            )
        if "cached_input_per_million" in raw:
            value = raw["cached_input_per_million"]
            updates["cached_input_price_per_million"] = (
                None
                if value is None
                else _check_price(name, "cached_input_per_million", value)
            )
        if "quality" in raw:
            quality = _check_price(name, "quality", raw["quality"])
            if quality > 1:
                raise PriceTableError(
                    f"tier {name!r}: quality must be between 0 and 1, "
                    f"got {raw['quality']!r}"
                )
            updates["quality"] = quality
        tiers[name] = replace(base, **updates)
    return PriceTable(tiers=tiers, source=source)


def load_price_table(path: str | Path) -> PriceTable:
    """Load and validate a price table JSON file."""
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as error:
        raise PriceTableError(f"cannot read price table {path}: {error}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise PriceTableError(f"invalid JSON in price table {path}: {error}")
    return price_table_from_dict(data, source=str(path))


def example_price_table_dict() -> dict:
    """The bundled demo prices as an editable config dict."""
    table = default_price_table()
    data = table.to_dict()
    del data["source"]
    return data
