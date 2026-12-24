"""Self-hosted LLM cost routing gateway core.

Classifies requests by complexity, routes them across model tiers, serves
repeats from cache, enforces per-team budgets, and guards routed quality
against an always-premium baseline. Bundled providers are deterministic
demo providers, so everything runs locally with no API key.
"""

__version__ = "0.2.0"

__all__ = ["__version__"]
