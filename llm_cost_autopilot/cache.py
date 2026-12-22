"""Exact and similarity response cache (embedding-free).

Exact hits match on the normalised prompt (lowercase, punctuation
removed, whitespace collapsed). Similarity hits use token-set Jaccard
similarity against stored prompts, which catches rewordings and word
reordering without an embedding model. One guard matters: prompts whose
numeric values differ are never similarity-matched, because "refund
policy for 30 days" and "refund policy for 90 days" are near-identical
as token sets but need different answers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_WORD_RE = re.compile(r"[a-z0-9]+")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def normalize(prompt: str) -> str:
    return " ".join(_WORD_RE.findall(prompt.lower()))


def token_set(prompt: str) -> frozenset[str]:
    return frozenset(_WORD_RE.findall(prompt.lower()))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class CacheEntry:
    prompt: str
    normalized: str
    tokens: frozenset[str]
    numbers: frozenset[str]
    answer: str
    tier_name: str
    original_cost_usd: float
    hits: int = 0


@dataclass
class CacheStats:
    exact_hits: int = 0
    similarity_hits: int = 0
    misses: int = 0
    estimated_savings_usd: float = 0.0

    @property
    def hits(self) -> int:
        return self.exact_hits + self.similarity_hits

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0


@dataclass
class CacheLookup:
    entry: CacheEntry
    match_type: str  # "exact" or "similarity"
    similarity: float


class ResponseCache:
    def __init__(self, similarity_threshold: float = 0.85, max_entries: int = 512):
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0, 1]")
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self._entries: dict[str, CacheEntry] = {}
        self.stats = CacheStats()

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, prompt: str) -> CacheLookup | None:
        normalized = normalize(prompt)
        entry = self._entries.get(normalized)
        if entry is not None:
            entry.hits += 1
            self.stats.exact_hits += 1
            self.stats.estimated_savings_usd += entry.original_cost_usd
            return CacheLookup(entry=entry, match_type="exact", similarity=1.0)

        tokens = token_set(prompt)
        numbers = frozenset(_NUMBER_RE.findall(prompt))
        best: CacheEntry | None = None
        best_similarity = 0.0
        for candidate in self._entries.values():
            if candidate.numbers != numbers:
                continue
            similarity = jaccard(tokens, candidate.tokens)
            if similarity > best_similarity:
                best, best_similarity = candidate, similarity

        if best is not None and best_similarity >= self.similarity_threshold:
            best.hits += 1
            self.stats.similarity_hits += 1
            self.stats.estimated_savings_usd += best.original_cost_usd
            return CacheLookup(
                entry=best, match_type="similarity", similarity=best_similarity
            )

        self.stats.misses += 1
        return None

    def put(self, prompt: str, answer: str, tier_name: str, cost_usd: float) -> None:
        normalized = normalize(prompt)
        if normalized not in self._entries and len(self._entries) >= self.max_entries:
            # FIFO eviction of the oldest entry.
            oldest = next(iter(self._entries))
            del self._entries[oldest]
        self._entries[normalized] = CacheEntry(
            prompt=prompt,
            normalized=normalized,
            tokens=token_set(prompt),
            numbers=frozenset(_NUMBER_RE.findall(prompt)),
            answer=answer,
            tier_name=tier_name,
            original_cost_usd=cost_usd,
        )
