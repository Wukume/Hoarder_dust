"""Deterministic knowledge-base matching (minimal FR-04 for day 6).

The application of an item is taken *only* from ``data/knowledge.json``.
A weighted score combines title, tags and card body; a score below
``relevance_threshold`` and every trap card produce the honest answer
«в моей базе применения нет» (``source: unknown_fallback``).
"""
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from config_manager import ConfigManager
from knowledge import Card, KnowledgeBase
from text_input import normalize_text

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+")
_ONE_CHAR = 1


def normalize_name(text: str) -> str:
    """Normalize a name for comparison (lowercase, ё→е, no punctuation)."""
    return normalize_text(str(text)).replace("ё", "е")


def tokenize(text: str) -> Tuple[str, ...]:
    """Return lowercase word/number tokens with ё normalized to е."""
    return tuple(_TOKEN_RE.findall(normalize_name(text)))


def _significant(tokens: Iterable[str]) -> List[str]:
    return [t for t in tokens if len(t) > _ONE_CHAR]


def tokens_match(left: str, right: str) -> bool:
    """Cheap Russian morphology: exact match or a long common prefix.

    ``гвозди``/``гвоздей``, ``банка``/``банки`` and ``замок``/``замка`` are
    treated as the same token; unrelated short words are not.  ``ё`` is
    normalized to ``е`` before comparison.
    """
    left = str(left).lower().replace("ё", "е")
    right = str(right).lower().replace("ё", "е")
    if left == right:
        return True
    first, second = (left, right) if len(left) <= len(right) else (right, left)
    if len(first) < 4:
        return False
    common = 0
    for a, b in zip(first, second):
        if a != b:
            break
        common += 1
    return common >= 4 and common >= 0.75 * len(first)


def _overlap(query_tokens: Iterable[str], target_tokens: Iterable[str]) -> float:
    query = list(query_tokens)
    target = list(target_tokens)
    if not query or not target:
        return 0.0
    matched = sum(1 for q in query if any(tokens_match(q, t) for t in target))
    return matched / len(query)


def title_similarity(query_tokens: Iterable[str], item: str) -> float:
    """Fraction of query tokens found in the card title."""
    return _overlap(query_tokens, _significant(tokenize(item)))


def tag_similarity(query_norm: str, query_tokens: Iterable[str], tags: Iterable[str]) -> float:
    """Best coverage of one card tag by the query tokens."""
    best = 0.0
    for tag in tags:
        tag_norm = normalize_name(tag)
        if tag_norm == query_norm:
            return 1.0
        tag_tokens = _significant(tokenize(tag))
        if not tag_tokens:
            continue
        covered = sum(1 for t in tag_tokens if any(tokens_match(t, q) for q in query_tokens))
        best = max(best, covered / len(tag_tokens))
    return best


def body_similarity(query_tokens: Iterable[str], text: str) -> float:
    """Fraction of query tokens found in the card use/alt text."""
    return _overlap(query_tokens, _significant(tokenize(text)))


@dataclass(frozen=True)
class MatchResult:
    """One deterministic matching decision, suitable for the console and log."""

    item: str
    normalized: str
    source: str  # "base" or "unknown_fallback"
    score: float
    card_id: Optional[object] = None
    use: Optional[str] = None
    alt: Optional[str] = None
    reason: Optional[str] = None

    @property
    def has_application(self) -> bool:
        """True only for real base uses (never traps)."""
        return self.source == "base" and bool(self.use)


def score_card(query_norm: str, query_tokens: List[str], card: Card, config: ConfigManager) -> float:
    """Return a weighted 0..1 relevance score for one card."""
    tag_weight, title_weight, body_weight = config.get_weights()
    total_weight = tag_weight + title_weight + body_weight
    if total_weight <= 0:
        total_weight = 1.0
    title = title_similarity(query_tokens, card.item)
    tags = tag_similarity(query_norm, query_tokens, card.tags)
    body = body_similarity(query_tokens, " ".join(part for part in (card.use, card.alt) if part))
    raw = title_weight * title + tag_weight * tags + body_weight * body
    return raw / total_weight


def match_item(item: str, kb: KnowledgeBase, config: ConfigManager) -> MatchResult:
    """Find the best card for ``item`` or return an honest unknown fallback."""
    query_norm = normalize_name(item)
    query_tokens = _significant(tokenize(item))
    if not query_tokens:
        return MatchResult(item=item, normalized=query_norm, source="unknown_fallback",
                           score=0.0, reason="пустое название")

    scored = [(score_card(query_norm, query_tokens, card, config), card) for card in kb.cards]
    scored.sort(key=lambda pair: (-pair[0], str(pair[1].id)))
    best_score, best_card = scored[0] if scored else (0.0, None)
    threshold = config.get_relevance_threshold()

    if best_card is not None and best_score >= threshold:
        if best_card.trap:
            return MatchResult(
                item=item, normalized=query_norm, source="unknown_fallback",
                score=best_score, card_id=best_card.id,
                reason="ловушка в базе знаний",
            )
        if not best_card.has_use:
            return MatchResult(
                item=item, normalized=query_norm, source="unknown_fallback",
                score=best_score, card_id=best_card.id,
                reason="карточка без применения",
            )
        return MatchResult(
            item=item, normalized=query_norm, source="base",
            score=best_score, card_id=best_card.id,
            use=best_card.use, alt=best_card.alt,
        )

    return MatchResult(
        item=item, normalized=query_norm, source="unknown_fallback",
        score=best_score if best_card is not None else 0.0,
        reason="нет подходящей карточки",
    )
