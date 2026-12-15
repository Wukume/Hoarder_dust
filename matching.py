"""Детерминированный подбор применения по базе знаний (FR-04, день 6).

Применение вещи берётся *только* из ``data/knowledge.json``. Взвешенная
оценка сочетает название, теги и текст карточки; оценка ниже
``relevance_threshold`` и любая карточка-ловушка дают честный ответ
«в моей базе применения нет» (``source: unknown_fallback``).
"""
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from config_manager import ConfigManager
from knowledge import Card, KnowledgeBase
from text_input import normalize_text

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+")

# Порог эвристики словоформ: слова короче не склоняем, общий префикс — не меньше 4 букв.
MIN_TOKEN_LENGTH = 2
MIN_STEM_LENGTH = 4
MIN_COMMON_PREFIX = 4
MIN_PREFIX_RATIO = 0.75

# Значения поля source и причины отказа от применения.
SOURCE_BASE = "base"
SOURCE_UNKNOWN = "unknown_fallback"
REASON_EMPTY = "пустое название"
REASON_TRAP = "ловушка в базе знаний"
REASON_NO_USE = "карточка без применения"
REASON_NO_CARD = "нет подходящей карточки"


def normalize_name(text: str) -> str:
    """Нормализовать название для сравнения (нижний регистр, ё→е, без пунктуации)."""
    return normalize_text(str(text)).replace("ё", "е")


def tokenize(text: str) -> Tuple[str, ...]:
    """Вернуть слова и числа в нижнем регистре с заменой ё на е."""
    return tuple(_TOKEN_RE.findall(normalize_name(text)))


def _significant(tokens: Iterable[str]) -> List[str]:
    return [t for t in tokens if len(t) >= MIN_TOKEN_LENGTH]


def tokens_match(left: str, right: str) -> bool:
    """Простая русская морфология: точное совпадение или длинный общий префикс.

    ``гвозди``/``гвоздей``, ``банка``/``банки`` и ``замок``/``замка``
    считаются одним словом; несвязанные короткие слова — нет. Перед
    сравнением ``ё`` заменяется на ``е``.
    """
    left = str(left).lower().replace("ё", "е")
    right = str(right).lower().replace("ё", "е")
    if left == right:
        return True
    first, second = (left, right) if len(left) <= len(right) else (right, left)
    if len(first) < MIN_STEM_LENGTH:
        return False
    common = 0
    for a, b in zip(first, second):
        if a != b:
            break
        common += 1
    return common >= MIN_COMMON_PREFIX and common >= MIN_PREFIX_RATIO * len(first)


def _overlap(query_tokens: Iterable[str], target_tokens: Iterable[str]) -> float:
    query = list(query_tokens)
    target = list(target_tokens)
    if not query or not target:
        return 0.0
    matched = sum(1 for q in query if any(tokens_match(q, t) for t in target))
    return matched / len(query)


def title_similarity(query_tokens: Iterable[str], item: str) -> float:
    """Доля слов запроса, найденных в названии карточки."""
    return _overlap(query_tokens, _significant(tokenize(item)))


def tag_similarity(query_norm: str, query_tokens: Iterable[str], tags: Iterable[str]) -> float:
    """Лучшее покрытие одного тега карточки словами запроса."""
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
    """Доля слов запроса, найденных в тексте применения (use/alt)."""
    return _overlap(query_tokens, _significant(tokenize(text)))


@dataclass(frozen=True)
class MatchResult:
    """Одно детерминированное решение по вещи для консоли и журнала."""

    item: str
    normalized: str
    source: str  # SOURCE_BASE или SOURCE_UNKNOWN
    score: float
    card_id: Optional[object] = None
    use: Optional[str] = None
    alt: Optional[str] = None
    reason: Optional[str] = None
    section: Optional[str] = None

    @property
    def has_application(self) -> bool:
        """True только для реального применения из базы (ловушки не считаются)."""
        return self.source == SOURCE_BASE and bool(self.use)


def score_card(query_norm: str, query_tokens: List[str], card: Card, config: ConfigManager) -> float:
    """Вернуть взвешенную оценку релевантности карточки от 0 до 1."""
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
    """Найти лучшую карточку для ``item`` или вернуть честный отказ «не знаю»."""
    query_norm = normalize_name(item)
    query_tokens = _significant(tokenize(item))
    if not query_tokens:
        return MatchResult(item=item, normalized=query_norm, source=SOURCE_UNKNOWN,
                           score=0.0, reason=REASON_EMPTY)

    scored = [(score_card(query_norm, query_tokens, card, config), card) for card in kb.cards]
    scored.sort(key=lambda pair: (-pair[0], str(pair[1].id)))
    best_score, best_card = scored[0] if scored else (0.0, None)
    threshold = config.get_relevance_threshold()

    if best_card is not None and best_score >= threshold:
        if best_card.trap:
            return MatchResult(
                item=item, normalized=query_norm, source=SOURCE_UNKNOWN,
                score=best_score, card_id=best_card.id,
                reason=REASON_TRAP, section=best_card.section,
            )
        if not best_card.has_use:
            return MatchResult(
                item=item, normalized=query_norm, source=SOURCE_UNKNOWN,
                score=best_score, card_id=best_card.id,
                reason=REASON_NO_USE, section=best_card.section,
            )
        return MatchResult(
            item=item, normalized=query_norm, source=SOURCE_BASE,
            score=best_score, card_id=best_card.id,
            use=best_card.use, alt=best_card.alt, section=best_card.section,
        )

    return MatchResult(
        item=item, normalized=query_norm, source=SOURCE_UNKNOWN,
        score=best_score if best_card is not None else 0.0,
        reason=REASON_NO_CARD,
    )
