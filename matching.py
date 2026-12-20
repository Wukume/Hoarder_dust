"""Детерминированный подбор применения по базе знаний (FR-04).

Применение вещи берётся *только* из ``data/knowledge.json``. Взвешенная
оценка сочетает название, теги и текст карточки; оценка ниже
``relevance_threshold`` и любая карточка-ловушка дают честный ответ
«в моей базе применения нет» (``source: unknown_fallback``).

Сравнение устойчиво к падежам и окончаниям (простое отсечение русских
окончаний), служебным словам и лишним уточнениям в запросе; применение
по-прежнему берётся только из карточки базы.
"""
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from config_manager import ConfigManager
from knowledge import Card, KnowledgeBase
from text_input import normalize_text

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+")

# Параметры выделения значимых слов и сравнения основ.
MIN_TOKEN_LENGTH = 2
MIN_WORD_FOR_STEM = 4
MIN_STEM = 3
MIN_STEM_LENGTH = 4
MIN_COMMON_PREFIX = 4
MIN_PREFIX_RATIO = 0.75

# Служебные слова, не участвующие в оценке совпадения.
STOP_WORDS = frozenset(
    """
    а без более бы был была были было быть в вам вас ведь весь во вот все всего
    всех вы где да даже для до его ее ей ему если есть еще ещё ж же за здесь и
    из или им их к как какая какие какой когда кто куда ли либо мне может можно
    мой моя мои на над надо наш не него нее нет ни них но ну о об однако он она
    они оно от очень по под при про с сам сама сами свои себя со так такой там
    те тебя тем теперь то тогда того тоже только том тот тут ты у уже хорошо
    хоть чего чей чем что чтобы чья эта эти это этот я
    """.split()
)

# Окончания для простого отсечения; длинные проверяются раньше коротких.
_WORD_ENDINGS = tuple(
    sorted(
        """
        иями ями ами ией иях иям ием ию ия ии ого его ому ему ыми ими ым им
        ых их ая яя ое ее ые ие ой ей ий ый ов ев ую юю а я о е ы и у ю ь
        """.split(),
        key=len,
        reverse=True,
    )
)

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


def stem_token(token: str) -> str:
    """Отсечь типичное русское окончание у слова (простая эвристика)."""
    token = str(token).lower().replace("ё", "е")
    if len(token) < MIN_WORD_FOR_STEM:
        return token
    for ending in _WORD_ENDINGS:
        if token.endswith(ending) and len(token) - len(ending) >= MIN_STEM:
            return token[: -len(ending)]
    return token


def _keywords_from_tokens(tokens: Iterable[str]) -> List[str]:
    result: List[str] = []
    for token in tokens:
        if token in STOP_WORDS or len(token) < MIN_TOKEN_LENGTH:
            continue
        stem = stem_token(token)
        if stem and stem not in result:
            result.append(stem)
    return result


def keywords(text: str) -> List[str]:
    """Вернуть значимые основы слов текста без служебных слов (без повторов)."""
    return _keywords_from_tokens(tokenize(text))


def tokens_match(left: str, right: str) -> bool:
    """Проверить, что два слова — формы одного слова.

    Учитываются совпадение основ (``гвозди``/``гвоздей``, ``банка``/``банки``,
    ``старая``/``старые``, ``отвёртка``/``отвертка``) и длинный общий префикс;
    несвязанные короткие слова не считаются совпадающими. Перед сравнением
    ``ё`` заменяется на ``е``.
    """
    left_norm = str(left).lower().replace("ё", "е")
    right_norm = str(right).lower().replace("ё", "е")
    if left_norm == right_norm:
        return True
    if stem_token(left_norm) == stem_token(right_norm):
        return True
    first, second = (
        (left_norm, right_norm) if len(left_norm) <= len(right_norm) else (right_norm, left_norm)
    )
    if len(first) < MIN_STEM_LENGTH:
        return False
    common = 0
    for a, b in zip(first, second):
        if a != b:
            break
        common += 1
    return common >= MIN_COMMON_PREFIX and common >= MIN_PREFIX_RATIO * len(first)


def _matches(token: str, others: Iterable[str]) -> bool:
    """Есть ли среди ``others`` совпадающее слово (по основе или префиксу)."""
    other_list = list(others)
    return token in other_list or any(tokens_match(token, other) for other in other_list)


def _overlap(query_tokens: Iterable[str], target_tokens: Iterable[str]) -> float:
    query = list(query_tokens)
    target = list(target_tokens)
    if not query or not target:
        return 0.0
    matched = sum(1 for q in query if _matches(q, target))
    return matched / len(query)


def _title_coverage(query_tokens: Iterable[str], item: str) -> Tuple[float, float]:
    """Вернуть покрытие запроса названием и покрытие названия запросом."""
    query = list(query_tokens)
    title = keywords(item)
    if not query or not title:
        return 0.0, 0.0
    query_covered = sum(1 for q in query if _matches(q, title)) / len(query)
    title_covered = sum(1 for t in title if _matches(t, query)) / len(title)
    return query_covered, title_covered


def title_similarity(query_tokens: Iterable[str], item: str) -> float:
    """Мера совпадения запроса с названием карточки (0..1).

    Учитывается и покрытие запроса словами названия, и покрытие названия
    словами запроса: лишнее уточнение в запросе («отвёртка крестовая») не
    обнуляет совпадение с коротким названием «отвёртка».
    """
    query_covered, title_covered = _title_coverage(query_tokens, item)
    return max(query_covered, title_covered)


def tag_similarity(query_norm: str, query_tokens: Iterable[str], tags: Iterable[str]) -> float:
    """Лучшее покрытие одного тега карточки словами запроса."""
    query = list(query_tokens)
    best = 0.0
    for tag in tags:
        tag_norm = normalize_name(tag)
        if tag_norm == query_norm:
            return 1.0
        tag_tokens = keywords(tag)
        if not tag_tokens:
            continue
        covered = sum(1 for t in tag_tokens if _matches(t, query))
        best = max(best, covered / len(tag_tokens))
    return best


def body_similarity(query_tokens: Iterable[str], text: str) -> float:
    """Доля значимых слов запроса, найденных в тексте применения (use/alt)."""
    return _overlap(query_tokens, keywords(text))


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
    query_tokens = keywords(item)
    if not query_tokens:
        return MatchResult(item=item, normalized=query_norm, source=SOURCE_UNKNOWN,
                           score=0.0, reason=REASON_EMPTY)

    scored = []
    for card in kb.cards:
        score = score_card(query_norm, query_tokens, card, config)
        query_covered, title_covered = _title_coverage(query_tokens, card.item)
        scored.append((score, query_covered + title_covered, card))
    scored.sort(key=lambda row: (-row[0], -row[1], str(row[2].id)))
    best_score, _, best_card = scored[0] if scored else (0.0, 0.0, None)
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
