"""Модуль базы знаний (FR-01).

Загружает и проверяет ``data/knowledge.json``: после фиксации неизменяемый
набор карточек ``{id, section, item, tags[], use, alt?, trap?}``, составленный
автором проекта. Программа базу не изменяет; целостность контролируется по
SHA-256.
"""
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

DEFAULT_KB_PATH = Path("data") / "knowledge.json"
SECTIONS = ("clothes", "tools", "kitchen", "other")
MIN_CARDS, MAX_CARDS = 60, 100
MIN_TRAPS, MAX_TRAPS = 3, 4
MAX_LOAD_SEC = 2.0
HASH_SUFFIX = ".sha256"
HASH_MISMATCH_PREFIX = "HASH MISMATCH"


class KnowledgeBaseError(Exception):
    """Ошибка базы знаний: файл отсутствует или имеет неверный формат."""


@dataclass(frozen=True)
class Card:
    """Одна карточка базы знаний: вещь и способ её применения."""

    id: Union[int, str]
    section: str
    item: str
    tags: tuple
    use: str
    alt: Optional[str] = None
    trap: bool = False

    @property
    def has_use(self) -> bool:
        """True, если у карточки есть реальное применение (у ловушек его не бывает)."""
        return (not self.trap) and bool(self.use.strip())


@dataclass
class KnowledgeBase:
    """Загруженная база: карточки, метаданные загрузки и некритичные предупреждения."""

    cards: List[Card]
    sha256: str
    load_sec: float
    warnings: List[str] = field(default_factory=list)

    def get(self, card_id) -> Optional[Card]:
        """Вернуть карточку с указанным id или None."""
        return next((c for c in self.cards if str(c.id) == str(card_id)), None)

    def by_section(self, section: str) -> List[Card]:
        """Вернуть все карточки одного раздела."""
        return [c for c in self.cards if c.section == section]

    @property
    def traps(self) -> List[Card]:
        """Карточки, по которым система должна ответить «не знаю»."""
        return [c for c in self.cards if c.trap]


def file_sha256(path: Path) -> str:
    """Вернуть SHA-256-хеш файла в шестнадцатеричном виде."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_card(raw: dict, index: int = 0) -> Card:
    """Проверить один объект JSON и собрать из него карточку Card.

    При ошибке бросает KnowledgeBaseError с точным описанием проблемы.
    """
    where = f"карточка #{index + 1}"
    if not isinstance(raw, dict):
        raise KnowledgeBaseError(f"{where}: ожидался объект, получено {type(raw).__name__}")
    missing = [k for k in ("id", "section", "item", "tags", "use") if k not in raw]
    if missing:
        raise KnowledgeBaseError(f"{where}: отсутствуют поля {missing}")
    where = f"карточка id={raw['id']!r}"
    if raw["section"] not in SECTIONS:
        raise KnowledgeBaseError(
            f"{where}: неизвестный раздел {raw['section']!r}, ожидается один из {SECTIONS}"
        )
    if not isinstance(raw["item"], str) or not raw["item"].strip():
        raise KnowledgeBaseError(f"{where}: пустое название item")
    tags = raw["tags"]
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise KnowledgeBaseError(f"{where}: tags должен быть списком строк")
    use = raw["use"] if raw["use"] is not None else ""
    if not isinstance(use, str):
        raise KnowledgeBaseError(f"{where}: use должен быть строкой")
    trap = bool(raw.get("trap", False))
    if trap and use.strip():
        raise KnowledgeBaseError(f"{where}: у карточки-ловушки поле use должно быть пустым")
    if not trap and not use.strip():
        raise KnowledgeBaseError(f"{where}: у обычной карточки пустое поле use")
    return Card(
        id=raw["id"],
        section=raw["section"],
        item=raw["item"].strip(),
        tags=tuple(t.strip().lower() for t in tags if t.strip()),
        use=use.strip(),
        alt=raw.get("alt"),
        trap=trap,
    )


def load_knowledge(path: Path = DEFAULT_KB_PATH) -> KnowledgeBase:
    """Прочитать базу знаний из JSON и вернуть проверенный объект KnowledgeBase.

    Принимает список карточек верхнего уровня или ``{"cards": [...]}``.
    Фатальные ошибки бросают KnowledgeBaseError; проблемы размера, скорости
    и хеша попадают в ``KnowledgeBase.warnings``.
    """
    path = Path(path)
    if not path.is_file():
        raise KnowledgeBaseError(f"база знаний не найдена: {path}")
    started = time.perf_counter()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise KnowledgeBaseError(f"{path}: некорректный JSON ({exc})") from exc
    if isinstance(data, dict):
        data = data.get("cards")
    if not isinstance(data, list):
        raise KnowledgeBaseError(f"{path}: ожидался список карточек")

    cards = [parse_card(raw, i) for i, raw in enumerate(data)]
    ids = [str(c.id) for c in cards]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise KnowledgeBaseError(f"дублирующиеся id карточек: {duplicates}")

    load_sec = time.perf_counter() - started
    kb = KnowledgeBase(cards=cards, sha256=file_sha256(path), load_sec=load_sec)
    if not MIN_CARDS <= len(cards) <= MAX_CARDS:
        kb.warnings.append(f"ожидалось {MIN_CARDS}-{MAX_CARDS} карточек, найдено {len(cards)}")
    if not MIN_TRAPS <= len(kb.traps) <= MAX_TRAPS:
        kb.warnings.append(
            f"ожидалось {MIN_TRAPS}-{MAX_TRAPS} карточки-ловушки, найдено {len(kb.traps)}"
        )
    if load_sec > MAX_LOAD_SEC:
        kb.warnings.append(f"медленная загрузка: {load_sec:.2f} с (лимит {MAX_LOAD_SEC} с)")
    kb.warnings.extend(check_hash(path, kb.sha256))
    return kb


def check_hash(path: Path, actual: Optional[str] = None) -> List[str]:
    """Сравнить хеш базы с ``<path>.sha256``, если этот файл существует.

    Эталонный файл создаётся один раз после копирования базы преподавателя
    в репозиторий (см. README). Возвращает список предупреждений.
    """
    ref_file = Path(str(path) + HASH_SUFFIX)
    if not ref_file.is_file():
        return [f"нет эталонного файла хеша {ref_file.name}: целостность не проверена"]
    expected = ref_file.read_text(encoding="utf-8").split()[0].lower()
    actual = actual or file_sha256(path)
    if expected != actual:
        return [f"{HASH_MISMATCH_PREFIX}: файл {Path(path).name} изменён "
                f"(ожидалось {expected[:12]}…, получено {actual[:12]}…)"]
    return []
