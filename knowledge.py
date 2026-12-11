"""Knowledge base module (FR-01).

Loads and validates ``data/knowledge.json``: a read-only (after freeze) set of cards
``{id, section, item, tags[], use, alt?, trap?}`` written by the project author.
The base is never modified by the program; integrity is checked by SHA-256.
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
MAX_LOAD_SEC = 2.0


class KnowledgeBaseError(Exception):
    """Raised when the knowledge base file is missing or malformed."""


@dataclass(frozen=True)
class Card:
    """One knowledge base card: an item and how it can be used."""

    id: Union[int, str]
    section: str
    item: str
    tags: tuple
    use: str
    alt: Optional[str] = None
    trap: bool = False

    @property
    def has_use(self) -> bool:
        """True if the card offers a real use (traps never do)."""
        return (not self.trap) and bool(self.use.strip())


@dataclass
class KnowledgeBase:
    """Loaded base: cards plus load metadata and non-fatal warnings."""

    cards: List[Card]
    sha256: str
    load_sec: float
    warnings: List[str] = field(default_factory=list)

    def get(self, card_id) -> Optional[Card]:
        """Return the card with the given id, or None."""
        return next((c for c in self.cards if str(c.id) == str(card_id)), None)

    def by_section(self, section: str) -> List[Card]:
        """Return all cards of one section."""
        return [c for c in self.cards if c.section == section]

    @property
    def traps(self) -> List[Card]:
        """Cards for which the system must answer "не знаю"."""
        return [c for c in self.cards if c.trap]


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_card(raw: dict, index: int = 0) -> Card:
    """Validate one raw JSON object and build a Card.

    Raises KnowledgeBaseError describing exactly what is wrong.
    """
    where = f"card #{index + 1}"
    if not isinstance(raw, dict):
        raise KnowledgeBaseError(f"{where}: expected an object, got {type(raw).__name__}")
    missing = [k for k in ("id", "section", "item", "tags", "use") if k not in raw]
    if missing:
        raise KnowledgeBaseError(f"{where}: missing fields {missing}")
    where = f"card id={raw['id']!r}"
    if raw["section"] not in SECTIONS:
        raise KnowledgeBaseError(f"{where}: unknown section {raw['section']!r}, expected one of {SECTIONS}")
    if not isinstance(raw["item"], str) or not raw["item"].strip():
        raise KnowledgeBaseError(f"{where}: empty item")
    tags = raw["tags"]
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise KnowledgeBaseError(f"{where}: tags must be a list of strings")
    use = raw["use"] if raw["use"] is not None else ""
    if not isinstance(use, str):
        raise KnowledgeBaseError(f"{where}: use must be a string")
    trap = bool(raw.get("trap", False))
    if trap and use.strip():
        raise KnowledgeBaseError(f"{where}: trap card must have an empty use")
    if not trap and not use.strip():
        raise KnowledgeBaseError(f"{where}: non-trap card has an empty use")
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
    """Read the knowledge base from JSON and return a validated KnowledgeBase.

    Accepts either a top-level list of cards or ``{"cards": [...]}``.
    Fatal problems raise KnowledgeBaseError; size/speed/hash issues are
    reported in ``KnowledgeBase.warnings``.
    """
    path = Path(path)
    if not path.is_file():
        raise KnowledgeBaseError(f"knowledge base not found: {path}")
    started = time.perf_counter()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise KnowledgeBaseError(f"{path}: invalid JSON ({exc})") from exc
    if isinstance(data, dict):
        data = data.get("cards")
    if not isinstance(data, list):
        raise KnowledgeBaseError(f"{path}: expected a list of cards")

    cards = [parse_card(raw, i) for i, raw in enumerate(data)]
    ids = [str(c.id) for c in cards]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise KnowledgeBaseError(f"duplicate card ids: {duplicates}")

    load_sec = time.perf_counter() - started
    kb = KnowledgeBase(cards=cards, sha256=file_sha256(path), load_sec=load_sec)
    if not MIN_CARDS <= len(cards) <= MAX_CARDS:
        kb.warnings.append(f"expected {MIN_CARDS}-{MAX_CARDS} cards, found {len(cards)}")
    if not 3 <= len(kb.traps) <= 4:
        kb.warnings.append(f"expected 3-4 trap cards, found {len(kb.traps)}")
    if load_sec > MAX_LOAD_SEC:
        kb.warnings.append(f"slow load: {load_sec:.2f}s (limit {MAX_LOAD_SEC}s)")
    kb.warnings.extend(check_hash(path, kb.sha256))
    return kb


def check_hash(path: Path, actual: Optional[str] = None) -> List[str]:
    """Compare the base hash with ``<path>.sha256`` if that file exists.

    The reference file is created once, right after the teacher's base is
    copied into the repo (see README). Returns a list of warnings.
    """
    ref_file = Path(str(path) + ".sha256")
    if not ref_file.is_file():
        return [f"no reference hash file {ref_file.name}: integrity not verified"]
    expected = ref_file.read_text(encoding="utf-8").split()[0].lower()
    actual = actual or file_sha256(path)
    if expected != actual:
        return [f"HASH MISMATCH: {Path(path).name} was modified (expected {expected[:12]}…, got {actual[:12]}…)"]
    return []
