"""Тесты загрузчика базы знаний (FR-01). Запуск: python -m unittest discover -s tests -v"""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from knowledge import (  # noqa: E402
    HASH_MISMATCH_PREFIX,
    HASH_SUFFIX,
    MAX_CARDS,
    MAX_TRAPS,
    MIN_CARDS,
    MIN_TRAPS,
    SECTIONS,
    KnowledgeBaseError,
    file_sha256,
    load_knowledge,
)

SAMPLE = Path(__file__).parent / "fixtures" / "knowledge.sample.json"


def write_tmp(content) -> Path:
    """Записать JSON-содержимое во временный файл и вернуть путь к нему."""
    tmp = Path(tempfile.mkdtemp()) / "kb.json"
    tmp.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    return tmp


def make_card(card_id, **overrides):
    """Собрать валидную карточку для тестов с возможностью переопределения полей."""
    card = {
        "id": card_id,
        "section": "other",
        "item": f"вещь {card_id}",
        "tags": ["тег"],
        "use": "применить",
    }
    card.update(overrides)
    return card


def make_cards(count=3, traps=0):
    """Собрать ``count`` карточек; первые ``traps`` штук — ловушки."""
    cards = []
    for index in range(1, count + 1):
        card = make_card(index, section=SECTIONS[(index - 1) % len(SECTIONS)])
        if index <= traps:
            card.update({"use": "", "trap": True})
        cards.append(card)
    return cards


def write_hash_ref(path: Path, content=None) -> Path:
    """Записать эталонный файл хеша рядом с базой (по умолчанию — корректный)."""
    if content is None:
        content = f"{file_sha256(path)}  {path.name}\n"
    ref = Path(str(path) + HASH_SUFFIX)
    if isinstance(content, bytes):
        ref.write_bytes(content)
    else:
        ref.write_text(content, encoding="utf-8")
    return ref


class LoadKnowledgeTest(unittest.TestCase):
    def test_sample_loads(self):
        kb = load_knowledge(SAMPLE)
        self.assertEqual(len(kb.cards), 8)
        self.assertEqual(len(kb.traps), 2)
        self.assertLess(kb.load_sec, 2.0)

    def test_traps_have_no_use(self):
        kb = load_knowledge(SAMPLE)
        self.assertTrue(all(not c.has_use for c in kb.traps))
        self.assertTrue(kb.get(1).has_use)

    def test_missing_file(self):
        with self.assertRaises(KnowledgeBaseError):
            load_knowledge(Path("no/such/file.json"))

    def test_bad_section(self):
        bad = [{"id": 1, "section": "toys", "item": "x", "tags": [], "use": "y"}]
        with self.assertRaises(KnowledgeBaseError):
            load_knowledge(write_tmp(bad))

    def test_trap_with_use_rejected(self):
        bad = [{"id": 1, "section": "other", "item": "x", "tags": [], "use": "y", "trap": True}]
        with self.assertRaises(KnowledgeBaseError):
            load_knowledge(write_tmp(bad))

    def test_duplicate_ids(self):
        card = {"id": 1, "section": "other", "item": "x", "tags": [], "use": "y"}
        with self.assertRaises(KnowledgeBaseError):
            load_knowledge(write_tmp([card, card]))

    def test_hash_mismatch_warns(self):
        path = write_tmp([{"id": 1, "section": "other", "item": "x", "tags": [], "use": "y"}])
        write_hash_ref(path, "0" * 64)
        kb = load_knowledge(path)
        self.assertTrue(any(HASH_MISMATCH_PREFIX in w for w in kb.warnings))

    def test_hundred_cards_load_fast(self):
        path = write_tmp(make_cards(MAX_CARDS, traps=MAX_TRAPS))
        write_hash_ref(path)
        started = time.perf_counter()
        kb = load_knowledge(path)
        elapsed = time.perf_counter() - started
        self.assertEqual(len(kb.cards), MAX_CARDS)
        self.assertEqual(len(kb.traps), MAX_TRAPS)
        self.assertEqual(kb.warnings, [])
        self.assertLess(kb.load_sec, 2.0)
        self.assertLess(elapsed, 2.0)

    def test_dict_cards_format_loads(self):
        kb = load_knowledge(write_tmp({"cards": make_cards(3)}))
        self.assertEqual(len(kb.cards), 3)

    def test_non_trap_empty_use_rejected(self):
        path = write_tmp([make_card(1, use="   ")])
        with self.assertRaises(KnowledgeBaseError):
            load_knowledge(path)

    def test_missing_required_field_rejected(self):
        card = make_card(1)
        del card["tags"]
        with self.assertRaises(KnowledgeBaseError):
            load_knowledge(write_tmp([card]))

    def test_non_dict_card_rejected(self):
        with self.assertRaises(KnowledgeBaseError):
            load_knowledge(write_tmp(["не карточка"]))

    def test_invalid_json_rejected(self):
        path = Path(tempfile.mkdtemp()) / "kb.json"
        path.write_text("{не json", encoding="utf-8")
        with self.assertRaises(KnowledgeBaseError):
            load_knowledge(path)

    def test_not_a_list_root_rejected(self):
        with self.assertRaises(KnowledgeBaseError):
            load_knowledge(write_tmp({"foo": 1}))

    def test_bom_json_loads(self):
        path = Path(tempfile.mkdtemp()) / "kb.json"
        Path(path).write_text(
            json.dumps(make_cards(3), ensure_ascii=False), encoding="utf-8-sig"
        )
        self.assertEqual(len(load_knowledge(path).cards), 3)

    def test_trap_must_be_bool(self):
        for bad_trap in ("false", 1, None):
            with self.subTest(trap=bad_trap):
                with self.assertRaises(KnowledgeBaseError):
                    load_knowledge(write_tmp([make_card(1, trap=bad_trap)]))

    def test_alt_must_be_string_or_none(self):
        with self.assertRaises(KnowledgeBaseError):
            load_knowledge(write_tmp([make_card(1, alt=123)]))
        kb = load_knowledge(write_tmp([make_card(1, alt="  ")]))
        self.assertIsNone(kb.cards[0].alt)

    def test_id_must_be_int_or_nonempty_string(self):
        for bad_id in (None, "", "   ", True, 1.5, []):
            with self.subTest(card_id=bad_id):
                with self.assertRaises(KnowledgeBaseError):
                    load_knowledge(write_tmp([make_card(bad_id)]))
        kb = load_knowledge(write_tmp([make_card("вещь-1")]))
        self.assertEqual(kb.cards[0].id, "вещь-1")

    def test_warnings_for_out_of_range_counts(self):
        kb = load_knowledge(write_tmp([make_card(1)]))
        self.assertTrue(any(f"ожидалось {MIN_CARDS}-{MAX_CARDS} карточек" in w for w in kb.warnings))
        self.assertTrue(any(f"ожидалось {MIN_TRAPS}-{MAX_TRAPS} карточки-ловушки" in w for w in kb.warnings))

    def test_missing_hash_reference_warns(self):
        kb = load_knowledge(write_tmp(make_cards(3)))
        self.assertTrue(any("нет эталонного файла хеша" in w for w in kb.warnings))

    def test_empty_hash_reference_warns(self):
        path = write_tmp(make_cards(3))
        write_hash_ref(path, "")
        kb = load_knowledge(path)
        self.assertTrue(any("эталонный файл хеша" in w and "пуст" in w for w in kb.warnings))

    def test_invalid_hash_reference_warns(self):
        path = write_tmp(make_cards(3))
        write_hash_ref(path, "z" * 64)
        kb = load_knowledge(path)
        self.assertTrue(any("некорректный формат эталонного хеша" in w for w in kb.warnings))

    def test_unreadable_hash_reference_warns(self):
        path = write_tmp(make_cards(3))
        write_hash_ref(path, b"\xff\xfe\x00")
        kb = load_knowledge(path)
        self.assertTrue(any("не удалось прочитать эталонный файл хеша" in w for w in kb.warnings))


if __name__ == "__main__":
    unittest.main()
