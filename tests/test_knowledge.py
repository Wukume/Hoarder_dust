"""Тесты загрузчика базы знаний (FR-01). Запуск: python -m unittest discover -s tests -v"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from knowledge import (  # noqa: E402
    HASH_MISMATCH_PREFIX,
    HASH_SUFFIX,
    KnowledgeBaseError,
    load_knowledge,
)

SAMPLE = Path(__file__).parent / "fixtures" / "knowledge.sample.json"


def write_tmp(content) -> Path:
    """Записать JSON-содержимое во временный файл и вернуть путь к нему."""
    tmp = Path(tempfile.mkdtemp()) / "kb.json"
    tmp.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    return tmp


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
        Path(str(path) + HASH_SUFFIX).write_text("0" * 64, encoding="utf-8")
        kb = load_knowledge(path)
        self.assertTrue(any(HASH_MISMATCH_PREFIX in w for w in kb.warnings))


if __name__ == "__main__":
    unittest.main()
