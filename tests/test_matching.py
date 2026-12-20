"""Тесты детерминированного подбора по базе знаний (FR-04, день 6)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config_manager import ConfigManager  # noqa: E402
from knowledge import load_knowledge  # noqa: E402
from matching import match_item, normalize_name, tokens_match  # noqa: E402


class MatchingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kb = load_knowledge(ROOT / "data" / "knowledge.json")
        cls.cfg = ConfigManager(str(ROOT / "config.json"))

    def test_known_items_get_expected_cards(self):
        cases = {
            "отвёртка": 21,
            "стеклянная банка": 41,
            "старая футболка": 1,
            "банка гвоздей": 22,
            "пакет с пакетами": 44,
        }
        for item, card_id in cases.items():
            with self.subTest(item=item):
                result = match_item(item, self.kb, self.cfg)
                self.assertEqual(result.source, "base")
                self.assertEqual(result.card_id, card_id)
                self.assertTrue(result.has_application)
                self.assertTrue(result.use)
                self.assertGreaterEqual(result.score, self.cfg.get_relevance_threshold())

    def test_traps_are_honest_unknowns(self):
        for item in ("провода без подписи", "сломанный будильник",
                     "ключ от неизвестного замка", "засохший маркер"):
            with self.subTest(item=item):
                result = match_item(item, self.kb, self.cfg)
                self.assertEqual(result.source, "unknown_fallback")
                self.assertIsNone(result.use)
                self.assertIsNone(result.alt)
                self.assertIn("ловушка", result.reason or "")
                self.assertFalse(result.has_application)

    def test_unknown_item_gets_no_invented_use(self):
        result = match_item("непонятная штуковина", self.kb, self.cfg)
        self.assertEqual(result.source, "unknown_fallback")
        self.assertIsNone(result.use)
        self.assertEqual(result.reason, "нет подходящей карточки")

    def test_threshold_controls_matching(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text(json.dumps({"relevance_threshold": 0.95}), encoding="utf-8")
            strict = ConfigManager(str(path))
            result = match_item("отвёртка", self.kb, strict)
            self.assertEqual(result.source, "unknown_fallback")
            self.assertIsNone(result.use)
            path.write_text(json.dumps({"relevance_threshold": 0.1}), encoding="utf-8")
            loose = ConfigManager(str(path))
            self.assertEqual(match_item("отвёртка", self.kb, loose).source, "base")

    def test_tokens_match_handles_russian_endings(self):
        self.assertTrue(tokens_match("гвозди", "гвоздей"))
        self.assertTrue(tokens_match("банка", "банки"))
        self.assertTrue(tokens_match("отвертка", "отвёртка"))
        self.assertTrue(tokens_match("старая", "старые"))
        self.assertTrue(tokens_match("футболки", "футболка"))
        self.assertTrue(tokens_match("газета", "газеты"))
        self.assertFalse(tokens_match("кот", "кит"))
        self.assertFalse(tokens_match("стол", "стул"))
        self.assertEqual(normalize_name("  Старая Футболка! "), "старая футболка")

    def test_natural_phrases_with_extra_words_find_cards(self):
        cases = {
            "отвертка крестовая": 21,
            "старая газета": 62,
            "футболки старые": 1,
            "старый синий свитер": 4,
            "стеклянная бутылка": 57,
            "пластиковая бутылка": 47,
            "бумажные пакеты": 52,
            "картонные коробки": 61,
            "жестяная коробка": 54,
            "гвозди": 22,
            "гвоздей": 22,
            "полотенца": 7,
            "шарфы": 8,
        }
        for item, card_id in cases.items():
            with self.subTest(item=item):
                result = match_item(item, self.kb, self.cfg)
                self.assertEqual(result.source, "base")
                self.assertEqual(result.card_id, card_id)
                self.assertTrue(result.has_application)

    def test_different_qualifiers_stay_unknown(self):
        for item in ("новая футболка", "новый телефон", "деревянная доска", "непонятная штуковина"):
            with self.subTest(item=item):
                result = match_item(item, self.kb, self.cfg)
                self.assertEqual(result.source, "unknown_fallback")
                self.assertIsNone(result.use)
                self.assertIsNone(result.alt)

    def test_stop_words_only_query_is_unknown(self):
        result = match_item("для", self.kb, self.cfg)
        self.assertEqual(result.source, "unknown_fallback")
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.reason, "пустое название")

    def test_matched_cards_carry_category_section(self):
        self.assertEqual(match_item("отвёртка", self.kb, self.cfg).section, "tools")
        self.assertEqual(match_item("стеклянная банка", self.kb, self.cfg).section, "kitchen")
        self.assertEqual(match_item("старая футболка", self.kb, self.cfg).section, "clothes")
        self.assertIsNone(match_item("непонятная штуковина", self.kb, self.cfg).section)

    def test_photo_like_item_without_card_is_unknown(self):
        for item in ("обувь", "шкаф", "одежда"):
            with self.subTest(item=item):
                result = match_item(item, self.kb, self.cfg)
                self.assertEqual(result.source, "unknown_fallback")
                self.assertIsNone(result.use)


if __name__ == "__main__":
    unittest.main()
