"""Тесты значений по умолчанию config.json и согласованности разделов."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config_manager import ConfigManager  # noqa: E402
from knowledge import SECTIONS  # noqa: E402


class ConfigManagerTest(unittest.TestCase):
    def test_repo_config_uses_gigachat_and_kb_sections(self):
        cfg = ConfigManager(str(ROOT / "config.json"))
        self.assertEqual(cfg.get_model(), "GigaChat-2-Max")
        self.assertEqual(cfg.get_sections(), SECTIONS)
        self.assertEqual(cfg.get_min_confidence(), 0.8)
        self.assertEqual(cfg.get_timeout(), 20)
        self.assertEqual(cfg.get_temperature(), 0.0)
        self.assertEqual(cfg.get_relevance_threshold(), 0.7)
        self.assertEqual(cfg.get_weights(), (2.0, 1.5, 1.0))
        self.assertTrue(cfg.is_ai_enabled())

    def test_missing_and_broken_config_fall_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            missing = ConfigManager(str(Path(d) / "missing.json"))
            self.assertEqual(missing.get_model(), "GigaChat-2-Max")
            self.assertEqual(missing.get_sections(), SECTIONS)
            broken_path = Path(d) / "broken.json"
            broken_path.write_text("{not json", encoding="utf-8")
            broken = ConfigManager(str(broken_path))
            self.assertEqual(broken.get_relevance_threshold(), 0.7)

    def test_custom_thresholds_are_read_without_code_changes(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text(json.dumps({
                "relevance_threshold": 0.55,
                "min_confidence": 2.5,
                "timeout_sec": -3,
                "ai_model": "  ",
                "sections": ["clothes"],
            }), encoding="utf-8")
            cfg = ConfigManager(str(path))
            self.assertEqual(cfg.get_relevance_threshold(), 0.55)
            self.assertEqual(cfg.get_min_confidence(), 1.0)
            self.assertEqual(cfg.get_timeout(), 1)
            self.assertFalse(cfg.is_ai_enabled())
            self.assertEqual(cfg.get_sections(), ("clothes",))

    def test_partial_config_fills_missing_keys_with_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text(json.dumps({"relevance_threshold": 0.5}), encoding="utf-8")
            cfg = ConfigManager(str(path))
            self.assertEqual(cfg.get_relevance_threshold(), 0.5)
            self.assertEqual(cfg.get_model(), "GigaChat-2-Max")
            self.assertEqual(cfg.get_timeout(), 20)
            self.assertEqual(cfg.get_min_confidence(), 0.8)
            self.assertEqual(cfg.get_temperature(), 0.0)
            self.assertEqual(cfg.get_weights(), (2.0, 1.5, 1.0))
            self.assertEqual(cfg.get_sections(), SECTIONS)

    def test_bom_config_is_read(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text(json.dumps({"min_confidence": 0.65}), encoding="utf-8-sig")
            self.assertEqual(ConfigManager(str(path)).get_min_confidence(), 0.65)

    def test_invalid_utf8_config_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_bytes(b"\xff\xfe\x00{")
            cfg = ConfigManager(str(path))
            self.assertEqual(cfg.get_relevance_threshold(), 0.7)
            self.assertEqual(cfg.get_model(), "GigaChat-2-Max")

    def test_non_object_json_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text("[1, 2]", encoding="utf-8")
            cfg = ConfigManager(str(path))
            self.assertEqual(cfg.get_relevance_threshold(), 0.7)
            self.assertEqual(cfg.get_sections(), SECTIONS)

    def test_invalid_numeric_values_fall_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text(json.dumps({
                "relevance_threshold": "abc",
                "tag_weight": "abc",
                "title_weight": -5,
                "body_weight": 0,
                "timeout_sec": "abc",
                "min_confidence": "abc",
                "ai_temperature": "abc",
            }), encoding="utf-8")
            cfg = ConfigManager(str(path))
            self.assertEqual(cfg.get_relevance_threshold(), 0.7)
            self.assertEqual(cfg.get_weights(), (2.0, 0.0, 0.0))
            self.assertEqual(cfg.get_timeout(), 20)
            self.assertEqual(cfg.get_min_confidence(), 0.8)
            self.assertEqual(cfg.get_temperature(), 0.0)

    def test_custom_weights_and_temperature_are_read(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text(json.dumps({
                "tag_weight": 3.0,
                "title_weight": 1.0,
                "body_weight": 0.5,
                "ai_temperature": 0.2,
                "ai_model": " GigaChat-2-Max ",
                "timeout_sec": 15,
            }), encoding="utf-8")
            cfg = ConfigManager(str(path))
            self.assertEqual(cfg.get_weights(), (3.0, 1.0, 0.5))
            self.assertEqual(cfg.get_temperature(), 0.2)
            self.assertEqual(cfg.get_model(), "GigaChat-2-Max")
            self.assertEqual(cfg.get_timeout(), 15)

    def test_empty_or_invalid_sections_fall_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            for bad_sections in ([], ["clothes", 1], ["", "  "], "clothes"):
                with self.subTest(sections=bad_sections):
                    path.write_text(json.dumps({"sections": bad_sections}), encoding="utf-8")
                    self.assertEqual(ConfigManager(str(path)).get_sections(), SECTIONS)

    def test_sections_are_stripped(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text(json.dumps({"sections": [" clothes ", "tools"]}), encoding="utf-8")
            self.assertEqual(ConfigManager(str(path)).get_sections(), ("clothes", "tools"))


if __name__ == "__main__":
    unittest.main()
