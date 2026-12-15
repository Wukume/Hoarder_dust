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


if __name__ == "__main__":
    unittest.main()
