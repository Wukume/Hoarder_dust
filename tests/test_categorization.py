"""Тесты классификации текстовых вещей через GigaChat (FR-03)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import categorization as cat  # noqa: E402
from config_manager import ConfigManager  # noqa: E402


def make_config(tmp: Path, **overrides) -> ConfigManager:
    data = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    data.update(overrides)
    path = tmp / "config.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return ConfigManager(str(path))


class FakeClient:
    def __init__(self, content=None, chat_error=None):
        self.content = content
        self.chat_error = chat_error
        self.chats = []

    def chat(self, payload):
        if self.chat_error:
            raise self.chat_error
        self.chats.append(payload)
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def response_json(categories_list) -> str:
    """Собрать ответ модели в формате «номер вещи → категория»."""
    return json.dumps({str(index): category for index, category in enumerate(categories_list, 1)},
                      ensure_ascii=False)


class TextCategoryClassifierTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.log = self.tmp / "output" / "ai_log.jsonl"
        self.config = make_config(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def read_log(self):
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    def test_classify_returns_categories_and_logs_call(self):
        items = ["отвёртка", "стеклянная банка", "непонятная штуковина"]
        mapping = {
            "отвёртка": "tools",
            "стеклянная банка": "kitchen",
            "непонятная штуковина": "other",
        }
        client = FakeClient(content=response_json(["tools", "kitchen", "other"]))
        classifier = cat.TextCategoryClassifier(self.config, log_path=self.log, client=client)
        result = classifier.classify(items)
        self.assertEqual(result, mapping)
        payload = client.chats[0]
        self.assertEqual(payload.model, "GigaChat-2-Max")
        self.assertEqual(payload.temperature, 0.0)
        records = self.read_log()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["kind"], "text_categories")
        self.assertEqual(records[0]["source"], "ai")
        self.assertEqual(records[0]["confidence"], 1.0)
        self.assertEqual(records[0]["categories"], mapping)

    def test_invalid_response_logs_error_and_returns_empty(self):
        client = FakeClient(content="не JSON")
        classifier = cat.TextCategoryClassifier(self.config, log_path=self.log, client=client)
        self.assertEqual(classifier.classify(["отвёртка"]), {})
        records = self.read_log()
        self.assertEqual(records[0]["kind"], "text_categories")
        self.assertEqual(records[0]["source"], "error")
        self.assertEqual(records[0]["confidence"], 0.0)
        self.assertIn("JSON", records[0]["error"])

    def test_unknown_category_is_rejected(self):
        client = FakeClient(content=response_json(["toys"]))
        classifier = cat.TextCategoryClassifier(self.config, log_path=self.log, client=client)
        self.assertEqual(classifier.classify(["отвёртка"]), {})
        self.assertEqual(self.read_log()[0]["source"], "error")

    def test_missing_or_extra_keys_are_rejected(self):
        for payload in ('{"1": "tools"}', '{"1": "tools", "2": "tools", "3": "tools"}', '{"1": "tools", "x": "tools"}'):
            with self.subTest(payload=payload):
                client = FakeClient(content=payload)
                classifier = cat.TextCategoryClassifier(self.config, log_path=self.log, client=client)
                self.assertEqual(classifier.classify(["отвёртка", "банка"]), {})
                self.assertEqual(self.read_log()[-1]["source"], "error")

    def test_no_credentials_returns_empty_without_logging(self):
        classifier = cat.TextCategoryClassifier(self.config, log_path=self.log)
        with mock.patch.dict(os.environ, {"PATH": os.environ.get("PATH", "")}, clear=True):
            self.assertIsNotNone(classifier.unavailable_reason())
            self.assertEqual(classifier.classify(["отвёртка"]), {})
        self.assertFalse(self.log.exists())

    def test_timeout_is_logged(self):
        client = FakeClient(content=response_json(["tools"]))
        classifier = cat.TextCategoryClassifier(self.config, log_path=self.log, client=client)
        with mock.patch.object(cat, "run_with_timeout", side_effect=TimeoutError("timeout")):
            self.assertEqual(classifier.classify(["отвёртка"]), {})
        self.assertEqual(self.read_log()[0]["source"], "timeout")
        self.assertEqual(self.read_log()[0]["confidence"], 0.0)

    def test_gigachat_token_enables_classifier(self):
        classifier = cat.TextCategoryClassifier(self.config, log_path=self.log)
        with mock.patch.dict(os.environ, {"GIGACHAT_TOKEN": "test-key"}, clear=True):
            self.assertIsNone(classifier.unavailable_reason())


if __name__ == "__main__":
    unittest.main()
