"""Тесты распознавания фото через GigaChat и протокола ai_log (FR-02).

Все вызовы GigaChat замоканы: сеть и настоящий токен не нужны.
Запуск: python -m unittest discover -s tests -v
"""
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
import photo_recognition as pr  # noqa: E402
from ai_log import append_ai_log  # noqa: E402
from config_manager import ConfigManager  # noqa: E402


def make_config(tmp: Path, **overrides) -> ConfigManager:
    data = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    data.update(overrides)
    path = tmp / "config.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return ConfigManager(str(path))


def make_photo(tmp: Path, name: str = "photo.png") -> Path:
    path = tmp / name
    path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    return path


def model_json(**overrides) -> str:
    data = {
        "item": "отвёртка",
        "quantity": "один",
        "label_text": None,
        "category": "tools",
        "confidence": 0.92,
        "question": None,
    }
    data.update(overrides)
    return json.dumps(data, ensure_ascii=False)


class FakeClient:
    def __init__(self, content=None, upload_error=None, chat_error=None):
        self.content = content
        self.upload_error = upload_error
        self.chat_error = chat_error
        self.uploaded = []
        self.chats = []
        self.deleted = []

    def upload_file(self, file, purpose="general"):
        if self.upload_error:
            raise self.upload_error
        self.uploaded.append((file[0], file[2], purpose))
        return SimpleNamespace(id_="file-123")

    def chat(self, payload):
        if self.chat_error:
            raise self.chat_error
        self.chats.append(payload)
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    def delete_file(self, file_id):
        self.deleted.append(file_id)
        return SimpleNamespace(deleted=True)


class HelperTest(unittest.TestCase):
    def test_load_env_file_does_not_override_existing(self):
        with tempfile.TemporaryDirectory() as d:
            env_path = Path(d) / ".env"
            env_path.write_text(
                "# comment\nexport FOO=bar\nQUOTED='hello world'\nEMPTY=\nNO_EQUALS\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"QUOTED": "keep"}, clear=False):
                os.environ.pop("FOO", None)
                os.environ.pop("EMPTY", None)
                loaded = pr.load_env_file(env_path)
                self.assertEqual(loaded, env_path)
                self.assertEqual(os.environ.get("FOO"), "bar")
                self.assertEqual(os.environ.get("QUOTED"), "keep")
                self.assertEqual(os.environ.get("EMPTY"), "")
        os.environ.pop("FOO", None)
        os.environ.pop("EMPTY", None)

    def test_load_env_file_missing_is_ignored(self):
        self.assertIsNone(pr.load_env_file(Path("/no/such/.env")))

    def test_find_photos_filters_and_sorts(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            make_photo(tmp, "b.PNG")
            make_photo(tmp, "a.jpg")
            make_photo(tmp, "notes.txt")
            make_photo(tmp, ".hidden.png")
            self.assertEqual([p.name for p in pr.find_photos(tmp)], ["a.jpg", "b.PNG"])

    def test_schema_and_prompt_use_config(self):
        schema = pr.build_photo_schema(("clothes", "tools"))
        self.assertEqual(
            set(schema["properties"]["category"]["enum"]),
            {"clothes", "tools", "unknown"},
        )
        prompt = pr.build_photo_prompt(0.75, ("clothes", "tools"))
        self.assertIn("0.75", prompt)
        self.assertIn("clothes", prompt)
        self.assertIn("unknown", prompt)

    def test_parse_model_response_variants(self):
        parsed = pr.parse_model_response(model_json(), ("clothes", "tools"))
        self.assertEqual(parsed["item"], "отвёртка")
        self.assertEqual(parsed["confidence"], 0.92)
        fenced = "```json\n" + model_json(category="strange", item="  ") + "\n```"
        parsed2 = pr.parse_model_response(fenced, ("clothes", "tools"))
        self.assertIsNone(parsed2["item"])
        self.assertEqual(parsed2["category"], "unknown")

    def test_parse_model_response_quantity_scale(self):
        for value in pr.QUANTITY_VALUES:
            parsed = pr.parse_model_response(model_json(quantity=value), ("tools",))
            self.assertEqual(parsed["quantity"], value)

    def test_parse_model_response_rejects_bad_answers(self):
        with self.assertRaises(ValueError):
            pr.parse_model_response("not json", ("tools",))
        with self.assertRaises(ValueError):
            pr.parse_model_response(json.dumps({"item": "x"}), ("tools",))
        with self.assertRaises(ValueError):
            pr.parse_model_response(model_json(confidence=1.5), ("tools",))
        with self.assertRaises(ValueError):
            pr.parse_model_response(model_json(quantity="5"), ("tools",))
        with self.assertRaises(ValueError):
            pr.parse_model_response(model_json(quantity=1), ("tools",))

    def test_run_with_timeout(self):
        self.assertEqual(pr.run_with_timeout(lambda: 42, 1), 42)
        import time
        with self.assertRaises(TimeoutError):
            pr.run_with_timeout(lambda: time.sleep(0.3), 0.02)
        with self.assertRaises(ValueError):
            pr.run_with_timeout(lambda: (_ for _ in ()).throw(ValueError("boom")), 1)


class PhotoRecognizerTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.photo = make_photo(self.tmp, "photo_1.png")
        self.log = self.tmp / "output" / "ai_log.jsonl"
        self.config = make_config(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def read_log(self):
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    def test_success_logs_source_and_confidence(self):
        client = FakeClient(content=model_json())
        rec = pr.PhotoRecognizer(self.config, log_path=self.log, client=client)
        result = rec.recognize_photo(self.photo)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["source"], "ai")
        self.assertAlmostEqual(result["confidence"], 0.92)
        self.assertEqual(result["item"], "отвёртка")
        self.assertEqual(result["quantity"], "один")
        self.assertEqual(client.uploaded, [("photo_1.png", "image/png", "general")])
        self.assertEqual(client.deleted, ["file-123"])
        payload = client.chats[0]
        self.assertEqual(payload.model, "GigaChat-2-Max")
        self.assertEqual(payload.temperature, 0.0)
        self.assertEqual(payload.messages[0].attachments, ["file-123"])
        records = self.read_log()
        self.assertEqual(len(records), 1)
        for key in ("timestamp", "kind", "file", "model", "source", "confidence", "status"):
            self.assertIn(key, records[0])
        self.assertEqual(records[0]["file"], "photo_1.png")

    def test_low_confidence_asks_question(self):
        client = FakeClient(content=model_json(confidence=0.41, question=None))
        rec = pr.PhotoRecognizer(self.config, log_path=self.log, client=client)
        result = rec.recognize_photo(self.photo)
        self.assertEqual(result["status"], "needs_clarification")
        self.assertEqual(result["source"], "ai")
        self.assertAlmostEqual(result["confidence"], 0.41)
        self.assertTrue(result["question"])
        self.assertEqual(self.read_log()[0]["status"], "needs_clarification")

    def test_null_item_asks_question_even_with_high_confidence(self):
        client = FakeClient(content=model_json(item=None, confidence=0.99))
        rec = pr.PhotoRecognizer(self.config, log_path=self.log, client=client)
        result = rec.recognize_photo(self.photo)
        self.assertEqual(result["status"], "needs_clarification")
        self.assertTrue(result["question"])

    def test_api_error_is_logged_and_does_not_crash(self):
        client = FakeClient(upload_error=RuntimeError("API is down"))
        rec = pr.PhotoRecognizer(self.config, log_path=self.log, client=client)
        result = rec.recognize_photo(self.photo)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["source"], "error")
        self.assertEqual(result["confidence"], 0.0)
        self.assertIn("API is down", result["error"])
        self.assertEqual(len(self.read_log()), 1)

    def test_bad_model_json_is_logged_as_error(self):
        client = FakeClient(content="не JSON")
        rec = pr.PhotoRecognizer(self.config, log_path=self.log, client=client)
        result = rec.recognize_photo(self.photo)
        self.assertEqual(result["status"], "error")
        self.assertIn("JSON", result["error"])
        self.assertEqual(client.deleted, ["file-123"])

    def test_timeout_is_logged(self):
        client = FakeClient(content=model_json())
        rec = pr.PhotoRecognizer(self.config, log_path=self.log, client=client)
        with mock.patch.object(pr, "run_with_timeout", side_effect=TimeoutError("timeout")):
            result = rec.recognize_photo(self.photo)
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["source"], "timeout")
        self.assertEqual(result["confidence"], 0.0)
        self.assertEqual(self.read_log()[0]["status"], "timeout")

    def test_missing_credentials_is_graceful(self):
        rec = pr.PhotoRecognizer(self.config, log_path=self.log)
        empty_env = {"PATH": os.environ.get("PATH", "")}
        with mock.patch.dict(os.environ, empty_env, clear=True):
            self.assertIsNotNone(rec.unavailable_reason())
            result = rec.recognize_photo(self.photo)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["source"], "error")
        self.assertEqual(result["confidence"], 0.0)
        self.assertEqual(len(self.read_log()), 1)

    def test_gigachat_token_env_enables_recognition(self):
        rec = pr.PhotoRecognizer(self.config, log_path=self.log)
        with mock.patch.dict(os.environ, {"GIGACHAT_TOKEN": "test-key"}, clear=True):
            self.assertIsNone(rec.unavailable_reason())

    def test_gigachat_token_is_passed_as_credentials(self):
        rec = pr.PhotoRecognizer(self.config, log_path=self.log)
        with mock.patch.dict(os.environ, {"GIGACHAT_TOKEN": "test-key"}, clear=True):
            with mock.patch("gigachat.GigaChat") as giga_cls:
                rec._get_client()
        giga_cls.assert_called_once()
        self.assertEqual(giga_cls.call_args.kwargs["credentials"], "test-key")

    def test_log_is_append_only_and_records_have_required_fields(self):
        client = FakeClient(content=model_json())
        rec = pr.PhotoRecognizer(self.config, log_path=self.log, client=client)
        rec.recognize_photo(self.photo)
        rec.recognize_photo(self.photo)
        records = self.read_log()
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertIn("source", record)
            self.assertIn("confidence", record)
        append_ai_log({"kind": "test", "source": "base", "confidence": 1.0}, self.log)
        self.assertEqual(len(self.read_log()), 3)

    def test_recognize_directory_processes_all_photos(self):
        make_photo(self.tmp, "photo_2.jpg")
        (self.tmp / "list.txt").write_text("отвёртка\n", encoding="utf-8")
        client = FakeClient(content=model_json())
        rec = pr.PhotoRecognizer(self.config, log_path=self.log, client=client)
        results = rec.recognize_directory(self.tmp)
        self.assertEqual([r["file"] for r in results], ["photo_1.png", "photo_2.jpg"])
        self.assertEqual(len(self.read_log()), 2)


if __name__ == "__main__":
    unittest.main()
