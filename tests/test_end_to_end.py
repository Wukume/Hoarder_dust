"""Сквозная проверка №1: текстовый разбор работает без токена модели.

Запуск: python -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import hoarder  # noqa: E402

LIST_ITEMS = [
    "отвёртка", "отвёртка",
    "стеклянная банка", "стеклянная банка",
    "старая футболка", "старая футболка",
    "банка гвоздей",
    "пакет с пакетами",
    "провода без подписи",
    "сломанный будильник",
    "ключ от неизвестного замка",
]


class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.input = self.work / "input"
        self.input.mkdir()
        (self.input / "list.txt").write_text(
            "# тестовый список\n" + "\n".join(LIST_ITEMS) + "\n", encoding="utf-8"
        )
        (self.work / "config.json").write_text(
            (ROOT / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
        )

    def tearDown(self):
        self._tmp.cleanup()

    def run_cli(self, extra_args=None, env=None):
        args = ["--input", str(self.input), "--kb", str(ROOT / "data" / "knowledge.json")]
        args.extend(extra_args or [])
        stdout = io.StringIO()
        old_cwd = os.getcwd()
        try:
            os.chdir(self.work)
            with mock.patch.object(hoarder, "load_env_file", return_value=None):
                with mock.patch.dict(os.environ, env or {"PATH": os.environ.get("PATH", "")}, clear=True):
                    with contextlib.redirect_stdout(stdout):
                        code = hoarder.main(args)
        finally:
            os.chdir(old_cwd)
        return code, stdout.getvalue()

    def read_log(self):
        path = self.work / "output" / "ai_log.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_text_pipeline_without_model(self):
        code, out = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("Текстовый разбор", out)
        self.assertIn("строк 11", out)
        self.assertIn("уникальных 8", out)
        self.assertIn("групп дублей 3", out)
        self.assertIn("«отвёртка» ×2", out)
        self.assertIn("«отвёртка» ×2 [tools]", out)
        self.assertIn("карточка #21", out)
        self.assertIn("карточка #41", out)
        self.assertIn("карточка #1", out)
        self.assertIn("карточка #22", out)
        self.assertIn("карточка #44", out)
        self.assertEqual(out.count("в моей базе применения нет"), 3)
        self.assertIn("Итого по тексту: найдено применений — 5, ответов «не знаю» — 3", out)
        self.assertIn("Разбор завершён", out)
        records = self.read_log()
        self.assertEqual(len(records), 8)
        self.assertTrue(all(r["kind"] == "match" for r in records))
        for record in records:
            self.assertIn("source", record)
            self.assertIn("confidence", record)
        self.assertEqual(sum(1 for r in records if r["source"] == "base"), 5)
        self.assertEqual(sum(1 for r in records if r["source"] == "unknown_fallback"), 3)
        for record in records:
            if record["source"] == "unknown_fallback":
                self.assertIsNone(record["use"])

    def test_photos_are_skipped_without_token_but_text_works(self):
        (self.input / "photo_1.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
        code, out = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("Фото: найдено 1, распознано 0, требуют уточнения 0, пропущено 1", out)
        self.assertIn("пропущено — нет учётных данных GigaChat", out)
        self.assertIn("Итого по тексту: найдено применений — 5, ответов «не знаю» — 3", out)
        self.assertNotIn("Обработка ввода ещё не реализована", out)
        records = self.read_log()
        photo_records = [r for r in records if r["kind"] == "photo"]
        self.assertEqual(len(photo_records), 1)
        self.assertEqual(photo_records[0]["source"], "error")
        self.assertEqual(photo_records[0]["confidence"], 0.0)
        self.assertEqual(sum(1 for r in records if r["kind"] == "match"), 8)

    def test_check_kb_does_not_run_input_pipeline(self):
        code, out = self.run_cli(["--check-kb"])
        self.assertEqual(code, 0)
        self.assertIn("База знаний: 82 карточек", out)
        self.assertNotIn("Папка ввода", out)
        self.assertFalse((self.work / "output" / "ai_log.jsonl").exists())

    def test_missing_input_folder_returns_error(self):
        stdout = io.StringIO()
        old_cwd = os.getcwd()
        try:
            os.chdir(self.work)
            with mock.patch.object(hoarder, "load_env_file", return_value=None):
                with mock.patch.dict(os.environ, {"PATH": os.environ.get("PATH", "")}, clear=True):
                    with contextlib.redirect_stdout(stdout):
                        code = hoarder.main(["--input", str(self.work / "missing"),
                                             "--kb", str(ROOT / "data" / "knowledge.json")])
        finally:
            os.chdir(old_cwd)
        self.assertEqual(code, 1)

    def _clarification_record(self, **overrides):
        record = {
            "timestamp": "2026-12-15T00:00:00Z",
            "kind": "photo",
            "file": "photo_1.png",
            "model": "GigaChat-2-Max",
            "source": "ai",
            "confidence": 0.41,
            "status": "needs_clarification",
            "item": None,
            "quantity": "несколько",
            "label_text": None,
            "category": "unknown",
            "question": "Что изображено на фото?",
            "error": None,
        }
        record.update(overrides)
        return record

    def _run_with_clarification(self, input_value, extra_args=None):
        (self.input / "photo_1.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
        fake_recognizer = mock.Mock()
        fake_recognizer.recognize_directory.return_value = [self._clarification_record()]
        with mock.patch.object(hoarder, "PhotoRecognizer", return_value=fake_recognizer):
            with mock.patch.object(hoarder, "_can_ask_user", return_value=True):
                with mock.patch("builtins.input", return_value=input_value) as ask:
                    code, out = self.run_cli(extra_args)
        return code, out, ask, fake_recognizer

    def test_clarification_answer_is_used_and_logged(self):
        code, out, ask, fake_recognizer = self._run_with_clarification("старая футболка")
        self.assertEqual(code, 0)
        ask.assert_called_once()
        self.assertTrue(fake_recognizer.close.called)
        self.assertIn("уточнено пользователем", out)
        self.assertIn("старая футболка", out)
        self.assertIn("карточка #1", out)
        records = self.read_log()
        clarifications = [r for r in records if r.get("kind") == "photo_clarification"]
        self.assertEqual(len(clarifications), 1)
        self.assertEqual(clarifications[0]["file"], "photo_1.png")
        self.assertEqual(clarifications[0]["question"], "Что изображено на фото?")
        self.assertEqual(clarifications[0]["answer"], "старая футболка")
        self.assertEqual(clarifications[0]["source"], "user")
        self.assertEqual(clarifications[0]["confidence"], 1.0)
        photo_matches = [r for r in records if r.get("kind") == "match" and r.get("origin") == "photo"]
        self.assertEqual(len(photo_matches), 1)
        self.assertEqual(photo_matches[0]["card_id"], 1)
        self.assertEqual(photo_matches[0]["source"], "base")
        self.assertEqual(photo_matches[0]["category"], "clothes")

    def test_clarification_empty_answer_skips_photo(self):
        code, out, ask, _ = self._run_with_clarification("   ")
        self.assertEqual(code, 0)
        ask.assert_called_once()
        self.assertIn("пропущено пользователем", out)
        records = self.read_log()
        self.assertFalse([r for r in records if r.get("kind") == "photo_clarification"])
        self.assertFalse([r for r in records if r.get("kind") == "match" and r.get("origin") == "photo"])

    def test_no_clarify_flag_does_not_prompt(self):
        code, out, ask, _ = self._run_with_clarification("старая футболка", ["--no-clarify"])
        self.assertEqual(code, 0)
        ask.assert_not_called()
        self.assertNotIn("уточнено пользователем", out)
        records = self.read_log()
        self.assertFalse([r for r in records if r.get("kind") == "photo_clarification"])

    def test_model_disabled_in_config_falls_back_to_text(self):
        config_path = self.work / "config.json"
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        cfg["ai_model"] = ""
        config_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
        (self.input / "photo_1.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
        code, out = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("Итого по тексту: найдено применений — 5, ответов «не знаю» — 3", out)
        self.assertIn("пропущено — модель не настроена (ai_model пуст)", out)
        records = self.read_log()
        self.assertEqual(len([r for r in records if r.get("kind") == "match"]), 8)
        self.assertFalse([r for r in records if r.get("kind") == "text_categories"])

    def test_text_categories_from_model_are_printed_and_logged(self):
        predicted = {
            "отвёртка": "tools",
            "стеклянная банка": "kitchen",
            "старая футболка": "clothes",
            "банка гвоздей": "tools",
            "пакет с пакетами": "other",
            "провода без подписи": "other",
            "сломанный будильник": "kitchen",
            "ключ от неизвестного замка": "other",
        }
        fake_classifier = mock.Mock()
        fake_classifier.classify.return_value = predicted
        with mock.patch.object(hoarder, "TextCategoryClassifier", return_value=fake_classifier):
            code, out = self.run_cli()
        self.assertEqual(code, 0)
        fake_classifier.classify.assert_called_once()
        self.assertIn("«сломанный будильник» [kitchen]", out)
        records = self.read_log()
        alarm = [r for r in records if r.get("item") == "сломанный будильник"][0]
        self.assertEqual(alarm["category"], "kitchen")

    def test_check_kb_returns_error_on_hash_mismatch(self):
        kb_path = self.work / "kb_bad_hash.json"
        kb_path.write_text(
            json.dumps([{"id": 1, "section": "other", "item": "x", "tags": [], "use": "y"}],
                       ensure_ascii=False),
            encoding="utf-8",
        )
        Path(str(kb_path) + ".sha256").write_text("0" * 64, encoding="utf-8")
        stdout = io.StringIO()
        old_cwd = os.getcwd()
        try:
            os.chdir(self.work)
            with mock.patch.object(hoarder, "load_env_file", return_value=None):
                with mock.patch.dict(os.environ, {"PATH": os.environ.get("PATH", "")}, clear=True):
                    with contextlib.redirect_stdout(stdout):
                        code = hoarder.main(["--check-kb", "--kb", str(kb_path)])
        finally:
            os.chdir(old_cwd)
        self.assertEqual(code, 1)
        self.assertIn("HASH MISMATCH", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
