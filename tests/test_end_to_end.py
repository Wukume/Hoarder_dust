"""End-to-end check #1: text declutter works without any model token.

Run: python -m unittest discover -s tests -v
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
        self.assertIsNone(photo_records[0]["confidence"])
        self.assertEqual(sum(1 for r in records if r["kind"] == "match"), 8)

    def test_check_kb_does_not_run_input_pipeline(self):
        code, out = self.run_cli(["--check-kb"])
        self.assertEqual(code, 0)
        self.assertIn("База знаний: 82 карточек", out)
        self.assertNotIn("Input folder", out)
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


if __name__ == "__main__":
    unittest.main()
