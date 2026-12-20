"""Тесты разбора текстовых списков и группировки дублей (FR-03)."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from text_input import (  # noqa: E402
    canonical_key,
    find_text_files,
    group_duplicates,
    group_items,
    normalize_text,
    read_items_file,
    read_items_from_directory,
)


class TextInputTest(unittest.TestCase):
    def test_normalize_text(self):
        self.assertEqual(normalize_text("  Старый СИНИЙ свитер!! "), "старый синий свитер")
        self.assertEqual(normalize_text("Кружка, белая,"), "кружка, белая")
        self.assertEqual(normalize_text("   "), "")

    def test_group_items_and_duplicates(self):
        items = ["Отвёртка", "отвёртка ", "Кружка белая", "Белая кружка"]
        groups = group_items(items)
        self.assertEqual(list(groups), ["отвёртка", "белая кружка"])
        self.assertEqual(groups["отвёртка"], [0, 1])
        self.assertEqual(groups["белая кружка"], [2, 3])
        self.assertEqual(group_duplicates(items), {"отвёртка": [0, 1], "белая кружка": [2, 3]})

    def test_canonical_key_ignores_word_order_and_punctuation(self):
        self.assertEqual(canonical_key("  Кружка, белая! "), "белая кружка")
        self.assertEqual(canonical_key("Белая кружка"), "белая кружка")
        self.assertEqual(
            group_duplicates(["Старый синий свитер", "старый свитер синий "]),
            {"свитер синий старый": [0, 1]},
        )

    def test_canonical_key_keeps_yo_and_has_no_false_groups(self):
        self.assertIn("ё", canonical_key("Отвёртка"))
        self.assertEqual(canonical_key("Отвёртка"), "отвёртка")
        self.assertEqual(group_duplicates(["Отвёртка", "отвертка"]), {})
        self.assertEqual(group_duplicates(["Кружка белая", "Кружка синяя"]), {})
        self.assertEqual(group_duplicates(["Кружка белая", "Белая тарелка"]), {})

    def test_test_input_list_has_expected_groups(self):
        items = read_items_file(ROOT / "test_input" / "list.txt")
        self.assertEqual(len(items), 11)
        groups = group_items(items)
        self.assertEqual(len(groups), 8)
        duplicates = group_duplicates(items)
        self.assertEqual(set(duplicates), {"отвёртка", "банка стеклянная", "старая футболка"})
        self.assertEqual([len(v) for v in duplicates.values()], [2, 2, 2])

    def test_read_items_ignores_comments_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "list.txt"
            path.write_text("\ufeff# comment\n\nмолоток\n  гвозди  \n# ещё\n", encoding="utf-8")
            self.assertEqual(read_items_file(path), ["молоток", "гвозди"])

    def test_find_text_files_and_directory_reader(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "b.txt").write_text("банка\n", encoding="utf-8")
            (folder / "a.txt").write_text("отвёртка\n", encoding="utf-8")
            (folder / ".hidden.txt").write_text("скрыто\n", encoding="utf-8")
            (folder / "notes.md").write_text("не список\n", encoding="utf-8")
            files = find_text_files(folder)
            self.assertEqual([p.name for p in files], ["a.txt", "b.txt"])
            items, read_files = read_items_from_directory(folder)
            self.assertEqual(items, ["отвёртка", "банка"])
            self.assertEqual(read_files, files)

    def test_group_items_skips_empty_and_punctuation_only(self):
        items = ["", "   ", "!!!", "отвёртка", "Отвёртка"]
        self.assertEqual(group_items(items), {"отвёртка": [3, 4]})
        self.assertEqual(group_duplicates(items), {"отвёртка": [3, 4]})

    def test_duplicates_across_multiple_files(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "b.txt").write_text("Кружка белая\n", encoding="utf-8")
            (folder / "a.txt").write_text("Белая кружка\nотвёртка\n", encoding="utf-8")
            items, files = read_items_from_directory(folder)
            self.assertEqual([p.name for p in files], ["a.txt", "b.txt"])
            self.assertEqual(items, ["Белая кружка", "отвёртка", "Кружка белая"])
            self.assertEqual(group_duplicates(items), {"белая кружка": [0, 2]})

    def test_find_text_files_accepts_uppercase_extension(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "LIST.TXT").write_text("отвёртка\n", encoding="utf-8")
            (folder / "notes.md").write_text("не список\n", encoding="utf-8")
            self.assertEqual([p.name for p in find_text_files(folder)], ["LIST.TXT"])

    def test_canonical_key_handles_numbers_punctuation_and_hyphen(self):
        self.assertEqual(canonical_key("Чайник 2 л"), canonical_key("2 л, чайник!"))
        self.assertEqual(canonical_key("тёмно-синий"), canonical_key("синий тёмно"))

    def test_group_duplicates_does_not_merge_similar_reordered_items(self):
        items = ["Кружка белая", "Белая кружка", "Кружка синяя", "Синяя кружка"]
        self.assertEqual(
            group_duplicates(items),
            {"белая кружка": [0, 1], "кружка синяя": [2, 3]},
        )


if __name__ == "__main__":
    unittest.main()
