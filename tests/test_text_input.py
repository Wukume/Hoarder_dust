"""Tests for text list parsing and duplicate grouping (FR-03 integration)."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from text_input import (  # noqa: E402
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
        self.assertEqual(list(groups), ["отвёртка", "кружка белая", "белая кружка"])
        self.assertEqual(groups["отвёртка"], [0, 1])
        self.assertEqual(group_duplicates(items), {"отвёртка": [0, 1]})

    def test_test_input_list_has_expected_groups(self):
        items = read_items_file(ROOT / "test_input" / "list.txt")
        self.assertEqual(len(items), 11)
        groups = group_items(items)
        self.assertEqual(len(groups), 8)
        duplicates = group_duplicates(items)
        self.assertEqual(set(duplicates), {"отвёртка", "стеклянная банка", "старая футболка"})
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


if __name__ == "__main__":
    unittest.main()
