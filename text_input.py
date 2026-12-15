"""Text input parsing and duplicate grouping (prototype FR-03).

Used by the day-6 end-to-end pipeline: read ``.txt`` lists with one item per
line, normalize names and group exact duplicates without a neural network.
Lines starting with ``#`` and blank lines are ignored.
"""
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def normalize_text(text: str) -> str:
    """Нормализация названия вещи: нижний регистр, удаление спецсимволов."""
    text = text.strip().lower()
    # Удаляем лишние пробелы и знаки препинания по краям
    text = re.sub(r"^[^\w\s]+|[^\w\s]+$", "", text)
    # Заменяем множественные пробелы на один
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def group_items(items: Iterable[str]) -> Dict[str, List[int]]:
    """Group all items by normalized name, including unique ones."""
    normalized_map: Dict[str, List[int]] = {}
    for idx, item in enumerate(items):
        norm_item = normalize_text(str(item))
        if not norm_item:
            continue
        normalized_map.setdefault(norm_item, []).append(idx)
    return normalized_map


def group_duplicates(items: Iterable[str]) -> Dict[str, List[int]]:
    """
    Группирует одинаковые вещи по индексам их появления в списке.
    Возвращает словарь: нормализованное название -> список индексов дублей.
    В результат попадают только группы, где есть повторения.
    """
    return {name: positions for name, positions in group_items(items).items() if len(positions) > 1}


def read_items_file(path: Path) -> List[str]:
    """Read one text list: one item per line, ``#`` comments ignored."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    items: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        items.append(stripped)
    return items


def find_text_files(input_dir: Path) -> List[Path]:
    """Return ``.txt`` files in ``input_dir`` sorted by filename."""
    directory = Path(input_dir)
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".txt"
    )


def read_items_from_directory(input_dir: Path) -> Tuple[List[str], List[Path]]:
    """Read and concatenate all text lists from ``input_dir``.

    Returns ``(items, files)`` preserving file order and line order.
    """
    files = find_text_files(input_dir)
    items: List[str] = []
    for path in files:
        items.extend(read_items_file(path))
    return items, files


# Пример использования для проверки (можно удалить в итоговом коде)
if __name__ == "__main__":
    test_list = [
        "Старый синий свитер",
        "старый свитер синий ",
        "Кружка белая",
        "Белая кружка",
        "Книга по Python"
    ]
    print("Входной список:", test_list)
    dup_groups = group_duplicates(test_list)
    print("Найденные дубликаты:")
    for name, indices in dup_groups.items():
        print(f"  '{name}' встречается на позициях: {indices}")
