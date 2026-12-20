"""Разбор текстового ввода и группировка дублей (FR-03).

Используется в сквозном пайплайне дня 6: читает списки ``.txt`` (по одному
предмету на строку), нормализует названия и группирует дубли кодом, без
нейросети. Строки, начинающиеся с ``#``, и пустые строки игнорируются.
Дубли определяются по каноническому ключу: регистр, пунктуация и порядок
слов не важны, буква ``ё`` сохраняется.
"""
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

TEXT_FILE_SUFFIX = ".txt"
_KEY_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+")


def normalize_text(text: str) -> str:
    """Нормализовать название: нижний регистр, обрезка пунктуации по краям и лишних пробелов."""
    text = text.strip().lower()
    # Удаляем лишние пробелы и знаки препинания по краям
    text = re.sub(r"^[^\w\s]+|[^\w\s]+$", "", text)
    # Заменяем множественные пробелы на один
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def canonical_key(text: str) -> str:
    """Канонический ключ названия: слова в нижнем регистре, отсортированные по алфавиту.

    Порядок слов, регистр, пунктуация и лишние пробелы не влияют на ключ;
    буква ``ё`` сохраняется как есть.
    """
    tokens = _KEY_TOKEN_RE.findall(str(text).lower())
    return " ".join(sorted(tokens))


def group_items(items: Iterable[str]) -> Dict[str, List[int]]:
    """Сгруппировать все вещи по каноническому ключу, включая уникальные."""
    grouped: Dict[str, List[int]] = {}
    for idx, item in enumerate(items):
        key = canonical_key(str(item))
        if not key:
            continue
        grouped.setdefault(key, []).append(idx)
    return grouped


def group_duplicates(items: Iterable[str]) -> Dict[str, List[int]]:
    """
    Группирует одинаковые вещи по индексам их появления в списке.
    Возвращает словарь: канонический ключ -> список индексов дублей.
    В результат попадают только группы, где есть повторения.
    """
    return {key: positions for key, positions in group_items(items).items() if len(positions) > 1}


def read_items_file(path: Path) -> List[str]:
    """Прочитать один текстовый список: по предмету на строку, строки ``#`` игнорируются."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    items: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        items.append(stripped)
    return items


def find_text_files(input_dir: Path) -> List[Path]:
    """Вернуть файлы ``.txt`` из ``input_dir``, отсортированные по имени."""
    directory = Path(input_dir)
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == TEXT_FILE_SUFFIX
    )


def read_items_from_directory(input_dir: Path) -> Tuple[List[str], List[Path]]:
    """Прочитать и объединить все текстовые списки из ``input_dir``.

    Возвращает ``(items, files)`` с сохранением порядка файлов и строк.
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
