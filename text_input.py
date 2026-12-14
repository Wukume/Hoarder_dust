import re
from collections import defaultdict
from typing import List, Dict, Tuple


def normalize_text(text: str) -> str:
    """Нормализация названия вещи: нижний регистр, удаление спецсимволов."""
    text = text.lower()
    # Удаляем лишние пробелы и знаки препинания по краям
    text = re.sub(r"^[^\w\s]+|[^\w\s]+$", "", text)
    # Заменяем множественные пробелы на один
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def group_duplicates(items: List[str]) -> Dict[str, List[int]]:
    """
    Группирует одинаковые вещи по индексам их появления в списке.
    Возвращает словарь: нормализованное название -> список индексов дублей.
    Если вещь уникальна, её индекс будет единственным в списке.
    """
    normalized_map = {}
    for idx, item in enumerate(items):
        norm_item = normalize_text(item)
        if not norm_item:
            continue
        normalized_map.setdefault(norm_item, []).append(idx)
    
    # Оставляем только те группы, где есть дубликаты (длина списка > 1)
    duplicates = {k: v for k, v in normalized_map.items() if len(v) > 1}
    return duplicates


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