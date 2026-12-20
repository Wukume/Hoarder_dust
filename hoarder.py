"""Точка входа CLI проекта «ИИ-барахольщик».

День 2: загружает и проверяет базу знаний.
День 5: распознаёт фото в папке ввода через GigaChat и записывает каждую
попытку в ``output/ai_log.jsonl``.
День 6: разбирает текстовые списки, группирует дубли, подбирает применение
по базе и выводит честные ответы или «в моей базе применения нет».
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

from ai_log import DEFAULT_LOG_PATH, append_ai_log, utc_now_iso
from categorization import TextCategoryClassifier
from config_manager import ConfigManager
from knowledge import DEFAULT_KB_PATH, KnowledgeBaseError, SECTIONS, load_knowledge
from matching import MatchResult, match_item
from photo_recognition import (
    KIND_PHOTO_CLARIFICATION,
    SOURCE_USER,
    STATUS_NEEDS_CLARIFICATION,
    STATUS_OK,
    UNKNOWN_CATEGORY,
    PhotoRecognizer,
    find_photos,
    load_env_file,
)
from text_input import canonical_key, group_duplicates, group_items, read_items_from_directory

KIND_MATCH = "match"
ORIGIN_TEXT = "text"
ORIGIN_PHOTO = "photo"
FALLBACK_CATEGORY = "other"
SCORE_ROUND_DIGITS = 4


def build_parser() -> argparse.ArgumentParser:
    """Создать парсер аргументов командной строки."""
    parser = argparse.ArgumentParser(
        prog="hoarder.py",
        description="ИИ-барахольщик: разбор накопившихся вещей (только предложения, без действий).",
    )
    parser.add_argument("--input", default="./test_input",
                        help="папка с тестовым набором (фото .jpg/.png и текстовый список)")
    parser.add_argument("--kb", default=str(DEFAULT_KB_PATH),
                        help="путь к базе знаний (по умолчанию data/knowledge.json)")
    parser.add_argument("--check-kb", action="store_true",
                        help="только проверить базу знаний и выйти")
    parser.add_argument("--no-clarify", action="store_true",
                        help="не задавать уточняющие вопросы по фото (неинтерактивный режим)")
    return parser


def print_kb_summary(kb) -> None:
    """Вывести краткую сводку по загруженной базе знаний."""
    print(f"База знаний: {len(kb.cards)} карточек, ловушек: {len(kb.traps)}, "
          f"загрузка {kb.load_sec * 1000:.1f} мс, sha256 {kb.sha256[:12]}…")
    for section in SECTIONS:
        print(f"  {section}: {len(kb.by_section(section))}")
    for warning in kb.warnings:
        print(f"  ! {warning}")


def format_match(result: MatchResult) -> str:
    """Отформатировать решение по вещи для вывода в консоль."""
    if result.has_application:
        text = f"можно использовать как «{result.use}» (карточка #{result.card_id})"
        if result.alt:
            text += f"; альтернатива: «{result.alt}»"
        return text
    reason = f" ({result.reason})" if result.reason else ""
    return f"в моей базе применения нет{reason}"


def safe_match_log(item: str, result: MatchResult, origin: str,
                   count: Optional[int] = None, quantity: Optional[str] = None,
                   category: Optional[str] = None,
                   photo_file: Optional[str] = None) -> None:
    """Дописать одно решение по вещи в общий журнал AI-вызовов и подбора."""
    record = {
        "timestamp": utc_now_iso(),
        "kind": KIND_MATCH,
        "origin": origin,
        "item": item,
        "normalized": result.normalized,
        "count": count,
        "quantity": quantity,
        "category": category,
        "photo_file": photo_file,
        "source": result.source,
        "confidence": round(float(result.score), SCORE_ROUND_DIGITS),
        "card_id": result.card_id,
        "use": result.use,
        "alt": result.alt,
        "reason": result.reason,
    }
    try:
        append_ai_log(record, DEFAULT_LOG_PATH)
    except OSError as exc:
        print(f"Предупреждение: не удалось записать ai_log.jsonl: {exc}")


def print_photo_results(results: List[dict], threshold: float,
                        matches: Optional[Dict[str, MatchResult]] = None) -> None:
    """Вывести результаты распознавания фото в понятном для человека виде."""
    if not results:
        return
    ok = sum(1 for r in results if r["status"] == STATUS_OK)
    clarify = sum(1 for r in results if r["status"] == STATUS_NEEDS_CLARIFICATION)
    skipped = len(results) - ok - clarify
    print(f"Фото: найдено {len(results)}, распознано {ok}, требуют уточнения {clarify}, пропущено {skipped}")
    for r in results:
        status = r["status"]
        if status == STATUS_OK:
            if r.get("clarified"):
                details = f"Фото {r['file']}: {r['item']} × {r['quantity']} — уточнено пользователем"
            else:
                details = f"Фото {r['file']}: {r['item']} × {r['quantity']}"
                if r.get("label_text"):
                    details += f", этикетка: «{r['label_text']}»"
                details += f" — категория {r['category']}, уверенность {r['confidence']:.2f}"
            print(details)
            if matches and r["file"] in matches:
                print(f"    применение: {format_match(matches[r['file']])}")
        elif status == STATUS_NEEDS_CLARIFICATION:
            confidence = r["confidence"] if r["confidence"] is not None else 0.0
            print(f"Фото {r['file']}: {r['question']} "
                  f"(уверенность {confidence:.2f} ниже порога {threshold:.2f})")
        else:
            print(f"Фото {r['file']}: пропущено — {r['error']}")


def _can_ask_user() -> bool:
    """Проверить, можно ли задавать уточняющие вопросы в текущем запуске."""
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _resolve_photo_category(match: MatchResult, raw_category: Optional[str]) -> str:
    """Выбрать категорию фото: из ответа модели, иначе из карточки базы или ``other``."""
    if raw_category and raw_category != UNKNOWN_CATEGORY:
        return raw_category
    return match.section or FALLBACK_CATEGORY


def process_text(input_dir: Path, kb, config: ConfigManager) -> tuple:
    """Разобрать текстовые списки, сгруппировать дубли и вывести применения по базе."""
    items, files = read_items_from_directory(input_dir)
    if not files:
        return 0, 0, 0
    groups = group_items(items)
    duplicates = group_duplicates(items)
    first_spelling: Dict[str, str] = {}
    for item in items:
        key = canonical_key(item)
        if key and key not in first_spelling:
            first_spelling[key] = item.strip()

    file_names = ", ".join(p.name for p in files)
    print(f"Текстовый разбор: файлов {len(files)} ({file_names}), строк {len(items)}, "
          f"уникальных {len(groups)}, групп дублей {len(duplicates)}")

    if duplicates:
        print("Дубликаты:")
        for key, positions in duplicates.items():
            display = first_spelling.get(key, key)
            shown = ", ".join(str(pos + 1) for pos in positions)
            print(f"  «{display}» — {len(positions)} шт. (позиции {shown})")

    displays = [first_spelling.get(key, key) for key in groups]
    classifier = TextCategoryClassifier(config)
    try:
        predicted = classifier.classify(displays)
    finally:
        classifier.close()

    print("Применения по базе:")
    found = unknown = 0
    for key, positions in groups.items():
        display = first_spelling.get(key, key)
        result = match_item(display, kb, config)
        category = predicted.get(display) or result.section or FALLBACK_CATEGORY
        safe_match_log(display, result, origin=ORIGIN_TEXT, count=len(positions), category=category)
        if result.has_application:
            found += 1
        else:
            unknown += 1
        quantity = f" ×{len(positions)}" if len(positions) > 1 else ""
        print(f"  «{display}»{quantity} [{category}]: {format_match(result)}")
    print(f"Итого по тексту: найдено применений — {found}, ответов «не знаю» — {unknown}")
    return len(groups), found, unknown


def process_photos(input_dir: Path, kb, config: ConfigManager,
                   allow_clarify: bool = True) -> List[dict]:
    """Распознать фото (если есть) и подобрать применение по базе знаний."""
    if not find_photos(input_dir):
        return []
    recognizer = PhotoRecognizer(config)
    try:
        results = recognizer.recognize_directory(input_dir)
    finally:
        recognizer.close()

    interactive = allow_clarify and _can_ask_user()
    matches: Dict[str, MatchResult] = {}
    for result in results:
        if result["status"] == STATUS_OK and result.get("item"):
            match = match_item(result["item"], kb, config)
            matches[result["file"]] = match
            category = _resolve_photo_category(match, result.get("category"))
            safe_match_log(result["item"], match, origin=ORIGIN_PHOTO,
                           quantity=result.get("quantity"), category=category,
                           photo_file=result["file"])
        elif result["status"] == STATUS_NEEDS_CLARIFICATION and interactive:
            answer = input(f"{result['question']} (Enter — пропустить): ").strip()
            if not answer:
                print(f"Фото {result['file']}: пропущено пользователем.")
                continue
            clarification = {
                "timestamp": utc_now_iso(),
                "kind": KIND_PHOTO_CLARIFICATION,
                "file": result["file"],
                "model": result.get("model"),
                "question": result.get("question"),
                "answer": answer,
                "source": SOURCE_USER,
                "confidence": 1.0,
            }
            try:
                append_ai_log(clarification, DEFAULT_LOG_PATH)
            except OSError as exc:
                print(f"Предупреждение: не удалось записать ai_log.jsonl: {exc}")
            result.update({
                "status": STATUS_OK,
                "item": answer,
                "source": SOURCE_USER,
                "confidence": 1.0,
                "clarified": True,
            })
            match = match_item(answer, kb, config)
            matches[result["file"]] = match
            category = _resolve_photo_category(match, result.get("category"))
            safe_match_log(answer, match, origin=ORIGIN_PHOTO,
                           quantity=result.get("quantity"), category=category,
                           photo_file=result["file"])

    print_photo_results(results, config.get_min_confidence(), matches)
    if matches:
        found = sum(1 for m in matches.values() if m.has_application)
        print(f"Итого по фото: найдено применений — {found}, "
              f"ответов «не знаю» — {len(matches) - found}")
    return results


def main(argv=None) -> int:
    """Запустить приложение и вернуть код выхода процесса."""
    args = build_parser().parse_args(argv)
    try:
        kb = load_knowledge(Path(args.kb))
    except KnowledgeBaseError as exc:
        print(f"Ошибка базы знаний: {exc}", file=sys.stderr)
        return 1
    print_kb_summary(kb)
    if args.check_kb:
        return 1 if kb.warnings else 0

    print(f"Папка ввода: {args.input}")
    input_dir = Path(args.input)
    if not input_dir.is_dir():
        print(f"Папка ввода не найдена: {args.input}", file=sys.stderr)
        return 1
    load_env_file()
    config = ConfigManager()
    process_text(input_dir, kb, config)
    process_photos(input_dir, kb, config, allow_clarify=not args.no_clarify)
    print("Разбор завершён. Это только предложения: система ничего не делает с вещами.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
