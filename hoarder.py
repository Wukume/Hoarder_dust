"""CLI entry point of the "AI-hoarder" project.

Day 2: loads and validates the knowledge base.
Day 5: recognizes photos in the input folder via GigaChat and logs every
attempt to ``output/ai_log.jsonl``.
Day 6: parses text lists, groups duplicates, matches every item against the
knowledge base and prints honest uses or «в моей базе применения нет».
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

from ai_log import DEFAULT_LOG_PATH, append_ai_log, utc_now_iso
from config_manager import ConfigManager
from knowledge import DEFAULT_KB_PATH, KnowledgeBaseError, load_knowledge
from matching import MatchResult, match_item
from photo_recognition import PhotoRecognizer, find_photos, load_env_file
from text_input import group_duplicates, group_items, normalize_text, read_items_from_directory


def build_parser() -> argparse.ArgumentParser:
    """Create the command line argument parser."""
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
    return parser


def print_kb_summary(kb) -> None:
    """Print a short summary of the loaded knowledge base."""
    print(f"База знаний: {len(kb.cards)} карточек, ловушек: {len(kb.traps)}, "
          f"загрузка {kb.load_sec * 1000:.1f} мс, sha256 {kb.sha256[:12]}…")
    for section in ("clothes", "tools", "kitchen", "other"):
        print(f"  {section}: {len(kb.by_section(section))}")
    for warning in kb.warnings:
        print(f"  ! {warning}")


def format_match(result: MatchResult) -> str:
    """Format a matching decision for the console."""
    if result.has_application:
        text = f"можно использовать как «{result.use}» (карточка #{result.card_id})"
        if result.alt:
            text += f"; альтернатива: «{result.alt}»"
        return text
    reason = f" ({result.reason})" if result.reason else ""
    return f"в моей базе применения нет{reason}"


def safe_match_log(item: str, result: MatchResult, origin: str,
                   count: Optional[int] = None, photo_file: Optional[str] = None) -> None:
    """Append one matching decision to the shared AI log."""
    record = {
        "timestamp": utc_now_iso(),
        "kind": "match",
        "origin": origin,
        "item": item,
        "normalized": result.normalized,
        "count": count,
        "photo_file": photo_file,
        "source": result.source,
        "confidence": round(float(result.score), 4),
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
    """Print human-readable photo recognition results."""
    if not results:
        return
    ok = sum(1 for r in results if r["status"] == "ok")
    clarify = sum(1 for r in results if r["status"] == "needs_clarification")
    skipped = len(results) - ok - clarify
    print(f"Фото: найдено {len(results)}, распознано {ok}, требуют уточнения {clarify}, пропущено {skipped}")
    for r in results:
        status = r["status"]
        if status == "ok":
            details = f"Фото {r['file']}: {r['item']} × {r['quantity']}"
            if r.get("label_text"):
                details += f", этикетка: «{r['label_text']}»"
            details += f" — категория {r['category']}, уверенность {r['confidence']:.2f}"
            print(details)
            if matches and r["file"] in matches:
                print(f"    применение: {format_match(matches[r['file']])}")
        elif status == "needs_clarification":
            confidence = r["confidence"] if r["confidence"] is not None else 0.0
            print(f"Фото {r['file']}: {r['question']} "
                  f"(уверенность {confidence:.2f} ниже порога {threshold:.2f})")
        else:
            print(f"Фото {r['file']}: пропущено — {r['error']}")


def process_text(input_dir: Path, kb, config: ConfigManager) -> tuple:
    """Parse text lists, group duplicates and print base uses."""
    items, files = read_items_from_directory(input_dir)
    if not files:
        return 0, 0, 0
    groups = group_items(items)
    duplicates = group_duplicates(items)
    first_spelling: Dict[str, str] = {}
    for item in items:
        norm = normalize_text(item)
        if norm and norm not in first_spelling:
            first_spelling[norm] = item.strip()

    file_names = ", ".join(p.name for p in files)
    print(f"Текстовый разбор: файлов {len(files)} ({file_names}), строк {len(items)}, "
          f"уникальных {len(groups)}, групп дублей {len(duplicates)}")

    if duplicates:
        print("Дубликаты:")
        for norm, positions in duplicates.items():
            display = first_spelling.get(norm, norm)
            shown = ", ".join(str(pos + 1) for pos in positions)
            print(f"  «{display}» — {len(positions)} шт. (позиции {shown})")

    print("Применения по базе:")
    found = unknown = 0
    for norm, positions in groups.items():
        display = first_spelling.get(norm, norm)
        result = match_item(display, kb, config)
        safe_match_log(display, result, origin="text", count=len(positions))
        if result.has_application:
            found += 1
        else:
            unknown += 1
        quantity = f" ×{len(positions)}" if len(positions) > 1 else ""
        print(f"  «{display}»{quantity}: {format_match(result)}")
    print(f"Итого по тексту: найдено применений — {found}, ответов «не знаю» — {unknown}")
    return len(groups), found, unknown


def process_photos(input_dir: Path, kb, config: ConfigManager) -> List[dict]:
    """Recognize photos (if any), match confident items against the base."""
    if not find_photos(input_dir):
        return []
    recognizer = PhotoRecognizer(config)
    try:
        results = recognizer.recognize_directory(input_dir)
    finally:
        recognizer.close()

    matches: Dict[str, MatchResult] = {}
    for result in results:
        if result["status"] == "ok" and result.get("item"):
            match = match_item(result["item"], kb, config)
            matches[result["file"]] = match
            safe_match_log(result["item"], match, origin="photo",
                           count=result.get("quantity"), photo_file=result["file"])
    print_photo_results(results, config.get_min_confidence(), matches)
    if matches:
        found = sum(1 for m in matches.values() if m.has_application)
        print(f"Итого по фото: найдено применений — {found}, "
              f"ответов «не знаю» — {len(matches) - found}")
    return results


def main(argv=None) -> int:
    """Run the application and return a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        kb = load_knowledge(Path(args.kb))
    except KnowledgeBaseError as exc:
        print(f"Ошибка базы знаний: {exc}", file=sys.stderr)
        return 1
    print_kb_summary(kb)
    if args.check_kb:
        return 0

    print(f"Input folder: {args.input}")
    input_dir = Path(args.input)
    if not input_dir.is_dir():
        print(f"Папка ввода не найдена: {args.input}", file=sys.stderr)
        return 1
    load_env_file()
    config = ConfigManager()
    process_text(input_dir, kb, config)
    process_photos(input_dir, kb, config)
    print("Разбор завершён. Это только предложения: система ничего не делает с вещами.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
