"""CLI entry point of the "AI-hoarder" project.

Day 2: loads and validates the knowledge base.
Day 5: recognizes photos in the input folder via GigaChat and logs every
attempt to ``output/ai_log.jsonl``; text processing is added on day 6.
"""
import argparse
import sys
from pathlib import Path

from config_manager import ConfigManager
from knowledge import DEFAULT_KB_PATH, KnowledgeBaseError, load_knowledge
from photo_recognition import PhotoRecognizer, find_photos, load_env_file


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


def print_photo_results(results, threshold: float) -> None:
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
        elif status == "needs_clarification":
            confidence = r["confidence"] if r["confidence"] is not None else 0.0
            print(f"Фото {r['file']}: {r['question']} "
                  f"(уверенность {confidence:.2f} ниже порога {threshold:.2f})")
        elif status == "timeout":
            print(f"Фото {r['file']}: пропущено — {r['error']}")
        else:
            print(f"Фото {r['file']}: пропущено — {r['error']}")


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
    load_env_file()
    config = ConfigManager()
    input_dir = Path(args.input)
    if find_photos(input_dir):
        recognizer = PhotoRecognizer(config)
        try:
            results = recognizer.recognize_directory(input_dir)
        finally:
            recognizer.close()
        print_photo_results(results, config.get_min_confidence())
    print("Обработка ввода ещё не реализована.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
