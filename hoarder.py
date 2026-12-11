"""CLI entry point of the "AI-hoarder" project.

Day 2: loads and validates the knowledge base. Input processing is added
day by day (text input - day 3, model - day 5, etc.).
"""
import argparse
import sys
from pathlib import Path

from knowledge import DEFAULT_KB_PATH, KnowledgeBaseError, load_knowledge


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
    print("Обработка ввода ещё не реализована.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
