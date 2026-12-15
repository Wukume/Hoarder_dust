"""Протокол вызовов нейросети и решений по базе в формате JSONL (append-only).

Каждая запись содержит как минимум ``kind``, ``source`` и ``confidence``,
чтобы журнал можно было проверить: распознавание фото использует ``source``
из ``{ai, user, error, timeout}``, подбор по базе — ``{base, unknown_fallback}``,
а классификация текста — ``ai``, ``error`` или ``timeout``.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

DEFAULT_LOG_PATH = Path("output") / "ai_log.jsonl"


def utc_now_iso() -> str:
    """Вернуть текущую метку времени UTC в формате ISO-8601 с ``Z``."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def append_ai_log(record: Dict[str, Any], log_path: Path = DEFAULT_LOG_PATH) -> None:
    """Дописать одну запись как строку JSONL в ``log_path``.

    Родительская папка создаётся автоматически. Существующие строки журнала
    сохраняются (протокол append-only между запусками).
    """
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=False)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
