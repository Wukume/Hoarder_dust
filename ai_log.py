"""Append-only JSONL protocol for AI calls and knowledge-base matches.

Every record contains at least ``kind``, ``source`` and ``confidence`` so the
log can be audited: photo recognition uses ``source`` in
``{ai, error, timeout}`` and base matching uses ``{base, unknown_fallback}``.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

DEFAULT_LOG_PATH = Path("output") / "ai_log.jsonl"


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format with ``Z``."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def append_ai_log(record: Dict[str, Any], log_path: Path = DEFAULT_LOG_PATH) -> None:
    """Append one JSON record as a single line to ``log_path``.

    The parent directory is created automatically. Existing log lines are
    preserved (append-only protocol between runs).
    """
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, sort_keys=False)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
