"""Configuration loader for the AI-hoarder CLI.

Reads ``config.json`` from the project root, fills in defaults for missing
keys and exposes typed getters used by the text and photo pipelines.
"""
import json
from pathlib import Path
from typing import Any, Dict, Tuple

DEFAULT_SECTIONS = ("clothes", "tools", "kitchen", "other")


class ConfigManager:
    """Thin wrapper around ``config.json`` with safe defaults."""

    def __init__(self, config_path: str = "config.json"):
        self.config_path = Path(config_path)
        self._config: Dict[str, Any] = {}
        self.load_config()

    @staticmethod
    def _defaults() -> Dict[str, Any]:
        return {
            "relevance_threshold": 0.7,
            "tag_weight": 2.0,
            "title_weight": 1.5,
            "body_weight": 1.0,
            "ai_model": "GigaChat-2-Max",
            "ai_temperature": 0.0,
            "timeout_sec": 20,
            "min_confidence": 0.8,
            "sections": list(DEFAULT_SECTIONS),
        }

    def load_config(self) -> None:
        """Load config from JSON or fall back to built-in defaults."""
        self._config = self._defaults()
        try:
            with open(self.config_path, encoding="utf-8") as f:
                user_config = json.load(f)
            if isinstance(user_config, dict):
                self._config.update(user_config)
            else:
                print(
                    f"Файл конфигурации {self.config_path} должен содержать объект JSON. "
                    "Используется конфигурация по умолчанию."
                )
        except FileNotFoundError:
            print(
                f"Файл конфигурации {self.config_path} не найден. "
                "Используется конфигурация по умолчанию."
            )
        except (json.JSONDecodeError, OSError):
            print(
                f"Ошибка чтения JSON в {self.config_path}. "
                "Используется конфигурация по умолчанию."
            )

    def get(self, key: str, default: Any = None) -> Any:
        """Return a raw configuration value."""
        return self._config.get(key, default)

    def is_ai_enabled(self) -> bool:
        """Return True when a non-empty model name is configured."""
        model = self.get("ai_model")
        return bool(isinstance(model, str) and model.strip())

    def get_model(self) -> str:
        """Return the configured model name (empty string if not set)."""
        model = self.get("ai_model", "")
        return model.strip() if isinstance(model, str) else ""

    def get_timeout(self) -> int:
        """Return the per-photo timeout in seconds."""
        try:
            return max(1, int(self.get("timeout_sec", 20)))
        except (TypeError, ValueError):
            return 20

    def get_min_confidence(self) -> float:
        """Return the minimum confidence required to accept a photo result."""
        try:
            value = float(self.get("min_confidence", 0.8))
        except (TypeError, ValueError):
            return 0.8
        return min(1.0, max(0.0, value))

    def get_temperature(self) -> float:
        """Return generation temperature (0.0 by default for reproducibility)."""
        try:
            return float(self.get("ai_temperature", 0.0))
        except (TypeError, ValueError):
            return 0.0

    def get_relevance_threshold(self) -> float:
        """Return the minimum score for a knowledge-base match."""
        try:
            return float(self.get("relevance_threshold", 0.7))
        except (TypeError, ValueError):
            return 0.7

    def get_weights(self) -> Tuple[float, float, float]:
        """Return ``(tag_weight, title_weight, body_weight)``."""
        defaults = (2.0, 1.5, 1.0)
        values = []
        for key, fallback in zip(("tag_weight", "title_weight", "body_weight"), defaults):
            try:
                values.append(max(0.0, float(self.get(key, fallback))))
            except (TypeError, ValueError):
                values.append(fallback)
        return values[0], values[1], values[2]

    def get_sections(self) -> Tuple[str, ...]:
        """Return configured sections as a tuple of strings."""
        sections = self.get("sections", DEFAULT_SECTIONS)
        if isinstance(sections, (list, tuple)) and all(isinstance(s, str) for s in sections):
            return tuple(sections)
        return DEFAULT_SECTIONS
