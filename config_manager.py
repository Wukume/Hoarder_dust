"""Загрузчик конфигурации CLI «ИИ-барахольщик».

Читает ``config.json`` из корня проекта, подставляет значения по умолчанию
для отсутствующих ключей и предоставляет типизированные геттеры для
текстового и фото-пайплайнов.
"""
import json
from pathlib import Path
from typing import Any, Dict, Tuple

DEFAULT_SECTIONS = ("clothes", "tools", "kitchen", "other")
MIN_TIMEOUT_SEC = 1
MIN_CONFIDENCE = 0.0
MAX_CONFIDENCE = 1.0

# Значения по умолчанию — единый источник для загрузчика и всех геттеров.
DEFAULTS: Dict[str, Any] = {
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


class ConfigManager:
    """Тонкая обёртка над ``config.json`` с безопасными значениями по умолчанию."""

    def __init__(self, config_path: str = "config.json"):
        self.config_path = Path(config_path)
        self._config: Dict[str, Any] = {}
        self.load_config()

    @staticmethod
    def _defaults() -> Dict[str, Any]:
        defaults = dict(DEFAULTS)
        defaults["sections"] = list(DEFAULT_SECTIONS)
        return defaults

    def load_config(self) -> None:
        """Загрузить конфигурацию из JSON или откатиться на встроенные значения."""
        self._config = self._defaults()
        try:
            with open(self.config_path, encoding="utf-8-sig") as f:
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
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            print(
                f"Ошибка чтения JSON в {self.config_path}. "
                "Используется конфигурация по умолчанию."
            )

    def get(self, key: str, default: Any = None) -> Any:
        """Вернуть сырое значение параметра конфигурации."""
        return self._config.get(key, default)

    def is_ai_enabled(self) -> bool:
        """True, если в конфигурации задано непустое имя модели."""
        model = self.get("ai_model", DEFAULTS["ai_model"])
        return bool(isinstance(model, str) and model.strip())

    def get_model(self) -> str:
        """Вернуть имя настроенной модели (пустая строка, если не задана)."""
        model = self.get("ai_model", DEFAULTS["ai_model"])
        return model.strip() if isinstance(model, str) else ""

    def get_timeout(self) -> int:
        """Вернуть таймаут на одно фото в секундах."""
        try:
            return max(MIN_TIMEOUT_SEC, int(self.get("timeout_sec", DEFAULTS["timeout_sec"])))
        except (TypeError, ValueError):
            return int(DEFAULTS["timeout_sec"])

    def get_min_confidence(self) -> float:
        """Вернуть минимальную уверенность для принятия результата фото."""
        try:
            value = float(self.get("min_confidence", DEFAULTS["min_confidence"]))
        except (TypeError, ValueError):
            return float(DEFAULTS["min_confidence"])
        return min(MAX_CONFIDENCE, max(MIN_CONFIDENCE, value))

    def get_temperature(self) -> float:
        """Вернуть температуру генерации (0.0 по умолчанию для воспроизводимости)."""
        try:
            return float(self.get("ai_temperature", DEFAULTS["ai_temperature"]))
        except (TypeError, ValueError):
            return float(DEFAULTS["ai_temperature"])

    def get_relevance_threshold(self) -> float:
        """Вернуть минимальную оценку для совпадения с карточкой базы."""
        try:
            return float(self.get("relevance_threshold", DEFAULTS["relevance_threshold"]))
        except (TypeError, ValueError):
            return float(DEFAULTS["relevance_threshold"])

    def get_weights(self) -> Tuple[float, float, float]:
        """Вернуть ``(tag_weight, title_weight, body_weight)``."""
        values = []
        for key in ("tag_weight", "title_weight", "body_weight"):
            fallback = float(DEFAULTS[key])
            try:
                values.append(max(0.0, float(self.get(key, fallback))))
            except (TypeError, ValueError):
                values.append(fallback)
        return values[0], values[1], values[2]

    def get_sections(self) -> Tuple[str, ...]:
        """Вернуть разделы из конфигурации кортежем строк."""
        sections = self.get("sections", DEFAULTS["sections"])
        if isinstance(sections, (list, tuple)):
            cleaned = tuple(s.strip() for s in sections if isinstance(s, str) and s.strip())
            if cleaned and len(cleaned) == len(sections):
                return cleaned
        return DEFAULT_SECTIONS
