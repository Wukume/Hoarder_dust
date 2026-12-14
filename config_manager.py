import json
import os
from pathlib import Path
from typing import Any, Dict


class ConfigManager:
    def __init__(self, config_path: str = "config.json"):
        self.config_path = Path(config_path)
        self._config: Dict[str, Any] = {}
        self.load_config()

    def load_config(self) -> None:
        """Загружает конфиг из файла или создает дефолтный."""
        default_config = {
            "relevance_threshold": 0.7,
            "tag_weight": 2.0,
            "title_weight": 1.5,
            "body_weight": 1.0,
            "ai_model": "",
            "ai_temperature": 0.0,
            "timeout_sec": 20,
            "min_confidence": 0.8,
            "sections": []
        }
        
        try:
            with open(self.config_path, encoding="utf-8") as f:
                user_config = json.load(f)
                self._config = {**default_config, **user_config}
        except FileNotFoundError:
            print(f"Файл конфигурации {self.config_path} не найден. Используется конфигурация по умолчанию.")
            self._config = default_config
        except json.JSONDecodeError:
            print(f"Ошибка чтения JSON в {self.config_path}. Используется конфигурация по умолчанию.")
            self._config = default_config

    def get(self, key: str, default: Any = None) -> Any:
        return self._config.get(key, default)

    def is_ai_enabled(self) -> bool:
        """Проверяет, доступен ли ИИ для работы (модель указана и не пуста)."""
        model = self.get("ai_model")
        return bool(model and model.strip())

    def get_timeout(self) -> int:
        return int(self.get("timeout_sec", 20))

    def get_min_confidence(self) -> float:
        return float(self.get("min_confidence", 0.8))
