"""Классификация текстовых вещей по категориям через GigaChat-2-Max (FR-03).

Нейросеть получает пронумерованный список вещей и относит каждую к одному
из разделов ``config.json``. Ответ привязан к номерам вещей, поэтому модель
не может подменить название. Без доступной модели классификатор не падает
и возвращает пустой словарь — вызывающий код берёт раздел найденной
карточки базы или категорию «other».
"""
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from ai_log import DEFAULT_LOG_PATH, append_ai_log, utc_now_iso
from config_manager import ConfigManager
from photo_recognition import (
    CATEGORY_HINTS,
    SOURCE_AI,
    SOURCE_ERROR,
    SOURCE_TIMEOUT,
    STATUS_ERROR,
    STATUS_OK,
    STATUS_TIMEOUT,
    build_gigachat_client,
    credentials_available,
    extract_json_object,
    run_with_timeout,
)

KIND_TEXT_CATEGORIES = "text_categories"
CATEGORY_UNAVAILABLE_MESSAGE = "нет учётных данных GigaChat (GIGACHAT_TOKEN)"


def build_category_schema(categories: Iterable[str], count: int) -> Dict[str, Any]:
    """Собрать строгую JSON-схему ответа для классификации ``count`` вещей.

    Ключи схемы — номера вещей «1»..«count», значения — раздел из конфигурации.
    """
    allowed = sorted(set(categories))
    properties = {
        str(index): {"type": "string", "enum": allowed}
        for index in range(1, count + 1)
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def build_category_prompt(categories: Iterable[str], items: List[str]) -> str:
    """Сформировать промпт классификации пронумерованных вещей по разделам."""
    category_lines = []
    for name in categories:
        hint = CATEGORY_HINTS.get(name, "")
        category_lines.append(f"  - {name} — {hint}" if hint else f"  - {name}")
    categories_text = "\n".join(category_lines)
    numbered_items = "\n".join(f"{index}. {item}" for index, item in enumerate(items, 1))
    return (
        "Ты — модуль классификации вещей для учебного проекта «ИИ-барахольщик».\n"
        "Определи категорию каждой вещи из пронумерованного списка. Допустимые категории:\n"
        f"{categories_text}\n"
        "Верни строго JSON-объект по схеме: ключи — номера вещей (\"1\"..\""
        f"{len(items)}\"), значения — выбранная категория. "
        "Ничего не добавляй и не пропускай.\n"
        f"Список вещей:\n{numbered_items}"
    )


def parse_category_response(content: Any, count: int, categories: Iterable[str]) -> List[str]:
    """Разобрать и проверить ответ модели; вернуть список категорий по порядку вещей."""
    allowed = set(categories)
    raw = extract_json_object(content)
    expected_keys = {str(index) for index in range(1, count + 1)}
    missing = sorted(expected_keys - set(raw))
    if missing:
        raise ValueError(f"в ответе модели нет категорий для номеров: {missing}")
    extra = sorted(set(raw) - expected_keys)
    if extra:
        raise ValueError(f"лишние ключи в ответе модели: {extra}")
    result: List[str] = []
    for index in range(1, count + 1):
        category = raw[str(index)]
        if category not in allowed:
            raise ValueError(f"недопустимая категория для номера {index}: {category!r}")
        result.append(category)
    return result


class TextCategoryClassifier:
    """Классификация текстовых вещей через GigaChat-2-Max с записью вызова в журнал."""

    def __init__(
        self,
        config: ConfigManager,
        log_path: Path = DEFAULT_LOG_PATH,
        client: Any = None,
    ):
        self.config = config
        self.log_path = Path(log_path)
        self.model = config.get_model()
        self._client = client

    def unavailable_reason(self) -> Optional[str]:
        """Вернуть причину недоступности модели или ``None``, если классификация возможна."""
        if not self.config.is_ai_enabled() or not self.model:
            return "модель не настроена (ai_model пуст)"
        if self._client is not None:
            return None
        if not credentials_available():
            return CATEGORY_UNAVAILABLE_MESSAGE
        return None

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = build_gigachat_client(self.config)
        return self._client

    def _log(self, record: Dict[str, Any]) -> None:
        try:
            append_ai_log(record, self.log_path)
        except OSError as exc:
            print(f"Предупреждение: не удалось записать ai_log.jsonl: {exc}")

    def _call_gigachat(self, items: List[str]) -> Dict[str, str]:
        """Отправить список вещей в GigaChat и разобрать JSON-ответ."""
        from gigachat.models import Chat, Messages, MessagesRole
        from gigachat.models.response_format import JsonSchemaResponseFormat

        client = self._get_client()
        categories = self.config.get_sections()
        payload = Chat(
            messages=[
                Messages(
                    role=MessagesRole.USER,
                    content=build_category_prompt(categories, items),
                )
            ],
            model=self.model,
            temperature=self.config.get_temperature(),
            response_format=JsonSchemaResponseFormat(
                schema=build_category_schema(categories, len(items))
            ),
        )
        response = client.chat(payload)
        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise ValueError("неожиданный формат ответа GigaChat") from exc
        predicted = parse_category_response(content, len(items), categories)
        return dict(zip(items, predicted))

    def classify(self, items: List[str]) -> Dict[str, str]:
        """Вернуть категории вещей; при недоступности модели или ошибке — пустой словарь."""
        unique = [item for item in dict.fromkeys(items) if item]
        if not unique:
            return {}
        if self.unavailable_reason() is not None:
            return {}
        timeout = self.config.get_timeout()
        record: Dict[str, Any] = {
            "timestamp": utc_now_iso(),
            "kind": KIND_TEXT_CATEGORIES,
            "model": self.model or None,
            "source": SOURCE_ERROR,
            "confidence": 0.0,
            "status": STATUS_ERROR,
            "items": unique,
            "categories": None,
            "error": None,
        }
        try:
            parsed = run_with_timeout(lambda: self._call_gigachat(unique), timeout)
        except TimeoutError:
            record.update({
                "source": SOURCE_TIMEOUT,
                "status": STATUS_TIMEOUT,
                "error": f"превышен таймаут {timeout} с",
            })
            self._log(record)
            return {}
        except Exception as exc:  # ошибки API не должны ронять пайплайн
            record.update({
                "source": SOURCE_ERROR,
                "status": STATUS_ERROR,
                "error": str(exc) or type(exc).__name__,
            })
            self._log(record)
            return {}
        record.update({
            "source": SOURCE_AI,
            "status": STATUS_OK,
            "confidence": 1.0,
            "categories": parsed,
        })
        self._log(record)
        return parsed

    def close(self) -> None:
        """Закрыть клиент, если он поддерживает метод ``close()``."""
        if self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception:
                pass
