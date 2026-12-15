"""Распознавание фотографий через GigaChat (FR-02).

Распознаватель отправляет каждое фото ``.jpg/.jpeg/.png`` в GigaChat-2-Max,
запрашивает строгий JSON-ответ (item, quantity, label_text, category,
confidence, question), применяет порог ``min_confidence`` и записывает
каждую попытку в ``output/ai_log.jsonl``. Отсутствие учётных данных,
ошибки API и таймауты не роняют программу: фото пропускается с честной
записью в журнале, код возврата 0.
"""
import json
import mimetypes
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from ai_log import DEFAULT_LOG_PATH, append_ai_log, utc_now_iso
from config_manager import ConfigManager

# Поддерживаемые расширения фото и соответствующие MIME-типы (единый источник).
MIME_BY_SUFFIX = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
PHOTO_EXTENSIONS = tuple(MIME_BY_SUFFIX)
UNKNOWN_CATEGORY = "unknown"
CATEGORY_HINTS = {
    "clothes": "одежда, обувь, аксессуары",
    "tools": "инструменты, крепёж",
    "kitchen": "кухня, посуда, продукты",
    "other": "прочее (техника, книги, канцелярия и т.п.)",
    UNKNOWN_CATEGORY: "не удалось уверенно определить",
}

# Имена переменных окружения. Значение токена берётся только из окружения
# (или локального .env), в коде и коммитах токена нет.
ENV_TOKEN = "GIGACHAT_TOKEN"
ENV_CREDENTIALS = "GIGACHAT_CREDENTIALS"
ENV_ACCESS_TOKEN = "GIGACHAT_ACCESS_TOKEN"
ENV_USER = "GIGACHAT_USER"
ENV_PASSWORD = "GIGACHAT_PASSWORD"
ENV_SCOPE = "GIGACHAT_SCOPE"
ENV_CA_BUNDLE = "GIGACHAT_CA_BUNDLE_FILE"
ENV_FILE_NAME = ".env"

# Поля ответа модели — единый список для схемы, парсера и записи журнала.
RESPONSE_FIELDS = ("item", "quantity", "label_text", "category", "confidence", "question")

# Шкала приблизительного количества по ТЗ (FR-02).
QUANTITY_ONE = "один"
QUANTITY_SEVERAL = "несколько"
QUANTITY_MANY = "много"
QUANTITY_UNKNOWN = "трудно назвать определенное количество"
QUANTITY_VALUES = (QUANTITY_ONE, QUANTITY_SEVERAL, QUANTITY_MANY, QUANTITY_UNKNOWN)

# Статусы, источники и виды записей журнала.
STATUS_OK = "ok"
STATUS_NEEDS_CLARIFICATION = "needs_clarification"
STATUS_ERROR = "error"
STATUS_TIMEOUT = "timeout"
SOURCE_AI = "ai"
SOURCE_USER = "user"
SOURCE_ERROR = "error"
SOURCE_TIMEOUT = "timeout"
KIND_PHOTO = "photo"
KIND_PHOTO_CLARIFICATION = "photo_clarification"

# Запасной текст уточняющего вопроса, если модель не предложила свой.
FALLBACK_QUESTION = "Уточните, пожалуйста, что изображено на фото {name}?"


def load_env_file(path: Optional[Path] = None) -> Optional[Path]:
    """Загрузить пары ``KEY=VALUE`` из ``.env`` в ``os.environ``.

    Существующие переменные окружения не перезаписываются. Отсутствие файла
    игнорируется. Возвращает путь загруженного файла или ``None``.
    """
    if path is None:
        candidates = [Path(__file__).resolve().parent / ENV_FILE_NAME,
                      Path.cwd() / ENV_FILE_NAME]
        env_path = next((p for p in candidates if p.is_file()), None)
    else:
        env_path = Path(path)
    if env_path is None or not env_path.is_file():
        return None
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or not key.replace("_", "a").isalnum():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)
    return env_path


def credentials_available() -> bool:
    """Проверить, заданы ли учётные данные GigaChat в переменных окружения."""
    return bool(
        os.environ.get(ENV_TOKEN)
        or os.environ.get(ENV_CREDENTIALS)
        or os.environ.get(ENV_ACCESS_TOKEN)
        or (os.environ.get(ENV_USER) and os.environ.get(ENV_PASSWORD))
    )


def resolve_ca_bundle() -> Optional[str]:
    """Вернуть путь к CA-сертификату GigaChat из окружения или ``None``."""
    value = os.environ.get(ENV_CA_BUNDLE)
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return str(path)
    for base in (Path.cwd(), Path(__file__).resolve().parent):
        candidate = base / path
        if candidate.is_file():
            return str(candidate)
    return str(path)


def build_gigachat_client(config: ConfigManager) -> Any:
    """Создать клиент GigaChat по параметрам config.json и переменным окружения."""
    from gigachat import GigaChat  # ленивый импорт: --check-kb работает без зависимости

    kwargs: Dict[str, Any] = {
        "model": config.get_model(),
        "timeout": config.get_timeout(),
        "verify_ssl_certs": True,
    }
    credentials = os.environ.get(ENV_TOKEN) or os.environ.get(ENV_CREDENTIALS)
    access_token = os.environ.get(ENV_ACCESS_TOKEN)
    user = os.environ.get(ENV_USER)
    password = os.environ.get(ENV_PASSWORD)
    if credentials:
        kwargs["credentials"] = credentials
    if access_token:
        kwargs["access_token"] = access_token
    if user and password:
        kwargs["user"] = user
        kwargs["password"] = password
    scope = os.environ.get(ENV_SCOPE)
    if scope:
        kwargs["scope"] = scope
    ca_bundle = resolve_ca_bundle()
    if ca_bundle:
        if not Path(ca_bundle).is_file():
            raise FileNotFoundError(f"файл сертификата не найден: {ca_bundle}")
        kwargs["ca_bundle_file"] = ca_bundle
    return GigaChat(**kwargs)


def mime_for_photo(path: Path) -> str:
    """Вернуть MIME-тип для поддерживаемого расширения фото."""
    suffix = Path(path).suffix.lower()
    if suffix in MIME_BY_SUFFIX:
        return MIME_BY_SUFFIX[suffix]
    return mimetypes.guess_type(str(path))[0] or "application/octet-stream"


def find_photos(input_dir: Path) -> List[Path]:
    """Вернуть поддерживаемые фото из ``input_dir``, отсортированные по имени."""
    directory = Path(input_dir)
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in PHOTO_EXTENSIONS
    )


def build_photo_schema(categories: Iterable[str]) -> Dict[str, Any]:
    """Собрать строгую JSON-схему ответа по одному фото."""
    allowed = sorted(set(categories) | {UNKNOWN_CATEGORY})
    properties: Dict[str, Any] = {
        "item": {
            "type": ["string", "null"],
            "description": "Название вещи или группы однотипных вещей на русском или null.",
        },
        "quantity": {
            "type": "string",
            "enum": list(QUANTITY_VALUES),
            "description": "Приблизительное количество: один, несколько, много; "
                           "«трудно назвать определенное количество» — если оценить нельзя.",
        },
        "label_text": {"type": ["string", "null"]},
        "category": {"type": "string", "enum": allowed},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "question": {"type": ["string", "null"]},
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(RESPONSE_FIELDS),
        "additionalProperties": False,
    }


def build_photo_prompt(min_confidence: float, categories: Iterable[str]) -> str:
    """Вернуть промпт распознавания фото с настроенным порогом уверенности."""
    category_lines = []
    for name in list(categories) + [UNKNOWN_CATEGORY]:
        hint = CATEGORY_HINTS.get(name, "")
        category_lines.append(f"  - {name} — {hint}" if hint else f"  - {name}")
    categories_text = "\n".join(category_lines)
    return (
        "Ты — модуль распознавания вещей на фото для учебного проекта «ИИ-барахольщик».\n"
        "Опиши, что изображено на фотографии, строго по JSON-схеме.\n"
        "- item — название вещи или группы однотипных вещей одной короткой фразой на русском "
        "(например, «отвёртка», «стеклянная банка», «одежда»). Если на фото несколько разных "
        "предметов или невозможно надёжно определить, что это за вещь, верни null.\n"
        f"- quantity — приблизительное количество предметов одной строкой: «{QUANTITY_ONE}», "
        f"«{QUANTITY_SEVERAL}», «{QUANTITY_MANY}» или «{QUANTITY_UNKNOWN}». "
        "Не пиши количество цифрой.\n"
        "- label_text — текст, который реально читается на этикетке или упаковке; если текста "
        "нет или он нечитаем — null. Не придумывай текст.\n"
        "- category — одна из категорий:\n"
        f"{categories_text}\n"
        "- confidence — число от 0 до 1: насколько уверенно ты определил item и category. "
        "Честно занижай, если фото нечёткое, предмет перекрыт или подходит под несколько вариантов.\n"
        f"- question — если confidence < {min_confidence:.2f} или item=null, сформулируй короткий "
        "уточняющий вопрос пользователю на русском; иначе null.\n"
        "Не выдумывай название, количество или текст. Если сомневаешься — ставь item=null "
        "или низкий confidence и задавай вопрос."
    )


def extract_json_object(content: Any) -> Dict[str, Any]:
    """Выделить JSON-объект из текста ответа модели (включая обёртку ```)."""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("модель вернула пустой ответ")
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"модель вернула невалидный JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("ответ модели должен быть JSON-объектом")
    return raw


def parse_model_response(content: Any, categories: Iterable[str]) -> Dict[str, Any]:
    """Разобрать и проверить JSON, возвращённый моделью.

    Бросает ``ValueError`` при некорректном или неполном ответе.
    """
    raw = extract_json_object(content)
    missing = [k for k in RESPONSE_FIELDS if k not in raw]
    if missing:
        raise ValueError(f"в ответе модели нет полей: {missing}")

    allowed = set(categories) | {UNKNOWN_CATEGORY}
    item = raw["item"]
    if item is not None:
        if not isinstance(item, str):
            raise ValueError("поле item должно быть строкой или null")
        item = item.strip() or None

    quantity = raw["quantity"]
    if not isinstance(quantity, str):
        raise ValueError("поле quantity должно быть строкой")
    quantity = quantity.strip().lower()
    if quantity not in QUANTITY_VALUES:
        raise ValueError(f"поле quantity должно быть одним из: {', '.join(QUANTITY_VALUES)}")

    label_text = raw["label_text"]
    if label_text is not None:
        if not isinstance(label_text, str):
            raise ValueError("поле label_text должно быть строкой или null")
        label_text = label_text.strip() or None

    category = raw["category"]
    if not isinstance(category, str) or category not in allowed:
        category = UNKNOWN_CATEGORY

    confidence = raw["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("поле confidence должно быть числом")
    confidence = float(confidence)
    if confidence < 0.0 or confidence > 1.0:
        raise ValueError("поле confidence должно быть в диапазоне от 0 до 1")

    question = raw["question"]
    if question is not None:
        if not isinstance(question, str):
            raise ValueError("поле question должно быть строкой или null")
        question = question.strip() or None

    return {
        "item": item,
        "quantity": quantity,
        "label_text": label_text,
        "category": category,
        "confidence": confidence,
        "question": question,
    }


def run_with_timeout(func: Callable[[], Any], timeout_sec: float) -> Any:
    """Запустить ``func`` в фоновом потоке и бросить ``TimeoutError`` по таймауту."""
    outcome: Dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["value"] = func()
        except BaseException as exc:  # исключение будет повторно брошено в вызывающем потоке
            outcome["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout_sec)
    if worker.is_alive():
        raise TimeoutError(f"превышен таймаут {timeout_sec:g} с")
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


class PhotoRecognizer:
    """Распознавание фото через GigaChat с записью каждой попытки в JSONL."""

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
        """Вернуть причину, по которой распознавание невозможно, или ``None``."""
        if not self.config.is_ai_enabled() or not self.model:
            return "модель не настроена (ai_model пуст)"
        if self._client is not None:
            return None
        if not credentials_available():
            return "нет учётных данных GigaChat (GIGACHAT_TOKEN)"
        return None

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = build_gigachat_client(self.config)
        return self._client

    def _call_gigachat(self, photo_path: Path) -> Dict[str, Any]:
        """Загрузить фото в GigaChat, запросить JSON и удалить удалённый файл."""
        from gigachat.models import Chat, Messages, MessagesRole
        from gigachat.models.response_format import JsonSchemaResponseFormat

        client = self._get_client()
        categories = self.config.get_sections()
        file_id = None
        try:
            with Path(photo_path).open("rb") as fh:
                uploaded = client.upload_file(
                    (Path(photo_path).name, fh, mime_for_photo(photo_path)),
                    purpose="general",
                )
            file_id = getattr(uploaded, "id_", None)
            if not file_id:
                raise RuntimeError("GigaChat не вернул идентификатор загруженного файла")
            payload = Chat(
                messages=[
                    Messages(
                        role=MessagesRole.USER,
                        content=build_photo_prompt(self.config.get_min_confidence(), categories),
                        attachments=[file_id],
                    )
                ],
                model=self.model,
                temperature=self.config.get_temperature(),
                response_format=JsonSchemaResponseFormat(schema=build_photo_schema(categories)),
            )
            response = client.chat(payload)
            try:
                content = response.choices[0].message.content
            except (AttributeError, IndexError, TypeError) as exc:
                raise ValueError("неожиданный формат ответа GigaChat") from exc
            return parse_model_response(content, categories)
        finally:
            if file_id and client is not None:
                try:
                    client.delete_file(file_id)
                except Exception:
                    pass

    def _log(self, record: Dict[str, Any]) -> None:
        try:
            append_ai_log(record, self.log_path)
        except OSError as exc:
            print(f"Предупреждение: не удалось записать ai_log.jsonl: {exc}")

    def recognize_photo(self, photo_path: Path) -> Dict[str, Any]:
        """Распознать одно фото и вернуть запись результата (она же пишется в журнал)."""
        path = Path(photo_path)
        threshold = self.config.get_min_confidence()
        timeout = self.config.get_timeout()
        record: Dict[str, Any] = {
            "timestamp": utc_now_iso(),
            "kind": KIND_PHOTO,
            "file": path.name,
            "model": self.model or None,
            "source": SOURCE_ERROR,
            "confidence": 0.0,
            "status": STATUS_ERROR,
            "item": None,
            "quantity": None,
            "label_text": None,
            "category": None,
            "question": None,
            "error": None,
        }

        reason = self.unavailable_reason()
        if reason:
            record["error"] = reason
            self._log(record)
            return record

        try:
            parsed = run_with_timeout(lambda: self._call_gigachat(path), timeout)
        except TimeoutError:
            record.update({
                "source": SOURCE_TIMEOUT,
                "status": STATUS_TIMEOUT,
                "error": f"превышен таймаут {timeout} с",
            })
            self._log(record)
            return record
        except Exception as exc:  # ошибки API не должны ронять пайплайн
            record.update({"source": SOURCE_ERROR, "status": STATUS_ERROR,
                           "error": str(exc) or type(exc).__name__})
            self._log(record)
            return record

        record.update({
            "source": SOURCE_AI,
            "confidence": parsed["confidence"],
            "item": parsed["item"],
            "quantity": parsed["quantity"],
            "label_text": parsed["label_text"],
            "category": parsed["category"],
            "question": parsed["question"],
        })
        if parsed["item"] is None or parsed["confidence"] < threshold:
            record["status"] = STATUS_NEEDS_CLARIFICATION
            if not record["question"]:
                record["question"] = FALLBACK_QUESTION.format(name=path.name)
        else:
            record["status"] = STATUS_OK
        self._log(record)
        return record

    def recognize_directory(self, input_dir: Path) -> List[Dict[str, Any]]:
        """Распознать все поддерживаемые фото из ``input_dir`` по порядку имён."""
        return [self.recognize_photo(p) for p in find_photos(Path(input_dir))]

    def close(self) -> None:
        """Закрыть клиент, если он поддерживает метод ``close()``."""
        if self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception:
                pass
