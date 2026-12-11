# ИИ-барахольщик

Учебный CLI-проект: помогает разобрать накопившиеся вещи (одежда, инструменты,
кухня/продукты, прочее). Применения вещей берутся **только** из локальной базы
знаний `data/knowledge.json`; если подходящей карточки нет — ответ «не знаю».
Система ничего не делает с вещами, только формирует план и предложения.

> README дополняется по мере разработки (полная версия — день 11).

## Запуск

```bash
git clone <repo-url>
cd ai-hoarder
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python hoarder.py --input ./test_input
```

## Структура

| Путь | Назначение |
|------|-----------|
| `hoarder.py` | точка входа (CLI) |
| `knowledge.py` | загрузка и проверка базы знаний (FR-01) |
| `tests/` | unit-тесты (`python -m unittest discover tests`) |
| `data/knowledge.json` | база применений (82 карточки), составлена вручную, после фиксации **не редактируется** |
| `data/knowledge.json.sha256` | эталонный хеш базы (контроль неизменности) |
| `test_input/` | тестовый набор: 2 фото + 1 текстовый список |
| `output/` | результаты запуска (CSV, графики, `ai_log.jsonl`) |

## Токен модели

Только через переменную окружения `GIGACHAT_TOKEN`. В коде и коммитах его быть не должно.

## База знаний

Базу составляет сам исполнитель (по решению преподавателя): 82 карточки
`{id, section, item, tags[], use, alt?, trap?}`, разделы `clothes / tools / kitchen / other`
(20/21/20/21), 4 «ловушки» (`trap: true`, пустой `use`) — на них система отвечает «не знаю».

Проверка целостности:

```bash
python hoarder.py --check-kb
```

Загрузчик проверяет поля, разделы, уникальность `id`, пустой `use` у ловушек, число карточек (60–100),
скорость загрузки (≤ 2 с) и сверяет хеш с `data/knowledge.json.sha256`.
Если базу всё же изменили сознательно, хеш нужно пересчитать:

```bash
python -c "import hashlib,pathlib;p=pathlib.Path('data/knowledge.json');print(hashlib.sha256(p.read_bytes()).hexdigest(), p.name)" > data/knowledge.json.sha256
```

`tests/fixtures/knowledge.sample.json` — маленькая база только для unit-тестов.
