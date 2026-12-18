from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ALIASES = {
    "category": ["category", "категория", "категории", "тип", "вид", "группа"],
    "duplicate_group": [
        "duplicate_group", "duplicate_group_id", "group_id", "duplicate_id",
        "группа_дубликатов", "группа дубликатов", "группа_дублей",
        "группа дублей", "дубликаты", "дубль_id",
    ],
    "duplicate_count": [
        "duplicate_count", "duplicates_count", "count", "количество",
        "число", "кол_во", "количество_дубликатов", "число_дубликатов",
    ],
    "section": ["section", "раздел", "папка", "каталог", "место", "локация"],
    "idle": [
        "idle", "is_idle", "unused", "is_unused", "лежит_без_дела",
        "лежит без дела", "без_дела", "не_используется", "неиспользуемое",
        "залежалось", "статус",
    ],
}

TRUE_VALUES = {"1", "true", "yes", "да", "лежит без дела", "без дела", "не используется", "unused", "idle"}
FALSE_VALUES = {"0", "false", "no", "нет", "используется", "активно", "active", "в использовании"}


def normalize(value: object) -> str:
    value = str(value).strip().lower()
    value = re.sub(r"[\s\-]+", "_", value)
    return re.sub(r"[^\w]", "", value)


def find_column(df: pd.DataFrame, requested: str | None, key: str, required: bool = True) -> str | None:
    if requested:
        if requested not in df.columns:
            raise ValueError(f"Колонка '{requested}' не найдена. Доступны: {', '.join(map(str, df.columns))}")
        return requested

    normalized = {normalize(c): c for c in df.columns}
    for alias in ALIASES[key]:
        candidate = normalize(alias)
        if candidate in normalized:
            return normalized[candidate]

    # A few safe partial matches for common naming variations.
    tokens = {
        "category": ("категор", "category"),
        "duplicate_group": ("duplicate_group", "группадублик", "группадубл"),
        "duplicate_count": ("duplicate_count", "количестводублик", "count"),
        "section": ("section", "раздел"),
        "idle": ("лежитбездела", "неиспольз", "is_idle", "unused"),
    }[key]
    for norm, original in normalized.items():
        if any(token in norm for token in tokens):
            return original

    if required:
        raise ValueError(
            f"Не удалось определить колонку '{key}'. "
            f"Укажите её явно через --{key.replace('_', '-')}. "
            f"Доступные колонки: {', '.join(map(str, df.columns))}"
        )
    return None


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        # sep=None handles comma/semicolon/tab for typical UTF-8 CSV files.
        return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".json":
        try:
            return pd.read_json(path, lines=True)
        except ValueError:
            with path.open(encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                data = data.get("items", data.get("plan", data))
            return pd.json_normalize(data)
    raise ValueError("Поддерживаются только CSV, XLSX, XLS и JSON.")


def parse_idle(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).ne(0)
    values = series.fillna("").astype(str).str.strip().str.lower()
    result = values.isin(TRUE_VALUES)
    # Status text can be richer than a single boolean label.
    result |= values.str.contains(r"лежит\s+без\s+дела|не\s+использ|unused|idle", regex=True)
    return result


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.22, linestyle="--")
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description="Построение графиков из таблицы плана.")
    parser.add_argument("plan", nargs="?", help="Путь к таблице плана (CSV/XLSX/XLS/JSON).")
    parser.add_argument("--output-dir", default="output/charts", help="Каталог PNG (по умолчанию output/charts).")
    parser.add_argument("--category", help="Название колонки категории.")
    parser.add_argument("--duplicate-group", help="Название колонки группы дубликатов.")
    parser.add_argument("--duplicate-count", help="Название колонки count.")
    parser.add_argument("--section", help="Название колонки раздела.")
    parser.add_argument("--idle", help="Колонка-флаг/статус «лежит без дела».")
    args = parser.parse_args()

    if args.plan:
        plan_path = Path(args.plan)
    else:
        candidates = [
            Path("output/plan.csv"), Path("output/plan.xlsx"), Path("output/plan.json"),
            Path("data/plan.csv"), Path("data/plan.xlsx"), Path("plan.csv"),
            Path("plan.xlsx"), Path("plan.json"),
        ]
        plan_path = next((p for p in candidates if p.exists()), None)
        if plan_path is None:
            parser.error("Не найдена таблица плана. Передайте путь: python scripts/build_charts.py путь/к/плану.csv")

    if not plan_path.exists():
        raise FileNotFoundError(f"Таблица плана не найдена: {plan_path}")

    df = load_table(plan_path)
    if df.empty:
        raise ValueError("Таблица плана пустая.")

    category_col = find_column(df, args.category, "category")
    group_col = find_column(df, args.duplicate_group, "duplicate_group")
    count_col = find_column(df, args.duplicate_count, "duplicate_count")
    section_col = find_column(df, args.section, "section")
    idle_col = find_column(df, args.idle, "idle")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = datetime.now().astimezone().strftime("%d.%m.%Y %H:%M")
    title_date = f"Дата формирования: {generated}"

    # 1. Category bar chart: number of plan rows in each category.
    category_data = df[category_col].fillna("Не указано").astype(str).value_counts()
    fig_width = max(9, min(16, 0.65 * len(category_data) + 4))
    fig, ax = plt.subplots(figsize=(fig_width, 6), constrained_layout=True)
    category_data.plot(kind="bar", ax=ax, color="#4472C4", width=0.72)
    ax.set_title(f"Количество вещей по категориям\n{title_date}", fontsize=13, pad=14)
    ax.set_xlabel("Категория")
    ax.set_ylabel("Количество вещей")
    ax.tick_params(axis="x", labelrotation=35)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    style_axis(ax)
    fig.savefig(output_dir / "categories.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Top 10 duplicate groups by their count.
    duplicates = df[[group_col, count_col]].copy()
    duplicates[count_col] = pd.to_numeric(duplicates[count_col], errors="coerce")
    duplicates = duplicates.dropna(subset=[group_col, count_col])
    duplicates = duplicates.groupby(group_col, as_index=False)[count_col].max()
    duplicates = duplicates.sort_values(count_col, ascending=False).head(10)
    if duplicates.empty:
        raise ValueError("В таблице нет числовых значений count для групп дубликатов.")
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    labels = duplicates[group_col].astype(str)
    ax.barh(labels.iloc[::-1], duplicates[count_col].iloc[::-1], color="#ED7D31")
    ax.set_title(f"Топ-10 групп дубликатов по count\n{title_date}", fontsize=13, pad=14)
    ax.set_xlabel("count")
    ax.set_ylabel("Группа дубликатов")
    style_axis(ax)
    fig.savefig(output_dir / "top_duplicates.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. Share of idle items by section: count of idle rows per section.
    idle_mask = parse_idle(df[idle_col])
    idle_by_section = (
        df.loc[idle_mask, section_col]
        .fillna("Не указан")
        .astype(str)
        .value_counts()
    )
    if idle_by_section.empty:
        raise ValueError(
            "Не найдено вещей со статусом «лежит без дела». "
            "Проверьте значения колонки или передайте правильную колонку через --idle."
        )
    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    wedges, texts, autotexts = ax.pie(
        idle_by_section.values,
        labels=idle_by_section.index,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 3 else "",
        startangle=90,
        pctdistance=0.72,
        textprops={"fontsize": 9},
    )
    ax.set_title(f"Доля вещей «лежит без дела» по разделам\n{title_date}", fontsize=13, pad=16)
    ax.axis("equal")
    ax.legend(
        wedges,
        [f"{name} — {count}" for name, count in idle_by_section.items()],
        title="Раздел — количество",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        fontsize=8,
    )
    fig.savefig(output_dir / "idle_by_section.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("Графики сохранены:")
    for name in ("categories.png", "top_duplicates.png", "idle_by_section.png"):
        print(f" - {output_dir / name}")


if __name__ == "__main__":
    main()
