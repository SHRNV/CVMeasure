"""Автогенератор annotations.json по содержимому data/samples/.

Соглашение об именах файлов:
- Имя начинается со slug-а объекта (Watch, Lego, Massage, ...) — регистр игнорируется
- Суффикс `_card` означает, что в кадре эталонная банковская карта
  → distance_m не задаётся, пайплайн сам определит масштаб по карте
- Отсутствие `_card` означает, что снимок сделан без карты на дистанции 21 см
  от ближайшей точки объекта → distance_m = 0,21 + H/2 (в метрах), где H —
  минимальный из эталонных размеров объекта (то есть наиболее вероятная
  ось «глубины» в кадре). Поправка нужна, потому что пайплайн интерпретирует
  distance_override как ЦЕЛЕВУЮ МЕДИАНУ облака точек коробки, а не расстояние
  до её ближайшей точки.

Эталонные размеры приведены к ближайшему целому (см.) — evaluate.py всё равно
делает int() на входе.

Использование:
    python scripts/init_annotations.py
    python scripts/init_annotations.py --samples data/samples --output data/annotations.json
    python scripts/init_annotations.py --dry-run

Скрипт идемпотентен: повторный запуск перезапишет annotations.json по актуальному
содержимому samples/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Эталонные размеры (см). Округлено к ближайшему целому из исходного замера рулеткой.
# Ключи — slug объекта, который должен присутствовать в начале имени файла.
OBJECTS: dict[str, dict] = {
    "Watch":      {"L": 12, "W": 10, "H": 8,  "raw": "11,5×10×8",     "note": "Часы"},
    "Lego":       {"L": 38, "W": 26, "H": 7,  "raw": "38×26×7",       "note": "Конструктор"},
    "Massage":    {"L": 39, "W": 33, "H": 19, "raw": "38,5×32,5×19",  "note": "Массажер"},
    "Slovar":     {"L": 27, "W": 22, "H": 6,  "raw": "26,5×21,5×6",   "note": "Словарь"},
    "Box":        {"L": 17, "W": 9,  "H": 6,  "raw": "17×9×5,5",      "note": "Коробка"},
    "Zinger":     {"L": 18, "W": 13, "H": 3,  "raw": "17,5×12,5×3",   "note": "Набор (тонкая)"},
    "Detail":     {"L": 31, "W": 22, "H": 7,  "raw": "30,5×22×7",     "note": "Набор для машины"},
    "Jange":      {"L": 28, "W": 12, "H": 8,  "raw": "28×11,5×8",     "note": "Дженга"},
    "Shoes":      {"L": 34, "W": 20, "H": 12, "raw": "33,5×20×12",    "note": "Обувь"},
    "Camera":     {"L": 14, "W": 14, "H": 8,  "raw": "13,5×13,5×8",   "note": "Камера (≈ Logitech C270)"},
    "Light":      {"L": 17, "W": 10, "H": 7,  "raw": "16,5×10×7",     "note": "Фонарь"},
    "Fan":        {"L": 22, "W": 22, "H": 8,  "raw": "22×22×8",       "note": "Фен"},
    "Headphones": {"L": 11, "W": 11, "H": 8,  "raw": "11×11×8",       "note": "Наушники"},
    "Cards":      {"L": 13, "W": 10, "H": 8,  "raw": "13×7,5×10",     "note": "Карточки (исходно H>W, после сортировки L≥W≥H)"},
}

# Алиасы slug-ов (для опечаток и альтернативных написаний)
ALIASES: dict[str, str] = {
    "wahtch": "Watch",
    "whatch": "Watch",
    "wath":   "Watch",
}

# Расширения, которые считаем валидными фотографиями
IMG_EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png"}

# Дистанция от ближайшей точки объекта до камеры (м), задана пользователем при съёмке
NEAREST_POINT_DISTANCE_M = 0.21


def parse_filename(filename: str) -> tuple[str | None, bool]:
    """Возвращает (object_slug, has_card).

    object_slug = ключ из OBJECTS, если имя начинается со slug-а на границе слова;
                  None, если совпадения нет.
    has_card    = True, если в имени присутствует подстрока "_card" (регистронезависимо).
    """
    stem = filename.rsplit(".", 1)[0]
    stem_lower = stem.lower()
    has_card = "_card" in stem_lower

    # Сначала пробуем точные slug-и, потом алиасы. Сортируем по длине (длинные первыми),
    # чтобы избежать «Cards» матчинга в «CardsLong» (не наш случай, но safety).
    candidates = sorted(
        [(s.lower(), s) for s in OBJECTS] + [(a.lower(), t) for a, t in ALIASES.items()],
        key=lambda x: -len(x[0]),
    )

    for lower_key, target_slug in candidates:
        if stem_lower.startswith(lower_key):
            after = stem_lower[len(lower_key):]
            # Граница слова: либо конец строки, либо неалфавитно-цифровой символ
            if after == "" or not after[0].isalnum():
                return target_slug, has_card

    return None, has_card


def median_distance_for(meta: dict) -> float:
    """Корректировка 'нечайшая точка → медиана': прибавляем H_min/2 в метрах.

    H_min — минимальный из эталонных размеров объекта; в типичном кадре «сверху-под-углом»
    эта ось наиболее вероятно ориентирована вдоль направления взгляда камеры, поэтому
    медиана видимой части объекта оказывается приблизительно на nearest_point + H_min/2.
    """
    h_min_cm = min(meta["L"], meta["W"], meta["H"])
    return round(NEAREST_POINT_DISTANCE_M + h_min_cm / 200.0, 3)


def build_annotations(samples_dir: Path) -> tuple[list[dict], list[str], list[str]]:
    """Возвращает (annotations, matched_files, unmatched_files)."""
    if not samples_dir.exists():
        raise FileNotFoundError(f"Папка не найдена: {samples_dir}")

    files = sorted(p for p in samples_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in IMG_EXTS)

    annotations: list[dict] = []
    matched: list[str] = []
    unmatched: list[str] = []

    for f in files:
        slug, has_card = parse_filename(f.name)
        if slug is None:
            unmatched.append(f.name)
            continue
        meta = OBJECTS[slug]
        entry: dict = {
            "image": f.name,
            "object_id": slug,
            "length_cm": meta["L"],
            "width_cm": meta["W"],
            "height_cm": meta["H"],
        }
        if has_card:
            entry["_comment"] = f"{meta['note']} ({meta['raw']}); карта в кадре → дистанция авто"
        else:
            entry["distance_m"] = median_distance_for(meta)
            entry["_comment"] = (
                f"{meta['note']} ({meta['raw']}); без карты, "
                f"distance_m={entry['distance_m']:.3f} м (21 см к ближайшей точке + H_min/2 на медиану)"
            )
        annotations.append(entry)
        matched.append(f.name)

    return annotations, matched, unmatched


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", default="data/samples", help="Папка с фотографиями (default: data/samples)")
    parser.add_argument("--output", default="data/annotations.json", help="Куда писать annotations.json")
    parser.add_argument("--dry-run", action="store_true", help="Не записывать, только вывести план")
    args = parser.parse_args()

    samples_dir = Path(args.samples)
    output_path = Path(args.output)

    annotations, matched, unmatched = build_annotations(samples_dir)

    # Сводка
    n_card = sum(1 for a in annotations if "distance_m" not in a)
    n_nocard = sum(1 for a in annotations if "distance_m" in a)

    print(f"Папка samples:        {samples_dir}")
    print(f"Файлов всего:         {len(matched) + len(unmatched)}")
    print(f"Распознано:           {len(matched)}")
    print(f"  └ с картой:         {n_card}")
    print(f"  └ без карты (21см): {n_nocard}")
    print(f"Не распознано:        {len(unmatched)}")
    print()

    if unmatched:
        print("⚠ Не распознанные файлы (имя не начинается со slug-а объекта):")
        for n in unmatched:
            print(f"  - {n}")
        print("  Известные slug-и: " + ", ".join(OBJECTS.keys()))
        print()

    # Покрытие объектов
    matched_objs = {a["object_id"] for a in annotations}
    missing_objs = set(OBJECTS.keys()) - matched_objs
    print(f"Объектов с фото:    {len(matched_objs)} / {len(OBJECTS)}")
    if missing_objs:
        print(f"Объекты без фото:   {sorted(missing_objs)}")
    print()

    # Распределение по объектам
    print("Фото на объект (card / no-card):")
    per_obj_card: dict[str, int] = {}
    per_obj_nocard: dict[str, int] = {}
    for a in annotations:
        if "distance_m" in a:
            per_obj_nocard[a["object_id"]] = per_obj_nocard.get(a["object_id"], 0) + 1
        else:
            per_obj_card[a["object_id"]] = per_obj_card.get(a["object_id"], 0) + 1
    for slug in OBJECTS:
        c = per_obj_card.get(slug, 0)
        nc = per_obj_nocard.get(slug, 0)
        total = c + nc
        marker = "  " if total > 0 else "✗ "
        print(f"  {marker}{slug:<12} card={c}  no-card={nc}  total={total}  ({OBJECTS[slug]['note']})")
    print()

    if args.dry_run:
        print(f"(dry-run) Не записываю в {output_path}")
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)
    print(f"✓ Записано {len(annotations)} аннотаций в {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
