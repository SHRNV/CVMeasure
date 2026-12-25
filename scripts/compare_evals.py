"""Сравнение двух eval_report.json — v1 (baseline) vs v3 (after card improvements).

Печатает таблицу «до/после» по:
  * Общим метрикам (MAE, median, p95)
  * По каждому объекту
  * По источнику дистанции
  * Топ-5 кадров, где v3 улучшил больше всего
  * Топ-5 кадров, где v3 ухудшил (если есть — индикатор регрессии)

Запуск:
    python scripts/compare_evals.py results/eval_report.json results/eval_report_v3.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def per_image_lookup(report: dict) -> dict[str, dict]:
    """image_name → результат."""
    return {r["image"]: r for r in report["per_image"]}


def fmt_pct(v: float) -> str:
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.1f}%"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", help="Путь к baseline eval_report.json (v1)")
    parser.add_argument("improved", help="Путь к улучшенному eval_report.json (v3)")
    args = parser.parse_args()

    v1 = load(Path(args.baseline))
    v3 = load(Path(args.improved))

    print("=" * 72)
    print("СРАВНЕНИЕ ДВУХ ПРОГОНОВ")
    print("=" * 72)
    print(f"  v1: {args.baseline}")
    print(f"  v3: {args.improved}")
    print()

    # 1) Общие метрики
    print("1) ОБЩИЕ МЕТРИКИ")
    print(f"   {'':30s} {'v1':>10s} {'v3':>10s} {'дельта':>10s}")
    for metric, getter in [
        ("MAE overall, см",      lambda r: r["mae_cm"]["overall"]),
        ("MAE L, см",            lambda r: r["mae_cm"]["L"]),
        ("MAE W, см",            lambda r: r["mae_cm"]["W"]),
        ("MAE H, см",            lambda r: r["mae_cm"]["H"]),
        ("Median, см",           lambda r: r["median_err_cm"]["overall"]),
        ("p95, см",              lambda r: r["p95_err_cm"]["overall"]),
        ("Success rate",         lambda r: r["success_rate"]),
        ("Mean latency, мс",     lambda r: r["mean_time_ms"]),
    ]:
        v1v = getter(v1)
        v3v = getter(v3)
        delta = (v3v - v1v) / v1v * 100 if v1v else 0.0
        print(f"   {metric:30s} {v1v:10.2f} {v3v:10.2f} {fmt_pct(delta):>10s}")

    # 2) Distance sources
    print("\n2) РАСПРЕДЕЛЕНИЕ ИСТОЧНИКОВ ДИСТАНЦИИ")
    print(f"   {'источник':20s} {'v1':>10s} {'v3':>10s}")
    sources = sorted(set(list(v1["distance_source_dist"].keys()) + list(v3["distance_source_dist"].keys())))
    for s in sources:
        print(f"   {s:20s} {v1['distance_source_dist'].get(s, 0):>10d} {v3['distance_source_dist'].get(s, 0):>10d}")

    # 3) Per-source MAE (вычисляем из per_image)
    print("\n3) MAE ПО ИСТОЧНИКАМ ДИСТАНЦИИ")
    print(f"   {'источник':20s} {'v1 n':>6s} {'v1 MAE':>9s} {'v1 median':>11s} {'v3 n':>6s} {'v3 MAE':>9s} {'v3 median':>11s}")

    def mae_per_source(report):
        by_src = defaultdict(list)
        for r in report["per_image"]:
            if r["status"] != "completed":
                continue
            errs = r["abs_errors_cm"]
            overall = sum(errs) / 3
            by_src[r["distance_source"]].append(overall)
        out = {}
        for s, es in by_src.items():
            out[s] = (len(es), statistics.mean(es), statistics.median(es), max(es))
        return out

    m1 = mae_per_source(v1)
    m3 = mae_per_source(v3)
    for s in sorted(set(list(m1.keys()) + list(m3.keys()))):
        n1, mae1, med1, _ = m1.get(s, (0, 0, 0, 0))
        n3, mae3, med3, _ = m3.get(s, (0, 0, 0, 0))
        print(f"   {s:20s} {n1:>6d} {mae1:>9.2f} {med1:>11.2f} {n3:>6d} {mae3:>9.2f} {med3:>11.2f}")

    # 4) Per-object MAE
    print("\n4) MAE ПО ОБЪЕКТАМ")
    print(f"   {'объект':16s} {'n':>4s} {'v1 MAE':>9s} {'v3 MAE':>9s} {'дельта':>10s}")

    def mae_per_object(report):
        by_obj = defaultdict(list)
        for r in report["per_image"]:
            if r["status"] != "completed":
                continue
            errs = r["abs_errors_cm"]
            overall = sum(errs) / 3
            by_obj[r["object_id"]].append(overall)
        return {o: (len(es), statistics.mean(es)) for o, es in by_obj.items()}

    o1 = mae_per_object(v1)
    o3 = mae_per_object(v3)
    for obj in sorted(o1.keys()):
        n1, mae1 = o1.get(obj, (0, 0))
        _, mae3 = o3.get(obj, (0, 0))
        delta = (mae3 - mae1) / mae1 * 100 if mae1 else 0.0
        marker = "↓" if mae3 < mae1 - 0.5 else ("↑" if mae3 > mae1 + 0.5 else " ")
        print(f"   {obj:16s} {n1:>4d} {mae1:>9.2f} {mae3:>9.2f} {fmt_pct(delta):>9s} {marker}")

    # 5) Кадры с максимальным улучшением и регрессией
    print("\n5) ТОП-7 КАДРОВ С МАКСИМАЛЬНЫМ УЛУЧШЕНИЕМ (v1 → v3)")
    lookup1 = per_image_lookup(v1)
    lookup3 = per_image_lookup(v3)
    diffs = []
    for name in lookup1:
        r1 = lookup1[name]
        r3 = lookup3.get(name)
        if not r3 or r1["status"] != "completed" or r3["status"] != "completed":
            continue
        e1 = sum(r1["abs_errors_cm"]) / 3
        e3 = sum(r3["abs_errors_cm"]) / 3
        diffs.append((e1 - e3, name, r1, r3, e1, e3))

    diffs.sort(key=lambda t: -t[0])
    for d, name, r1, r3, e1, e3 in diffs[:7]:
        if d <= 0.1:
            break
        print(f"   {name:32s} v1: MAE={e1:.1f}см ({r1['distance_source']:6s}) → v3: MAE={e3:.1f}см ({r3['distance_source']:6s})   −{d:.1f}см")

    print("\n6) ТОП-7 КАДРОВ С РЕГРЕССИЕЙ (если есть)")
    for d, name, r1, r3, e1, e3 in sorted(diffs)[:7]:
        if d >= -0.1:
            break
        print(f"   {name:32s} v1: MAE={e1:.1f}см ({r1['distance_source']:6s}) → v3: MAE={e3:.1f}см ({r3['distance_source']:6s})   +{-d:.1f}см")
    if all(d >= -0.1 for d, *_ in diffs):
        print("   (ни одного кадра с регрессией > 0.1 см)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
