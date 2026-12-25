"""Симуляция мультикадровой агрегации на существующем eval_report.

Для каждого объекта (с известным object_id) и каждой комбинации из N кадров (N=2, 3, max)
вычисляет «ансамблевое» предсказание через поосевую медиану и сравнивает с эталоном.

Запуск:
    python scripts/simulate_ensemble.py results/eval_report_v4.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path


def axis_median(preds: list[list[int]]) -> list[int]:
    """Возвращает [median(L), median(W), median(H)] по списку предсказаний.

    Предсказания уже отсортированы L>=W>=H в evaluate.py.
    """
    return [round(statistics.median(p[i] for p in preds)) for i in range(3)]


def mae_3(pred: list[int], gt: list[int]) -> float:
    return sum(abs(p - g) for p, g in zip(pred, gt)) / 3


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("report")
    p.add_argument("--source-filter", default=None, help="Только кадры с этим distance_source (card/override/...)")
    args = p.parse_args()

    rep = json.load(open(args.report, encoding="utf-8"))
    by_obj = defaultdict(list)
    for r in rep["per_image"]:
        if r["status"] != "completed":
            continue
        if args.source_filter and r["distance_source"] != args.source_filter:
            continue
        by_obj[r["object_id"]].append({
            "image": r["image"],
            "gt": r["gt_dims_cm"],
            "pred": r["pred_dims_cm"],
            "source": r["distance_source"],
        })

    print("=" * 88)
    print(f"СИМУЛЯЦИЯ МУЛЬТИКАДРОВОЙ АГРЕГАЦИИ (поосевая медиана)")
    print(f"Источник: {args.report}" + (f"  ФИЛЬТР: only {args.source_filter}" if args.source_filter else ""))
    print("=" * 88)
    print(f"{'Object':<14} {'N':>3} {'Single MAE':>12} {'2-фото':>10} {'3-фото':>10} {'Все':>10}")

    single_maes_all = []
    pair_maes_all = []
    triple_maes_all = []
    all_maes_all = []

    for obj, photos in sorted(by_obj.items()):
        if not photos:
            continue
        gt = photos[0]["gt"]
        n = len(photos)

        single_mae = statistics.mean(mae_3(p["pred"], gt) for p in photos)

        if n >= 2:
            pair_maes = [
                mae_3(axis_median([a["pred"], b["pred"]]), gt)
                for a, b in combinations(photos, 2)
            ]
            pair_mae = statistics.mean(pair_maes)
        else:
            pair_mae = None

        if n >= 3:
            triple_maes = [
                mae_3(axis_median([a["pred"], b["pred"], c["pred"]]), gt)
                for a, b, c in combinations(photos, 3)
            ]
            triple_mae = statistics.mean(triple_maes)
        else:
            triple_mae = None

        all_ensemble = axis_median([p["pred"] for p in photos])
        all_mae = mae_3(all_ensemble, gt)

        single_maes_all.append(single_mae)
        if pair_mae is not None:
            pair_maes_all.append(pair_mae)
        if triple_mae is not None:
            triple_maes_all.append(triple_mae)
        all_maes_all.append(all_mae)

        print(
            f"{obj:<14} {n:>3d} {single_mae:>10.2f} "
            f"{(f'{pair_mae:>8.2f}' if pair_mae is not None else '    —   ')} "
            f"{(f'{triple_mae:>8.2f}' if triple_mae is not None else '    —   ')} "
            f"{all_mae:>10.2f}"
        )

    print("-" * 88)
    print(
        f"{'MEAN':<14} {'':>3} {statistics.mean(single_maes_all):>10.2f} "
        f"{statistics.mean(pair_maes_all) if pair_maes_all else 0:>10.2f} "
        f"{statistics.mean(triple_maes_all) if triple_maes_all else 0:>10.2f} "
        f"{statistics.mean(all_maes_all):>10.2f}"
    )

    # Глобальная статистика дельт
    if single_maes_all and triple_maes_all:
        delta_pair = (statistics.mean(pair_maes_all) - statistics.mean(single_maes_all)) / statistics.mean(single_maes_all) * 100
        delta_triple = (statistics.mean(triple_maes_all) - statistics.mean(single_maes_all)) / statistics.mean(single_maes_all) * 100
        delta_all = (statistics.mean(all_maes_all) - statistics.mean(single_maes_all)) / statistics.mean(single_maes_all) * 100
        print()
        print(f"Δ от single к 2-фото:  {delta_pair:+.1f} %")
        print(f"Δ от single к 3-фото:  {delta_triple:+.1f} %")
        print(f"Δ от single к All-фото: {delta_all:+.1f} %")

    return 0


if __name__ == "__main__":
    sys.exit(main())
