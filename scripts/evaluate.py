"""Численная оценка точности CV-пайплайна на размеченном датасете.

Формат датасета:
    data/
      samples/
        box1_v1.heic
        box1_v2.heic
        box2_v1.heic
        ...
      annotations.json   # см. формат ниже

Формат annotations.json (список объектов):
    [
      {
        "image": "box1_v1.heic",        # имя файла в data/samples/
        "object_id": "box1",            # ID для группировки ракурсов одной коробки
        "length_cm": 40,                # реальная длина (рулетка)
        "width_cm": 30,                 # реальная ширина
        "height_cm": 20,                # реальная высота
        "distance_m": 0.4               # опционально: дистанция съёмки. Если есть — передаём
                                        #   как override; если нет — пайплайн ищет карту/EXIF
      },
      ...
    ]

Метрики:
    * MAE по L/W/H (после сортировки L>=W>=H в обоих наборах) — главная метрика
    * Median absolute error по L/W/H
    * Success rate (доля фото, где пайплайн отработал)
    * Среднее и p95 время инференса
    * Variance по object_id: std предсказаний для каждой стороны → устойчивость к ракурсу
    * Распределение distance_source (card / exif / override / none)

Запуск:
    python scripts/evaluate.py
    python scripts/evaluate.py --dataset data --output results/eval_report.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.cv.pipeline import CVConfig, CVPipeline


@dataclass
class PerImageResult:
    image: str
    object_id: str
    gt_dims_cm: list[int]            # отсортированные [L, W, H]
    pred_dims_cm: list[int] | None
    abs_errors_cm: list[int] | None  # |pred - gt| по каждой оси
    distance_m: float | None
    distance_source: str | None
    confidence: float | None
    confidence_level: str | None
    processing_time_ms: int | None
    warnings: list[str]
    status: str                       # "completed" | "failed"
    error: str | None = None


@dataclass
class EvalReport:
    n_total: int
    n_completed: int
    n_failed: int
    success_rate: float
    mae_cm: dict[str, float]              # {"L": .., "W": .., "H": .., "overall": ..}
    median_err_cm: dict[str, float]
    p95_err_cm: dict[str, float]
    mean_time_ms: float
    p95_time_ms: float
    variance_by_object: dict[str, dict[str, float]]  # object_id → {"std_L": .., "std_W": .., "std_H": ..}
    distance_source_dist: dict[str, int]  # {"card": .., "exif": .., "override": .., "none": ..}
    per_image: list[PerImageResult] = field(default_factory=list)


def load_annotations(annotations_path: Path) -> list[dict]:
    if not annotations_path.exists():
        raise FileNotFoundError(f"Не найден файл разметки: {annotations_path}")
    with open(annotations_path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{annotations_path}: ожидается список объектов")
    return data


def evaluate(dataset_dir: Path, config: CVConfig) -> EvalReport:
    annotations_path = dataset_dir / "annotations.json"
    samples_dir = dataset_dir / "samples"

    annotations = load_annotations(annotations_path)
    if not annotations:
        raise ValueError("annotations.json пуст. Заполните его перед запуском evaluate.")

    print(f"Загружаем pipeline (device={config.device}) …")
    pipeline = CVPipeline(config)
    print(f"Pipeline готов. Прогоняем {len(annotations)} изображений.\n")

    results: list[PerImageResult] = []

    for i, item in enumerate(annotations, 1):
        image_name = item["image"]
        image_path = samples_dir / image_name
        gt_sorted = sorted(
            [int(item["length_cm"]), int(item["width_cm"]), int(item["height_cm"])],
            reverse=True,
        )
        object_id = str(item.get("object_id", image_path.stem))
        distance_override = item.get("distance_m")

        print(f"[{i}/{len(annotations)}] {image_name}", end=" ", flush=True)

        if not image_path.exists():
            print("✗ файл не найден")
            results.append(
                PerImageResult(
                    image=image_name, object_id=object_id, gt_dims_cm=gt_sorted,
                    pred_dims_cm=None, abs_errors_cm=None, distance_m=None,
                    distance_source=None, confidence=None, confidence_level=None,
                    processing_time_ms=None, warnings=[], status="failed",
                    error="image_not_found",
                )
            )
            continue

        try:
            t0 = time.perf_counter()
            res = pipeline.process(
                image_bytes=image_path.read_bytes(),
                distance_override_m=distance_override,
            )
            elapsed = int((time.perf_counter() - t0) * 1000)

            pred_sorted = sorted([res.length_cm, res.width_cm, res.height_cm], reverse=True)
            errors = [abs(p - g) for p, g in zip(pred_sorted, gt_sorted)]

            results.append(
                PerImageResult(
                    image=image_name, object_id=object_id, gt_dims_cm=gt_sorted,
                    pred_dims_cm=pred_sorted, abs_errors_cm=errors,
                    distance_m=res.distance_m, distance_source=res.distance_source,
                    confidence=res.confidence, confidence_level=res.confidence_level,
                    processing_time_ms=res.processing_time_ms or elapsed,
                    warnings=res.warnings, status="completed",
                )
            )
            mae_str = f"L={errors[0]} W={errors[1]} H={errors[2]} cm"
            print(f"✓ pred={pred_sorted} gt={gt_sorted} err=({mae_str}) "
                  f"dist={res.distance_m:.2f}m via {res.distance_source}" if res.distance_m
                  else f"✓ pred={pred_sorted} gt={gt_sorted} err=({mae_str}) [no distance]")

        except Exception as e:
            print(f"✗ {type(e).__name__}: {e}")
            results.append(
                PerImageResult(
                    image=image_name, object_id=object_id, gt_dims_cm=gt_sorted,
                    pred_dims_cm=None, abs_errors_cm=None, distance_m=None,
                    distance_source=None, confidence=None, confidence_level=None,
                    processing_time_ms=None, warnings=[], status="failed",
                    error=str(e),
                )
            )

    # --- агрегация ---
    completed = [r for r in results if r.status == "completed"]
    n_total = len(results)
    n_completed = len(completed)

    mae = _aggregate_errors(completed)
    median_err = _aggregate_errors(completed, agg=statistics.median)
    p95_err = _aggregate_errors(completed, agg=lambda xs: _percentile(xs, 95))

    times = [r.processing_time_ms for r in completed if r.processing_time_ms is not None]
    mean_time = float(statistics.mean(times)) if times else 0.0
    p95_time = float(_percentile(times, 95)) if times else 0.0

    variance_by_object = _variance_by_object(completed)

    src_counter: dict[str, int] = defaultdict(int)
    for r in completed:
        src_counter[r.distance_source or "none"] += 1

    return EvalReport(
        n_total=n_total,
        n_completed=n_completed,
        n_failed=n_total - n_completed,
        success_rate=n_completed / n_total if n_total else 0.0,
        mae_cm=mae,
        median_err_cm=median_err,
        p95_err_cm=p95_err,
        mean_time_ms=mean_time,
        p95_time_ms=p95_time,
        variance_by_object=variance_by_object,
        distance_source_dist=dict(src_counter),
        per_image=results,
    )


def _aggregate_errors(results: list[PerImageResult], agg=statistics.mean) -> dict[str, float]:
    """Агрегация ошибок по осям. Возвращает {"L": .., "W": .., "H": .., "overall": ..}."""
    by_axis: dict[str, list[int]] = {"L": [], "W": [], "H": []}
    for r in results:
        if r.abs_errors_cm is None:
            continue
        by_axis["L"].append(r.abs_errors_cm[0])
        by_axis["W"].append(r.abs_errors_cm[1])
        by_axis["H"].append(r.abs_errors_cm[2])

    out: dict[str, float] = {}
    for k, vals in by_axis.items():
        out[k] = float(agg(vals)) if vals else 0.0
    all_vals = by_axis["L"] + by_axis["W"] + by_axis["H"]
    out["overall"] = float(agg(all_vals)) if all_vals else 0.0
    return out


def _variance_by_object(results: list[PerImageResult]) -> dict[str, dict[str, float]]:
    """Для каждого object_id (с >=2 ракурсами) — std предсказаний по L/W/H."""
    by_obj: dict[str, list[list[int]]] = defaultdict(list)
    for r in results:
        if r.pred_dims_cm is None:
            continue
        by_obj[r.object_id].append(r.pred_dims_cm)

    out: dict[str, dict[str, float]] = {}
    for obj_id, preds in by_obj.items():
        if len(preds) < 2:
            continue
        Ls = [p[0] for p in preds]
        Ws = [p[1] for p in preds]
        Hs = [p[2] for p in preds]
        out[obj_id] = {
            "n_views": len(preds),
            "std_L_cm": round(statistics.stdev(Ls), 2),
            "std_W_cm": round(statistics.stdev(Ws), 2),
            "std_H_cm": round(statistics.stdev(Hs), 2),
            "max_L_cm": max(Ls), "min_L_cm": min(Ls),
            "max_W_cm": max(Ws), "min_W_cm": min(Ws),
            "max_H_cm": max(Hs), "min_H_cm": min(Hs),
        }
    return out


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    lo, hi = int(k), int(k) + 1
    if hi >= len(s):
        return float(s[-1])
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))


def print_report(report: EvalReport) -> None:
    print()
    print("=" * 60)
    print("РЕЗУЛЬТАТЫ ОЦЕНКИ")
    print("=" * 60)
    print(f"Всего фото:      {report.n_total}")
    print(f"Успешно:         {report.n_completed} ({report.success_rate*100:.0f}%)")
    print(f"Провалено:       {report.n_failed}")
    print()
    print("Точность (MAE, см):")
    print(f"  L:       {report.mae_cm['L']:.1f}")
    print(f"  W:       {report.mae_cm['W']:.1f}")
    print(f"  H:       {report.mae_cm['H']:.1f}")
    print(f"  Overall: {report.mae_cm['overall']:.1f}  ← главная цифра")
    print()
    print("Медианная ошибка (см):")
    print(f"  L: {report.median_err_cm['L']:.1f}, W: {report.median_err_cm['W']:.1f}, "
          f"H: {report.median_err_cm['H']:.1f}, overall: {report.median_err_cm['overall']:.1f}")
    print()
    print("p95 ошибки (см):")
    print(f"  L: {report.p95_err_cm['L']:.1f}, W: {report.p95_err_cm['W']:.1f}, "
          f"H: {report.p95_err_cm['H']:.1f}, overall: {report.p95_err_cm['overall']:.1f}")
    print()
    print(f"Время инференса:  mean={report.mean_time_ms:.0f} мс, p95={report.p95_time_ms:.0f} мс")
    print()
    print(f"Источники дистанции: {dict(report.distance_source_dist)}")
    print()
    if report.variance_by_object:
        print("Variance по ракурсам (один объект, разные ракурсы):")
        for obj_id, stats in report.variance_by_object.items():
            n = stats["n_views"]
            print(f"  {obj_id} ({n} ракурсов): std L={stats['std_L_cm']:.1f}, "
                  f"W={stats['std_W_cm']:.1f}, H={stats['std_H_cm']:.1f} см")
    else:
        print("Variance по ракурсам: нет объектов с >=2 ракурсами в датасете")
    print("=" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parent.parent / "data",
                        help="папка с samples/ и annotations.json (default: data/)")
    parser.add_argument("--output", type=Path, default=None,
                        help="куда сохранить полный JSON-отчёт (default: results/eval_report.json)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path(__file__).resolve().parent.parent / "models" / "mobile_sam.pt",
    )
    args = parser.parse_args()

    config = CVConfig(
        mobile_sam_checkpoint=args.checkpoint,
        device=args.device,
        debug=False,
    )

    report = evaluate(args.dataset, config)
    print_report(report)

    output_path = args.output or (Path(__file__).resolve().parent.parent / "results" / "eval_report.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(asdict(report), f, ensure_ascii=False, indent=2)
    print(f"\nПолный отчёт сохранён: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
