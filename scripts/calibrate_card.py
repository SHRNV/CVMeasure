"""Диагностический прогон choose_card на изолированных фото карты.

Запускает SAM на каждом фото из data/card_calibration/, прогоняет choose_card в двух
режимах:
  v1  — текущая логика (axis-aligned bbox)
  v2  — улучшенная (size_bonus в ранкер + minAreaRect для оценки дистанции)

На изолированных кадрах (где в сцене только карта на однотонном фоне) ожидается:
  * Detection rate близко к 100 %
  * Дистанции, считанные через bbox и minAreaRect, должны быть близки для прямых
    кадров и расходиться для повёрнутых (bbox завышает long_side при повороте → дистанция занижается)
  * SAM может предлагать несколько кандидатов с похожим aspect (текстуры на столе,
    блики и т.п.) — посмотрим топ-3 на каждом фото

Запуск:
    python scripts/calibrate_card.py
    python scripts/calibrate_card.py --photos data/card_calibration
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import numpy as np
import cv2

from app.cv.preprocessor import load_and_preprocess
from app.cv.segmentor import (
    Segmentor,
    CARD_REAL_LONG_SIDE_M,
    CARD_ASPECT_RATIO,
    CARD_ASPECT_TOLERANCE,
    MIN_CARD_AREA_FRAC,
    MAX_CARD_AREA_FRAC,
)
from app.cv.reconstruction import build_intrinsic_matrix


IMG_EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png"}


@dataclass
class CardCandidate:
    rank_v1: int                # позиция в текущем ранжировании
    rank_v2: int                # позиция в улучшенном
    bbox: tuple[int, int, int, int]
    area_frac: float
    bbox_long_side_px: int
    oriented_long_side_px: int
    aspect_bbox: float
    aspect_oriented: float
    density: float              # area / oriented_rect_area
    iou: float
    stab: float
    distance_via_bbox_m: float
    distance_via_oriented_m: float
    score_v1: float
    score_v2: float


@dataclass
class PhotoResult:
    image: str
    detected_v1: bool
    detected_v2: bool
    fx_px_preprocessed: float
    n_candidates: int            # сколько прошли начальные фильтры
    chosen_v1: CardCandidate | None = None
    chosen_v2: CardCandidate | None = None
    all_candidates: list[CardCandidate] = field(default_factory=list)
    error: str | None = None


def compute_oriented(mask: np.ndarray) -> tuple[int, int, float, float]:
    """Возвращает (long_side, short_side, aspect, density). Density = area_mask / area_oriented_rect."""
    m_uint = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m_uint, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0, 0.0, 0.0
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 4:
        return 0, 0, 0.0, 0.0
    (_cx, _cy), (rect_w, rect_h), _angle = cv2.minAreaRect(cnt)
    long_side = max(rect_w, rect_h)
    short_side = min(rect_w, rect_h)
    aspect = long_side / short_side if short_side > 0 else 0.0
    rect_area = long_side * short_side
    density = float(mask.sum()) / rect_area if rect_area > 0 else 0.0
    return int(long_side), int(short_side), float(aspect), float(density)


def score_v1(aspect_diff: float, iou: float, stab: float, depth_diff_norm: float) -> float:
    """Текущая логика choose_card."""
    return (
        0.5 * (1.0 - aspect_diff / CARD_ASPECT_TOLERANCE)
        + 0.3 * iou
        + 0.2 * stab
        - 0.2 * depth_diff_norm
    )


def score_v2(aspect_diff: float, iou: float, stab: float, depth_diff_norm: float,
             oriented_long: int, frame_diag: float) -> float:
    """Улучшенная: добавлен size_bonus, ничего не убрано из фильтров.

    size_score = min(long_side / diag * 5, 1.0)  → насыщается при long_side ≥ 20 % диагонали
    """
    size_score = min(oriented_long / frame_diag * 5, 1.0)
    return (
        0.4 * (1.0 - aspect_diff / CARD_ASPECT_TOLERANCE)
        + 0.2 * iou
        + 0.1 * stab
        + 0.3 * size_score
        - 0.2 * depth_diff_norm
    )


def collect_candidates(masks: list[dict], shape: tuple[int, int], fx_px: float) -> list[CardCandidate]:
    h, w = shape
    img_area = h * w
    frame_diag = float(np.hypot(h, w))

    raw: list[CardCandidate] = []
    for m in masks:
        area = float(m["area"])
        area_frac = area / img_area
        if not (MIN_CARD_AREA_FRAC <= area_frac <= MAX_CARD_AREA_FRAC):
            continue

        x, y, bw, bh = m["bbox"]
        if bw < 10 or bh < 10:
            continue

        long_side_bbox = max(bw, bh)
        short_side_bbox = min(bw, bh)
        aspect_bbox = long_side_bbox / short_side_bbox
        aspect_diff = abs(aspect_bbox - CARD_ASPECT_RATIO) / CARD_ASPECT_RATIO
        if aspect_diff > CARD_ASPECT_TOLERANCE:
            continue

        m_seg = m["segmentation"].astype(bool)
        ori_long, ori_short, ori_aspect, density = compute_oriented(m_seg)
        if ori_long <= 0:
            continue

        iou = float(m.get("predicted_iou", 0.0))
        stab = float(m.get("stability_score", 0.0))

        # без depth в этом тесте
        depth_diff = 0.0

        s1 = score_v1(aspect_diff, iou, stab, depth_diff)
        s2 = score_v2(aspect_diff, iou, stab, depth_diff, ori_long, frame_diag)

        dist_bbox = float(fx_px * CARD_REAL_LONG_SIDE_M / long_side_bbox)
        dist_ori = float(fx_px * CARD_REAL_LONG_SIDE_M / ori_long) if ori_long > 0 else 0.0

        raw.append(CardCandidate(
            rank_v1=0, rank_v2=0,
            bbox=(int(x), int(y), int(x + bw), int(y + bh)),
            area_frac=area_frac,
            bbox_long_side_px=int(long_side_bbox),
            oriented_long_side_px=ori_long,
            aspect_bbox=float(aspect_bbox),
            aspect_oriented=float(ori_aspect),
            density=float(density),
            iou=iou, stab=stab,
            distance_via_bbox_m=dist_bbox,
            distance_via_oriented_m=dist_ori,
            score_v1=s1, score_v2=s2,
        ))

    # ранжируем по v1 и v2
    sorted_v1 = sorted(enumerate(raw), key=lambda t: -t[1].score_v1)
    sorted_v2 = sorted(enumerate(raw), key=lambda t: -t[1].score_v2)
    for rank, (orig_idx, _) in enumerate(sorted_v1, 1):
        raw[orig_idx].rank_v1 = rank
    for rank, (orig_idx, _) in enumerate(sorted_v2, 1):
        raw[orig_idx].rank_v2 = rank
    return raw


def process(photos_dir: Path, checkpoint: str, device: str) -> list[PhotoResult]:
    print(f"Загружаем SAM (device={device})…")
    segmentor = Segmentor(checkpoint, device=device, debug=False)
    files = sorted(p for p in photos_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    print(f"Готов. Прогоняем {len(files)} калибровочных кадров.\n")

    results: list[PhotoResult] = []
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f.name}", end=" ", flush=True)
        try:
            with open(f, "rb") as fh:
                img_bytes = fh.read()
            pre = load_and_preprocess(img_bytes)
            new_h, new_w = pre.image_rgb.shape[:2]
            K_orig = build_intrinsic_matrix(
                focal_length_mm=pre.metadata.focal_length_mm,
                sensor_width_mm=pre.metadata.sensor_width_mm,
                image_width_px=pre.metadata.width_px,
                image_height_px=pre.metadata.height_px,
            )
            fx_orig = float(K_orig[0, 0])
            scale_factor = new_w / pre.metadata.width_px
            fx_pre = fx_orig * scale_factor

            all_masks = segmentor.generate_all_masks(pre.image_rgb)
            candidates = collect_candidates(all_masks, (new_h, new_w), fx_pre)

            if not candidates:
                print("✗ нет кандидатов")
                results.append(PhotoResult(
                    image=f.name, detected_v1=False, detected_v2=False,
                    fx_px_preprocessed=fx_pre, n_candidates=0,
                ))
                continue

            chosen_v1 = min(candidates, key=lambda c: c.rank_v1)
            chosen_v2 = min(candidates, key=lambda c: c.rank_v2)
            print(
                f"✓ cand={len(candidates)} v1: long_bbox={chosen_v1.bbox_long_side_px}px "
                f"dist_bbox={chosen_v1.distance_via_bbox_m:.3f}m  "
                f"v2: long_ori={chosen_v2.oriented_long_side_px}px "
                f"dist_ori={chosen_v2.distance_via_oriented_m:.3f}m"
                + (" [same]" if chosen_v1.bbox == chosen_v2.bbox else " [DIFF]")
            )
            results.append(PhotoResult(
                image=f.name,
                detected_v1=True, detected_v2=True,
                fx_px_preprocessed=fx_pre,
                n_candidates=len(candidates),
                chosen_v1=chosen_v1, chosen_v2=chosen_v2,
                all_candidates=candidates,
            ))
        except Exception as e:
            print(f"✗ {type(e).__name__}: {e}")
            results.append(PhotoResult(
                image=f.name, detected_v1=False, detected_v2=False,
                fx_px_preprocessed=0.0, n_candidates=0, error=f"{type(e).__name__}:{e}"
            ))
    return results


def summarize(results: list[PhotoResult]) -> dict:
    n_total = len(results)
    n_with_candidates = sum(1 for r in results if r.n_candidates > 0)
    n_v1_v2_same = sum(1 for r in results if r.chosen_v1 and r.chosen_v2 and r.chosen_v1.bbox == r.chosen_v2.bbox)
    n_v1_v2_diff = sum(1 for r in results if r.chosen_v1 and r.chosen_v2 and r.chosen_v1.bbox != r.chosen_v2.bbox)

    # Стабильность дистанции через bbox vs oriented (на тех же выбранных масках v1)
    bbox_distances = [r.chosen_v1.distance_via_bbox_m for r in results if r.chosen_v1]
    ori_distances = [r.chosen_v1.distance_via_oriented_m for r in results if r.chosen_v1]
    bbox_vs_ori_diff = [
        abs(r.chosen_v1.distance_via_bbox_m - r.chosen_v1.distance_via_oriented_m) * 100
        for r in results if r.chosen_v1
    ]

    s = {
        "n_total": n_total,
        "detection_rate": n_with_candidates / max(n_total, 1),
        "n_v1_v2_chose_same": n_v1_v2_same,
        "n_v1_v2_chose_different": n_v1_v2_diff,
    }
    if bbox_vs_ori_diff:
        import statistics
        s["distance_bbox_minus_oriented_cm"] = {
            "mean": float(statistics.mean(bbox_vs_ori_diff)),
            "median": float(statistics.median(bbox_vs_ori_diff)),
            "max": float(max(bbox_vs_ori_diff)),
        }
    if bbox_distances:
        s["distance_via_bbox_m"] = {
            "min": float(min(bbox_distances)),
            "max": float(max(bbox_distances)),
            "mean": float(np.mean(bbox_distances)),
        }
    return s


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", default="data/card_calibration")
    parser.add_argument("--output", default="results/card_calibration.json")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    photos_dir = Path(args.photos)
    output_path = Path(args.output)
    checkpoint = args.checkpoint or os.environ.get("MOBILE_SAM_CHECKPOINT", "models/mobile_sam.pt")

    t0 = time.perf_counter()
    results = process(photos_dir, checkpoint, args.device)
    elapsed = time.perf_counter() - t0

    summary = summarize(results)
    summary["elapsed_seconds"] = elapsed

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_image": [asdict(r) for r in results]}, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТЫ ДИАГНОСТИКИ choose_card")
    print("=" * 60)
    print(f"Всего фото:                   {summary['n_total']}")
    print(f"С хотя бы 1 кандидатом:       {int(summary['detection_rate'] * summary['n_total'])} ({100*summary['detection_rate']:.0f} %)")
    print(f"v1 и v2 выбрали ОДНУ маску:   {summary['n_v1_v2_chose_same']}")
    print(f"v1 и v2 выбрали РАЗНЫЕ:       {summary['n_v1_v2_chose_different']}")
    if "distance_bbox_minus_oriented_cm" in summary:
        d = summary["distance_bbox_minus_oriented_cm"]
        print(f"\n|dist_bbox − dist_oriented|:  mean={d['mean']:.2f} см  median={d['median']:.2f} см  max={d['max']:.2f} см")
    if "distance_via_bbox_m" in summary:
        d = summary["distance_via_bbox_m"]
        print(f"Диапазон оценённых дистанций: {d['min']:.3f}–{d['max']:.3f} м (mean {d['mean']:.3f})")
    print(f"\nВремя: {elapsed:.1f} сек")
    print(f"Полный отчёт: {output_path}")

    # Распределение по числу кандидатов
    print("\nЧисло кандидатов на кадр (распределение):")
    from collections import Counter
    cnt = Counter(r.n_candidates for r in results)
    for n_c in sorted(cnt):
        print(f"  {n_c} кандидатов: {cnt[n_c]} фото")

    return 0


if __name__ == "__main__":
    sys.exit(main())
