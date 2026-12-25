"""CLI-обёртка: путь к фото → размеры коробки. Для отладки и демо.

Запуск:
    python scripts/measure_one.py data/samples/box1.jpg
    python scripts/measure_one.py data/samples/box1.jpg --debug --distance 0.3 --save-mask out.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.cv.pipeline import CVConfig, CVPipeline
from app.cv.preprocessor import load_and_preprocess
from app.cv.reconstruction import erode_mask


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "models" / "mobile_sam.pt",
    )
    parser.add_argument("--json", action="store_true", help="вывести JSON вместо человекочитаемого")
    parser.add_argument("--debug", action="store_true", help="печатать промежуточные значения пайплайна")
    parser.add_argument(
        "--distance",
        type=float,
        default=None,
        help="дистанция от камеры до объекта в метрах (override). "
             "Если задано — масштабируем ZoeDepth так, чтобы медиана глубины в маске = этому значению.",
    )
    parser.add_argument(
        "--erosion",
        type=int,
        default=5,
        help="морфологическая эрозия маски в пикселях (по умолчанию 5). "
             "Увеличивай (10-25), если маска SAM захватывает тень/фон вокруг объекта.",
    )
    parser.add_argument(
        "--depth-pct-low",
        type=float,
        default=15.0,
        help="нижний перцентиль для отсечения хвоста точек по Z (по умолчанию 15)",
    )
    parser.add_argument(
        "--depth-pct-high",
        type=float,
        default=85.0,
        help="верхний перцентиль для отсечения хвоста точек по Z (по умолчанию 85)",
    )
    parser.add_argument(
        "--save-mask",
        type=Path,
        default=None,
        help="сохранить overlay маски (пурпурная заливка на исходном фото) для визуальной проверки",
    )
    args = parser.parse_args()

    if not args.image.exists():
        print(f"Файл не найден: {args.image}", file=sys.stderr)
        return 1

    if not args.checkpoint.exists():
        print(
            f"MobileSAM checkpoint не найден: {args.checkpoint}\n"
            "Запусти: python scripts/download_models.py",
            file=sys.stderr,
        )
        return 1

    config = CVConfig(
        mobile_sam_checkpoint=args.checkpoint,
        device=args.device,
        debug=args.debug,
        distance_override_m=args.distance,
        mask_erosion_px=args.erosion,
        depth_percentile_low=args.depth_pct_low,
        depth_percentile_high=args.depth_pct_high,
    )
    pipeline = CVPipeline(config)

    image_bytes = args.image.read_bytes()
    result = pipeline.process(image_bytes)

    # Опционально сохранить overlay маски для визуальной проверки
    if args.save_mask:
        pre = load_and_preprocess(image_bytes)
        seg = pipeline.segmentor.segment(pre.image_rgb)
        mask = seg.mask
        if config.mask_erosion_px > 0:
            mask = erode_mask(mask, config.mask_erosion_px)
        overlay = pre.image_rgb.copy()
        # пурпурный (255, 0, 255), смешать 50/50 в области маски
        purple = np.array([255, 0, 255], dtype=np.uint8)
        overlay[mask] = (overlay[mask].astype(np.int32) // 2 + purple // 2).astype(np.uint8)
        Image.fromarray(overlay).save(args.save_mask)
        print(f"Overlay saved: {args.save_mask}")

    if args.json:
        print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
    else:
        print(f"Файл:        {args.image.name}")
        print(f"Размеры:     {result.length_cm} × {result.width_cm} × {result.height_cm} см")
        print(f"Объём:       {result.volume_cm3} см³")
        print(f"Уверенность: {result.confidence:.2f} ({result.confidence_level})")
        print(f"Время:       {result.processing_time_ms} мс")
        print(f"Источник:    {result.depth_source}")
        if result.warnings:
            print(f"Warnings:    {', '.join(result.warnings)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
