"""MobileSAM wrapper: автоматическая сегментация + выбор маски коробки и эталонной карты."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class SegmentationResult:
    mask: np.ndarray
    score: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2 (axis-aligned)
    oriented_long_side_px: int | None = None  # длинная сторона minAreaRect для карты


# --- параметры выбора маски коробки ---
MIN_BOX_AREA_FRAC = 0.02
MAX_BOX_AREA_FRAC = 0.45

# --- параметры выбора эталонной карты (ID-1: 85.6 × 54 мм, aspect ≈ 1.586) ---
CARD_REAL_LONG_SIDE_M = 0.0856
CARD_ASPECT_RATIO = 85.6 / 54.0  # ≈ 1.586
CARD_ASPECT_TOLERANCE = 0.30  # допуск ±30% (учитывает перспективу)
MIN_CARD_AREA_FRAC = 0.003
MAX_CARD_AREA_FRAC = 0.08


class Segmentor:
    def __init__(self, checkpoint: str | Path, device: str = "cuda", debug: bool = False):
        from mobile_sam import SamAutomaticMaskGenerator, sam_model_registry

        self.device = device
        self.debug = debug
        sam = sam_model_registry["vit_t"](checkpoint=str(checkpoint))
        sam.to(device=device)
        sam.eval()
        self._mask_generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=32,
            pred_iou_thresh=0.86,
            stability_score_thresh=0.92,
            min_mask_region_area=2000,
        )

    @torch.inference_mode()
    def generate_all_masks(self, image_rgb: np.ndarray) -> list[dict]:
        """Дорогой вызов: запускаем SAM-генератор и возвращаем все кандидаты."""
        masks = self._mask_generator.generate(image_rgb)
        if not masks:
            raise RuntimeError("MobileSAM не нашёл ни одной маски на изображении")
        return masks

    @torch.inference_mode()
    def segment(self, image_rgb: np.ndarray) -> SegmentationResult:
        """Совместимость с прошлым API: только маска коробки."""
        all_masks = self.generate_all_masks(image_rgb)
        return self.choose_box(all_masks, image_rgb.shape[:2])

    def choose_box(self, masks: list[dict], shape: tuple[int, int]) -> SegmentationResult:
        h, w = shape
        cx, cy = w / 2.0, h / 2.0
        img_area = h * w

        scored: list[tuple[float, dict, dict]] = []
        for m in masks:
            area = float(m["area"])
            area_frac = area / img_area
            x, y, bw, bh = m["bbox"]
            mask_cx = x + bw / 2.0
            mask_cy = y + bh / 2.0
            dist_norm = np.sqrt((mask_cx - cx) ** 2 + (mask_cy - cy) ** 2) / np.sqrt(cx**2 + cy**2)
            touches_edge = x <= 1 or y <= 1 or (x + bw) >= w - 1 or (y + bh) >= h - 1
            iou = float(m.get("predicted_iou", 0.0))
            stab = float(m.get("stability_score", 0.0))

            valid_size = MIN_BOX_AREA_FRAC <= area_frac <= MAX_BOX_AREA_FRAC

            edge_penalty = 0.5 if touches_edge else 0.0
            score = (
                0.4 * iou
                + 0.2 * stab
                + 0.3 * (1.0 - dist_norm)
                + 0.1 * min(area_frac / 0.30, 1.0)
                - edge_penalty
            )
            if not valid_size:
                score -= 1.0

            scored.append(
                (
                    score,
                    m,
                    {
                        "area_frac": area_frac,
                        "dist_norm": float(dist_norm),
                        "touches_edge": touches_edge,
                        "iou": iou,
                        "stab": stab,
                        "valid_size": valid_size,
                        "bbox": (int(x), int(y), int(x + bw), int(y + bh)),
                    },
                )
            )

        scored.sort(key=lambda t: t[0], reverse=True)

        if self.debug:
            print(f"[debug] segmentor box: {len(masks)} candidates, top-5 ranked:")
            for i, (sc, _, info) in enumerate(scored[:5], 1):
                print(
                    f"[debug]   #{i} score={sc:.3f} area_frac={info['area_frac']:.3f} "
                    f"dist={info['dist_norm']:.2f} edge={info['touches_edge']} "
                    f"iou={info['iou']:.2f} stab={info['stab']:.2f} valid={info['valid_size']} "
                    f"bbox={info['bbox']}"
                )

        best = scored[0][1]
        return self._to_result(best)

    def choose_card(
        self,
        masks: list[dict],
        shape: tuple[int, int],
        box_mask: np.ndarray | None = None,
        depth_map: np.ndarray | None = None,
        box_median_depth: float | None = None,
    ) -> SegmentationResult | None:
        """Найти маску, похожую на банковскую карту.

        Критерии:
        - Площадь 0.3-8% кадра
        - Aspect ratio bbox в диапазоне [card_aspect/(1+tol), card_aspect×(1+tol)]
        - Не пересекается с маской коробки (если она дана)
        - На той же глубине что и коробка (если depth_map дан)
        """
        h, w = shape
        img_area = h * w

        candidates: list[tuple[float, dict, dict]] = []
        for m in masks:
            area = float(m["area"])
            area_frac = area / img_area
            if not (MIN_CARD_AREA_FRAC <= area_frac <= MAX_CARD_AREA_FRAC):
                continue

            x, y, bw, bh = m["bbox"]
            if bw < 10 or bh < 10:
                continue

            # aspect ratio bbox: long_side/short_side
            long_side = max(bw, bh)
            short_side = min(bw, bh)
            aspect = long_side / short_side
            aspect_diff = abs(aspect - CARD_ASPECT_RATIO) / CARD_ASPECT_RATIO
            if aspect_diff > CARD_ASPECT_TOLERANCE:
                continue

            # Если есть маска коробки — отсекаем сильно пересекающиеся
            if box_mask is not None:
                m_seg = m["segmentation"].astype(bool)
                overlap = float(np.logical_and(m_seg, box_mask).sum())
                if overlap / max(m_seg.sum(), 1) > 0.30:
                    continue

            # Если есть depth_map и box_median_depth — карта должна быть на схожей глубине
            depth_diff_norm = 0.0
            if depth_map is not None and box_median_depth is not None and box_median_depth > 0:
                m_seg = m["segmentation"].astype(bool)
                if depth_map.shape != m_seg.shape:
                    import cv2
                    depth_for_card = cv2.resize(depth_map, (m_seg.shape[1], m_seg.shape[0]), interpolation=cv2.INTER_LINEAR)
                else:
                    depth_for_card = depth_map
                d_card = depth_for_card[m_seg]
                if len(d_card) == 0:
                    continue
                card_median = float(np.median(d_card))
                depth_diff_norm = abs(card_median - box_median_depth) / box_median_depth
                # Карта должна быть в пределах ±50% глубины коробки (обычно лежит рядом)
                if depth_diff_norm > 0.5:
                    continue

            iou = float(m.get("predicted_iou", 0.0))
            stab = float(m.get("stability_score", 0.0))

            # Ориентированный long_side через minAreaRect — для точной оценки дистанции
            # на повёрнутых картах. Также используется в ранкере (size_score).
            import cv2 as _cv2
            m_seg_uint = m["segmentation"].astype(np.uint8)
            contours, _ = _cv2.findContours(m_seg_uint, _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cnt = max(contours, key=_cv2.contourArea)
                if len(cnt) >= 4:
                    (_cx, _cy), (rect_w, rect_h), _ang = _cv2.minAreaRect(cnt)
                    oriented_long_px = int(max(rect_w, rect_h))
                else:
                    oriented_long_px = int(long_side)
            else:
                oriented_long_px = int(long_side)

            # Size-score: насыщается при oriented_long >= 20 % диагонали кадра.
            # Награждает крупные маски — настоящая карта на близкой съёмке должна
            # быть существенно больше случайных card-shaped артефактов (наклеек, кнопок).
            frame_diag = float(np.hypot(h, w))
            size_score = min(oriented_long_px / frame_diag * 5.0, 1.0)

            # ранжирование: aspect + iou + stab + size − depth_diff
            score = (
                0.40 * (1.0 - aspect_diff / CARD_ASPECT_TOLERANCE)
                + 0.20 * iou
                + 0.10 * stab
                + 0.30 * size_score
                - 0.20 * depth_diff_norm
            )
            candidates.append(
                (
                    score,
                    m,
                    {
                        "area_frac": area_frac,
                        "aspect": aspect,
                        "aspect_diff": aspect_diff,
                        "long_side_px": int(long_side),
                        "short_side_px": int(short_side),
                        "oriented_long_side_px": oriented_long_px,
                        "size_score": size_score,
                        "depth_diff_norm": depth_diff_norm,
                        "bbox": (int(x), int(y), int(x + bw), int(y + bh)),
                    },
                )
            )

        if not candidates:
            if self.debug:
                print("[debug] segmentor card: 0 candidates pass filters")
            return None

        # Containment-фильтр: убираем кандидатов, которые целиком вложены в более крупного
        # card-aspect кандидата. Это снимает класс ошибок «SAM нашёл и карту, и её фрагмент»
        # (чип, графика на карте, контрастная зона), где ранкер мог предпочесть фрагмент.
        # Также снимает случай, когда крупный card-aspect фрагмент объекта (например наклейка
        # на коробке) включает в себя более мелкий — оставляем более крупный.
        filtered_candidates: list[tuple[float, dict, dict]] = []
        for i, (sc_a, mask_a, info_a) in enumerate(candidates):
            a_seg = mask_a["segmentation"].astype(bool)
            a_area = float(a_seg.sum())
            is_contained = False
            for j, (sc_b, mask_b, info_b) in enumerate(candidates):
                if i == j:
                    continue
                b_seg = mask_b["segmentation"].astype(bool)
                b_area = float(b_seg.sum())
                # Кандидат B должен быть существенно крупнее A — иначе это «равноценные»
                # маски, между ними выбирает ранкер.
                if b_area < a_area * 1.10:
                    continue
                # Сколько A пересекается с B
                intersect = float(np.logical_and(a_seg, b_seg).sum())
                if intersect / max(a_area, 1.0) >= 0.85:
                    is_contained = True
                    if self.debug:
                        print(
                            f"[debug] card containment: removing inner candidate "
                            f"(long={info_a['oriented_long_side_px']}px, "
                            f"contained in outer long={info_b['oriented_long_side_px']}px)"
                        )
                    break
            if not is_contained:
                filtered_candidates.append((sc_a, mask_a, info_a))

        if not filtered_candidates:
            # Все кандидаты вложены — крайне маловероятно, но на всякий случай — возвращаемся к исходному набору
            filtered_candidates = candidates

        filtered_candidates.sort(key=lambda t: t[0], reverse=True)

        if self.debug:
            print(
                f"[debug] segmentor card: {len(candidates)} candidates pre-containment, "
                f"{len(filtered_candidates)} post-containment, top-5:"
            )
            for i, (sc, _, info) in enumerate(filtered_candidates[:5], 1):
                print(
                    f"[debug]   #{i} score={sc:.3f} area_frac={info['area_frac']:.4f} "
                    f"aspect={info['aspect']:.2f} (diff={info['aspect_diff']:.2f}) "
                    f"long_bbox={info['long_side_px']}px long_ori={info['oriented_long_side_px']}px "
                    f"size_score={info['size_score']:.2f} depth_diff={info['depth_diff_norm']:.2f}"
                )

        best_score, best_mask, best_info = filtered_candidates[0]
        result = self._to_result(best_mask)
        result.oriented_long_side_px = best_info["oriented_long_side_px"]
        return result

    def _to_result(self, m: dict) -> SegmentationResult:
        seg_mask = m["segmentation"].astype(bool)
        score = float(m.get("predicted_iou", m.get("stability_score", 0.0)))
        bbox = self._mask_bbox(seg_mask)
        return SegmentationResult(mask=seg_mask, score=score, bbox=bbox)

    @staticmethod
    def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return (0, 0, 0, 0)
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def estimate_distance_from_card(
    card_long_side_px: int | float | tuple[int, int, int, int],
    focal_px: float,
    card_real_long_side_m: float = CARD_REAL_LONG_SIDE_M,
) -> float:
    """Геометрическая оценка дистанции до карты.

    distance = focal_px × W_real / W_pixels.

    Args:
        card_long_side_px: длинная сторона карты в пикселях. Принимается:
            • число — ориентированный long side из cv2.minAreaRect (рекомендуется,
              геометрически точно для повёрнутых в кадре карт);
            • кортеж (x1, y1, x2, y2) — axis-aligned bbox (legacy, завышает long_side
              для повёрнутых карт → даёт заниженную дистанцию).
    """
    if isinstance(card_long_side_px, tuple):
        x1, y1, x2, y2 = card_long_side_px
        long_side_px = max(x2 - x1, y2 - y1)
    else:
        long_side_px = float(card_long_side_px)
    if long_side_px <= 0:
        raise ValueError("Card long side has zero size")
    return float(focal_px * card_real_long_side_m / long_side_px)
