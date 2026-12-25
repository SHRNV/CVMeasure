"""Оркестрация полного пайплайна: bytes → размеры коробки."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.cv.depth import DepthEstimator, DepthResult
from app.cv.obb import OBBCalculator, DimensionsResult
from app.cv.preprocessor import PreprocessResult, load_and_preprocess
from app.cv.reconstruction import (
    backproject,
    build_intrinsic_matrix,
    erode_mask,
    filter_by_depth_percentile,
    filter_outliers,
)
from app.cv.segmentor import SegmentationResult, Segmentor, estimate_distance_from_card


@dataclass
class CVConfig:
    mobile_sam_checkpoint: str | Path
    depth_model: str = "ZoeD_NK"
    device: str = "cuda"
    debug: bool = False
    distance_override_m: float | None = None  # принудительная дистанция до объекта
    mask_erosion_px: int = 5  # морфологическая эрозия маски (отрезает «бахрому» SAM)
    depth_percentile_low: float = 15.0  # отсекаем хвост точек по Z снизу
    depth_percentile_high: float = 85.0  # ... и сверху
    use_card_reference: bool = True  # искать в кадре банковскую карту как эталон масштаба
    obb_method: str = "auto"  # "pca" | "ransac" | "auto"


@dataclass
class MeasurementResult:
    length_cm: int
    width_cm: int
    height_cm: int
    volume_cm3: int
    confidence: float
    confidence_level: str
    processing_time_ms: int
    depth_source: str
    warnings: list[str] = field(default_factory=list)
    distance_m: float | None = None  # фактически использованная дистанция
    distance_source: str = "none"  # "card" | "exif" | "override" | "none"
    obb_method: str = "pca"  # "pca" | "ransac"
    n_planes: int = 0  # сколько плоскостей нашёл RANSAC (если применимо)


def _confidence_level(conf: float) -> str:
    if conf >= 0.75:
        return "high"
    if conf >= 0.5:
        return "medium"
    return "low"


def _aggregate_confidence(seg: SegmentationResult, depth: DepthResult, dims: DimensionsResult) -> float:
    base = 0.4 * seg.score + 0.4 * depth.confidence
    base += 0.2 if not dims.warnings else 0.1
    return float(np.clip(base, 0.0, 1.0))


class CVPipeline:
    def __init__(self, config: CVConfig):
        self.config = config
        self.segmentor = Segmentor(config.mobile_sam_checkpoint, config.device, debug=config.debug)
        self.depth_estimator = DepthEstimator(config.depth_model, config.device)
        self.obb = OBBCalculator(method=config.obb_method, debug=config.debug)

    def process_with_depth(
        self,
        image_bytes: bytes,
        depth_array: np.ndarray,
        intrinsics: np.ndarray,
        image_orig_size: tuple[int, int] | None = None,
        distance_override_m: float | None = None,
    ) -> MeasurementResult:
        """Альтернативный пайплайн: использует готовую depth-карту (LiDAR / другой источник).

        ZoeDepth не вызывается. Card detection не запускается. Калибровка масштаба
        пропускается (depth уже metric). Опционально можно scale через distance_override_m.

        Args:
            image_bytes: исходное RGB изображение (JPEG/PNG/HEIC).
            depth_array: numpy (H, W) float32, метры. Любое разрешение, ресайзится
                под маску SAM.
            intrinsics: numpy (3, 3) — K-матрица камеры. По умолчанию интерпретируется
                как K для preprocessed RGB (после ресайза до 1024 по длинной стороне);
                если задан image_orig_size, K автоматически пересчитывается.
            image_orig_size: (orig_w, orig_h) исходного RGB. Если задано —
                K интерпретируется как K для исходного RGB и масштабируется под
                preprocessed разрешение.
            distance_override_m: если задано, depth_array масштабируется так,
                чтобы медиана внутри маски = этому значению.
        """
        t0 = time.perf_counter()
        warnings_: list[str] = ["depth_source_lidar"]

        pre: PreprocessResult = load_and_preprocess(image_bytes)

        if self.config.debug:
            print(f"[debug-lidar] image: {pre.image_rgb.shape}, depth_array: {depth_array.shape}")

        # SAM на preprocessed RGB
        all_masks = self.segmentor.generate_all_masks(pre.image_rgb)
        seg = self.segmentor.choose_box(all_masks, pre.image_rgb.shape[:2])

        if self.config.mask_erosion_px > 0:
            eroded_mask = erode_mask(seg.mask, self.config.mask_erosion_px)
            if eroded_mask.sum() > 1000:
                seg = SegmentationResult(mask=eroded_mask, score=seg.score, bbox=seg.bbox)

        # Адаптируем K под preprocessed размер
        new_h, new_w = pre.image_rgb.shape[:2]
        if image_orig_size is not None:
            orig_w, orig_h = image_orig_size
            scale_x = new_w / float(orig_w)
            scale_y = new_h / float(orig_h)
            K = intrinsics.astype(np.float64).copy()
            K[0, 0] *= scale_x   # fx
            K[1, 1] *= scale_y   # fy
            K[0, 2] *= scale_x   # cx
            K[1, 2] *= scale_y   # cy
        else:
            K = intrinsics.astype(np.float64)

        if self.config.debug:
            print(f"[debug-lidar] K (scaled): fx={K[0,0]:.1f}, fy={K[1,1]:.1f}, cx={K[0,2]:.1f}, cy={K[1,2]:.1f}")

        # Resize depth до размера preprocessed RGB
        if depth_array.shape != (new_h, new_w):
            depth_map = _resize_depth(depth_array.astype(np.float32), (new_h, new_w))
        else:
            depth_map = depth_array.astype(np.float32)

        # Optional manual scale (если LiDAR недоступен или не точен)
        runtime_distance = distance_override_m or self.config.distance_override_m
        target_dist_m: float | None = None
        distance_source = "lidar"
        if runtime_distance is not None:
            current_median = float(np.median(depth_map[seg.mask]))
            if current_median > 0:
                scale = runtime_distance / current_median
                depth_map = depth_map * scale
                target_dist_m = runtime_distance
                distance_source = "lidar+override"
                warnings_.append(f"depth_scaled_to_{runtime_distance:.2f}m_via_override")

        if self.config.debug:
            d_in = depth_map[seg.mask]
            print(f"[debug-lidar] depth in mask: min={d_in.min():.3f}, median={np.median(d_in):.3f}, max={d_in.max():.3f}")

        # Backproject + filtering + OBB
        points = backproject(depth_map, seg.mask, K)
        if len(points) < 100:
            raise RuntimeError(f"Слишком мало 3D-точек объекта: {len(points)}")

        points = filter_outliers(points, k=20, std_ratio=2.0)
        points = filter_by_depth_percentile(
            points,
            low_pct=self.config.depth_percentile_low,
            high_pct=self.config.depth_percentile_high,
        )

        dims = self.obb.compute(points)
        warnings_.extend(dims.warnings)

        # Confidence для LiDAR-режима — выше дефолтной (т.к. depth точная)
        conf = float(np.clip(0.6 * seg.score + 0.3 + (0.1 if not dims.warnings else 0.05), 0.0, 1.0))
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        if target_dist_m is None:
            target_dist_m = float(np.median(depth_map[seg.mask]))

        return MeasurementResult(
            length_cm=dims.length_cm,
            width_cm=dims.width_cm,
            height_cm=dims.height_cm,
            volume_cm3=dims.volume_cm3,
            confidence=conf,
            confidence_level=_confidence_level(conf),
            processing_time_ms=elapsed_ms,
            depth_source="lidar",
            warnings=warnings_,
            distance_m=target_dist_m,
            distance_source=distance_source,
            obb_method=dims.method,
            n_planes=dims.n_planes,
        )

    def process(
        self,
        image_bytes: bytes,
        distance_override_m: float | None = None,
    ) -> MeasurementResult:
        """Запуск пайплайна на одном изображении.

        Args:
            image_bytes: байты исходного изображения (JPEG/PNG/HEIC).
            distance_override_m: дистанция до объекта в метрах. Если задана —
                перекрывает значение из CVConfig.distance_override_m и SubjectDistance EXIF.
        """
        t0 = time.perf_counter()
        warnings_: list[str] = []
        # runtime override > config > exif
        runtime_distance = distance_override_m or self.config.distance_override_m

        pre: PreprocessResult = load_and_preprocess(image_bytes)
        if not pre.metadata.exif_available:
            warnings_.append("exif_missing_using_defaults")

        if self.config.debug:
            print(f"[debug] image: {pre.image_rgb.shape}")
            sd = pre.metadata.subject_distance_m
            sd_str = f"{sd:.3f}m" if sd is not None else "—"
            print(
                f"[debug] camera: focal={pre.metadata.focal_length_mm:.2f}mm, "
                f"sensor_w={pre.metadata.sensor_width_mm:.2f}mm, exif={pre.metadata.exif_available}, "
                f"subject_distance={sd_str}"
            )

        # Один раз генерируем все маски SAM — потом выбираем box и card отдельно.
        all_masks = self.segmentor.generate_all_masks(pre.image_rgb)
        seg = self.segmentor.choose_box(all_masks, pre.image_rgb.shape[:2])
        depth = self.depth_estimator.estimate(pre.image_rgb)

        # Эрозия маски коробки — съедаем «бахрому» SAM (фон/тень).
        if self.config.mask_erosion_px > 0:
            eroded_mask = erode_mask(seg.mask, self.config.mask_erosion_px)
            if eroded_mask.sum() > 1000:
                seg = SegmentationResult(mask=eroded_mask, score=seg.score, bbox=seg.bbox)
                if self.config.debug:
                    print(f"[debug] mask erosion: {self.config.mask_erosion_px}px applied, "
                          f"new area={int(eroded_mask.sum())}px")

        if self.config.debug:
            mask_area = int(seg.mask.sum())
            mask_pct = 100.0 * mask_area / seg.mask.size
            print(f"[debug] mask: area={mask_area}px ({mask_pct:.1f}% of image), score={seg.score:.3f}, bbox={seg.bbox}")
            depth_in_mask = depth.depth_map
            if depth_in_mask.shape != seg.mask.shape:
                depth_in_mask = _resize_depth(depth_in_mask, seg.mask.shape)
            d_in = depth_in_mask[seg.mask]
            print(
                f"[debug] depth in mask (m): min={d_in.min():.3f}, "
                f"median={np.median(d_in):.3f}, mean={d_in.mean():.3f}, max={d_in.max():.3f}"
            )
            print(
                f"[debug] depth global (m): min={depth.depth_map.min():.3f}, "
                f"max={depth.depth_map.max():.3f}, conf={depth.confidence:.3f}"
            )

        K = build_intrinsic_matrix(
            focal_length_mm=pre.metadata.focal_length_mm,
            sensor_width_mm=pre.metadata.sensor_width_mm,
            image_width_px=pre.metadata.width_px,
            image_height_px=pre.metadata.height_px,
        )
        if self.config.debug:
            fx = K[0, 0]
            print(f"[debug] K: fx=fy={fx:.1f}px, cx={K[0,2]:.1f}, cy={K[1,2]:.1f}")

        # Карта глубины может прийти не в том же разрешении — приведём.
        if depth.depth_map.shape != seg.mask.shape:
            depth_map = _resize_depth(depth.depth_map, seg.mask.shape)
        else:
            depth_map = depth.depth_map

        # Источники дистанции в порядке приоритета:
        #   1. runtime override (CLI/API param)
        #   2. эталонная карта в кадре (auto)
        #   3. EXIF SubjectDistance (если iPhone сохранил)
        target_dist_m: float | None = runtime_distance
        distance_source = "override" if runtime_distance else "none"

        if target_dist_m is None and self.config.use_card_reference:
            box_median_depth = float(np.median(depth_map[seg.mask])) if seg.mask.any() else None
            card = self.segmentor.choose_card(
                masks=all_masks,
                shape=pre.image_rgb.shape[:2],
                box_mask=seg.mask,
                depth_map=depth_map,
                box_median_depth=box_median_depth,
            )
            if card is not None:
                fx_px = float(K[0, 0])
                try:
                    # Используем ориентированный long_side (через minAreaRect), если доступен —
                    # это геометрически точно для повёрнутых карт. Откат на axis-aligned bbox
                    # сохранён для совместимости.
                    card_long = card.oriented_long_side_px if card.oriented_long_side_px is not None else card.bbox
                    card_distance = estimate_distance_from_card(card_long, fx_px)
                    if 0.05 < card_distance < 5.0:
                        target_dist_m = card_distance
                        distance_source = "card"
                        if self.config.debug:
                            long_str = (
                                f"{card_long}px (oriented)" if isinstance(card_long, int)
                                else f"{max(card.bbox[2]-card.bbox[0], card.bbox[3]-card.bbox[1])}px (bbox)"
                            )
                            print(f"[debug] card found: long_side={long_str}, distance={card_distance:.3f}m")
                        warnings_.append(f"distance_from_card_{card_distance:.2f}m")
                    elif self.config.debug:
                        print(f"[debug] card distance {card_distance:.3f}m out of range, ignored")
                except Exception as e:
                    if self.config.debug:
                        print(f"[debug] card distance estimation failed: {e}")
            elif self.config.debug:
                print("[debug] no reference card found in frame")

        if target_dist_m is None and pre.metadata.subject_distance_m is not None:
            target_dist_m = pre.metadata.subject_distance_m
            distance_source = "exif"

        if target_dist_m is not None:
            current_median = float(np.median(depth_map[seg.mask]))
            if current_median > 0:
                scale = target_dist_m / current_median
                depth_map = depth_map * scale
                if self.config.debug:
                    print(
                        f"[debug] depth scaled by {scale:.4f} ({distance_source}): "
                        f"target_median={target_dist_m:.3f}m, was={current_median:.3f}m"
                    )
                warnings_.append(f"depth_scaled_to_{target_dist_m:.2f}m_via_{distance_source}")
        else:
            warnings_.append("no_distance_reference_found")

        points = backproject(depth_map, seg.mask, K)
        if self.config.debug:
            print(f"[debug] points after backproject: {len(points)}")
            if len(points) > 0:
                print(
                    f"[debug] points range (m): "
                    f"x=[{points[:,0].min():.3f}..{points[:,0].max():.3f}], "
                    f"y=[{points[:,1].min():.3f}..{points[:,1].max():.3f}], "
                    f"z=[{points[:,2].min():.3f}..{points[:,2].max():.3f}]"
                )
        if len(points) < 100:
            raise RuntimeError(f"Слишком мало 3D-точек объекта: {len(points)}")

        points = filter_outliers(points, k=20, std_ratio=2.0)
        if self.config.debug:
            print(f"[debug] points after outlier filter: {len(points)}")

        # Depth-based фильтр: оставляем точки в центральном диапазоне Z, отрезая хвосты
        # точек с фона (стол, тени, продолжение сцены).
        points = filter_by_depth_percentile(
            points,
            low_pct=self.config.depth_percentile_low,
            high_pct=self.config.depth_percentile_high,
        )
        if self.config.debug:
            print(
                f"[debug] points after depth-percentile [{self.config.depth_percentile_low:.0f},"
                f"{self.config.depth_percentile_high:.0f}]: {len(points)}"
            )
            if len(points) > 0:
                print(
                    f"[debug] filtered points range (m): "
                    f"x=[{points[:,0].min():.3f}..{points[:,0].max():.3f}], "
                    f"y=[{points[:,1].min():.3f}..{points[:,1].max():.3f}], "
                    f"z=[{points[:,2].min():.3f}..{points[:,2].max():.3f}]"
                )

        dims = self.obb.compute(points)
        if self.config.debug:
            method_str = f"{dims.method}" + (f" ({dims.n_planes} planes)" if dims.method == "ransac" else "")
            print(
                f"[debug] OBB cm: L={dims.length_cm}, W={dims.width_cm}, H={dims.height_cm} "
                f"[method={method_str}, warnings={dims.warnings}]"
            )
        warnings_.extend(dims.warnings)

        conf = _aggregate_confidence(seg, depth, dims)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        return MeasurementResult(
            length_cm=dims.length_cm,
            width_cm=dims.width_cm,
            height_cm=dims.height_cm,
            volume_cm3=dims.volume_cm3,
            confidence=conf,
            confidence_level=_confidence_level(conf),
            processing_time_ms=elapsed_ms,
            depth_source=depth.source,
            warnings=warnings_,
            distance_m=target_dist_m,
            distance_source=distance_source,
            obb_method=dims.method,
            n_planes=dims.n_planes,
        )


def _resize_depth(depth: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    import cv2
    h, w = target_shape
    return cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
