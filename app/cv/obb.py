"""Oriented Bounding Box через PCA + размеры коробки в см.

Доступны два метода:
- PCA-OBB: быстро, но переоценивает L при угловой съёмке (диагональ 3 граней)
- RANSAC plane-based OBB: находит реальные грани коробки → точные L/W/H

Используется автоматический выбор: пробуем RANSAC, если найдено >=2
ортогональные плоскости — берём его. Иначе fallback на PCA.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.cv.reconstruction import (
    dimensions_from_planes,
    find_box_planes,
    planes_orthogonality_score,
)


@dataclass
class DimensionsResult:
    length_cm: int
    width_cm: int
    height_cm: int
    volume_cm3: int
    warnings: list[str] = field(default_factory=list)
    method: str = "pca"  # "pca" | "ransac"
    n_planes: int = 0    # сколько плоскостей нашёл RANSAC (если применимо)


MIN_DIMENSION_CM = 5
MAX_DIMENSION_CM = 200
RANSAC_MIN_ORTHOGONALITY = 0.85  # требуем "ортогональности" >= 0.85 (sin угла между нормалями)


def compute_obb(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (eigenvectors, dimensions_meters) — PCA-OBB."""
    if len(points) < 10:
        raise ValueError("Слишком мало точек для PCA-OBB")

    centroid = points.mean(axis=0)
    centered = points - centroid
    cov = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # сортируем по убыванию собственных чисел
    order = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, order]

    projected = centered @ eigenvectors
    dims_m = projected.max(axis=0) - projected.min(axis=0)
    return eigenvectors, dims_m


def _pack_dimensions(dims_m: np.ndarray, method: str, n_planes: int = 0) -> DimensionsResult:
    """Из 3 размеров в метрах собрать DimensionsResult с сортировкой L>=W>=H и валидацией."""
    warnings_: list[str] = []
    dims_cm_sorted = np.sort(dims_m * 100.0)[::-1]
    L, W, H = (int(round(d)) for d in dims_cm_sorted)

    for name, value in (("L", L), ("W", W), ("H", H)):
        if value < MIN_DIMENSION_CM:
            warnings_.append(f"{name}_too_small")
        elif value > MAX_DIMENSION_CM:
            warnings_.append(f"{name}_too_large")

    volume = max(L, 1) * max(W, 1) * max(H, 1)
    return DimensionsResult(
        length_cm=L, width_cm=W, height_cm=H,
        volume_cm3=volume, warnings=warnings_,
        method=method, n_planes=n_planes,
    )


class OBBCalculator:
    """Вычисляет габариты коробки. Стратегия = "pca" | "ransac" | "auto".

    auto: пробует RANSAC; если плоскости непохожи на грани коробки (плохая ортогональность
    или мало плоскостей), откатывается к PCA.
    """

    def __init__(
        self,
        method: str = "auto",
        ransac_threshold_m: float = 0.005,
        ransac_n_iter: int = 300,
        ransac_min_inliers: int = 200,
        debug: bool = False,
    ):
        self.method = method
        self.ransac_threshold_m = ransac_threshold_m
        self.ransac_n_iter = ransac_n_iter
        self.ransac_min_inliers = ransac_min_inliers
        self.debug = debug

    def compute(self, points: np.ndarray) -> DimensionsResult:
        if len(points) == 0:
            raise ValueError("Облако точек пустое")

        if self.method == "pca":
            return self._compute_pca(points)
        if self.method == "ransac":
            return self._compute_ransac(points, fallback_to_pca=False)
        # auto
        try:
            return self._compute_ransac(points, fallback_to_pca=True)
        except Exception as e:
            if self.debug:
                print(f"[debug] RANSAC failed ({e}), fallback to PCA")
            return self._compute_pca(points)

    def _compute_pca(self, points: np.ndarray) -> DimensionsResult:
        _, dims_m = compute_obb(points)
        return _pack_dimensions(dims_m, method="pca")

    def _compute_ransac(self, points: np.ndarray, fallback_to_pca: bool) -> DimensionsResult:
        planes = find_box_planes(
            points,
            threshold_m=self.ransac_threshold_m,
            n_iter=self.ransac_n_iter,
            min_inlier_count=self.ransac_min_inliers,
            max_planes=3,
        )

        ortho = planes_orthogonality_score(planes) if planes else 0.0

        if self.debug:
            print(
                f"[debug] RANSAC: found {len(planes)} planes, orthogonality={ortho:.3f} "
                f"(threshold {RANSAC_MIN_ORTHOGONALITY})"
            )
            for i, (n, _, ips) in enumerate(planes):
                print(f"[debug]   plane {i}: {len(ips)} inliers, normal=({n[0]:+.2f}, {n[1]:+.2f}, {n[2]:+.2f})")

        if len(planes) < 2 or ortho < RANSAC_MIN_ORTHOGONALITY:
            if fallback_to_pca:
                if self.debug:
                    print(f"[debug] RANSAC quality insufficient, falling back to PCA")
                return self._compute_pca(points)
            raise RuntimeError(f"RANSAC found {len(planes)} planes, ortho={ortho:.2f} — insufficient")

        dims_m = dimensions_from_planes(planes)
        if dims_m is None or any(d < 0.005 for d in dims_m):
            if fallback_to_pca:
                return self._compute_pca(points)
            raise RuntimeError("RANSAC dimensions invalid")

        return _pack_dimensions(dims_m, method="ransac", n_planes=len(planes))
