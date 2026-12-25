"""3D-реконструкция: depth + mask + K → облако точек объекта."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def build_intrinsic_matrix(
    focal_length_mm: float,
    sensor_width_mm: float,
    image_width_px: int,
    image_height_px: int,
) -> np.ndarray:
    """Строим K. sensor_width_mm — это длинная сторона сенсора (как в EXIF).

    Учитываем ориентацию: длинная сторона сенсора всегда соответствует длинной
    стороне кадра. Для квадратных пикселей (что верно для современных камер)
    fx = fy = focal * image_long_side / sensor_long_side.
    """
    image_long = max(image_width_px, image_height_px)
    fx = focal_length_mm * image_long / sensor_width_mm
    fy = fx  # квадратные пиксели
    cx = image_width_px / 2.0
    cy = image_height_px / 2.0
    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def backproject(depth_map: np.ndarray, mask: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Получить (N, 3) облако точек только в пределах маски."""
    if depth_map.shape != mask.shape:
        raise ValueError(
            f"depth shape {depth_map.shape} != mask shape {mask.shape}"
        )

    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    z = depth_map[ys, xs].astype(np.float64)
    valid = np.isfinite(z) & (z > 0)
    xs, ys, z = xs[valid], ys[valid], z[valid]

    K_inv = np.linalg.inv(K)
    pixels = np.stack([xs, ys, np.ones_like(xs)], axis=0).astype(np.float64)
    rays = K_inv @ pixels  # (3, N)
    points = (rays * z).T  # (N, 3)
    return points.astype(np.float32)


def filter_outliers(points: np.ndarray, k: int = 20, std_ratio: float = 2.0) -> np.ndarray:
    """Statistical outlier removal по среднему расстоянию до k ближайших соседей."""
    if len(points) < k + 1:
        return points

    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(points)
    distances, _ = nn.kneighbors(points)
    mean_distances = distances.mean(axis=1)

    threshold = mean_distances.mean() + std_ratio * mean_distances.std()
    inlier_mask = mean_distances < threshold
    return points[inlier_mask]


def filter_by_depth_percentile(
    points: np.ndarray,
    low_pct: float = 15.0,
    high_pct: float = 85.0,
) -> np.ndarray:
    """Оставляем только точки в центральном диапазоне Z (отрезаем хвосты на фон/стол).

    Это ключевой фильтр для случая, когда маска SAM шире самой коробки и захватывает
    кусочки фона/тени с другой глубиной.
    """
    if len(points) < 10:
        return points
    z = points[:, 2]
    z_low, z_high = np.percentile(z, [low_pct, high_pct])
    mask = (z >= z_low) & (z <= z_high)
    return points[mask]


def erode_mask(mask: np.ndarray, kernel_px: int = 5) -> np.ndarray:
    """Морфологическая эрозия — съедает kernel_px пикселей с краёв маски."""
    import cv2
    if kernel_px <= 0:
        return mask
    kernel = np.ones((kernel_px, kernel_px), dtype=np.uint8)
    eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
    return eroded.astype(bool)


# --- RANSAC plane detection ---


def ransac_plane(
    points: np.ndarray,
    threshold_m: float = 0.005,
    n_iter: int = 300,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Найти лучшую плоскость в облаке точек методом RANSAC.

    Args:
        points: (N, 3) облако в метрах.
        threshold_m: точка считается inlier, если её расстояние до плоскости < threshold (м).
        n_iter: число случайных попыток подобрать тройку точек.
        rng: numpy random generator.

    Returns:
        (normal, centroid, inlier_mask) для лучшей найденной плоскости.
        Нормаль и centroid пересчитаны через PCA на inliers (refinement).
    """
    if len(points) < 10:
        raise ValueError("Слишком мало точек для RANSAC")

    rng = rng if rng is not None else np.random.default_rng(42)
    n = len(points)

    best_inlier_count = 0
    best_inlier_mask: np.ndarray | None = None

    for _ in range(n_iter):
        idx = rng.choice(n, 3, replace=False)
        p1, p2, p3 = points[idx]
        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm < 1e-9:
            continue
        normal = normal / norm

        # расстояние всех точек до плоскости (point-plane distance)
        distances = np.abs((points - p1) @ normal)
        inlier_mask = distances < threshold_m
        count = int(inlier_mask.sum())

        if count > best_inlier_count:
            best_inlier_count = count
            best_inlier_mask = inlier_mask

    if best_inlier_mask is None or best_inlier_count < 10:
        raise RuntimeError(f"RANSAC plane: не нашлось ни одной плоскости (best inliers: {best_inlier_count})")

    # Refinement: пересчёт нормали через PCA на inliers — устраняет шум от 3 случайных точек.
    inlier_points = points[best_inlier_mask]
    centroid = inlier_points.mean(axis=0)
    centered = inlier_points - centroid
    # Минимальное собственное направление ковариационной матрицы — это нормаль плоскости.
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    refined_normal = eigvecs[:, 0]
    refined_normal = refined_normal / np.linalg.norm(refined_normal)

    return refined_normal, centroid, best_inlier_mask


def find_box_planes(
    points: np.ndarray,
    threshold_m: float = 0.005,
    n_iter: int = 300,
    min_inlier_count: int = 200,
    max_planes: int = 3,
    rng: np.random.Generator | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Sequential RANSAC: находим до max_planes плоскостей в облаке точек.

    Каждая следующая ищется на оставшихся точках (после удаления inliers предыдущих).
    Возвращает список (normal, centroid, inlier_points).
    """
    rng = rng if rng is not None else np.random.default_rng(42)
    remaining = points.copy()
    planes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for _ in range(max_planes):
        if len(remaining) < min_inlier_count:
            break
        try:
            normal, centroid, inlier_mask = ransac_plane(remaining, threshold_m, n_iter, rng)
        except (RuntimeError, ValueError):
            break

        n_inliers = int(inlier_mask.sum())
        if n_inliers < min_inlier_count:
            break

        inlier_points = remaining[inlier_mask]
        planes.append((normal, centroid, inlier_points))
        remaining = remaining[~inlier_mask]

    return planes


def dimensions_from_planes(
    planes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray | None:
    """Из 2-3 плоскостей коробки вычислить размеры L, W, H в метрах.

    Алгоритм:
    1. Из нормалей плоскостей строим ортогональный базис (Gram-Schmidt + cross product).
    2. Объединяем все inlier-точки.
    3. Проецируем на каждую ось → размер = диапазон проекций.

    Returns:
        np.ndarray (3,) — размеры в метрах (несортированные). None если плоскостей < 2.
    """
    if len(planes) < 2:
        return None

    n1 = planes[0][0]
    n2 = planes[1][0]

    # Gram-Schmidt: u вдоль n1, v ортогональна u в плоскости n1-n2, w = u × v
    u = n1 / np.linalg.norm(n1)
    v = n2 - (n2 @ u) * u
    v_norm = np.linalg.norm(v)
    if v_norm < 0.05:
        # n1 и n2 почти параллельны → плоскости не "ортогональны" → не подходит для коробки
        return None
    v = v / v_norm
    w = np.cross(u, v)

    # Если есть третья плоскость, проверим что её нормаль ~ ортогональна найденным.
    # (Не используем её ось напрямую, т.к. u, v, w уже образуют ортогональный базис.)

    axes = np.stack([u, v, w], axis=0)  # (3, 3) — ряды это оси

    # Объединяем все inliers
    all_points = np.vstack([p[2] for p in planes])
    centroid = all_points.mean(axis=0)
    centered = all_points - centroid
    projections = centered @ axes.T  # (N, 3)
    dims_m = projections.max(axis=0) - projections.min(axis=0)
    return dims_m


def planes_orthogonality_score(
    planes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> float:
    """Метрика: насколько найденные плоскости близки к взаимно ортогональным.

    1.0 = идеально ортогональны, 0 = параллельны/коллинеарны.
    Используется для фильтрации некорректных RANSAC-решений.
    """
    if len(planes) < 2:
        return 0.0
    normals = [p[0] for p in planes]
    score = 0.0
    pairs = 0
    for i in range(len(normals)):
        for j in range(i + 1, len(normals)):
            cos_angle = abs(float(normals[i] @ normals[j]))
            # ортогональность = sin = sqrt(1 - cos^2)
            score += float(np.sqrt(max(0.0, 1.0 - cos_angle**2)))
            pairs += 1
    return score / pairs if pairs > 0 else 0.0
