"""Загрузка изображения, извлечение EXIF, нормализация под пайплайн."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import ExifTags, Image

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

DEFAULT_FOCAL_LENGTH_MM = 4.25
DEFAULT_SENSOR_WIDTH_MM = 5.6
TARGET_LONG_SIDE = 1024


@dataclass
class ImageMetadata:
    width_px: int
    height_px: int
    focal_length_mm: float
    sensor_width_mm: float
    exif_available: bool
    subject_distance_m: float | None = None  # из EXIF SubjectDistance, если есть


@dataclass
class PreprocessResult:
    image_rgb: np.ndarray
    metadata: ImageMetadata


def dump_exif(pil_image: Image.Image) -> dict:
    """Собрать все EXIF теги (главный + Exif IFD) в один словарь — для дебага."""
    out: dict = {}
    try:
        exif_obj = pil_image.getexif()
    except Exception:
        return out
    if not exif_obj:
        return out
    for k, v in exif_obj.items():
        out[ExifTags.TAGS.get(k, k)] = v
    try:
        ifd_exif = exif_obj.get_ifd(ExifTags.IFD.Exif)
        for k, v in ifd_exif.items():
            out.setdefault(ExifTags.TAGS.get(k, k), v)
    except Exception:
        pass
    return out


def _read_exif(pil_image: Image.Image) -> tuple[float | None, float | None, float | None]:
    """Читаем focal_length_mm и sensor_width_mm из EXIF.

    Используем новый PIL API getexif() — он работает и с JPEG, и с HEIC через pillow-heif.
    Sensor width часто в EXIF отсутствует — берём по модели камеры (LensMake/Model)
    или возвращаем None и upstream подставит дефолт.
    """
    try:
        exif_obj = pil_image.getexif()
    except Exception:
        return None, None, None

    if not exif_obj or len(exif_obj) == 0:
        return None, None, None

    # Парсим основной IFD
    exif = {ExifTags.TAGS.get(k, k): v for k, v in exif_obj.items()}

    # Также посмотрим в подIFD (Exif IFD) — там часто хранится FocalLength для iPhone
    try:
        ifd_exif = exif_obj.get_ifd(ExifTags.IFD.Exif)
        for k, v in ifd_exif.items():
            tag_name = ExifTags.TAGS.get(k, k)
            exif.setdefault(tag_name, v)
    except Exception:
        pass

    focal_mm: float | None = None
    raw_focal = exif.get("FocalLength")
    if raw_focal is not None:
        try:
            focal_mm = float(raw_focal)
        except (TypeError, ValueError):
            pass

    # FocalLengthIn35mmFilm используем как backup
    if focal_mm is None:
        raw_35mm = exif.get("FocalLengthIn35mmFilm") or exif.get("FocalLengthIn35mmFormat")
        if raw_35mm is not None:
            try:
                # 35мм film width = 36мм, оценим focal в нашем сенсоре через scale crop factor
                # Без знания sensor — просто вернём None
                pass
            except Exception:
                pass

    sensor_width_mm: float | None = None

    # Способ 1 (универсальный, лучший): через FocalLengthIn35mmFilm.
    # crop_factor = focal_35mm / focal_real
    # sensor_width_mm = 36 mm (full-frame width) / crop_factor
    raw_35mm = exif.get("FocalLengthIn35mmFilm") or exif.get("FocalLengthIn35mmFormat")
    if raw_35mm is not None and focal_mm is not None and focal_mm > 0:
        try:
            crop_factor = float(raw_35mm) / focal_mm
            if crop_factor > 0:
                sensor_width_mm = 36.0 / crop_factor
        except (TypeError, ValueError, ZeroDivisionError):
            pass

    # Способ 2: вычислить из FocalPlaneXResolution
    if sensor_width_mm is None:
        fpx_res = exif.get("FocalPlaneXResolution")
        fpx_unit = exif.get("FocalPlaneResolutionUnit")
        width_px = exif.get("PixelXDimension") or exif.get("ExifImageWidth") or pil_image.width
        if fpx_res is not None and fpx_unit in (2, 3):
            try:
                unit_to_mm = 25.4 if int(fpx_unit) == 2 else 10.0
                sensor_width_mm = float(width_px) / float(fpx_res) * unit_to_mm
            except (TypeError, ValueError, ZeroDivisionError):
                pass

    # Способ 3 (грубый fallback): для iPhone — берём среднее по моделям ~6 мм.
    # Лучше передать --distance через CLI, чем полагаться на этот fallback.
    if sensor_width_mm is None:
        make = str(exif.get("Make", "")).lower()
        model = str(exif.get("Model", "")).lower()
        if "apple" in make or "iphone" in model:
            sensor_width_mm = 6.0  # среднее по линейке iPhone

    # SubjectDistance — расстояние до объекта в метрах (если камера/iPhone сохранил)
    subject_distance_m: float | None = None
    raw_dist = exif.get("SubjectDistance")
    if raw_dist is not None:
        try:
            d = float(raw_dist)
            if 0.05 < d < 100.0:  # фильтр от мусорных значений (0, ∞)
                subject_distance_m = d
        except (TypeError, ValueError):
            pass

    return focal_mm, sensor_width_mm, subject_distance_m


def load_and_preprocess(image_bytes: bytes) -> PreprocessResult:
    pil = Image.open(BytesIO(image_bytes))
    pil = _apply_exif_rotation(pil)
    focal_mm, sensor_width_mm, subject_distance_m = _read_exif(pil)
    pil_rgb = pil.convert("RGB")

    # Ресайз: длинная сторона → TARGET_LONG_SIDE, сохраняем пропорции.
    w, h = pil_rgb.size
    if max(w, h) != TARGET_LONG_SIDE:
        scale = TARGET_LONG_SIDE / max(w, h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        pil_rgb = pil_rgb.resize((new_w, new_h), Image.LANCZOS)
        w, h = new_w, new_h

    image_rgb = np.array(pil_rgb)

    metadata = ImageMetadata(
        width_px=w,
        height_px=h,
        focal_length_mm=focal_mm if focal_mm else DEFAULT_FOCAL_LENGTH_MM,
        sensor_width_mm=sensor_width_mm if sensor_width_mm else DEFAULT_SENSOR_WIDTH_MM,
        exif_available=focal_mm is not None,
        subject_distance_m=subject_distance_m,
    )
    return PreprocessResult(image_rgb=image_rgb, metadata=metadata)


def _apply_exif_rotation(pil: Image.Image) -> Image.Image:
    try:
        from PIL import ImageOps
        return ImageOps.exif_transpose(pil)
    except Exception:
        return pil
