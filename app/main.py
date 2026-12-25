"""FastAPI приложение: HTTP-обёртка вокруг CVPipeline.

Endpoints:
    GET  /                     — HTML-форма для демо (загрузить фото → получить размеры)
    GET  /api/v1/health        — статус сервиса (модели, GPU)
    POST /api/v1/measure       — multipart upload, синхронный ответ с размерами

Запуск:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.cv.pipeline import CVConfig, CVPipeline
from app.schemas import HealthResponse, MeasurementResponse

logger = logging.getLogger("cv_dimensions")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

VERSION = "0.2.0"
ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"

# Глобальный singleton пайплайна, инициализируется в lifespan
pipeline: CVPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загрузка моделей при старте, освобождение GPU при остановке."""
    global pipeline
    checkpoint_path = os.environ.get(
        "MOBILE_SAM_CHECKPOINT",
        str(ROOT_DIR.parent / "models" / "mobile_sam.pt"),
    )
    device = os.environ.get("CV_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Initializing CVPipeline: checkpoint=%s, device=%s", checkpoint_path, device)

    config = CVConfig(
        mobile_sam_checkpoint=checkpoint_path,
        device=device,
        debug=False,
    )
    pipeline = CVPipeline(config)
    logger.info("CVPipeline ready (device=%s)", device)
    try:
        yield
    finally:
        logger.info("Shutting down")
        pipeline = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


app = FastAPI(
    title="CV Dimensions",
    description="Determine package dimensions (L×W×H) from a single photo.",
    version=VERSION,
    lifespan=lifespan,
)

# Раздача HTML/CSS/JS демо-формы
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index():
    """Корневая страница — HTML-форма."""
    index_html = STATIC_DIR / "index.html"
    if index_html.exists():
        return FileResponse(str(index_html))
    return JSONResponse({"message": "CV Dimensions API", "docs": "/docs"})


@app.get("/api/v1/health", response_model=HealthResponse)
async def health():
    """Здоровье сервиса. Проверяет, что модели загружены и GPU доступен."""
    gpu_ok = torch.cuda.is_available()
    models_status = {
        "mobile_sam": {"loaded": pipeline is not None, "device": pipeline.config.device if pipeline else None},
        "zoedepth": {"loaded": pipeline is not None, "device": pipeline.config.device if pipeline else None},
    }
    return HealthResponse(
        status="healthy" if pipeline is not None else "loading",
        version=VERSION,
        models=models_status,
        gpu_available=gpu_ok,
    )


@app.post(
    "/api/v1/measure",
    response_model=MeasurementResponse,
    responses={
        400: {"description": "Bad request (invalid file, etc.)"},
        500: {"description": "Inference error"},
        503: {"description": "Pipeline not ready"},
    },
)
async def measure(
    image: UploadFile = File(..., description="JPEG / PNG / HEIC изображение коробки"),
    distance_m: float | None = Form(
        None,
        description="Дистанция от камеры до объекта в метрах. "
                    "Если не указана — пайплайн пытается взять её из EXIF SubjectDistance, "
                    "иначе результат может быть сильно завышен.",
        ge=0.05,
        le=10.0,
    ),
):
    """Измерение габаритов коробки по одному фото.

    Возвращает L×W×H в сантиметрах + объём + уверенность пайплайна.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline is not initialized yet")

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image upload")

    try:
        result = pipeline.process(image_bytes, distance_override_m=distance_m)
    except RuntimeError as e:
        # Ожидаемые ошибки CV-пайплайна (мало точек, не нашлась маска)
        logger.warning("Pipeline error on file %s: %s", image.filename, e)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error on file %s", image.filename)
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")

    return _to_response(result)


def _to_response(result) -> MeasurementResponse:
    return MeasurementResponse(
        length_cm=result.length_cm,
        width_cm=result.width_cm,
        height_cm=result.height_cm,
        volume_cm3=result.volume_cm3,
        confidence=result.confidence,
        confidence_level=result.confidence_level,
        processing_time_ms=result.processing_time_ms,
        depth_source=result.depth_source,
        distance_m=result.distance_m,
        distance_source=result.distance_source,
        obb_method=result.obb_method,
        n_planes=result.n_planes,
        warnings=result.warnings,
    )


@app.post(
    "/api/v1/measure_multi",
    response_model=MeasurementResponse,
    responses={
        400: {"description": "Bad request (нет изображений, или все обработки провалились)"},
        500: {"description": "Inference error"},
        503: {"description": "Pipeline not ready"},
    },
    summary="Мультикадровое измерение с поосевой медианной агрегацией",
    description=(
        "Принимает 2–5 фотографий одной коробки и возвращает агрегированный результат:"
        " поосевая медиана по L, W, H. Устойчиво к одиночным выбросам (если из 3 кадров"
        " один даёт катастрофически плохой результат, медиана сохраняет правильное значение)."
        " По эмпирическим данным, переход с 1 на 3 фотографии"
        " сокращает MAE на ~31 % без изменения самого конвейера обработки."
    ),
)
async def measure_multi(
    images: list[UploadFile] = File(..., description="2–5 JPEG/PNG/HEIC изображений одной коробки"),
    distance_m: float | None = Form(
        None,
        description="Опциональный override дистанции (применяется ко всем кадрам)",
        ge=0.05, le=10.0,
    ),
):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline is not initialized yet")
    if not (2 <= len(images) <= 5):
        raise HTTPException(status_code=400, detail=f"Ожидается 2–5 изображений, получено {len(images)}")

    individual_results = []
    individual_errors: list[str] = []
    for i, img in enumerate(images, 1):
        try:
            img_bytes = await img.read()
            if not img_bytes:
                individual_errors.append(f"image_{i}_empty")
                continue
            r = pipeline.process(img_bytes, distance_override_m=distance_m)
            individual_results.append(r)
        except RuntimeError as e:
            logger.warning("Multi-shot pipeline error on image %d (%s): %s", i, img.filename, e)
            individual_errors.append(f"image_{i}_failed:{e}")
        except Exception as e:
            logger.exception("Unexpected error on image %d (%s)", i, img.filename)
            individual_errors.append(f"image_{i}_exception:{type(e).__name__}")

    if not individual_results:
        raise HTTPException(
            status_code=400,
            detail=f"Все {len(images)} изображений обработались с ошибками: {'; '.join(individual_errors)}",
        )

    # Поосевая медиана по отсортированным L>=W>=H (пайплайн уже сортирует)
    import statistics
    Ls = sorted(r.length_cm for r in individual_results)
    Ws = sorted(r.width_cm for r in individual_results)
    Hs = sorted(r.height_cm for r in individual_results)
    L_med = int(round(statistics.median(Ls)))
    W_med = int(round(statistics.median(Ws)))
    H_med = int(round(statistics.median(Hs)))
    volume = L_med * W_med * H_med

    # Средняя уверенность по всем успешным замерам
    avg_conf = sum(r.confidence for r in individual_results) / len(individual_results)
    conf_level = "high" if avg_conf >= 0.75 else ("medium" if avg_conf >= 0.5 else "low")
    total_time = sum(r.processing_time_ms for r in individual_results)

    # Собираем предупреждения от всех замеров + информацию об агрегации
    all_warnings = [
        f"multi_shot_n={len(individual_results)}_of_{len(images)}",
        f"per_image_L_range_cm={Ls[0]}_to_{Ls[-1]}",
        f"per_image_W_range_cm={Ws[0]}_to_{Ws[-1]}",
        f"per_image_H_range_cm={Hs[0]}_to_{Hs[-1]}",
    ]
    if individual_errors:
        all_warnings.extend(individual_errors)
    for i, r in enumerate(individual_results, 1):
        all_warnings.append(f"image_{i}_source={r.distance_source}")

    # Distance source = ensemble
    return MeasurementResponse(
        length_cm=L_med,
        width_cm=W_med,
        height_cm=H_med,
        volume_cm3=volume,
        confidence=avg_conf,
        confidence_level=conf_level,
        processing_time_ms=total_time,
        depth_source="ensemble_zoedepth",
        distance_m=None,
        distance_source="ensemble_median",
        obb_method="ensemble_median",
        n_planes=0,
        warnings=all_warnings,
    )


@app.post(
    "/api/v1/measure_with_depth",
    response_model=MeasurementResponse,
    responses={
        400: {"description": "Bad request (invalid file, wrong shape, etc.)"},
        500: {"description": "Inference error"},
        503: {"description": "Pipeline not ready"},
    },
    summary="Измерение с готовой depth-картой (для LiDAR / iOS-клиентов)",
    description=(
        "Альтернативный пайплайн: пользователь присылает не только фото, "
        "но и depth-карту с устройства (например с LiDAR-сенсора iPhone Pro), "
        "и intrinsics-параметры камеры. ZoeDepth не вызывается — используется "
        "присланная depth напрямую. Card detection не запускается. "
        "Точность ограничена точностью присланной depth-карты (для iPhone LiDAR ≈ 5–10 мм)."
    ),
)
async def measure_with_depth(
    image: UploadFile = File(..., description="RGB-фото (JPEG/PNG/HEIC)"),
    depth: UploadFile = File(..., description="Бинарный float32 LE буфер depth-карты в метрах"),
    depth_width: int = Form(..., description="Ширина depth-карты в пикселях", ge=16, le=8192),
    depth_height: int = Form(..., description="Высота depth-карты в пикселях", ge=16, le=8192),
    fx: float = Form(..., description="Фокусное расстояние по X (px) для исходного RGB", gt=0),
    fy: float = Form(..., description="Фокусное расстояние по Y (px)", gt=0),
    cx: float = Form(..., description="Координата principal point X (px)"),
    cy: float = Form(..., description="Координата principal point Y (px)"),
    image_width: int | None = Form(None, description="Ширина исходного RGB (для пересчёта K)", ge=16),
    image_height: int | None = Form(None, description="Высота исходного RGB", ge=16),
    distance_m: float | None = Form(
        None,
        description="Override дистанции в метрах. Если не задано — используем LiDAR depth как есть.",
        ge=0.05, le=10.0,
    ),
):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline is not initialized yet")

    image_bytes = await image.read()
    depth_bytes = await depth.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image upload")
    if not depth_bytes:
        raise HTTPException(status_code=400, detail="Empty depth upload")

    # Парсим depth-буфер
    expected_size = depth_width * depth_height * 4  # float32 = 4 bytes
    if len(depth_bytes) != expected_size:
        raise HTTPException(
            status_code=400,
            detail=f"Depth buffer size mismatch: got {len(depth_bytes)} bytes, "
                   f"expected {expected_size} ({depth_width}×{depth_height} float32)",
        )

    try:
        depth_array = np.frombuffer(depth_bytes, dtype=np.float32).reshape(depth_height, depth_width)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse depth buffer: {e}")

    intrinsics = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    image_orig_size = (image_width, image_height) if (image_width and image_height) else None

    try:
        result = pipeline.process_with_depth(
            image_bytes=image_bytes,
            depth_array=depth_array,
            intrinsics=intrinsics,
            image_orig_size=image_orig_size,
            distance_override_m=distance_m,
        )
    except RuntimeError as e:
        logger.warning("LiDAR pipeline error on file %s: %s", image.filename, e)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error on file %s (LiDAR endpoint)", image.filename)
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")

    return _to_response(result)
