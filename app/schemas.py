"""Pydantic-модели запросов и ответов API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class MeasurementResponse(BaseModel):
    """Результат измерения коробки."""

    length_cm: int = Field(..., ge=0, le=500, description="Самая длинная сторона, см")
    width_cm: int = Field(..., ge=0, le=500, description="Средняя сторона, см")
    height_cm: int = Field(..., ge=0, le=500, description="Самая короткая сторона, см")
    volume_cm3: int = Field(..., ge=0, description="Объём, см³")
    confidence: float = Field(..., ge=0, le=1, description="Уверенность 0..1")
    confidence_level: str = Field(..., description="high/medium/low")
    processing_time_ms: int = Field(..., ge=0, description="Время инференса, мс")
    depth_source: str = Field(..., description="Источник карты глубины")
    distance_m: float | None = Field(None, description="Дистанция до объекта (м), которая использовалась для масштабирования")
    distance_source: str = Field("none", description='card/exif/override/none')
    obb_method: str = Field("pca", description="pca/ransac — каким методом получены размеры")
    n_planes: int = Field(0, description="Сколько плоскостей нашёл RANSAC (если применимо)")
    warnings: list[str] = Field(default_factory=list, description="Предупреждения пайплайна")


class HealthResponse(BaseModel):
    """Состояние сервиса."""

    status: str
    version: str
    models: dict[str, dict]
    gpu_available: bool


class ErrorResponse(BaseModel):
    """Ошибка обработки."""

    error: str
    detail: str | None = None
