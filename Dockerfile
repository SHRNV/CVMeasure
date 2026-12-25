# CV Dimensions — Docker образ для FastAPI + CV pipeline.
#
# База: nvidia/cuda с runtime (без devel — компиляторы не нужны, мы тащим wheel).
# Модели MobileSAM кладём в образ; ZoeDepth монтируем как volume или скачиваем при первом запуске
# (1.4 GB веса не хочется ставить в образ, чтобы не раздувать).
#
# Сборка:
#   docker build -t cv-dimensions:latest .
# Запуск:
#   docker run --gpus all -p 8000:8000 \
#       -v $HOME/.cache/torch:/root/.cache/torch \
#       cv-dimensions:latest

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-venv python3-pip \
        git \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
        ca-certificates curl \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Сначала зависимости — для эффективного кеширования слоёв при изменениях кода
COPY requirements.txt .

RUN pip3 install --upgrade pip wheel setuptools && \
    pip3 install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121 && \
    pip3 install -r requirements.txt

# Копируем код и веса MobileSAM
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY models/ ./models/

ENV MOBILE_SAM_CHECKPOINT=/app/models/mobile_sam.pt \
    CV_DEVICE=cuda

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
