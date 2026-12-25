# CV Dimensions — определение габаритов посылки по одной фотографии

Микросервис компьютерного зрения, который по **одному фото** возвращает размеры
коробки в сантиметрах: длину, ширину и высоту.

![Фото коробки с банковской картой и результат: расчёт 13 × 9 × 7 см, реальные размеры 13 × 10 × 8 см](docs/example.jpg)

```
Фото (JPEG/HEIC) → Preprocessor → MobileSAM → ZoeDepth → 3D-реконструкция → RANSAC plane OBB → L × W × H
                                                              ↑
                                                    эталонная карта
                                                    в кадре → масштаб
```

## Ключевые числа

- ⏱ **~12 сек** на T4 GPU end-to-end
- 📦 Входной формат: JPEG/PNG/HEIC, любые ориентации (EXIF-rotate автоматический)
- 🎯 Ошибка по стороне на 91 снимке: **медианная 3 см, средняя 5,2 см** ([подробнее](#метрики))
- 💳 Источник масштаба: эталонная карта в кадре (85.6 × 54 мм) — автодетект, либо EXIF `SubjectDistance`, либо ручной ввод

## Структура

```
cv-dimensions/
├── app/
│   ├── main.py                    FastAPI: GET /, GET /health, POST /api/v1/measure
│   ├── schemas.py                 Pydantic-модели запроса/ответа
│   ├── static/
│   │   ├── index.html             HTML-форма с камерой + EXIF-парсингом + PWA
│   │   ├── manifest.json          PWA manifest (Add to Home Screen)
│   │   ├── sw.js                  Service Worker (offline-кэш статики)
│   │   └── icons/                 Иконки 192/512/180px
│   └── cv/
│       ├── preprocessor.py        EXIF-парсер (JPEG+HEIC), ресайз до 1024
│       ├── segmentor.py           MobileSAM: коробка + эталонная карта
│       ├── depth.py               ZoeDepth (ZoeD_NK)
│       ├── reconstruction.py      K из EXIF + backproject + outlier filter + RANSAC plane
│       ├── obb.py                 PCA-OBB или RANSAC plane-OBB (auto-выбор)
│       └── pipeline.py            Оркестрация всего
├── scripts/
│   ├── download_models.py         MobileSAM (~40 MB) + ZoeDepth (~1.4 GB)
│   ├── measure_one.py             CLI для отладки/демо одного фото
│   └── evaluate.py                Прогон по датасету: MAE, variance, success rate
├── data/
│   ├── samples/                   Тестовые фото (.heic/.jpg)
│   ├── annotations.json           Реальные L/W/H каждого фото (для evaluate.py)
│   └── annotations.example.json   Образец формата
├── tests/test_obb.py              Smoke-тест PCA-OBB на синтетике
├── results/                       Куда evaluate.py пишет JSON-отчёт
├── notebooks/                     Jupyter (опционально)
├── Dockerfile                     Один образ: nvidia/cuda + Python + FastAPI
├── requirements.txt
├── LICENSE                        MIT
└── README.md (этот файл)
```

## Архитектура пайплайна

```
┌──────────────────────────────────────────────────────────────────────┐
│  POST /api/v1/measure                                                │
│  multipart: image (file) + distance_m (optional, float)              │
└────────────────────────────┬─────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  CVPipeline.process(image_bytes, distance_override_m)               │
│                                                                      │
│  1. Preprocessor                                                     │
│     • PIL.Image.open (JPEG/HEIC через pillow-heif)                  │
│     • exif_transpose → правильная ориентация                         │
│     • EXIF: focal_length, sensor_width (через FocalLengthIn35mmFilm)│
│     • EXIF: SubjectDistance (если есть)                              │
│     • Resize до 1024 по длинной стороне                              │
│                                                                      │
│  2. Segmentor (MobileSAM)                                            │
│     • SamAutomaticMaskGenerator(points_per_side=32)                  │
│     • Choose box: большая (2-45% кадра), центральная, не у края      │
│     • Choose card: aspect ratio ≈ 1.586, area 0.3-8%, на той же     │
│       глубине что коробка                                            │
│                                                                      │
│  3. DepthEstimator (ZoeDepth ZoeD_NK)                                │
│     • Метрическая depth (но систематически завышена для близких)    │
│                                                                      │
│  4. Распределение масштаба                                           │
│     • Если есть карта → дистанция = focal_px × 0.0856 / card_long_px│
│     • Иначе EXIF SubjectDistance, иначе ручной distance_m            │
│     • Scale depth: target_median = найденная дистанция               │
│                                                                      │
│  5. 3D-реконструкция                                                 │
│     • Erode mask (5px) → отрезаем «бахрому» SAM                      │
│     • backproject(depth, mask, K) → облако точек                     │
│     • Statistical outlier removal (KNN)                              │
│     • Filter by depth percentile [15, 85] → отрезаем хвосты на стол │
│                                                                      │
│  6. OBB (RANSAC plane или PCA fallback)                              │
│     • Sequential RANSAC: до 3 ортогональных плоскостей граней       │
│     • Если найдено ≥2 с orthogonality ≥ 0.85 → размеры из плоскостей│
│     • Иначе PCA-OBB                                                  │
│     • Sort: L ≥ W ≥ H, округлить до cm                               │
└─────────────────────────────────────────────────────────────────────┘
                             │
                             ▼
              {length_cm, width_cm, height_cm,
               volume_cm3, confidence, distance_m,
               distance_source, obb_method, ...}
```

## Установка

Целевой стенд — **Linux + NVIDIA GPU** (Tesla T4 / RTX 3060+ / etc.) с CUDA 12.1+.
Также работает на CPU, но ZoeDepth медленный (60+ сек/фото).

```bash
# 1. venv
python3 -m venv .venv && source .venv/bin/activate

# 2. PyTorch (с CUDA 12.1, совместим с драйверами 525-580)
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

# 3. Остальные зависимости
pip install -r requirements.txt

# 4. Веса моделей (~1.4 GB)
python scripts/download_models.py
```

Системные пакеты (для opencv и HEIC):
```bash
apt-get install -y libgl1 libglib2.0-0 libsm6 libxext6 libxrender1
```

## Использование

### 1. CLI на одном фото (для отладки)

```bash
python scripts/measure_one.py data/samples/box1.heic --device cuda --debug

# С эталонной картой в кадре — дистанция вычислится автоматически:
python scripts/measure_one.py data/samples/box1.heic

# С ручной дистанцией (если в кадре нет карты):
python scripts/measure_one.py data/samples/box1.heic --distance 0.30

# Сохранить overlay маски для визуальной проверки:
python scripts/measure_one.py data/samples/box1.heic --debug --save-mask /tmp/mask.jpg
```

### 2. HTTP API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET  /`              — HTML-форма с камерой и PWA
- `GET  /docs`          — Swagger UI
- `GET  /api/v1/health` — статус моделей и GPU
- `POST /api/v1/measure` — multipart `image` + опц. `distance_m`

Пример запроса:
```bash
curl -F "image=@box.heic" http://localhost:8000/api/v1/measure
# Ответ: {"length_cm": 13, "width_cm": 13, "height_cm": 8, ..., "distance_source": "card"}
```

### 3. Docker

```bash
docker build -t cv-dimensions:latest .
docker run --gpus all -p 8000:8000 \
  -v ~/.cache/torch:/root/.cache/torch \
  cv-dimensions:latest
```

Volume `~/.cache/torch` нужен чтобы ZoeDepth (1.4 GB) не качался каждый раз.

### 4. PWA на телефоне

Открой в Safari/Chrome адрес сервера → **Поделиться → На экран Домой**.
Иконка появится как у нативного приложения, открывается в полный экран.

### 5. Оценка точности на датасете

1. Сними N фото коробок (по 2-3 ракурса каждой), положи в `data/samples/`
2. Заполни `data/annotations.json` (см. `annotations.example.json` как образец)
3. Запусти:

```bash
python scripts/evaluate.py
```

Получишь:
- **MAE по L/W/H** + общий
- Median и p95 ошибок
- Success rate
- Mean / p95 время инференса
- **Variance по object_id** (устойчивость к ракурсу)
- Распределение источников дистанции (card / exif / override / none)
- Полный JSON-отчёт в `results/eval_report.json`

## Метрики

Прогон на размеченном датасете: 91 снимок, 14 объектов. Ошибка — модуль разницы между расчётом и реальным размером стороны.

| Ошибка, см | Длина | Ширина | Высота | Все стороны |
|---|---|---|---|---|
| **Медианная** | 4,0 | 3,0 | 2,0 | **3,0** |
| **Средняя (MAE)** | 7,6 | 5,3 | 2,8 | **5,2** |
| 95-й перцентиль | 25,0 | 19,0 | 10,0 | 20,4 |

Средняя заметно выше медианной из-за отдельных снимков с большой ошибкой. Полный отчёт: [`results/eval_report_v4.json`](results/eval_report_v4.json).

### Сравнение методов OBB

Один снимок коробки Logitech C270 (реальные размеры **13.5 × 13.5 × 8 см**, дистанция 27.5 см):

| Метод OBB | Предсказание | Ошибка по L | MAE |
|---|---|---|---|
| PCA-OBB | 22 × 15 × 6 cm | 8.5 cm | 4.0 cm |
| **RANSAC plane** | **18 × 17 × 10 cm** | **4.5 cm** | **3.3 cm** |

RANSAC даёт лучший результат на угловых снимках, потому что находит **сами грани коробки** вместо охватывающего параллелепипеда.

## Технологический стек

| Слой | Что |
|---|---|
| API | FastAPI 0.115, Uvicorn (sync, single worker), Pydantic 2.9 |
| ML | PyTorch 2.4 + CUDA 12.1 |
| CV | MobileSAM (vit_t), ZoeDepth (ZoeD_NK), OpenCV, scikit-learn (KNN), numpy |
| Frontend | Vanilla HTML/CSS/JS + exifr.js (CDN) + PWA (manifest + SW) |
| Контейнер | Docker on `nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04` |
| Хостинг | Selectel Cloud, Tesla T4 16GB, ru-7a |

## Ограничения и известные проблемы

1. **ZoeDepth завышает абсолютную дистанцию** для близких сцен (< 1 м). Решено через эталонную карту в кадре или ручной ввод distance.
2. **Маска SAM может включать тень** под коробкой → 3D-облако шире самой коробки. Решено эрозией маски и фильтром по перцентилям глубины.
3. **PCA-OBB на угловой проекции 3 граней** даёт диагональный bbox (L переоценивается). Решено через RANSAC plane detection (требует ≥2 видимые грани).
4. **iPhone Safari не отдаёт LiDAR через браузер** — поэтому единственный путь к точной автоматической дистанции через web — эталонная карта.

## Перспективы развития

- **iOS native приложение (ARKit + LiDAR)**. Точная дистанция и depth прямо с устройства. Требует Mac с Apple Silicon + Xcode.
- **Расширенный API endpoint** `/measure_with_depth`: принимает фото + LiDAR depth-карту → пайплайн пропускает ZoeDepth и сразу строит 3D из honest LiDAR. Ожидаемый MAE снижается с ~5 см до 1-2 см.
- **Fine-tuning ZoeDepth** на indoor-объектах с близкого плана (~30-100 см) для лучшего абсолютного масштаба.
- **Замена MobileSAM на SAM2** для более точной сегментации мелких объектов.
- **GroundingDINO + SAM** для текстовых промптов («бокс на столе», «банковская карта»).
- **Quantization до INT8** для снижения GPU-нагрузки.

## Лицензия

Код распространяется по лицензии [MIT](LICENSE). Используются open-source модели со своими лицензиями:
- [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) — Apache 2.0
- [ZoeDepth](https://github.com/isl-org/ZoeDepth) — MIT
