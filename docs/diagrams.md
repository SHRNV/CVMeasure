# Диаграммы

Все диаграммы в формате **Mermaid** — исходный код в кодовых блоках.
Для экспорта в **PNG/SVG**: открой
https://mermaid.live → вставь код → Export.

ASCII-варианты внизу каждой секции — для случаев когда Mermaid недоступен.

---

## 1. Системная архитектура

Высокоуровневая компонентная диаграмма: клиенты, сервис, инфраструктура.

```mermaid
flowchart LR
    subgraph Clients ["Клиенты"]
        WebUI["Web PWA<br/>(HTML + camera)"]
        iOSApp["iOS App<br/>(ARKit + LiDAR)<br/><i>future</i>"]
        cURL["CLI / curl"]
    end

    subgraph Backend ["Backend (FastAPI)"]
        direction TB
        API["API Layer<br/>POST /measure<br/>POST /measure_with_depth<br/>GET /health"]
        Pipeline["CVPipeline<br/>(singleton, lifespan)"]
        subgraph CV ["CV Modules"]
            Pre["Preprocessor<br/>(EXIF, HEIC, resize)"]
            Seg["Segmentor<br/>(MobileSAM)"]
            Depth["DepthEstimator<br/>(ZoeDepth)"]
            Recon["Reconstruction<br/>(K + backproject)"]
            OBB["OBBCalculator<br/>(RANSAC / PCA)"]
        end
    end

    subgraph Infra ["Инфраструктура"]
        GPU["NVIDIA T4 GPU<br/>16 GB VRAM"]
        Models["Веса моделей<br/>~1.4 GB на диске"]
    end

    WebUI -- "multipart upload" --> API
    iOSApp -- "RGB + depth + K" --> API
    cURL --> API
    API --> Pipeline
    Pipeline --> Pre --> Seg
    Pipeline --> Depth
    Seg --> Recon
    Depth --> Recon
    Recon --> OBB
    OBB --> Pipeline
    Pipeline -.GPU inference.-> GPU
    Pipeline -.load .pt files.-> Models
    API -- "JSON: L×W×H + meta" --> WebUI
    API -- "JSON: L×W×H + meta" --> iOSApp
```

### ASCII-вариант

```
┌──────────────┐  ┌──────────────┐  ┌─────────┐
│  Web PWA     │  │  iOS App     │  │ curl /  │
│  (camera)    │  │  (LiDAR)     │  │  CLI    │
└──────┬───────┘  └──────┬───────┘  └────┬────┘
       │                 │               │
       └─── multipart upload (HTTP) ─────┘
                         │
                         ▼
       ┌──────────────────────────────────┐
       │      FastAPI (uvicorn)           │
       │  POST /api/v1/measure            │
       │  POST /api/v1/measure_with_depth │
       │  GET  /api/v1/health             │
       └──────────────┬───────────────────┘
                      │
                      ▼
       ┌──────────────────────────────────┐
       │   CVPipeline (singleton)         │
       │   ┌──────────────┐               │
       │   │ Preprocessor │ EXIF + resize │
       │   ├──────────────┤               │
       │   │ MobileSAM    │ box + card    │
       │   ├──────────────┤               │
       │   │ ZoeDepth     │ depth map     │
       │   ├──────────────┤               │
       │   │ Reconstruction│ K⁻¹·D + filt │
       │   ├──────────────┤               │
       │   │ OBB (RANSAC) │ L × W × H     │
       │   └──────────────┘               │
       └──────────────┬───────────────────┘
                      │
                  GPU (T4)
                  models on disk
```

---

## 2. CV-пайплайн (детальный flow)

Шаги обработки одного изображения от запроса до возврата размеров.

```mermaid
flowchart TD
    Start([POST /measure<br/>image bytes]) --> Pre[Preprocessor]
    Pre -- "ImageOps.exif_transpose" --> EXIF{EXIF<br/>есть?}
    EXIF -- "да" --> ReadEXIF[focal, sensor_width<br/>через FocalLengthIn35mmFilm<br/>SubjectDistance]
    EXIF -- "нет" --> Defaults[дефолтные значения камеры]
    ReadEXIF --> Resize
    Defaults --> Resize[Resize длинной стороной<br/>до 1024 px]
    Resize --> Masks[MobileSAM:<br/>generate_all_masks]
    Masks --> Box[choose_box<br/>area 2-45%, central, no edge]
    Masks --> Card[choose_card<br/>aspect ≈ 1.586,<br/>area 0.3-8%]
    Box --> Erode[erode_mask 5px<br/>отрезаем тень]
    Card -- "card found" --> CalcDist["distance = focal_px × 0.0856 / card_long_px"]
    Box --> ZoeD[ZoeDepth<br/>ZoeD_NK]
    ZoeD --> Scale{Источник<br/>дистанции?}
    CalcDist --> Scale
    Scale -- "card" --> Apply[depth × scale<br/>target_median = distance]
    Scale -- "EXIF SubjectDist" --> Apply
    Scale -- "manual override" --> Apply
    Scale -- "нет" --> NoScale["raw ZoeDepth<br/>(размеры завышены)"]
    Apply --> K[build_intrinsic_matrix<br/>K = focal × image_long / sensor_long]
    NoScale --> K
    K --> Backproj["backproject<br/>P(x,y,z) = D · K⁻¹ · pixel"]
    Erode --> Backproj
    Backproj --> Outlier[Statistical outlier removal<br/>KNN, k=20, std_ratio=2.0]
    Outlier --> Pct[Filter by depth percentile<br/>15...85, отрезаем хвосты]
    Pct --> RANSAC[Sequential RANSAC:<br/>до 3 ортогональных<br/>плоскостей граней]
    RANSAC --> Quality{Найдено ≥2 плоскостей<br/>с orthogonality ≥ 0.85?}
    Quality -- "да" --> RANSACOBB[Размеры из плоскостей<br/>через Gram-Schmidt + проекции]
    Quality -- "нет" --> PCAOBB[PCA-OBB fallback:<br/>собственные векторы<br/>cov-матрицы]
    RANSACOBB --> Sort[Sort: L ≥ W ≥ H<br/>Round to int cm]
    PCAOBB --> Sort
    Sort --> Result([JSON response<br/>L×W×H + meta])
```

---

## 3. Sequence: web-сценарий

Что происходит когда пользователь снимает коробку через PWA.

```mermaid
sequenceDiagram
    autonumber
    actor User as Пользователь
    participant PWA as Web PWA<br/>(HTML+JS)
    participant API as FastAPI<br/>POST /measure
    participant Pipe as CVPipeline
    participant SAM as MobileSAM
    participant Zoe as ZoeDepth
    participant OBB as RANSAC OBB

    User->>PWA: 📸 Снять фото<br/>(коробка + карта)
    PWA->>PWA: parse EXIF (exifr.js)<br/>SubjectDistance?
    PWA->>API: multipart: image
    activate API
    API->>Pipe: process(image_bytes)
    Pipe->>Pipe: preprocess (EXIF, resize 1024)
    Pipe->>SAM: generate_all_masks(rgb)
    SAM-->>Pipe: list of N masks
    Pipe->>Pipe: choose_box + choose_card
    Pipe->>Zoe: estimate(rgb)
    Zoe-->>Pipe: depth_map (relative metric)
    Pipe->>Pipe: distance = focal · 0.0856 / card_px
    Pipe->>Pipe: depth · (target / median)
    Pipe->>Pipe: backproject + filter outliers
    Pipe->>OBB: compute(points)
    OBB-->>Pipe: dims (L, W, H) + method
    Pipe-->>API: MeasurementResult
    API-->>PWA: JSON {length, width, height, ...}
    deactivate API
    PWA->>PWA: Switch to "Manual" tab<br/>fill L/W/H, focus weight
    PWA-->>User: 17×16×9 см ✓
```

---

## 4. Sequence: LiDAR-сценарий (iOS native)

Будущий поток для iOS-клиента с ARKit.

```mermaid
sequenceDiagram
    autonumber
    actor User as Пользователь
    participant iOS as iOS App<br/>(ARKit)
    participant LiDAR as LiDAR<br/>сенсор
    participant API as FastAPI<br/>/measure_with_depth
    participant Pipe as CVPipeline

    User->>iOS: Tap «Измерить»
    iOS->>LiDAR: ARSession (sceneDepth)
    LiDAR-->>iOS: CVPixelBuffer<br/>DepthFloat32 (256×192)
    iOS->>iOS: capture frame:<br/>RGB + depth + intrinsics
    iOS->>API: multipart:<br/>image + depth (binary)<br/>+ fx, fy, cx, cy<br/>+ image_width/height
    activate API
    API->>API: parse depth float32<br/>build K matrix
    API->>Pipe: process_with_depth(...)
    Pipe->>Pipe: preprocess RGB
    Pipe->>Pipe: MobileSAM → mask
    Note over Pipe: ZoeDepth НЕ вызывается<br/>(используем LiDAR)
    Pipe->>Pipe: K_scaled (orig→preprocessed)
    Pipe->>Pipe: depth resize to mask shape
    Pipe->>Pipe: backproject + filter
    Pipe->>Pipe: RANSAC OBB
    Pipe-->>API: MeasurementResult<br/>(depth_source = lidar)
    API-->>iOS: JSON
    deactivate API
    iOS-->>User: 14×14×8 см ✓<br/>MAE 1-2 см
```

---

## 5. Развёртывание (Selectel Cloud)

```mermaid
flowchart TB
    subgraph Internet ["Internet"]
        Phone["📱 iPhone Safari<br/>http://<server-ip>:8000"]
        Mac["💻 Dev Mac<br/>SSH + rsync"]
    end

    subgraph Selectel ["Selectel Cloud · ru-7a"]
        SecGroup{"Security Group<br/>:22 SSH<br/>:8000 HTTP"}
        subgraph VM ["Cloud Server: 4 vCPU / 32 GB / Tesla T4 16 GB"]
            direction TB
            OS["Ubuntu 24.04<br/>+ NVIDIA driver 580<br/>+ Docker 28.5"]
            subgraph Tmux ["tmux session 'api'"]
                UV["uvicorn :8000<br/>app.main:app"]
                Venv[".venv (Python 3.12)<br/>torch 2.4.1 + cu121"]
                UV --> Venv
            end
            DockerImg["Docker image<br/>cv-dimensions:latest<br/>9.5 GB (alt deployment)"]
            Disk["60 GB SSD<br/>├ <repo-path>/ (код)<br/>├ ~/.cache/torch/ (1.4 GB ZoeDepth)<br/>└ <repo-path>/models/ (40 MB MobileSAM)"]
        end
        FloatIP["Floating IP<br/><server-ip><br/>0.25 ₽/час"]
    end

    Phone -- ":8000" --> FloatIP
    FloatIP --> SecGroup --> UV
    Mac -- ":22 SSH" --> SecGroup
    Mac -.rsync code.-> Disk
    Venv -.read.-> Disk
```

### ASCII-вариант

```
                  Internet
                     │
        ┌────────────┴────────────┐
        │                         │
  📱 iPhone Safari          💻 Dev Mac (SSH)
        │                         │
        ▼                         ▼
        ┌─────────────────────────────────┐
        │  Floating IP <server-ip>     │
        │  Security Group :22, :8000      │
        └─────────────────────────────────┘
                          │
        ┌─────────────────▼─────────────────┐
        │     Selectel Cloud Server (ru-7a) │
        │  4 vCPU · 32 GB RAM · Tesla T4    │
        │  Ubuntu 24.04 · CUDA 13           │
        │                                   │
        │  ┌─────────────────────────────┐  │
        │  │ tmux 'api'                  │  │
        │  │ ▶ uvicorn :8000             │  │
        │  │   .venv (torch 2.4 cu121)   │  │
        │  └─────────────────────────────┘  │
        │  ┌─────────────────────────────┐  │
        │  │ Docker: cv-dimensions:latest │  │
        │  │ 9.5 GB (alt deployment)     │  │
        │  └─────────────────────────────┘  │
        │                                   │
        │  Disk 60 GB SSD:                  │
        │  ├ <repo-path>/ (код)     │
        │  ├ ~/.cache/torch/ (1.4 GB Zoe)   │
        │  └ models/ (40 MB MobileSAM)      │
        └───────────────────────────────────┘
```

---

## 6. Состояния UI (state diagram)

Как пользователь движется по экранам в PWA.

```mermaid
stateDiagram-v2
    [*] --> Empty: открыли приложение
    state "Auto tab" as Auto {
        Empty --> PhotoSelected: 📸 Снять / Из галереи
        PhotoSelected --> Empty: ✕ Заменить
        PhotoSelected --> Measuring: tap «Измерить»
        Measuring --> Done: success<br/>(switch to Manual tab)
        Measuring --> Empty: error
    }
    state "Manual tab" as Manual {
        Done --> NeedWeight: L/W/H заполнены<br/>фокус на «Вес»
        NeedWeight --> ReadyToSave: ввели вес
        Empty2: пустые поля
        Empty2 --> ManualFilled: ввели руками
        ManualFilled --> ReadyToSave: всё заполнено
        ReadyToSave --> Saved: tap «Сохранить»
        Saved --> [*]: localStorage history
    }
    [*] --> Empty2: переключение на Manual без фото
```

---

## 7. Сравнение методов OBB

```mermaid
flowchart LR
    Points[(Облако точек коробки)] --> A
    Points --> R

    subgraph PCA ["PCA-OBB (старый метод)"]
        A[Cov matrix] --> B[Eigenvectors] --> C[Project on axes] --> D["max - min<br/>= L, W, H"]
    end

    subgraph RANSAC ["RANSAC plane OBB"]
        R[Iterate: 3 random points<br/>→ candidate plane] --> R2[Count inliers] --> R3{> threshold?}
        R3 -- "да" --> R4[refine via PCA<br/>on inliers]
        R4 --> R5{Найдено<br/>3 плоскости?}
        R5 -- "нет" --> R[next attempt]
        R5 -- "да" --> R6[Gram-Schmidt<br/>ортогональные оси] --> R7[Project<br/>inliers on axes]
    end

    D --> Out1["Угловой снимок:<br/>L = диагональ 3 граней<br/>(переоценка)"]
    R7 --> Out2["Угловой снимок:<br/>L = реальная сторона<br/>(точно)"]
```

**Empirical (наша коробка Logitech 13.5×13.5×8 см, угол 30°):**

| Метод | Предсказание | L_err | MAE |
|---|---|---|---|
| PCA | 22 × 15 × 6 | 8.5 см | 4.0 см |
| RANSAC | 18 × 17 × 10 | 4.5 см | 3.3 см |

---

## 8. Структура датасета

Как организован размеченный датасет для evaluate.py.

```mermaid
flowchart TB
    subgraph Dataset ["data/"]
        subgraph Samples ["samples/"]
            B1V1["box1_v1.heic<br/>30° 3/4 справа"]
            B1V2["box1_v2.heic<br/>45° слева"]
            B1V3["box1_v3.heic<br/>20° фронт"]
            B2V1["box2_v1.heic<br/>...."]
            Etc["..."]
        end
        Anno["annotations.json<br/>[{image, object_id,<br/>length_cm, width_cm,<br/>height_cm, distance_m?}, ...]"]
    end

    Eval["scripts/evaluate.py"] --> Anno
    Eval --> Samples
    Eval --> Pipe[CVPipeline.process]
    Pipe --> Metrics[("Metrics:<br/>• MAE per axis<br/>• Median + p95 err<br/>• Success rate<br/>• Variance per object_id<br/>• Distance source distribution")]
    Metrics --> Report["results/eval_report.json<br/>+ console table"]

    Anno -. "object_id один и тот же<br/>для разных ракурсов<br/>одной коробки" .- B1V1
```

---

## Как использовать

### Для экспорта в PNG/SVG

1. Открой https://mermaid.live
2. Скопируй код любой Mermaid-диаграммы из этого файла
3. Вставь в редактор → диаграмма отрисуется
4. Кнопка **«Actions» → «PNG»** или **«SVG»** для экспорта

### Для редактирования

Диаграммы — это просто текст. Меняй имена блоков, добавляй элементы, меняй цвета через `style A fill:#FFDD2D,stroke:#000`. Туториал: https://mermaid.js.org/intro/

### Для PNG из CLI (опционально)

```bash
npm install -g @mermaid-js/mermaid-cli
mmdc -i diagrams.md -o ./out --outputFormat png
```
