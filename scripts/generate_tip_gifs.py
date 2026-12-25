"""Генерирует обучающие GIF для PWA: правильно/неправильно для трёх аспектов съёмки.

Сохраняются в app/static/tips/:
  tip-frame.gif  — наполнение кадра (слишком близко / слишком далеко / идеально)
  tip-card.gif   — позиционирование карты (на коробке / в углу / вплотную)
  tip-angle.gif  — угол съёмки (сверху / сбоку / под 30–45°)
"""
from __future__ import annotations

from math import cos, sin, pi
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


# Палитра (под тёмную тему PWA)
BG = (28, 28, 30, 255)         # surface
TABLE = (44, 44, 46, 255)      # surface-2
TEXT = (255, 255, 255, 255)
TEXT_DIM = (142, 142, 147, 255)
GOOD = (48, 209, 88, 255)
BAD = (255, 69, 58, 255)
ACCENT = (255, 221, 45, 255)
BOX_TOP = (229, 187, 135, 255)
BOX_LEFT = (201, 147, 96, 255)
BOX_RIGHT = (168, 117, 63, 255)
BOX_EDGE = (58, 41, 22, 255)
CARD = (66, 139, 249, 255)
CARD_EDGE = (30, 80, 160, 255)


W, H = 280, 200
FRAME_PAD = 18


def _font(size: int):
    """Берём системный шрифт; если не найден — fallback на дефолтный."""
    for fp in [
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _new_frame() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    """Стандартный фрейм с тёмным фоном и зоной 'кадра камеры'."""
    img = Image.new("RGB", (W, H), BG[:3])
    d = ImageDraw.Draw(img)
    # «Видоискатель» (рамка кадра камеры)
    d.rounded_rectangle([FRAME_PAD, FRAME_PAD, W - FRAME_PAD, H - FRAME_PAD - 28],
                        radius=10, fill=TABLE[:3])
    return img, d


def _draw_box(d: ImageDraw.ImageDraw, cx: float, cy: float, scale: float,
              perspective: float = 0.6) -> None:
    """Изометрическая коробка с центром в (cx, cy) и масштабом scale."""
    s = scale
    p = perspective
    # Точки изометрии
    top_back = (cx, cy - s * 1.1 * p)
    top_left = (cx - s, cy - s * 0.55 * p)
    top_right = (cx + s, cy - s * 0.55 * p)
    top_front = (cx, cy)
    bot_left = (cx - s, cy - s * 0.55 * p + s * 0.5 * p)
    bot_front = (cx, cy + s * 0.5 * p)
    bot_right = (cx + s, cy - s * 0.55 * p + s * 0.5 * p)

    # Грани
    d.polygon([top_left, bot_left, bot_front, top_front], fill=BOX_LEFT[:3])
    d.polygon([top_right, bot_right, bot_front, top_front], fill=BOX_RIGHT[:3])
    d.polygon([top_back, top_left, top_front, top_right], fill=BOX_TOP[:3])
    # Контур
    edges = [
        (top_back, top_left), (top_back, top_right),
        (top_left, top_front), (top_right, top_front),
        (top_left, bot_left), (top_right, bot_right), (top_front, bot_front),
        (bot_left, bot_front), (bot_front, bot_right),
    ]
    for a, b in edges:
        d.line([a, b], fill=BOX_EDGE[:3], width=1)


def _draw_card(d: ImageDraw.ImageDraw, cx: float, cy: float, w: float = 28, h: float = 18) -> None:
    d.rounded_rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
                        radius=2, fill=CARD[:3], outline=CARD_EDGE[:3], width=1)
    # «чип» на карте
    chip_w = w * 0.18
    chip_h = h * 0.30
    d.rounded_rectangle([cx - w/2 + 3, cy - chip_h/2,
                         cx - w/2 + 3 + chip_w, cy + chip_h/2],
                        radius=1, fill=ACCENT[:3])


def _draw_label(d: ImageDraw.ImageDraw, text: str, ok: bool) -> None:
    """Текст-подпись внизу с цветным значком."""
    fnt = _font(13)
    icon = "✓" if ok else "✗"
    color = GOOD[:3] if ok else BAD[:3]
    # Иконка слева
    d.text((FRAME_PAD, H - 22), icon, fill=color, font=_font(15))
    # Текст
    d.text((FRAME_PAD + 14, H - 21), text, fill=TEXT[:3], font=fnt)


# ---------- 1) Наполнение кадра ----------

def make_frame_filling() -> list[Image.Image]:
    frames = []
    # Сцены: too close / too far / perfect, каждая по 12 кадров
    # Усилили контраст: scale=90 для overflow, scale=10 для tiny, scale=42 для ok
    scenes = [
        (90, 0.85, "Слишком близко", False),
        (10, 0.50, "Слишком далеко", False),
        (40, 0.60, "Идеально: 40–60% кадра", True),
    ]
    for box_scale, persp, label, ok in scenes:
        for _ in range(12):
            img, d = _new_frame()
            cx, cy = W / 2, (H - FRAME_PAD - 28) / 2 + FRAME_PAD + 10
            _draw_box(d, cx, cy, box_scale, perspective=persp)
            _draw_label(d, label, ok)
            frames.append(img)
    return frames


# ---------- 2) Карта в кадре ----------

def make_card_position() -> list[Image.Image]:
    frames = []
    box_cx, box_cy = W / 2 - 18, (H - 60) / 2 + FRAME_PAD - 6
    box_s = 28
    # Сцена 1: карта НА коробке (плохо)
    for _ in range(12):
        img, d = _new_frame()
        _draw_box(d, box_cx, box_cy, box_s)
        # Карта поверх — выглядит как маленький прямоугольник на верхней грани
        _draw_card(d, box_cx + 4, box_cy - 14, w=22, h=14)
        _draw_label(d, "Не на коробке — рядом", False)
        frames.append(img)
    # Сцена 2: карта далеко в углу (плохо)
    for _ in range(12):
        img, d = _new_frame()
        _draw_box(d, box_cx, box_cy, box_s)
        _draw_card(d, W - FRAME_PAD - 24, H - FRAME_PAD - 50, w=30, h=19)
        _draw_label(d, "Слишком далеко от коробки", False)
        frames.append(img)
    # Сцена 3: карта вплотную к коробке (идеально)
    for _ in range(12):
        img, d = _new_frame()
        _draw_box(d, box_cx, box_cy, box_s)
        _draw_card(d, box_cx + box_s + 22, box_cy + box_s * 0.25 + 6, w=32, h=20)
        _draw_label(d, "Вплотную, на одной поверхности", True)
        frames.append(img)
    return frames


# ---------- 3) Угол съёмки ----------

def make_angle() -> list[Image.Image]:
    frames = []
    # Имитируем «поворот камеры» через изменение perspective
    sequences = [
        # (persp_value, label, ok)
        (0.05, "Снято строго сверху", False),
        (1.4, "Снято строго сбоку", False),
        (0.60, "Идеально: видны 3 грани (30–45°)", True),
    ]
    for persp, label, ok in sequences:
        for _ in range(12):
            img, d = _new_frame()
            cx, cy = W / 2, (H - FRAME_PAD - 28) / 2 + FRAME_PAD + 10
            _draw_box(d, cx, cy, 30, perspective=persp)
            _draw_label(d, label, ok)
            frames.append(img)
    return frames


# ---------- 4) Мультикадр — 3 разных ракурса ----------

def make_multi_angles() -> list[Image.Image]:
    """Показывает один объект с 3 разных ракурсов — иллюстрация для multi-режима."""
    frames = []
    # 3 ракурса: фронтальный / угол слева / угол справа
    # Реализуем через смещение перспективы и горизонтального позиционирования "ребра"
    scenes = [
        # (persp, x_shift_factor, label)
        (0.55, 0.0, "Ракурс 1: фронтальный угол"),
        (0.65, -0.18, "Ракурс 2: с левой стороны"),
        (0.65, 0.18, "Ракурс 3: с правой стороны"),
    ]
    for persp, x_shift, label in scenes:
        for _ in range(12):
            img, d = _new_frame()
            cx = W / 2 + x_shift * W
            cy = (H - FRAME_PAD - 28) / 2 + FRAME_PAD + 10
            _draw_box(d, cx, cy, 36, perspective=persp)
            _draw_label(d, label, True)  # все 3 — ok (демонстрация правильного поведения)
            frames.append(img)
    return frames


def save_gif(frames: list[Image.Image], path: Path, duration_ms: int = 80) -> None:
    """Сохраняем как анимированный GIF с оптимизированной палитрой."""
    # Конвертим в палитру для меньшего размера
    palette = frames[0].convert("P", palette=Image.ADAPTIVE, colors=64)
    converted = [f.convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
    converted[0].save(
        path,
        save_all=True,
        append_images=converted[1:],
        loop=0,
        duration=duration_ms,
        disposal=2,
        optimize=True,
    )
    print(f"  ✓ {path.name}  {path.stat().st_size // 1024} KB  ({len(frames)} кадров)")


def main():
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "app" / "static" / "tips"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Генерация GIF-подсказок:")
    save_gif(make_frame_filling(), out_dir / "tip-frame.gif", duration_ms=90)
    save_gif(make_card_position(), out_dir / "tip-card.gif", duration_ms=90)
    save_gif(make_angle(), out_dir / "tip-angle.gif", duration_ms=90)
    save_gif(make_multi_angles(), out_dir / "tip-multi.gif", duration_ms=90)
    print(f"\nИтого: {sum(p.stat().st_size for p in out_dir.glob('*.gif')) // 1024} KB")


if __name__ == "__main__":
    main()
