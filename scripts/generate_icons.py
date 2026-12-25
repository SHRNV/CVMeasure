"""Генерирует иконки PWA с коробкой в фирменном стиле.

Создаёт три файла:
  app/static/icons/icon-192.png       — 192×192 для Android
  app/static/icons/icon-512.png       — 512×512 для PWA
  app/static/icons/apple-touch-icon.png — 180×180 для iOS

Дизайн: изометрическая коробка на тёмном фоне, в нижнем правом углу — жёлтые
размерные стрелки (фирменный акцент целевой платформы #FFDD2D).
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw


# Палитра
BG = (0, 0, 0, 255)               # черный фон
BOX_TOP = (229, 187, 135, 255)    # светлая сторона коробки
BOX_LEFT = (201, 147, 96, 255)    # средняя сторона
BOX_RIGHT = (168, 117, 63, 255)   # тёмная сторона
BOX_EDGE = (58, 41, 22, 255)      # контур граней
ACCENT = (255, 221, 45, 255)      # жёлтый целевой платформы


def draw_isometric_box(size: int) -> Image.Image:
    """Рисует изометрическую коробку на тёмном фоне квадрата size × size с rounded-corners."""
    # Создаём с альфа-каналом для скруглённых углов
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Скруглённый чёрный фон (radius ~ 22 % от стороны как у iOS)
    radius = int(size * 0.22)
    draw.rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=BG)

    # Координаты изометрической коробки — пропорционально размеру
    # Центрируем
    cx, cy = size / 2, size / 2 + size * 0.04
    # «единичный» масштаб — 30 % от стороны
    s = size * 0.30

    # Ключевые точки (в условных единицах относительно центра)
    # Верхние 4 точки ромба
    top_back  = (cx, cy - s * 1.10)
    top_left  = (cx - s * 1.05, cy - s * 0.55)
    top_right = (cx + s * 1.05, cy - s * 0.55)
    top_front = (cx, cy)
    # Нижние 3 точки (top_back невидим снизу)
    bot_left  = (cx - s * 1.05, cy - s * 0.55 + s * 0.50)
    bot_front = (cx, cy + s * 0.50)
    bot_right = (cx + s * 1.05, cy - s * 0.55 + s * 0.50)

    # Грани (порядок важен для overlap)
    # Левая боковая
    draw.polygon([top_left, bot_left, bot_front, top_front], fill=BOX_LEFT)
    # Правая боковая
    draw.polygon([top_right, bot_right, bot_front, top_front], fill=BOX_RIGHT)
    # Верхняя
    draw.polygon([top_back, top_left, top_front, top_right], fill=BOX_TOP)

    # Контуры рёбер
    edge_w = max(2, int(size * 0.014))
    edges = [
        (top_back, top_left), (top_back, top_right),
        (top_left, top_front), (top_right, top_front),
        (top_left, bot_left), (top_right, bot_right), (top_front, bot_front),
        (bot_left, bot_front), (bot_front, bot_right),
    ]
    for a, b in edges:
        draw.line([a, b], fill=BOX_EDGE, width=edge_w)

    # Жёлтый акцент: размерная линия с двумя засечками вдоль вертикального
    # ребра правой стороны (имитация измерения «высоты»)
    accent_x_offset = s * 0.20
    line_x = top_right[0] + accent_x_offset
    line_top = (line_x, top_right[1])
    line_bot = (line_x, bot_right[1])
    acc_w = max(2, int(size * 0.018))
    draw.line([line_top, line_bot], fill=ACCENT, width=acc_w)
    # Засечки
    tick = s * 0.10
    draw.line([(line_x - tick, line_top[1]), (line_x + tick, line_top[1])], fill=ACCENT, width=acc_w)
    draw.line([(line_x - tick, line_bot[1]), (line_x + tick, line_bot[1])], fill=ACCENT, width=acc_w)

    return img


def main():
    root = Path(__file__).resolve().parent.parent
    icons_dir = root / "app" / "static" / "icons"
    icons_dir.mkdir(parents=True, exist_ok=True)

    for name, size in [
        ("icon-192.png", 192),
        ("icon-512.png", 512),
        ("apple-touch-icon.png", 180),
    ]:
        img = draw_isometric_box(size)
        out = icons_dir / name
        img.save(out, "PNG", optimize=True)
        print(f"  ✓ {out}  ({size}×{size}, {out.stat().st_size} bytes)")

    print("Готово.")


if __name__ == "__main__":
    main()
