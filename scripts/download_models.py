"""Скачивание весов MobileSAM. ZoeDepth подтянется автоматически через torch.hub."""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.request import urlretrieve

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MOBILE_SAM_URL = (
    "https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt"
)


def download_mobile_sam() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target = MODELS_DIR / "mobile_sam.pt"
    if target.exists():
        print(f"[skip] {target} уже существует")
        return target
    print(f"[download] {MOBILE_SAM_URL} → {target}")
    urlretrieve(MOBILE_SAM_URL, target)
    print(f"[ok] {target}  ({target.stat().st_size / 1024:.0f} KB)")
    return target


def warmup_zoedepth() -> None:
    """Скачивает кэш весов ZoeDepth в ~/.cache/torch/hub."""
    import torch
    print("[download] ZoeD_NK через torch.hub …")
    model = torch.hub.load("isl-org/ZoeDepth", "ZoeD_NK", pretrained=True, trust_repo=True)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[ok] ZoeD_NK загружен, параметров: {n_params:.1f} M")


if __name__ == "__main__":
    download_mobile_sam()
    if "--no-zoedepth" not in sys.argv:
        warmup_zoedepth()
    print("Готово.")
