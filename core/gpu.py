from __future__ import annotations

import os
import sys
from pathlib import Path

FILE_REPOSITORY = Path(r"C:\Windows\System32\DriverStore\FileRepository")


def find_nvidia_vulkan_icd() -> Path | None:
    """Newest nv-vk64.json in the driver store, or None."""
    if not FILE_REPOSITORY.is_dir():
        return None
    try:
        found = sorted(
            FILE_REPOSITORY.rglob("nv-vk64.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return None
    return found[0] if found else None


def prefer_discrete_gpu() -> str:
    """Set env vars so Brush (wgpu) uses the NVIDIA GPU. Returns a status line."""
    if sys.platform != "win32":
        return "GPU: not Windows, nothing changed."
    # Respect anything the user already set by hand.
    if "VK_DRIVER_FILES" in os.environ:
        os.environ.setdefault("WGPU_BACKEND", "vulkan")
        return "GPU: VK_DRIVER_FILES already set, left as is."
    icd = find_nvidia_vulkan_icd()
    if icd is None:
        return "GPU: no NVIDIA Vulkan driver found, using the default adapter."
    os.environ["VK_DRIVER_FILES"] = str(icd)
    os.environ["WGPU_BACKEND"] = "vulkan"
    return f"GPU: NVIDIA Vulkan driver selected ({icd})."