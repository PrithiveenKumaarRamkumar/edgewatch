"""Keyframe packaging for VLMs.

Multi-image models get one image per keyframe. Single-image models (Moondream 2, Qwen2-VL on
Hailo) get a collage with each frame's time burned in, so they can still reason over motion.
"""
from __future__ import annotations

import numpy as np

from ..util import decode_jpeg, encode_jpeg, resize_max_side


def fmt_times(times: list[float]) -> str:
    return ", ".join(f"{t:+.1f}s" for t in times)


def _label(img: np.ndarray, text: str) -> np.ndarray:
    import cv2

    out = img.copy()
    scale = max(0.5, img.shape[1] / 640)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(out, (0, 0), (tw + 10, th + 12), (0, 0, 0), -1)
    cv2.putText(out, text, (5, th + 5), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def collage(images: list[np.ndarray], labels: list[str], max_side: int = 768) -> np.ndarray:
    """Tile frames in a grid (1x2, 2x2, 2x3 ...) with labels, then fit to max_side."""
    n = len(images)
    cols = n if n <= 2 else 2 if n <= 4 else 3
    rows = (n + cols - 1) // cols
    h = min(im.shape[0] for im in images)
    tiles = []
    for im, lab in zip(images, labels):
        scale = h / im.shape[0]
        import cv2

        tiles.append(_label(cv2.resize(im, (round(im.shape[1] * scale), h)), lab))
    w = max(t.shape[1] for t in tiles)
    grid = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        grid[r * h:r * h + h, c * w:c * w + t.shape[1]] = t
    return resize_max_side(grid, max_side)


def pack_keyframes(jpegs: list[bytes], times: list[float], max_images: int, mode: str = "auto",
                   max_side: int = 512, quality: int = 85) -> list[bytes]:
    """JPEGs to send: one per keyframe when the model takes that many, else a labelled collage."""
    if not jpegs:
        return []
    use_collage = mode == "collage" or (mode == "auto" and len(jpegs) > max(1, max_images))
    if mode == "multi" and len(jpegs) > max_images:
        use_collage = True
    if not use_collage:
        return [encode_jpeg(decode_jpeg(j), quality, max_side) for j in jpegs]
    imgs = [decode_jpeg(j) for j in jpegs]
    labels = [f"t={t:+.1f}s" for t in times]
    return [encode_jpeg(collage(imgs, labels, max(max_side, 640)), quality)]
