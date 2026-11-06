"""Qwen2-VL-2B on the Hailo-10H (Raspberry Pi AI HAT+ 2), via HailoRT's GenAI Python API.

Follows hailo-apps' simple_vlm_chat example: VDevice with a shared group id, VLM(vdevice, hef),
generate_all(prompt=messages, frames=[336x336 RGB uint8]). One image per prompt, so keyframes
arrive as a labelled collage. No grammar-constrained JSON; direct answers rely on the prompt.
"""
from __future__ import annotations

import time

import numpy as np

from ..util import decode_jpeg
from .base import VLMResult


class HailoVLM:
    def __init__(self, hef_path, input_size: int = 336, group_id: str = "SHARED", name: str = "qwen2-vl-2b-hailo"):
        from hailo_platform import VDevice
        from hailo_platform.genai import VLM

        params = VDevice.create_params()
        if group_id:
            params.group_id = group_id
        t0 = time.perf_counter()
        self._vdevice = VDevice(params)
        self._vlm = VLM(self._vdevice, str(hef_path))
        self.load_s = time.perf_counter() - t0
        self.input_size = int(input_size)
        self.name = name

    def chat(self, images: list[bytes], prompt: str, system: str | None = None, max_tokens: int = 96,
             temperature: float = 0.1, json_schema: dict | None = None, seed: int = 0,
             should_stop=None) -> VLMResult:  # generate_all cannot be interrupted; should_stop is ignored
        import cv2

        frames = []
        for jpg in images[:1]:
            rgb = cv2.cvtColor(decode_jpeg(jpg), cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR).astype(np.uint8))
        user = [{"type": "image"} for _ in frames] + [{"type": "text", "text": prompt}]
        messages = ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else [])
        messages.append({"role": "user", "content": user})
        t0 = time.perf_counter()
        try:
            text = self._vlm.generate_all(prompt=messages, frames=frames, temperature=max(float(temperature), 0.01),
                                          seed=int(seed), max_generated_tokens=int(max_tokens))
        except Exception as e:
            return VLMResult("", self.name, (time.perf_counter() - t0) * 1e3, n_images=len(frames), error=str(e))
        finally:
            try:
                self._vlm.clear_context()
            except Exception:
                pass
        text = str(text).split(". [{'type'")[0].split("<|im_end|>")[0].strip()
        return VLMResult(text, self.name, (time.perf_counter() - t0) * 1e3, n_images=len(frames))

    def close(self) -> None:
        try:
            self._vlm.release()
        finally:
            self._vdevice.release()
