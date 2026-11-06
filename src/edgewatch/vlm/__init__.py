"""On-demand semantic understanding: small VLMs behind one interface.

Backends
  llamacpp     GGUF models on llama-server (CPU on the Pi; all four model families)
  ort          LFM2.5-VL ONNX (Liquid AI's exports) on ONNX Runtime in-process: no binary, no PyTorch
  onnx_genai   LFM2.5-VL ONNX exports on onnxruntime-genai, via vlm/liquid_server.py in .venv-liquid
  hailo_genai  Qwen2-VL-2B on the Hailo-10H NPU (AI HAT+ 2), in-process
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from .base import VLMResult
from .llamacpp import ManagedServer, OpenAIStyleVLM, find_binary, llama_server_cmd

__all__ = ["VLMResult", "VLMHandle", "open_vlm", "vlm_files", "liquid_python", "repo_dir"]


def repo_dir(settings, hf_repo: str) -> Path:
    base = settings.path(settings.models.get("llamacpp", {}).get("models_dir", "models/vlm"))
    return base / hf_repo.replace("/", "__")


def vlm_files(spec: dict, settings) -> tuple[Path, Path | None]:
    """(gguf, mmproj) paths for a llamacpp registry entry."""
    d = repo_dir(settings, spec["hf_repo"])
    return d / spec["gguf"], (d / spec["mmproj"]) if spec.get("mmproj") else None


def liquid_python(settings) -> Path:
    venv = settings.path(settings.models.get("liquid", {}).get("venv", ".venv-liquid"))
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


@dataclass
class VLMHandle:
    client: object          # .chat(images, prompt, ...) -> VLMResult
    server: ManagedServer | None
    spec: dict
    load_s: float | None

    @property
    def pid(self) -> int | None:
        return self.server.pid if self.server else None

    def close(self) -> None:
        try:
            if hasattr(self.client, "close"):
                self.client.close()
        finally:
            if self.server:
                self.server.stop()


def open_vlm(spec: dict, settings, *, slot: int = 0, threads: int | None = None, manage: bool = True,
             base_url: str | None = None, log_dir: Path | None = None, cache_prompt: bool | None = None,
             stream: bool = True, timeout_s: float = 900) -> VLMHandle:
    backend = spec.get("backend", "llamacpp")
    name = spec["name"]
    lc = settings.models.get("llamacpp", {})
    host = lc.get("host", "127.0.0.1")

    if backend == "ort":
        from .lfm2vl import OrtLfm2VL

        d = repo_dir(settings, spec["hf_repo"])
        missing = [f for f in [*spec["files"].values(), "tokenizer.json"] if not (d / f).exists()]
        if missing:
            raise FileNotFoundError(f"{name}: {', '.join(missing)} missing in {d} (edgewatch models download {name})")
        sem = settings.pipeline.get("semantic", {})
        vlm = OrtLfm2VL(d, spec["files"], name=name, threads=threads, spinning=bool(sem.get("ort_spinning", False)),
                        pad=spec.get("pad", "tight"))
        return VLMHandle(vlm, None, spec, vlm.load_s)

    if backend == "hailo_genai":
        from .hailo_vlm import HailoVLM

        hef = settings.path(spec["hef"])
        if not hef.exists():
            raise FileNotFoundError(f"{name}: HEF not found at {hef}")
        vlm = HailoVLM(hef, spec.get("input_size", 336), settings.pipeline.get("detector", {}).get("hailo_group_id", "SHARED"), name)
        return VLMHandle(vlm, None, spec, vlm.load_s)

    if not manage:
        if not base_url:
            raise ValueError(f"{name}: manage_server is false but no base_url was given")
        return VLMHandle(OpenAIStyleVLM(base_url, name, stream=stream and backend == "llamacpp",
                                        cache_prompt=cache_prompt), None, spec, None)

    log = (log_dir / f"{name}.server.log") if log_dir else None
    if backend == "llamacpp":
        server_bin = find_binary(settings.path(lc.get("bin_dir", "bin")), "llama-server")
        if not server_bin:
            raise FileNotFoundError("llama-server not found in bin/ or PATH (scripts/build_llamacpp.sh or scripts/setup_dev.ps1)")
        gguf, mmproj = vlm_files(spec, settings)
        for f in (gguf, mmproj):
            if f is not None and not f.exists():
                hint = f"edgewatch models quantize {name}" if spec.get("derive_from") and f == gguf else f"edgewatch models download {name}"
                raise FileNotFoundError(f"{name}: {f} missing ({hint})")
        port = int(lc.get("base_port", 8090)) + slot
        url = f"http://{host}:{port}"
        cmd = llama_server_cmd(server_bin, gguf, mmproj, port, host, spec.get("ctx", 4096), threads, spec.get("server_args"))
        server = ManagedServer(cmd, url, log, name=f"llama-server[{name}]")
        load_s = server.start(timeout_s)
        return VLMHandle(OpenAIStyleVLM(url, name, stream=stream, cache_prompt=cache_prompt), server, spec, load_s)

    if backend == "onnx_genai":
        py = liquid_python(settings)
        if not py.exists():
            raise FileNotFoundError(f"{py} missing: run `edgewatch liquid install`")
        export = settings.path(spec["export_dir"])
        if not (export / "genai_config.json").exists():
            raise FileNotFoundError(f"{export} is not an onnxruntime-genai export: run `edgewatch liquid export-vl`")
        port = int(settings.models.get("liquid", {}).get("base_port", 8180)) + slot
        url = f"http://{host}:{port}"
        script = Path(__file__).with_name("liquid_server.py")
        cmd = [py, script, "--mode", "vl", "--model", export, "--port", str(port), "--host", host]
        if spec.get("precision"):
            cmd += ["--precision", spec["precision"]]
        env = {"OMP_NUM_THREADS": str(threads)} if threads else None
        server = ManagedServer(cmd, url, log, env=env, name=f"liquid-vl[{name}]")
        load_s = server.start(timeout_s)
        # no grammar-constrained decoding in onnxruntime-genai here: JSON answers rely on the prompt
        return VLMHandle(OpenAIStyleVLM(url, name, stream=False, json_mode="prompt"), server, spec, load_s)

    raise ValueError(f"{name}: unknown backend {backend!r}")
