"""Model files: Hugging Face downloads (resumable), local GGUF quantization, Hailo HEFs, YOLO ONNX."""
from __future__ import annotations

import fnmatch
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import httpx

from .vlm import repo_dir, vlm_files
from .vlm.llamacpp import find_binary

HF = "https://huggingface.co"


def _headers() -> dict:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {tok}"} if tok else {}


PARALLEL_MIN_BYTES = 64 << 20   # larger files go over several connections


def download(url: str, dest: Path, expected_size: int | None = None, quiet: bool = False,
             connections: int | None = None) -> Path:
    """Stream url to dest, resuming a .part file; skips files already complete. Files of known size
    above 64 MB use several ranged connections (on a slow link one Hugging Face connection gave
    0.3 MB/s and six gave 1.05 MB/s)."""
    dest = Path(dest)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        if not quiet:
            print(f"  ok      {dest.name} (present)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = int(connections or os.environ.get("EDGEWATCH_DOWNLOAD_CONNECTIONS", 6))
    if expected_size and expected_size >= PARALLEL_MIN_BYTES and n > 1:
        return _download_ranges(url, dest, expected_size, n, quiet)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = dict(_headers(), **({"Range": f"bytes={have}-"} if have else {}))
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=httpx.Timeout(60.0, connect=20.0)) as r:
        if r.status_code == 416:  # already complete
            part.replace(dest)
            return dest
        r.raise_for_status()
        if have and r.status_code != 206:
            have = 0  # server ignored the range
        total = int(r.headers.get("content-length", 0)) + have
        mode = "ab" if have else "wb"
        done, last = have, -1
        with open(part, mode) as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
                pct = int(done * 100 / total) if total else -1
                if not quiet and pct != last and pct % 5 == 0:
                    last = pct
                    print(f"\r  get     {dest.name}: {done / 1e6:8.1f} / {total / 1e6:.1f} MB ({pct}%)", end="", flush=True)
    if not quiet:
        print()
    part.replace(dest)
    return dest


def _download_ranges(url: str, dest: Path, size: int, n: int, quiet: bool) -> Path:
    """The bytes after an existing .part, in n ranges fetched in parallel; each range resumes on its
    own (`<name>.part.<first>-<last>`), then all are appended to .part and renamed to dest."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    step = -(-(size - have) // n)
    ranges = [(a, min(size, a + step) - 1) for a in range(have, size, step)]
    for stale in dest.parent.glob(dest.name + ".part.*"):  # ranges from a different split
        if stale.name not in {f"{dest.name}.part.{a}-{b}" for a, b in ranges}:
            stale.unlink()
    lock, done, last = threading.Lock(), [0], [-1]

    def seg_file(a, b):
        return dest.with_name(f"{dest.name}.part.{a}-{b}")

    for a, b in ranges:
        f = seg_file(a, b)
        done[0] += f.stat().st_size if f.exists() else 0

    def fetch(r):
        a, b = r
        f = seg_file(a, b)
        for attempt in range(5):
            got = f.stat().st_size if f.exists() else 0
            if got >= b - a + 1:
                return
            try:
                with httpx.stream("GET", url, headers=dict(_headers(), Range=f"bytes={a + got}-{b}"),
                                  follow_redirects=True, timeout=httpx.Timeout(60.0, connect=20.0)) as resp:
                    resp.raise_for_status()
                    if resp.status_code != 206:
                        raise RuntimeError(f"{url}: the server ignored the byte range")
                    with open(f, "ab") as fh:
                        for chunk in resp.iter_bytes(1 << 20):
                            fh.write(chunk)
                            with lock:
                                done[0] += len(chunk)
                                pct = int((have + done[0]) * 100 / size)
                                if not quiet and pct != last[0] and pct % 5 == 0:
                                    last[0] = pct
                                    print(f"\r  get     {dest.name}: {(have + done[0]) / 1e6:8.1f} / {size / 1e6:.1f} MB "
                                          f"({pct}%, {len(ranges)} connections)", end="", flush=True)
            except (httpx.HTTPError, OSError):
                if attempt == 4:
                    raise

    with ThreadPoolExecutor(len(ranges)) as ex:
        list(ex.map(fetch, ranges))
    if not quiet:
        print()
    with open(part, "ab") as out:
        for a, b in ranges:
            f = seg_file(a, b)
            if f.stat().st_size != b - a + 1:
                raise IOError(f"{f.name}: {f.stat().st_size} bytes, expected {b - a + 1}")
            with open(f, "rb") as fh:
                while chunk := fh.read(8 << 20):
                    out.write(chunk)
    for a, b in ranges:
        seg_file(a, b).unlink()
    if part.stat().st_size != size:
        raise IOError(f"{dest.name}: {part.stat().st_size} bytes, expected {size}")
    part.replace(dest)
    return dest


def hf_tree(repo: str) -> list[tuple[str, int]]:
    r = httpx.get(f"{HF}/api/models/{repo}/tree/main", params={"recursive": "true"}, headers=_headers(), timeout=60)
    r.raise_for_status()
    return [(f["path"], int(f.get("size", 0))) for f in r.json() if f.get("type") == "file"]


def hf_file(repo: str, path: str, dest: Path, size: int | None = None) -> Path:
    return download(f"{HF}/{repo}/resolve/main/{path}", dest, size)


# ------------------------------------------------------------ VLMs and deciders

ORT_META = ("config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json",
            "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")


def ort_repo_files(spec: dict, tree: dict[str, int]) -> list[str]:
    """The three .onnx graphs of an ort entry, their external-data shards, and the tokenizer/configs."""
    graphs = list(spec["files"].values())
    out = [p for p in tree if any(p == g or p.startswith(g + "_data") for g in graphs)]
    return out + [m for m in ORT_META if m in tree]


def vlm_disk_mb(spec: dict, settings) -> float | None:
    backend = spec.get("backend", "llamacpp")
    if backend == "llamacpp":
        files = [f for f in vlm_files(spec, settings) if f and f.exists()]
    elif backend == "ort":
        d = repo_dir(settings, spec["hf_repo"])
        files = [p for g in spec["files"].values() for p in (d / g).parent.glob(Path(g).name + "*") if p.is_file()]
    else:
        return None
    return round(sum(f.stat().st_size for f in files) / 1e6, 1) if files else None


def download_vlm(settings, name: str) -> list[Path]:
    spec = settings.vlm_spec(name)
    backend = spec.get("backend", "llamacpp")
    if backend == "ort":
        tree = dict(hf_tree(spec["hf_repo"]))
        d = repo_dir(settings, spec["hf_repo"])
        wanted = ort_repo_files(spec, tree)
        print(f"{name} <- {spec['hf_repo']}: {len(wanted)} files, {sum(tree[p] for p in wanted) / 1e6:.0f} MB")
        return [hf_file(spec["hf_repo"], p, d / p, tree[p]) for p in wanted]
    if backend == "onnx_genai":
        print(f"{name}: exported locally with Liquid4All/onnx-export -> `edgewatch liquid export-vl --precision {spec.get('precision')}`")
        return []
    if backend == "hailo_genai":
        print(f"{name}: get the HEF with hailo-apps (hailo-download-resources) and place it at {spec['hef']}")
        return []
    if spec.get("derive_from"):
        src = settings.vlm_spec(spec["derive_from"])
        print(f"{name}: derived from {src['name']} by `edgewatch models quantize {name}`; downloading the source")
        out = download_vlm(settings, src["name"])
        return out
    sizes = dict(hf_tree(spec["hf_repo"]))
    gguf, mmproj = vlm_files(spec, settings)
    print(f"{name} <- {spec['hf_repo']}")
    out = [hf_file(spec["hf_repo"], spec["gguf"], gguf, sizes.get(spec["gguf"]))]
    if mmproj:
        out.append(hf_file(spec["hf_repo"], spec["mmproj"], mmproj, sizes.get(spec["mmproj"])))
    return out


def quantize_vlm(settings, name: str) -> Path:
    spec = settings.vlm_spec(name)
    if not spec.get("derive_from"):
        raise ValueError(f"{name} is downloaded, not derived")
    src = settings.vlm_spec(spec["derive_from"])
    src_gguf, _ = vlm_files(src, settings)
    dst_gguf, _ = vlm_files(spec, settings)
    if not src_gguf.exists():
        raise FileNotFoundError(f"{src_gguf} missing: edgewatch models download {src['name']}")
    qbin = find_binary(settings.path(settings.models.get("llamacpp", {}).get("bin_dir", "bin")), "llama-quantize")
    if not qbin:
        raise FileNotFoundError("llama-quantize not found in bin/ or PATH")
    print(f"{name}: {src_gguf.name} -> {dst_gguf.name} ({spec['quant']})")
    subprocess.run([str(qbin), str(src_gguf), str(dst_gguf), spec["quant"]], check=True)
    return dst_gguf


def decider_spec(settings, name: str) -> dict:
    d = settings.models.get("deciders", {})
    if name not in d:
        raise KeyError(f"unknown decider {name!r}; known: {', '.join(sorted(d))}")
    return dict(d[name], name=name)


def download_decider(settings, name: str) -> Path:
    spec = decider_spec(settings, name)
    root = settings.path(spec["model_dir"])
    files = [(p, s) for p, s in hf_tree(spec["hf_repo"]) if any(fnmatch.fnmatch(p, pat) for pat in spec["files"])]
    print(f"{name} <- {spec['hf_repo']}: {len(files)} files, {sum(s for _, s in files) / 1e9:.2f} GB")
    for path, size in files:
        hf_file(spec["hf_repo"], path, root / path, size)
    return root


# ------------------------------------------------------------ detectors

def hef_url(settings, model: str, arch: str) -> str:
    zoo = settings.models["detectors"]["model_zoo"]
    arch = arch.lower()
    return zoo["url"].format(version=zoo["versions"][arch], arch=arch, model=model)


def download_hef(settings, model: str, arch: str) -> Path:
    dest = settings.path(f"models/hailo/{arch.lower()}/{model}.hef")
    print(f"{model} ({arch}) <- Hailo Model Zoo {settings.models['detectors']['model_zoo']['versions'][arch.lower()]}")
    return download(hef_url(settings, model, arch), dest)


def download_onnx(settings, model: str = "yolov8n") -> Path:
    spec = settings.models["detectors"]["models"].get(model) or {}
    url = spec.get("onnx_zip")
    if not url:
        raise ValueError(f"no ONNX source for {model}; export one with Ultralytics (`yolo export model={model}.pt format=onnx`)")
    dest = settings.path(f"models/yolo/{model}.onnx")
    if dest.exists():
        print(f"  ok      {dest.name} (present)")
        return dest
    print(f"{model} ONNX <- {url}")
    r = httpx.get(url, follow_redirects=True, timeout=120)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        name = next(n for n in z.namelist() if n.endswith(".onnx"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(z.read(name))
    return dest


# ------------------------------------------------------------ listing

def vlm_status(settings) -> list[dict]:
    rows = []
    for name, raw in settings.models.get("vlms", {}).items():
        spec = dict(raw, name=name)
        backend = spec.get("backend", "llamacpp")
        if backend == "llamacpp":
            gguf, mmproj = vlm_files(spec, settings)
            files = [f for f in (gguf, mmproj) if f]
            present = all(f.exists() for f in files)
            size = sum(f.stat().st_size for f in files if f.exists())
            hint = f"edgewatch models quantize {name}" if spec.get("derive_from") and mmproj and mmproj.exists() \
                else f"edgewatch models download {name}"
        elif backend == "ort":
            d = repo_dir(settings, spec["hf_repo"])
            present = all((d / f).exists() for f in [*spec["files"].values(), "tokenizer.json"])
            size = (vlm_disk_mb(spec, settings) or 0) * 1e6
            hint = f"edgewatch models download {name}"
        elif backend == "onnx_genai":
            d = settings.path(spec["export_dir"])
            onnx = d / "onnx"
            present = (d / "genai_config.json").exists() and (onnx / f"decoder_{spec.get('precision')}.onnx").exists()
            size = sum(f.stat().st_size for f in onnx.glob(f"*_{spec.get('precision')}.onnx*")) if onnx.exists() else 0
            hint = f"edgewatch liquid install && edgewatch liquid export-vl --precision {spec.get('precision')}"
        else:
            hef = settings.path(spec["hef"])
            present, size = hef.exists(), hef.stat().st_size if hef.exists() else 0
            hint = f"AI HAT+ 2 only: get the HEF with hailo-apps and place it at {spec['hef']}"
        rows.append({"name": name, "family": spec.get("family"), "params": spec.get("params"), "quant": spec.get("quant"),
                     "backend": backend, "present": present, "size_mb": round(size / 1e6), "hint": hint})
    return rows


def python_exe(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
