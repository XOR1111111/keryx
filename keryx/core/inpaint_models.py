"""Inpainting model registry and on-demand downloader.

Only metadata is defined here.  No model is downloaded at import time or at
application startup; the GUI exposes a model picker and a Download button.

LaMa models are dynamic-size models (multiple of 32).  MI-GAN and AOT-GAN are
512x512 models and are exposed as optional/experimental choices.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import keryx.core.config as config

ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class InpaintFile:
    filename: str
    url: str
    sha256: str = ""
    size: int = 0


@dataclass(frozen=True)
class InpaintSpec:
    model_id: str
    label: str
    # "lama" = dynamic image+mask, "fixed" = square image+mask,
    # "migan" = MI-GAN style single tensor / image+mask.
    family: str
    filename: str
    files: Tuple[InpaintFile, ...] = ()
    local_filename: str = ""
    subdir: str = ""
    fixed_size: int = 0
    legacy_path: bool = False
    license: str = ""
    description: str = ""
    experimental: bool = False

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def size_hint(self) -> str:
        if self.size <= 0:
            return "local file"
        return f"{self.size / 1048576:.0f} MB"


INPAINT_SPECS: Dict[str, InpaintSpec] = {
    "lama_manga": InpaintSpec(
        model_id="lama_manga",
        label="LaMa FP16 ONNX (CPU) — FALLBACK",
        family="lama",
        filename="lama_manga.onnx",
        files=(
            InpaintFile(
                filename="lama_manga.onnx",
                url=(
                    "https://huggingface.co/CyberTimon/RapidRAW-Models/"
                    "resolve/main/lama_fp16.onnx"
                ),
                sha256="2d6be6277c400d6f1b91819737f7c3da935e5c63d1b521d393be1196a2bfa82c",
                size=111545583,
            ),
        ),
        legacy_path=True,
        license="LaMa / source model terms (see repository)",
        description=(
            "ONNX LaMa fallback. Used automatically when the PyTorch/SafeTensors "
            "backend or its model file is unavailable."
        ),
    ),
    "lama_fp32": InpaintSpec(
        model_id="lama_fp32",
        label="LaMa FP32 ONNX (CPU) — LOCAL, LAMBAT",
        family="lama",
        filename="lama_fp32b.onnx",
        local_filename="lama_fp32b.onnx",
        legacy_path=True,
        license="LaMa / local conversion",
        description=(
            "The local FP32 conversion in data/models/lama_fp32b.onnx. "
            "No download; results can differ slightly from the FP16 model."
        ),
        experimental=True,
    ),
    "lama_manga_torch": InpaintSpec(
        model_id="lama_manga_torch",
        label="LaMa Manga Torch SafeTensors (CUDA) — CEPAT",
        family="lama_torch",
        filename="lama-manga.safetensors",
        subdir="lama_manga_torch",
        files=(
            InpaintFile(
                filename="lama-manga.safetensors",
                url=(
                    "https://huggingface.co/mayocream/lama-manga/"
                    "resolve/main/lama-manga.safetensors"
                ),
                sha256="a790515e9da839b8d89af7d565ceb110d908b7d6fbdb991f2acb2ec7d9b08bdb",
                size=204332996,
            ),
        ),
        license="MIT (model card); LaMa code Apache-2.0",
        description=(
            "Model inpaint default. Big-LaMa manga fine-tune SafeTensors "
            "dijalankan lewat PyTorch: CUDA kalau tersedia, CPU kalau tidak. "
            "Kalau torch/model tidak ada, otomatis fallback ke ONNX LaMa."
        ),
    ),
    "migan_512": InpaintSpec(
        model_id="migan_512",
        label="MI-GAN 512 ONNX (CPU) — RINGAN, EKSPERIMENTAL",
        family="migan",
        filename="model.onnx",
        subdir="migan_512",
        fixed_size=512,
        files=(
            InpaintFile(
                filename="model.onnx",
                url=(
                    "https://huggingface.co/anyisalin/migan-onnx/"
                    "resolve/main/onnx/model.onnx"
                ),
                sha256="6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b",
                size=28079181,
            ),
        ),
        license="MIT (official MI-GAN weights); ONNX mirror is third-party",
        description=(
            "A ~27 MB mobile-friendly inpainting GAN. Fast, but trained on "
            "natural images; test it on manga line art before relying on it."
        ),
        experimental=True,
    ),
    "aotgan_512": InpaintSpec(
        model_id="aotgan_512",
        label="AOT-GAN 512 ONNX (CPU) — RINGAN, EKSPERIMENTAL",
        family="fixed",
        filename="aotgan.onnx",
        subdir="aotgan_512",
        fixed_size=512,
        files=(
            InpaintFile(
                filename="aotgan.onnx",
                url=(
                    "https://huggingface.co/cwxue/aotgan-onnx-float/"
                    "resolve/main/aotgan.onnx"
                ),
                sha256="72cd72624fbd64c834d2506f1f4a97da37ac7c6deaa0863ba11a7b6017de113e",
                size=87714,
            ),
            InpaintFile(
                filename="aotgan.data",
                url=(
                    "https://huggingface.co/cwxue/aotgan-onnx-float/"
                    "resolve/main/aotgan.data"
                ),
                sha256="9b3a773a02c91b71a8e4aff1b54ab29e44f56ae6c3da8d403d0d472648ae6290",
                size=60793600,
            ),
        ),
        license="MIT (AOT-GAN; Qualcomm AI Hub export, mirrored)",
        description=(
            "AOT-GAN at 512 px, about 58 MB. A general image inpainting model; "
            "useful as a lightweight alternative, but not manga-specific."
        ),
        experimental=True,
    ),
}


def inpaint_spec(model_id: Optional[str]) -> InpaintSpec:
    key = (
        model_id
        or getattr(config, "INPAINT_MODEL", "lama_manga_torch")
        or "lama_manga_torch"
    ).lower()
    # Unknown IDs fall back to the safe ONNX model; an empty setting uses the
    # torch default above.
    return INPAINT_SPECS.get(key, INPAINT_SPECS["lama_manga"])


def model_root() -> str:
    data_dir = getattr(getattr(config, "config_manager", None), "data_dir", "")
    if not data_dir:
        data_dir = os.path.join(config.ROOT_DIR, "data")
    path = os.path.join(data_dir, "models")
    os.makedirs(path, exist_ok=True)
    return path


def resolve_inpaint_path(model_id: Optional[str]) -> str:
    """Return the expected local path for a model (no download)."""
    spec = inpaint_spec(model_id)
    if spec.model_id == "lama_fp32":
        path = os.path.join(model_root(), "lama_fp32b.onnx")
        if os.path.isfile(path):
            return path
        path = os.path.join(model_root(), "inpaint", "lama_fp32b.onnx")
        if os.path.isfile(path):
            return path
        # Also check the checkout data directory, which is where the local
        # experimental file normally lives in development.
        return os.path.join(config.ROOT_DIR, "data", "models", "lama_fp32b.onnx")

    if spec.legacy_path:
        filename = spec.local_filename or spec.filename
        candidates = [
            os.path.join(model_root(), filename),
            os.path.join(model_root(), "inpaint", filename),
            os.path.join(config.ROOT_DIR, "data", "models", filename),
            os.path.join(config.ASSETS_DIR, filename),
        ]
        for path in candidates:
            if os.path.isfile(path):
                return path
        return candidates[0]

    if spec.subdir:
        subdir_path = os.path.join(model_root(), "inpaint", spec.subdir, spec.filename)
        if os.path.isfile(subdir_path):
            return subdir_path
        # A flat layout is also accepted for backwards compatibility with
        # earlier installations: models/inpaint/lama-manga.safetensors.
        flat_path = os.path.join(model_root(), "inpaint", spec.filename)
        if os.path.isfile(flat_path):
            return flat_path
        return subdir_path
    return os.path.join(model_root(), "inpaint", spec.filename)


def is_inpaint_ready(model_id: Optional[str]) -> bool:
    spec = inpaint_spec(model_id)
    if spec.model_id == "lama_fp32":
        return os.path.isfile(resolve_inpaint_path(spec.model_id))
    path = resolve_inpaint_path(spec.model_id)
    if not os.path.isfile(path):
        return False
    if spec.files:
        # External-data .onnx files are tiny; the companion .data carries the
        # weights.  Checking the primary file is enough for GUI status.
        return os.path.getsize(path) > 1024
    return True


def inpaint_status(model_id: Optional[str]) -> dict:
    spec = inpaint_spec(model_id)
    path = resolve_inpaint_path(spec.model_id)
    ready = is_inpaint_ready(spec.model_id)
    return {
        "id": spec.model_id,
        "label": spec.label,
        "path": path,
        "ready": ready,
        "local_only": spec.model_id == "lama_fp32",
        "size": spec.size,
        "size_hint": spec.size_hint,
        "license": spec.license,
        "description": spec.description,
        "experimental": spec.experimental,
    }


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_inpaint_model(
    model_id: str,
    progress: Optional[ProgressCallback] = None,
    force: bool = False,
) -> str:
    """Download one inpaint model into ``data/models/inpaint/<id>/``."""
    spec = inpaint_spec(model_id)
    if spec.model_id == "lama_fp32":
        path = resolve_inpaint_path(spec.model_id)
        if os.path.isfile(path):
            return path
        raise FileNotFoundError(
            "LaMa FP32 is a local experimental model; put lama_fp32b.onnx in data/models."
        )
    if not spec.files:
        raise ValueError(f"No download files configured for {spec.model_id}")

    target = resolve_inpaint_path(spec.model_id)
    target_dir = os.path.dirname(target)
    os.makedirs(target_dir, exist_ok=True)

    all_present = all(
        os.path.isfile(os.path.join(target_dir, item.filename)) for item in spec.files
    )
    if not force and all_present:
        if not spec.files[0].sha256 or _sha256(target) == spec.files[0].sha256:
            return target

    import requests

    total_expected = sum(f.size for f in spec.files if f.size)
    done_base = 0
    for item in spec.files:
        dest = os.path.join(target_dir, item.filename)
        if os.path.isfile(dest) and not force:
            done_base += os.path.getsize(dest)
            if progress and total_expected:
                progress(done_base, total_expected)
            continue
        tmp = dest + ".part"
        try:
            with requests.get(item.url, stream=True, timeout=config.REQUEST_TIMEOUT) as res:
                res.raise_for_status()
                total = int(res.headers.get("Content-Length") or item.size or 0)
                done = 0
                with open(tmp, "wb") as fh:
                    for chunk in res.iter_content(chunk_size=4 << 20):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        done += len(chunk)
                        if progress:
                            progress(done_base + done, total_expected or total)
            if item.size and os.path.getsize(tmp) != item.size:
                raise IOError(
                    f"Downloaded size mismatch for {item.filename}: "
                    f"{os.path.getsize(tmp)} != {item.size}"
                )
            if item.sha256:
                actual = _sha256(tmp)
                if actual != item.sha256:
                    raise IOError(
                        f"Checksum mismatch for {item.filename}: {actual} != {item.sha256}"
                    )
            os.replace(tmp, dest)
            done_base += os.path.getsize(dest)
        finally:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass

    return target


def inpaint_choices() -> List[Tuple[str, str]]:
    return [(spec.model_id, spec.label) for spec in INPAINT_SPECS.values()]


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="KERYX inpaint model manager")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--status", nargs="*")
    parser.add_argument("--download", nargs="*")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ids = args.status if args.status else args.download
    if args.list or not ids:
        for spec in INPAINT_SPECS.values():
            status = inpaint_status(spec.model_id)
            state = "ready" if status["ready"] else (
                "local missing" if status["local_only"] else f"missing ({spec.size_hint})"
            )
            print(f"{spec.model_id:12s}  {state:24s}  {spec.label}")
        if not args.download:
            return 0

    for model_id in args.download or []:
        print(f"[inpaint] downloading {model_id} ...")
        path = download_inpaint_model(
            model_id,
            progress=lambda done, total: print(
                f"\r  {done / 1048576:6.1f} / {max(1, total) / 1048576:6.1f} MB", end=""
            ),
            force=args.force,
        )
        print(f"\n[inpaint] ready: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
