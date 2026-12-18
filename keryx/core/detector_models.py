"""Model registry and download helpers for KERYX bubble detectors.

The detector files are intentionally kept separate from the legacy bundled
``eyekeryx.dat`` model.  MangaLens is small enough to ship in ``assets/models``;
larger/optional models are downloaded into the writable data directory on
demand so an offline install still has a working fallback.

Only metadata lives here.  Importing this module never downloads anything.
"""
from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import keryx.core.config as config

ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class DetectorSpec:
    model_id: str
    label: str
    filename: str
    kind: str                    # "legacy", "segment" or "rtdetr"
    input_size: int = 640
    dynamic: bool = False
    bundled: bool = False
    url: str = ""
    sha256: str = ""
    size: int = 0
    license: str = ""
    description: str = ""
    repo_id: str = ""
    revision: str = ""

    @property
    def size_hint(self) -> str:
        if self.size <= 0:
            return "unknown size"
        return f"{self.size / 1048576:.0f} MB"


DETECTOR_SPECS: Dict[str, DetectorSpec] = {
    "rtdetr_v2": DetectorSpec(
        model_id="rtdetr_v2",
        label="RTDetrV2 (default)",
        filename="rtdetr_v2",
        kind="rtdetr",
        input_size=640,
        dynamic=True,
        bundled=False,
        url=(
            "https://huggingface.co/ogkalu/comic-text-and-bubble-detector"
        ),
        size=171543900,
        license="MIT (model weights)",
        description=(
            "RTDetrV2 comic text & bubble detector. Returns three classes: "
            "0=bubble, 1=text_bubble, 2=text_free. Bubble+text are paired into "
            "one locked unit; free lettering outside any balloon is handled "
            "with the two-stage mask. Needs torch + transformers (downloaded "
            "into .hf when missing)."
        ),
        repo_id="ogkalu/comic-text-and-bubble-detector",
        revision="16e8a622f91fabc6b5b65c96d32d1183f8843546",
    ),
    "mangalens": DetectorSpec(
        model_id="mangalens",
        label="MangaLens",
        filename="mangalens_yolo11n_seg.pt",
        kind="yolo_pt",
        input_size=1600,
        dynamic=False,
        bundled=False,
        url=(
            "https://huggingface.co/huyvux3005/manga109-segmentation-bubble/resolve/"
            "main/best.pt"
        ),
        sha256="4028152940f7c910f40192f46ede3b3f6c7129e5c76849c324d3564f8ac50198",
        size=12003405,
        license="CC-BY-NC-4.0 / Apache-2.0 (model metadata)",
        description=(
            "YOLO11n-seg PyTorch (best.pt), 1600 px input. Runs on CUDA when "
            "available and unloads cleanly after masking."
        ),
    ),
    "eyecyre": DetectorSpec(
        model_id="eyecyre",
        label="eyecyre (fallback)",
        filename="eyekeryx.dat",
        kind="legacy",
        input_size=640,
        dynamic=False,
        bundled=True,
        sha256="efadc518455f3a53bea4b01ded01e1cdc00d27c623bd61998253edbb7f17cb9f",
        size=12265203,
        license="AGPL-3.0 (model metadata)",
        description=(
            "The original bundled YOLOv8 detect model. Fast and always "
            "available offline, but it only returns boxes (no mask)."
        ),
    ),
}


def detector_spec(model_id: Optional[str]) -> DetectorSpec:
    key = (model_id or getattr(config, "BUBBLE_DETECTOR", "rtdetr_v2") or "rtdetr_v2").lower()
    # Backward-compatible alias: the RT-DETR detector used to be called
    # "ogkalu"; old settings.json values still resolve to the same model.
    if key == "ogkalu":
        key = "rtdetr_v2"
    return DETECTOR_SPECS.get(key, DETECTOR_SPECS["eyecyre"])


def model_cache_dir() -> str:
    data_dir = getattr(getattr(config, "config_manager", None), "data_dir", "")
    if not data_dir:
        data_dir = os.path.join(config.ROOT_DIR, "data")
    path = os.path.join(data_dir, "models", "detectors")
    os.makedirs(path, exist_ok=True)
    return path


def bundled_path(spec: DetectorSpec) -> str:
    return os.path.join(config.ASSETS_DIR, "models", spec.filename)


def cache_path(spec: DetectorSpec) -> str:
    return os.path.join(model_cache_dir(), spec.filename)


def legacy_model_path() -> str:
    """Return the original eyecyre path (``.onnx`` or its ``.dat`` sibling).

    The model may live in ``assets`` (bundled), in ``models/detectors/``
    (the tidy central model folder) or in ``data/models/detectors/``.
    The first existing file wins; ``assets`` is the last-resort default so
    a missing file still produces a clear, predictable error path.
    """
    base, _ = os.path.splitext(config.MODEL_YOLO)
    candidates = [
        os.path.join(model_cache_dir(), "eyekeryx.dat"),
        os.path.join(model_cache_dir(), "eyekeryx.onnx"),
        config.MODEL_YOLO,
        base + ".dat",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return config.MODEL_YOLO


def resolve_detector_path(model_id: Optional[str]) -> str:
    """Return the preferred local path without downloading anything."""
    spec = detector_spec(model_id)
    if spec.model_id == "eyecyre":
        return legacy_model_path()

    if spec.kind == "rtdetr":
        cached = cache_path(spec)
        return cached

    if spec.bundled:
        path = bundled_path(spec)
        if os.path.isfile(path):
            return path
    return cache_path(spec)


def is_detector_ready(model_id: Optional[str]) -> bool:
    spec = detector_spec(model_id)
    if spec.model_id == "eyecyre":
        base, _ = os.path.splitext(config.MODEL_YOLO)
        candidates = [
            os.path.join(model_cache_dir(), "eyekeryx.dat"),
            os.path.join(model_cache_dir(), "eyekeryx.onnx"),
            config.MODEL_YOLO,
            base + ".dat",
        ]
        return any(os.path.isfile(p) for p in candidates)

    path = resolve_detector_path(spec.model_id)
    if spec.kind == "rtdetr":
        return (
            os.path.isdir(path)
            and os.path.isfile(os.path.join(path, "config.json"))
            and any(
                os.path.isfile(os.path.join(path, name))
                for name in ("model.safetensors", "pytorch_model.bin")
            )
        )
    if not os.path.isfile(path):
        return False
    # A bundled alias can be an encrypted .dat; only the legacy model does that.
    return os.path.getsize(path) > 1024


def detector_status(model_id: Optional[str]) -> dict:
    spec = detector_spec(model_id)
    path = resolve_detector_path(spec.model_id)
    ready = is_detector_ready(spec.model_id)
    bundled = bool(spec.bundled and path == bundled_path(spec) and ready)
    return {
        "id": spec.model_id,
        "label": spec.label,
        "path": path,
        "ready": ready,
        "bundled": bundled,
        "size": spec.size,
        "size_hint": spec.size_hint,
        "license": spec.license,
        "description": spec.description,
        "url": spec.url,
        "repo_id": spec.repo_id,
        "revision": spec.revision,
    }


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_detector(
    model_id: str,
    progress: Optional[ProgressCallback] = None,
    force: bool = False,
) -> str:
    """Download one detector into the writable model cache.

    The bundled MangaLens copy is used when present.  If it is missing (for
    example a stripped-down source checkout), this function downloads it to the
    cache instead of trying to write into ``assets``.
    """
    spec = detector_spec(model_id)
    if spec.model_id == "eyecyre":
        raise ValueError("eyecyre is bundled and has no download URL")

    if spec.kind == "rtdetr":
        if not force and is_detector_ready(spec.model_id):
            return resolve_detector_path(spec.model_id)
        from huggingface_hub import snapshot_download

        dest = cache_path(spec)
        os.makedirs(dest, exist_ok=True)
        return snapshot_download(
            repo_id=spec.repo_id or spec.url,
            revision=spec.revision or None,
            local_dir=dest,
        )

    if not force:
        bundled = bundled_path(spec)
        if spec.bundled and os.path.isfile(bundled):
            return bundled
        cached = cache_path(spec)
        if os.path.isfile(cached) and os.path.getsize(cached) > 1024:
            if not spec.sha256 or _sha256(cached) == spec.sha256:
                return cached

    if not spec.url:
        raise ValueError(f"No download URL configured for {spec.model_id}")

    import requests

    dest = cache_path(spec)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    try:
        with requests.get(spec.url, stream=True, timeout=config.REQUEST_TIMEOUT) as res:
            res.raise_for_status()
            total = int(res.headers.get("Content-Length") or spec.size or 0)
            done = 0
            with open(tmp, "wb") as fh:
                for chunk in res.iter_content(chunk_size=4 << 20):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total)

        if spec.size and os.path.getsize(tmp) != spec.size:
            raise IOError(
                f"Downloaded size mismatch for {spec.model_id}: "
                f"{os.path.getsize(tmp)} != {spec.size}"
            )
        if spec.sha256:
            actual = _sha256(tmp)
            if actual != spec.sha256:
                raise IOError(
                    f"Checksum mismatch for {spec.model_id}: {actual} != {spec.sha256}"
                )
        os.replace(tmp, dest)
        return dest
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="KERYX detector model manager")
    parser.add_argument("--list", action="store_true", help="list detector models")
    parser.add_argument("--status", nargs="*", help="show status for one or more model ids")
    parser.add_argument("--download", nargs="*", help="download one or more model ids")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()

    ids = args.status if args.status else args.download
    if args.list or not ids:
        for spec in DETECTOR_SPECS.values():
            status = detector_status(spec.model_id)
            state = "ready" if status["ready"] else f"missing ({spec.size_hint})"
            print(f"{spec.model_id:10s}  {state:22s}  {spec.label}")
        if not args.download:
            return 0

    if args.download:
        for model_id in args.download:
            print(f"[detector] downloading {model_id} ...")
            path = download_detector(
                model_id,
                progress=lambda done, total: print(
                    f"\r  {done / 1048576:6.1f} / {total / 1048576:6.1f} MB", end=""
                ),
                force=args.force,
            )
            print(f"\n[detector] ready: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
