"""keryx/core/services/detect_cache.py
✦ On-disk cache for bubble detection (translation units) ✦

Detection is deterministic: the same page pixels run through the same
detector revision always give the same units, because RT-DETR returns
class-labelled boxes and the unit assembly / dedupe step is pure geometry.

Caching it means a re-render (changing the mask, retrying a page whose API call
failed, restarting the app) never pays for the detector pass again. On a
machine where the AI inpaint model and the detector cannot share the GPU, the
detector then does not need to be loaded at all.

Schema (data/cache/detect/<signature>-<model_id>-<revision>.json):

    {
        "version": 1,
        "signature": "<sha1 of page pixels>",
        "model_id": "rtdetr_v2",
        "revision": "16e8a62...",
        "mask_source": "hybrid",
        "units": [
            {"box": [x1, y1, x2, y2], "mode": "bubble",
             "kind": "speech", "hints": [[...]], "mask": null}
        ],
        "updated_at": 1712345678.9
    }

Balloon masks are stored next to the JSON as compressed ``.npz`` files so the
small, human-readable index stays small.

Bump ``CACHE_VERSION`` (or ``_SIGNATURE_PREFIX``) when the meaning of a cached
unit changes, so old files are ignored instead of silently rendered.
"""
import hashlib
import json
import os
import re
import threading
import time
from typing import List, Optional

import numpy as np

import keryx.core.config as config

CACHE_VERSION = 3
_SIGNATURE_PREFIX = b"keryx-detect-v2"
# Hybrid mode stores one .npz mask per bubble, so a page that has ~6 bubbles
# already accounts for ~7 files (1 json + 6 masks).  A large batch therefore
# needs a far bigger cap than a per-page cache; otherwise _prune_cache would
# evict older (already-cached) pages while a long run is still in progress and
# a re-run would have to detect them again.
_MAX_FILES = 60000
_MAX_BYTES = 1024 * 1024 * 1024
_LOCK = threading.Lock()
_MODES = ("bubble", "free")


def _data_dir() -> str:
    data_dir = getattr(getattr(config, "config_manager", None), "data_dir", "")
    if not data_dir:
        data_dir = os.path.join(config.ROOT_DIR, "data")
    return data_dir


def cache_dir() -> str:
    return os.path.join(_data_dir(), "cache", "detect")


def is_enabled() -> bool:
    return bool(getattr(config, "DETECT_CACHE", True))


def _slug(value) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", str(value or "").lower()).strip("-")[:40]
    return text or "unknown"


def _cache_path(signature: str, model_id, revision=None) -> str:
    rev = _slug(revision)[:12] if revision else "any"
    return os.path.join(cache_dir(), f"{signature}-{_slug(model_id)}-{rev}.json")


def image_signature(image_bgr: np.ndarray) -> str:
    """Stable fingerprint of the pixels a detection was produced from."""
    if image_bgr is None:
        return ""
    try:
        arr = np.ascontiguousarray(image_bgr)
    except Exception:
        return ""
    if arr.ndim < 2:
        return ""
    height, width = arr.shape[:2]
    channels = 1 if arr.ndim == 2 else arr.shape[2]
    digest = hashlib.sha1()
    digest.update(_SIGNATURE_PREFIX)
    digest.update(f":{width}x{height}x{channels}:".encode("ascii"))
    try:
        digest.update(arr.tobytes())
    except Exception:
        return ""
    return digest.hexdigest()


def _clean_box(box) -> List[int]:
    try:
        values = [int(round(float(v))) for v in box[:4]]
    except Exception:
        return []
    if len(values) < 4:
        return []
    x1, y1, x2, y2 = values
    if x2 <= x1 or y2 <= y1:
        return []
    return [x1, y1, x2, y2]


def _clean_units(units) -> List[dict]:
    clean = []
    for unit in units or []:
        if not isinstance(unit, dict):
            continue
        box = _clean_box(unit.get("box"))
        if not box:
            continue
        mode = str(unit.get("mode") or "bubble").strip().lower()
        hints = []
        for hint in unit.get("hints") or []:
            hint_box = _clean_box(hint)
            if hint_box:
                hints.append(hint_box)
        mask = unit.get("mask")
        clean.append({
            "box": box,
            "mode": mode if mode in _MODES else "bubble",
            "kind": str(unit.get("kind") or "speech"),
            "hints": hints,
            "mask": None if mask is None else np.asarray(mask),
        })
    return clean


def _load(path: str, signature: str, model_id) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if data.get("version") != CACHE_VERSION:
        return None
    if str(data.get("signature", "")) != signature:
        return None
    if _slug(data.get("model_id")) != _slug(model_id):
        return None
    return data


def _mask_file(path: str, index: int) -> str:
    root, _ext = os.path.splitext(path)
    return f"{root}.m{index}.npz"


def _save_masks(path: str, units: List[dict]) -> List[Optional[str]]:
    names = []
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for index, unit in enumerate(units):
        mask = unit.get("mask")
        if mask is None:
            names.append(None)
            continue
        target = _mask_file(path, index)
        try:
            np.savez_compressed(target, mask=np.asarray(mask, dtype=np.uint8))
            names.append(os.path.basename(target))
        except Exception:
            names.append(None)
    return names


def _load_masks(path: str, units: List[dict], entries: List[dict]) -> None:
    os_dir_name = os.path.dirname(path)
    for unit, entry in zip(units, entries):
        name = entry.get("mask")
        if not name:
            continue
        try:
            with np.load(os.path.join(os_dir_name, name)) as data:
                unit["mask"] = np.asarray(data["mask"], dtype=np.uint8)
        except Exception:
            unit["mask"] = None


def lookup(signature: str, model_id, revision=None, mask_source=None) -> Optional[List[dict]]:
    """Return cached units for one page, or None on a miss."""
    if not signature or not is_enabled():
        return None
    path = _cache_path(signature, model_id, revision)
    with _LOCK:
        record = _load(path, signature, model_id)
        if record is None:
            return None
        if mask_source is not None:
            if _slug(record.get("mask_source")) != _slug(mask_source):
                return None
        entries = [e for e in (record.get("units") or []) if isinstance(e, dict)]
        units = _clean_units(entries)
        if len(units) != len(entries):
            return None
        _load_masks(path, units, entries)
    for unit in units:
        unit["_key"] = tuple(unit["box"])
    return units


def remember(signature: str, model_id, revision, mask_source, units) -> bool:
    """Persist the units of one page. Failures are silent (cache is optional)."""
    if not signature or not is_enabled():
        return False
    clean = _clean_units(units)
    if not clean:
        return False
    path = _cache_path(signature, model_id, revision)
    try:
        mask_names = _save_masks(path, clean)
    except Exception:
        return False
    record = {
        "version": CACHE_VERSION,
        "signature": signature,
        "model_id": str(model_id or ""),
        "revision": str(revision or ""),
        "mask_source": "" if mask_source is None else str(mask_source),
        "units": [
            {
                "box": unit["box"],
                "mode": unit["mode"],
                "kind": unit["kind"],
                "hints": unit["hints"],
                "mask": name,
            }
            for unit, name in zip(clean, mask_names)
        ],
        "updated_at": time.time(),
    }
    tmp_path = ""
    try:
        tmp_path = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=0)
        os.replace(tmp_path, path)
    except Exception:
        try:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        return False

    _prune_cache(cache_dir())
    return True


def _page_stem(name: str) -> str:
    """Group a cache file with the page it belongs to.

    A page is written as ``<stem>.json`` plus ``<stem>.m<N>.npz`` masks, so
    every file of one page shares the same stem (everything before ``.json``
    or the ``.m<N>`` mask suffix).  Treating a page as one unit means pruning
    either keeps the whole page or evicts it whole: it never orphans a JSON
    without its masks (which would force a re-detect on the next run).
    """
    base = os.path.basename(name)
    if base.endswith(".json"):
        return base[: -len(".json")]
    if base.endswith(".npz"):
        return base.rsplit(".m", 1)[0]
    return base


def _prune_cache(directory: str, max_files: int = _MAX_FILES,
                 max_bytes: int = _MAX_BYTES) -> None:
    """Keep the detection cache bounded, evicting whole pages (oldest first).

    Files of one page share a stem (``<stem>.json`` + ``<stem>.m<N>.npz``), so
    they are removed together instead of file-by-file.  This matters for hybrid
    mode where a single page writes many mask files: pruning one mask away
    while keeping its JSON (or vice versa) would make the cached page unusable
    and force the detector to run again on the next pass.
    """
    try:
        pages = {}  # stem -> (mtime, size, [paths])
        total = 0
        for name in os.listdir(directory):
            if not (name.endswith(".json") or name.endswith(".npz")):
                continue
            path = os.path.join(directory, name)
            try:
                stat = os.stat(path)
            except OSError:
                continue
            stem = _page_stem(name)
            mtime, size, paths = pages.get(stem, (stat.st_mtime, 0, []))
            pages[stem] = (max(mtime, stat.st_mtime), size + stat.st_size, paths + [path])
            total += stat.st_size
        page_list = sorted(pages.items(), key=lambda kv: kv[1][0])  # oldest first
        file_count = sum(len(v[2]) for _s, v in page_list)
        if file_count <= max_files and total <= max_bytes:
            return
        for _stem, (_mtime, size, paths) in page_list:
            if file_count <= max_files and total <= max_bytes:
                break
            for path in paths:
                try:
                    os.remove(path)
                except OSError:
                    pass
                try:
                    total -= os.path.getsize(path)
                except OSError:
                    pass
            file_count -= len(paths)
    except Exception:
        pass


def clear() -> int:
    """Delete every cached page detection. Returns the number of files removed."""
    removed = 0
    directory = cache_dir()
    if not os.path.isdir(directory):
        return removed
    for name in os.listdir(directory):
        if not (name.endswith(".json") or name.endswith(".npz")):
            continue
        try:
            os.remove(os.path.join(directory, name))
            removed += 1
        except OSError:
            pass
    return removed
