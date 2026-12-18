"""
keryx/core/services/translation_cache.py
✦ On-disk cache for page translations ✦

Translating is the only expensive step (vision API calls). Rendering is free
and local, so a page that was already translated should never be sent to the
API again just because its output PNG was deleted, the export format changed,
the font changed, or the app was restarted.

The cache is keyed by the *pixel content* of the page (not its path), so the
same page extracted from a CBZ/PDF into a temporary folder still hits. Because
detection box coordinates are the only link between cached text and the page,
each entry also stores the boxes so lookups can match new detections against
them with IoU. Unmatched boxes are the only ones that go to the API, which means
a partially failed batch resumes instead of restarting.

Schema (data/cache/translate/<signature>-<language>.json):

    {
        "version": 1,
        "signature": "<sha1 of page pixels>",
        "language": "indonesian",
        "entries": [{"box": [x1, y1, x2, y2], "text": "..."}, ...],
        "updated_at": 1712345678.9
    }

Bump ``CACHE_VERSION`` (or ``_SIGNATURE_PREFIX``) when the meaning of a cached
text changes, so old files are ignored instead of silently rendered.
"""
import hashlib
import json
import os
import re
import threading
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

import keryx.core.config as config


# v2: one balloon now yields one translation for the WHOLE lettering block
# (previously several text boxes of the same balloon were cropped one at a
# time, so old cached texts can describe only one line of the balloon).
CACHE_VERSION = 2
_SIGNATURE_PREFIX = b"keryx-translate-v2"
# Two detections of the same balloon are considered the same balloon above this.
_BOX_MATCH_IOU = 0.80
_MAX_FILES = 20000
_MAX_BYTES = 512 * 1024 * 1024
_LOCK = threading.Lock()


def _data_dir() -> str:
    data_dir = getattr(getattr(config, "config_manager", None), "data_dir", "")
    if not data_dir:
        data_dir = os.path.join(config.ROOT_DIR, "data")
    return data_dir


def cache_dir() -> str:
    """Directory holding cached page translations."""
    return os.path.join(_data_dir(), "cache", "translate")


def is_enabled() -> bool:
    """Respect the user-facing TRANSLATE_CACHE switch (default: on)."""
    return bool(getattr(config, "TRANSLATE_CACHE", True))


def image_signature(image_bgr: np.ndarray) -> str:
    """Stable fingerprint of the pixels a translation was produced from."""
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


def _language_key(target_language, source_language="English", prompt_style=None) -> str:
    target = str(target_language or "Indonesian").strip().lower()
    source = str(source_language or "English").strip().lower()
    base = target if source == "english" else f"{source}-to-{target}"
    style = str(prompt_style or getattr(config, "PROMPT_STYLE", "") or "").strip().lower()
    if style and not base.endswith(f"-{style}"):
        return f"{base}-{style}"
    return base


def _cache_path(signature: str, target_language, source_language="English", prompt_style=None) -> str:
    lang = _language_key(target_language, source_language, prompt_style=prompt_style)
    slug = re.sub(r"[^a-z0-9]+", "-", lang).strip("-")[:32] or "lang"
    return os.path.join(cache_dir(), f"{signature}-{slug}.json")


def _normalize_box(box) -> Optional[List[int]]:
    try:
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
    except Exception:
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _normalize_boxes(boxes) -> List[List[int]]:
    normalized = []
    for box in boxes or []:
        clean = _normalize_box(box)
        if clean is None:
            normalized.append([])
        else:
            normalized.append(clean)
    return normalized


def _iou(a: Sequence[int], b: Sequence[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    union = (
        float((a[2] - a[0]) * (a[3] - a[1]))
        + float((b[2] - b[0]) * (b[3] - b[1]))
        - inter
    )
    if union <= 0:
        return 0.0
    return inter / union


def _match_boxes(new_boxes: Sequence[Sequence[int]],
                 old_boxes: Sequence[Sequence[int]]) -> Dict[int, int]:
    """One-to-one greedy IoU matching: new index -> old index."""
    matches: Dict[int, int] = {}
    used_old = set()
    for new_idx, new_box in enumerate(new_boxes):
        if len(new_box) < 4:
            continue
        best_old = None
        best_iou = _BOX_MATCH_IOU
        for old_idx, old_box in enumerate(old_boxes):
            if old_idx in used_old or len(old_box) < 4:
                continue
            score = _iou(new_box, old_box)
            if score > best_iou:
                best_iou = score
                best_old = old_idx
        if best_old is not None:
            matches[new_idx] = best_old
            used_old.add(best_old)
    return matches


def _load_record(path: str, signature: str, target_language,
                 source_language="English") -> Optional[dict]:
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
    if str(data.get("language", "")).strip().lower() != _language_key(
        target_language, source_language
    ):
        return None
    return data


def _clean_record_entries(record: dict) -> List[dict]:
    entries = []
    for entry in record.get("entries") or []:
        if not isinstance(entry, dict):
            continue
        box = _normalize_box(entry.get("box") or [])
        text = entry.get("text")
        if box is None or not isinstance(text, str):
            continue
        text = text.strip()
        if not text:
            continue
        entries.append({"box": box, "text": text})
    return entries


def lookup(signature: str, target_language, boxes,
           source_language="English") -> Dict[str, str]:
    """Return cached translations that still apply to ``boxes``.

    Keys are 1-based string IDs matching the order of ``boxes`` (the same IDs
    the translator uses for coordinate_map). Boxes that were never translated
    are absent, so the caller sends only those to the API.
    """
    if not signature or not is_enabled():
        return {}
    normalized = _normalize_boxes(boxes)
    if not normalized:
        return {}

    path = _cache_path(signature, target_language, source_language)
    with _LOCK:
        record = _load_record(path, signature, target_language, source_language)
        if record is None:
            return {}
        entries = _clean_record_entries(record)
        if not entries:
            return {}
        matches = _match_boxes(normalized, [entry["box"] for entry in entries])

    cached: Dict[str, str] = {}
    for new_idx, old_idx in matches.items():
        text = entries[old_idx]["text"]
        if text:
            cached[str(new_idx + 1)] = text
    return cached


def remember(signature: str, target_language, boxes, translations,
             source_language="English") -> bool:
    """Persist final translations for one page, merging with what is known.

    ``translations`` maps 1-based string IDs (as used by coordinate_map) to
    text. Empty values are ignored; a previously cached text for the same box
    is kept when a new result is missing, so a partial failure does not erase
    good work.
    """
    if not signature or not is_enabled():
        return False
    normalized = _normalize_boxes(boxes)
    if not normalized:
        return False

    new_texts = {}
    for key, value in (translations or {}).items():
        try:
            index = int(key) - 1
        except Exception:
            continue
        if not isinstance(value, str):
            continue
        text = value.strip()
        if not text:
            continue
        new_texts[index] = text

    if not new_texts:
        return False

    path = _cache_path(signature, target_language, source_language)
    with _LOCK:
        old = _load_record(path, signature, target_language, source_language)
        old_entries = _clean_record_entries(old) if old else []
        carry = {}
        if old_entries:
            old_matches = _match_boxes(normalized, [entry["box"] for entry in old_entries])
            for new_idx, old_idx in old_matches.items():
                carry[new_idx] = old_entries[old_idx]["text"]

        entries = []
        for index, box in enumerate(normalized):
            if len(box) < 4:
                continue
            text = new_texts.get(index)
            if text is None:
                text = carry.get(index)
            if not text:
                continue
            entries.append({"box": box, "text": text})

        if not entries:
            return False

        record = {
            "version": CACHE_VERSION,
            "signature": signature,
            "language": _language_key(target_language, source_language),
            "entries": entries,
            "updated_at": time.time(),
        }

        tmp_path = ""
        try:
            os.makedirs(cache_dir(), exist_ok=True)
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


def _prune_cache(directory: str, max_files: int = _MAX_FILES,
                 max_bytes: int = _MAX_BYTES) -> None:
    """Keep the translation cache bounded (oldest files first)."""
    try:
        entries = []
        total = 0
        for name in os.listdir(directory):
            if not name.endswith(".json"):
                continue
            path = os.path.join(directory, name)
            try:
                stat = os.stat(path)
            except OSError:
                continue
            entries.append((stat.st_mtime, stat.st_size, path))
            total += stat.st_size
        if len(entries) <= max_files and total <= max_bytes:
            return
        entries.sort()
        while entries and (len(entries) > max_files or total > max_bytes):
            _mtime, size, path = entries.pop(0)
            try:
                os.remove(path)
                total -= size
            except OSError:
                pass
    except Exception:
        pass


def clear() -> int:
    """Delete every cached translation. Returns the number of files removed."""
    removed = 0
    directory = cache_dir()
    if not os.path.isdir(directory):
        return removed
    for name in os.listdir(directory):
        if not name.endswith(".json"):
            continue
        try:
            os.remove(os.path.join(directory, name))
            removed += 1
        except OSError:
            pass
    return removed
