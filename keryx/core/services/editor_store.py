"""
keryx/core/services/editor_store.py
✦ Persistent per-page manual edits for the translation editor ✦

The translation cache stores what the vision model returned.  Manual edits
from the bubble editor are kept in a separate layer keyed by the page pixel
signature + language, so they survive restart, cache clears and rerenders
without overwriting the original AI translation.

Record schema (keryx_cache/editor/<signature>-<language>.json):

    {
      "version": 1,
      "signature": "<sha1 of page pixels>",
      "language": "indonesian",
      "source_path": "...",
      "updated_at": 1712345678.9,
      "bubbles": {
        "x1,y1,x2,y2": {
          "box": [x1, y1, x2, y2],
          "text": "override text" | null,
          "draw_box": [x1, y1, x2, y2] | null,
          "font_size": 0 | int,
          "align": "center" | "left" | "right"
        }, ...
      }
    }
"""
import json
import os
import re
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import keryx.core.config as config
from keryx.core.services import translation_cache

CACHE_VERSION = 1
_BOX_MATCH_IOU = 0.80
_LOCK = threading.RLock()
_ALIGNMENTS = ("left", "center", "right")


def _data_dir() -> str:
    data_dir = getattr(getattr(config, "config_manager", None), "data_dir", "")
    if not data_dir:
        data_dir = os.path.join(config.ROOT_DIR, "data")
    return data_dir


def editor_dir() -> str:
    """Directory holding manual editor override records."""
    return os.path.join(_data_dir(), "keryx_cache", "editor")


def _language_key(target_language, source_language="English", prompt_style=None) -> str:
    return translation_cache._language_key(
        target_language, source_language, prompt_style=prompt_style
    )


def _record_path(signature: str, target_language,
                 source_language="English") -> str:
    lang = _language_key(target_language, source_language)
    slug = re.sub(r"[^a-z0-9]+", "-", lang).strip("-")[:32] or "lang"
    return os.path.join(editor_dir(), f"{signature}-{slug}.json")


def _normalize_box(box) -> Optional[List[int]]:
    try:
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
    except Exception:
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def box_key(box) -> str:
    clean = _normalize_box(box)
    if clean is None:
        return ""
    return ",".join(str(v) for v in clean)


def _box_from_key(key) -> Optional[List[int]]:
    try:
        parts = [int(v) for v in str(key).split(",")]
    except Exception:
        return None
    if len(parts) != 4:
        return None
    return _normalize_box(parts)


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


def _clean_bubble(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    box = _normalize_box(raw.get("box"))
    if box is None:
        return None
    text = raw.get("text")
    if text is not None:
        if not isinstance(text, str):
            text = None
        else:
            text = text.strip()
            if not text:
                text = None
    draw_box = _normalize_box(raw.get("draw_box")) if raw.get("draw_box") else None
    try:
        font_size = int(raw.get("font_size") or 0)
    except Exception:
        font_size = 0
    if font_size < 6:
        font_size = 0
    align = str(raw.get("align") or "center").strip().lower()
    if align not in _ALIGNMENTS:
        align = "center"
    if text is None and draw_box is None and not font_size and align == "center":
        return None
    return {
        "box": box,
        "text": text,
        "draw_box": draw_box,
        "font_size": font_size,
        "align": align,
    }


def _clean_bubbles(record: Any) -> Dict[str, Dict[str, Any]]:
    if not isinstance(record, dict):
        return {}
    bubbles = record.get("bubbles")
    result: Dict[str, Dict[str, Any]] = {}
    if isinstance(bubbles, dict):
        for key, raw in bubbles.items():
            cleaned = _clean_bubble(raw)
            if cleaned is None:
                continue
            result[box_key(cleaned["box"])] = cleaned
    elif isinstance(bubbles, list):
        for raw in bubbles:
            cleaned = _clean_bubble(raw)
            if cleaned is None:
                continue
            result[box_key(cleaned["box"])] = cleaned
    return result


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


def load_record(signature: str, target_language,
                source_language="English") -> Optional[dict]:
    """Return the raw stored record for a page, if any."""
    if not signature:
        return None
    with _LOCK:
        return _load_record(
            _record_path(signature, target_language, source_language),
            signature, target_language, source_language,
        )


def get_page_overrides(signature: str, target_language,
                       boxes, source_language="English") -> Dict[str, Dict[str, Any]]:
    """Return overrides matched to the current page boxes, keyed by bubble ID.

    Bubble IDs are 1-based strings in the same order as ``boxes`` so callers
    can feed the result straight into the renderer's coordinate map.
    """
    if not signature:
        return {}
    normalized = []
    for box in boxes or []:
        clean = _normalize_box(box)
        normalized.append(clean)
    if not normalized:
        return {}
    with _LOCK:
        record = _load_record(
            _record_path(signature, target_language, source_language),
            signature, target_language, source_language,
        )
    if record is None:
        return {}
    stored = list(_clean_bubbles(record).values())
    if not stored:
        return {}
    used = set()
    matched: Dict[str, Dict[str, Any]] = {}
    for idx, box in enumerate(normalized, start=1):
        if box is None:
            continue
        best = None
        best_score = _BOX_MATCH_IOU
        for s_idx, entry in enumerate(stored):
            if s_idx in used:
                continue
            score = _iou(box, entry["box"])
            if score > best_score:
                best_score = score
                best = s_idx
        if best is not None:
            used.add(best)
            matched[str(idx)] = dict(stored[best])
    return matched


def save_page_overrides(signature: str, target_language, boxes,
                        overrides_by_id: Dict[str, Dict[str, Any]],
                        source_language="English", source_path="") -> bool:
    """Persist manual overrides for one page atomically.

    ``overrides_by_id`` maps 1-based bubble IDs to dicts with optional keys
    ``text``, ``draw_box``, ``font_size`` and ``align``.  Entries that carry no
    effective override are dropped.
    """
    if not signature:
        return False
    normalized = []
    for box in boxes or []:
        normalized.append(_normalize_box(box))
    bubbles: Dict[str, Dict[str, Any]] = {}
    for key, patch in (overrides_by_id or {}).items():
        try:
            idx = int(str(key)) - 1
        except Exception:
            continue
        if not (0 <= idx < len(normalized)) or normalized[idx] is None:
            continue
        if not isinstance(patch, dict):
            continue
        source_box = normalized[idx]
        raw = {
            "box": source_box,
            "text": patch.get("text"),
            "draw_box": patch.get("draw_box"),
            "font_size": patch.get("font_size") or 0,
            "align": patch.get("align") or "center",
        }
        cleaned = _clean_bubble(raw)
        if cleaned is None:
            continue
        bubbles[box_key(source_box)] = cleaned

    path = _record_path(signature, target_language, source_language)
    # Preserve stored overrides whose boxes no longer match any current
    # detection (for example a bubble detector change or a restored SFX box).
    # They stay hidden until the box matches again, instead of being erased by
    # an unrelated edit on the same page.
    with _LOCK:
        old_record = _load_record(
            path, signature, target_language, source_language
        )
        old_bubbles = _clean_bubbles(old_record) if old_record else {}
    for old_key, old_entry in old_bubbles.items():
        old_box = old_entry.get("box")
        if not old_box:
            continue
        if any(
            box is not None and _iou(box, old_box) > _BOX_MATCH_IOU
            for box in normalized
        ):
            continue
        bubbles[old_key] = old_entry

    if not bubbles:
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            pass
        return True

    record = {
        "version": CACHE_VERSION,
        "signature": signature,
        "language": _language_key(target_language, source_language),
        "source_path": str(source_path or ""),
        "updated_at": time.time(),
        "bubbles": bubbles,
    }
    tmp_path = ""
    try:
        with _LOCK:
            os.makedirs(editor_dir(), exist_ok=True)
            tmp_path = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as handle:
                json.dump(record, handle, ensure_ascii=False, indent=2)
            os.replace(tmp_path, path)
        return True
    except Exception:
        try:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        return False


def clear_page(signature: str, target_language, source_language="English") -> bool:
    if not signature:
        return False
    path = _record_path(signature, target_language, source_language)
    try:
        if os.path.exists(path):
            os.remove(path)
        return True
    except Exception:
        return False


def clear_all() -> int:
    removed = 0
    directory = editor_dir()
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


def latest_mtime(signature: str, target_language,
                 source_language="English") -> float:
    if not signature:
        return 0.0
    path = _record_path(signature, target_language, source_language)
    latest = 0.0
    try:
        latest = os.path.getmtime(path)
    except OSError:
        pass
    record = load_record(signature, target_language, source_language)
    if record is not None:
        try:
            latest = max(latest, float(record.get("updated_at") or 0.0))
        except Exception:
            pass
    return latest


def apply_overrides(translations: Dict[str, Any],
                    overrides_by_id: Dict[str, Dict[str, Any]]
                    ) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Merge explicit overrides into a translation map + layout map."""
    merged = dict(translations or {})
    layouts: Dict[str, Dict[str, Any]] = {}
    for key, raw in (overrides_by_id or {}).items():
        if not isinstance(raw, dict):
            continue
        num = str(key)
        text = raw.get("text")
        if isinstance(text, str) and text.strip():
            merged[num] = text.strip()
        layout: Dict[str, Any] = {}
        draw_box = _normalize_box(raw.get("draw_box")) if raw.get("draw_box") else None
        if draw_box is not None:
            layout["draw_box"] = draw_box
        try:
            font_size = int(raw.get("font_size") or 0)
        except Exception:
            font_size = 0
        if font_size >= 6:
            layout["font_size"] = font_size
        align = str(raw.get("align") or "center").strip().lower()
        if align in ("left", "right"):
            layout["align"] = align
        elif align == "center":
            layout["align"] = "center"
        if layout:
            layouts[num] = layout
    return merged, layouts


def apply_to_translations(signature: str, target_language, boxes,
                          translations: Dict[str, Any],
                          source_language="English"
                          ) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Convenience helper used by the render pipelines."""
    if not signature:
        return dict(translations or {}), {}
    overrides = get_page_overrides(
        signature, target_language, boxes, source_language
    )
    if not overrides:
        return dict(translations or {}), {}
    return apply_overrides(translations, overrides)
