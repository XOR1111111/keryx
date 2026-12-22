"""keryx/core/services/detect_cache.py
✦ On-disk cache for bubble detection (translation units) ✦

Detection is deterministic: the same page pixels run through the same
detector revision always give the same units, because RT-DETR returns
class-labelled boxes and the unit assembly / dedupe step is pure geometry.

Caching it means a re-render (changing the mask, retrying a page whose API call
failed, restarting the app) never pays for the detector pass again. On a
machine where the AI inpaint model and the detector cannot share the GPU, the
detector then does not need to be loaded at all.

Storage is one SQLite database (``data/cache/detect/detect.sqlite3``) instead
of thousands of JSON/NPZ files.  Each row is one page:

    signature TEXT, model_key TEXT, revision_key TEXT,
    version INTEGER, mask_source TEXT,
    units_json TEXT, masks_blob BLOB,
    updated_at REAL, last_used REAL, size_bytes INTEGER

All balloon masks of a page are packed into a single compressed NPZ blob via
lossless ``np.savez_compressed``.  Old file-based caches (``.json`` +
``.mN.npz``) are intentionally ignored; the next run rebuilds them.

Bump ``CACHE_VERSION`` (or ``_SIGNATURE_PREFIX``) when the meaning of a cached
unit changes, so old rows are ignored instead of silently rendered.
"""
import hashlib
import io
import json
import os
import re
import sqlite3
import threading
import time
from typing import List, Optional

import numpy as np

import keryx.core.config as config

CACHE_VERSION = 3
_SIGNATURE_PREFIX = b"keryx-detect-v2"
# Bounds are counted per page and per stored byte, not per cache file.
_MAX_PAGES = 20000
_MAX_BYTES = 1024 * 1024 * 1024
_PRUNE_KEEP_RATIO = 0.8
_TOUCH_INTERVAL_SECONDS = 60.0
_LOCK = threading.Lock()
_CONN = None
_MODES = ("bubble", "free")


def _data_dir() -> str:
    data_dir = getattr(getattr(config, "config_manager", None), "data_dir", "")
    if not data_dir:
        data_dir = os.path.join(config.ROOT_DIR, "data")
    return data_dir


def cache_dir() -> str:
    return os.path.join(_data_dir(), "cache", "detect")


def _db_path() -> str:
    return os.path.join(cache_dir(), "detect.sqlite3")


def is_enabled() -> bool:
    return bool(getattr(config, "DETECT_CACHE", True))


def _slug(value) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", str(value or "").lower()).strip("-")[:40]
    return text or "unknown"


def _model_key(model_id) -> str:
    return _slug(model_id)


def _revision_key(revision) -> str:
    return _slug(revision)[:12] if revision else "any"


def _close_conn_locked() -> None:
    global _CONN
    conn = _CONN
    _CONN = None
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass


def close() -> None:
    """Close the active SQLite connection (it reopens lazily when needed)."""
    with _LOCK:
        _close_conn_locked()


def _get_conn_locked() -> sqlite3.Connection:
    global _CONN
    if _CONN is not None:
        return _CONN
    db_path = _db_path()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=30.0, check_same_thread=False)
    try:
        conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
        conn.execute("PRAGMA journal_mode=DELETE")
        # FULL waits for the disk before reporting a commit as done, so a
        # sudden power loss cannot leave a half-written cache transaction.
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS page_cache (
                id INTEGER PRIMARY KEY,
                signature TEXT NOT NULL,
                model_key TEXT NOT NULL,
                revision_key TEXT NOT NULL,
                version INTEGER NOT NULL,
                mask_source TEXT NOT NULL,
                units_json TEXT NOT NULL,
                masks_blob BLOB,
                updated_at REAL NOT NULL,
                last_used REAL NOT NULL,
                size_bytes INTEGER NOT NULL,
                UNIQUE(signature, model_key, revision_key)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_page_cache_lru "
            "ON page_cache(last_used)"
        )
        conn.commit()
    except Exception:
        try:
            conn.close()
        except Exception:
            pass
        raise
    _CONN = conn
    return conn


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


def _encode_record(clean_units: List[dict]):
    meta = []
    masks = {}
    for idx, unit in enumerate(clean_units):
        entry = {
            "box": unit["box"],
            "mode": unit["mode"],
            "kind": unit["kind"],
            "hints": unit["hints"],
            "mask_slot": -1,
        }
        mask = unit.get("mask")
        if mask is not None:
            try:
                arr = np.ascontiguousarray(mask, dtype=np.uint8)
                if arr.ndim >= 2:
                    entry["mask_slot"] = idx
                    masks[f"m{idx}"] = arr
            except Exception:
                pass
        meta.append(entry)
    units_json = json.dumps(meta, ensure_ascii=False, separators=(",", ":"))
    masks_blob = None
    if masks:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **masks)
        masks_blob = buffer.getvalue()
    return units_json, masks_blob


def _decode_units(units_json: str, masks_blob) -> Optional[List[dict]]:
    try:
        meta = json.loads(units_json)
    except Exception:
        return None
    if not isinstance(meta, list):
        return None
    masks = {}
    if masks_blob:
        try:
            with np.load(io.BytesIO(bytes(masks_blob)), allow_pickle=False) as data:
                for key in data.files:
                    try:
                        masks[key] = np.asarray(data[key], dtype=np.uint8)
                    except Exception:
                        pass
        except Exception:
            masks = {}
    raw = []
    for item in meta:
        if not isinstance(item, dict):
            return None
        slot = item.get("mask_slot", -1)
        mask = None
        if isinstance(slot, int) and slot >= 0:
            mask = masks.get(f"m{slot}")
        raw.append({
            "box": item.get("box"),
            "mode": item.get("mode"),
            "kind": item.get("kind"),
            "hints": item.get("hints") or [],
            "mask": mask,
        })
    clean = _clean_units(raw)
    if len(clean) != len(raw):
        return None
    return clean


def lookup(signature: str, model_id, revision=None, mask_source=None) -> Optional[List[dict]]:
    """Return cached units for one page, or None on a miss."""
    if not signature or not is_enabled():
        return None
    model_key = _model_key(model_id)
    revision_key = _revision_key(revision)
    now = time.time()
    with _LOCK:
        try:
            conn = _get_conn_locked()
            row = conn.execute(
                "SELECT id, version, mask_source, units_json, masks_blob, "
                "last_used FROM page_cache "
                "WHERE signature=? AND model_key=? AND revision_key=?",
                (signature, model_key, revision_key),
            ).fetchone()
        except Exception:
            _close_conn_locked()
            return None
        if row is None:
            return None
        row_id, version, stored_mask_source, units_json, masks_blob, last_used = row
        if int(version or 0) != CACHE_VERSION:
            return None
        if mask_source is not None:
            if _slug(stored_mask_source) != _slug(mask_source):
                return None
        units = _decode_units(units_json, masks_blob)
        if units is None:
            return None
        try:
            if now - float(last_used or 0.0) > _TOUCH_INTERVAL_SECONDS:
                conn.execute(
                    "UPDATE page_cache SET last_used=? WHERE id=?",
                    (now, row_id),
                )
                conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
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
    try:
        units_json, masks_blob = _encode_record(clean)
    except Exception:
        return False
    now = time.time()
    size_bytes = len(units_json.encode("utf-8"))
    if masks_blob:
        size_bytes += len(masks_blob)
    model_key = _model_key(model_id)
    revision_key = _revision_key(revision)
    source_text = "" if mask_source is None else str(mask_source)
    with _LOCK:
        try:
            conn = _get_conn_locked()
            conn.execute(
                """
                INSERT INTO page_cache
                    (signature, model_key, revision_key, version, mask_source,
                     units_json, masks_blob, updated_at, last_used, size_bytes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(signature, model_key, revision_key) DO UPDATE SET
                    version=excluded.version,
                    mask_source=excluded.mask_source,
                    units_json=excluded.units_json,
                    masks_blob=excluded.masks_blob,
                    updated_at=excluded.updated_at,
                    last_used=excluded.last_used,
                    size_bytes=excluded.size_bytes
                """,
                (
                    signature, model_key, revision_key, CACHE_VERSION,
                    source_text, units_json, masks_blob, now, now, size_bytes,
                ),
            )
            conn.commit()
            return True
        except Exception:
            try:
                if _CONN is not None:
                    _CONN.rollback()
            except Exception:
                pass
            _close_conn_locked()
            return False


def prune(max_pages: int = _MAX_PAGES, max_bytes: int = _MAX_BYTES) -> int:
    """Evict least-recently-used pages when the cache bounds are exceeded.

    Called once per batch wave, so the cache stays bounded without scanning
    anything after every single remembered page.
    """
    with _LOCK:
        try:
            conn = _get_conn_locked()
        except Exception:
            return 0
        try:
            removed = 0
            cur = conn.execute(
                "DELETE FROM page_cache WHERE version != ?", (CACHE_VERSION,)
            )
            removed += max(0, cur.rowcount or 0)
            if removed:
                conn.commit()

            row = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(size_bytes), 0) FROM page_cache"
            ).fetchone()
            total_pages = int(row[0] or 0) if row else 0
            total_bytes = int(row[1] or 0) if row else 0
            if total_pages <= max_pages and total_bytes <= max_bytes:
                if removed:
                    try:
                        conn.execute("PRAGMA incremental_vacuum").fetchall()
                    except Exception:
                        pass
                return removed

            keep_pages = max(0, int(max_pages * _PRUNE_KEEP_RATIO))
            keep_bytes = max(0, int(max_bytes * _PRUNE_KEEP_RATIO))
            remaining_pages = total_pages
            remaining_bytes = total_bytes
            remove_ids = []
            rows = conn.execute(
                "SELECT id, size_bytes FROM page_cache "
                "ORDER BY last_used ASC, updated_at ASC, id ASC"
            )
            for row_id, size_value in rows:
                if (
                    remaining_pages <= keep_pages
                    and remaining_bytes <= keep_bytes
                ):
                    break
                remove_ids.append(int(row_id))
                remaining_pages -= 1
                remaining_bytes -= int(size_value or 0)

            for start in range(0, len(remove_ids), 500):
                chunk = remove_ids[start:start + 500]
                placeholders = ",".join("?" for _ in chunk)
                cur = conn.execute(
                    f"DELETE FROM page_cache WHERE id IN ({placeholders})",
                    chunk,
                )
                removed += max(0, cur.rowcount or 0)
            conn.commit()
            if removed:
                try:
                    conn.execute("PRAGMA incremental_vacuum").fetchall()
                except Exception:
                    pass
            return removed
        except Exception:
            try:
                if _CONN is not None:
                    _CONN.rollback()
            except Exception:
                pass
            _close_conn_locked()
            return 0


def clear() -> int:
    """Delete every cached page detection. Returns the number of files removed."""
    with _LOCK:
        _close_conn_locked()
        removed = 0
        directory = cache_dir()
        if not os.path.isdir(directory):
            return removed
        try:
            names = os.listdir(directory)
        except Exception:
            return removed
        for name in names:
            path = os.path.join(directory, name)
            if not os.path.isfile(path):
                continue
            try:
                os.remove(path)
                removed += 1
            except OSError:
                pass
        return removed
