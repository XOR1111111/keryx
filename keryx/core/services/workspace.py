"""Persistent resume workspace for archive/PDF translation jobs.

Each input archive/PDF gets a stable workspace under
``<DATA_DIR>/keryx_cache/work/<name>-<identity>/`` containing:

    manifest.json      progress + validation metadata (atomic writes)
    .lock              advisory inter-process lock
    source/            extracted source pages
    <LANG>/            rendered pages (e.g. ID/...)

The identity is derived from the absolute input path, size, mtime and a fast
head/tail content fingerprint.  The archive itself is never fully hashed on
every run, and unidentified legacy ``archive_temp_*`` folders are never
adopted.

The manifest is the source of truth for resume decisions.  A page is reusable
only when its source is unchanged, its manifest settings hash still matches,
its SFX filter revision still matches, and the output file matches its stored
size/hash (verified when written).  Any doubt invalidates that page only.
Translation/detection caches stay completely separate: changing a render
setting re-renders locally while cached translations can still avoid API
calls.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import keryx.core.config as config
from keryx.core.services import sfx_exclude

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX
    msvcrt = None


MANIFEST_VERSION = 1
RENDER_REVISION = 1
_HEAD_TAIL_BYTES = 64 * 1024
RESUME_MAX_AGE_DAYS = 30
RESUME_MAX_TOTAL_BYTES = 4 * 1024 * 1024 * 1024

_ARCHIVE_EXTS = (".zip", ".cbz", ".rar", ".cbr")
_ACTIVE_LOCKS = set()
_ACTIVE_LOCKS_GUARD = threading.Lock()
_CLEANUP_DONE = set()
_CLEANUP_GUARD = threading.Lock()

# Settings that affect the rendered pixels of a page.  Provider/model/API
# settings are deliberately excluded: they affect translation of unfinished
# pages, while already rendered pages remain valid.  Prompt style is a
# translation setting too (it changes text only when translating again).
_RENDER_SETTING_ATTRS = (
    "output_image_format",
    "output_webp_quality",
    "custom_font_path",
    "crop_dari_teks",
    "pad_x_ratio",
    "pad_y_ratio",
    "min_pad",
    "skala_potongan_mosaik",
    "overlap_batas_crop",
    "mask_area_luar_box",
    "mask_margin",
    "bubble_detector",
    "detector_device",
    "detect_conf",
    "detect_iou",
    "bubble_mask_source",
    "flood_mask_dilate",
    "inpaint_model",
    "clean_mode",
    "mask_dilate",
    "mask_feather",
    "letter_mask_diff",
    "dark_text_detect",
    "lama_min_font",
    "placement_min_font",
    "text_placement",
    "widen_narrow_box",
    "widen_narrow_max_width",
    "larang_potong_per_huruf",
    "faktor_meluber_teks",
    "free_text_color_mode",
    "free_text_color",
    "free_stroke_color",
    "max_mosaik_dim",
    "max_tinggi_mosaik",
    "jarak_antar_potongan",
    "webtoon_split",
    "webtoon_segment_height",
    "filter_sfx_aktif",
    "filter_sfx_mode",
    "simpan_debug_filter_sfx",
)


# ==========================================
# PATH / IDENTITY HELPERS
# ==========================================
def _data_root() -> str:
    data_dir = getattr(getattr(config, "config_manager", None), "data_dir", "")
    if not data_dir:
        data_dir = os.path.join(getattr(config, "ROOT_DIR", "."), "data")
    return str(data_dir)


def work_root() -> str:
    return os.path.join(_data_root(), "keryx_cache", "work")


def kind_for_path(input_path: str) -> str:
    lower = str(input_path or "").lower()
    if lower.endswith(".pdf"):
        return "pdf"
    if lower.endswith(_ARCHIVE_EXTS):
        return "archive"
    return ""


def _slug_from_path(input_path: str) -> str:
    stem = os.path.splitext(os.path.basename(str(input_path)))[0]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")[:48]
    return stem or "input"


def compute_identity(input_path: str) -> Dict[str, Any]:
    """Fast, stable identity: abs path + size + mtime + head/tail fingerprint."""
    abs_path = os.path.abspath(str(input_path))
    stat = os.stat(abs_path)
    size = int(stat.st_size)
    mtime_ns = int(stat.st_mtime_ns)
    digest = hashlib.sha256()
    digest.update(b"keryx-workspace-input-v1\0")
    digest.update(abs_path.encode("utf-8", "replace"))
    digest.update(f"\0{size}\0{mtime_ns}\0".encode("ascii"))
    with open(abs_path, "rb") as handle:
        digest.update(handle.read(_HEAD_TAIL_BYTES))
        if size > _HEAD_TAIL_BYTES:
            handle.seek(max(0, size - _HEAD_TAIL_BYTES))
            digest.update(handle.read(_HEAD_TAIL_BYTES))
    fingerprint = digest.hexdigest()
    return {
        "path": abs_path,
        "size": size,
        "mtime_ns": mtime_ns,
        "fingerprint": fingerprint,
        "key": fingerprint[:20],
    }


def workspace_dir_for(input_path: str) -> str:
    ident = compute_identity(input_path)
    name = f"{_slug_from_path(ident['path'])}-{ident['key']}"
    return os.path.join(work_root(), name)


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _safe_join(base: str, rel: str) -> Optional[str]:
    if not rel or os.path.isabs(rel):
        return None
    base_abs = os.path.abspath(base)
    try:
        candidate = os.path.abspath(os.path.join(base_abs, rel))
        if os.path.commonpath([base_abs, candidate]) != base_abs:
            return None
    except Exception:
        return None
    return candidate


def _as_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ==========================================
# SETTINGS / OUTPUT / SFX HELPERS
# ==========================================
def _cfg(attr: str, default: Any = None) -> Any:
    try:
        return getattr(config, attr)
    except Exception:
        return default


def _json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def render_settings_payload(
    target_language: str = "Indonesian",
    source_language: str = "English",
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "workspace_version": MANIFEST_VERSION,
        "render_revision": RENDER_REVISION,
    }
    for attr in _RENDER_SETTING_ATTRS:
        payload[attr] = _json_safe(_cfg(attr))
    payload["target_language"] = str(target_language or "Indonesian")
    payload["source_language"] = str(source_language or "English")

    try:
        font_path = str(_cfg("FONT_MANGA", "") or "")
    except Exception:
        font_path = ""
    payload["font_path"] = font_path
    try:
        font_stat = os.stat(font_path)
        payload["font_file"] = [int(font_stat.st_size), int(font_stat.st_mtime_ns)]
    except Exception:
        payload["font_file"] = None

    override = _cfg("manual_translation_override")
    if isinstance(override, dict):
        payload["manual_translation_override"] = sorted(
            (str(k), str(v)) for k, v in override.items()
        )
    else:
        payload["manual_translation_override"] = _json_safe(override)
    return payload


def settings_hash(
    target_language: str = "Indonesian",
    source_language: str = "English",
) -> str:
    raw = json.dumps(
        render_settings_payload(target_language, source_language),
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def lang_folder(target_language: str) -> str:
    lang_str = str(target_language or "Indonesian")
    code = getattr(config, "LANG_CODES", {}).get(
        lang_str.lower(), lang_str[:2].lower()
    )
    return str(code or "id").upper()


def page_output_ext(source_ext: str) -> str:
    fmt = str(_cfg("output_image_format", "png") or "png").strip().lower()
    ext = str(source_ext or "").strip().lower()
    if ext and not ext.startswith("."):
        ext = "." + ext
    if fmt == "webp":
        return ".webp"
    if fmt == "auto" and ext in (".jpg", ".jpeg", ".png", ".webp"):
        return ext
    return ".png"


def output_rel_for(
    inner_rel: str, target_language: str, source_ext: Optional[str] = None
) -> str:
    inner = str(inner_rel or "").replace("\\", "/")
    if source_ext is None:
        source_ext = os.path.splitext(inner)[1]
    stem = os.path.splitext(inner)[0]
    ext = page_output_ext(source_ext)
    # Always store manifest-relative paths with forward slashes so rendered
    # and validated paths compare equal on Windows too.
    return f"{lang_folder(target_language)}/{stem}{ext}"


def scoped_sfx_name(input_path: str, source_root: str, source_path: str) -> str:
    """Same stable identity as translator._scoped_image_name.

    Kept here (without importing translator) so workspace validation and scan
    filter/exclude persistence always agree.
    """
    doc_abs = os.path.abspath(str(input_path))
    stem = os.path.splitext(os.path.basename(doc_abs))[0]
    try:
        rel = os.path.relpath(source_path, source_root)
    except Exception:
        rel = os.path.basename(str(source_path))
    rel_flat = rel.replace(os.sep, "_").replace("/", "_").replace("\\", "_")
    return f"{stem}__{rel_flat}::{doc_abs}"


# ==========================================
# MANIFEST / LOCK
# ==========================================
def _atomic_write_json(path: str, data: Dict[str, Any]) -> None:
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    tmp_path = os.path.join(
        directory, f".{os.path.basename(path)}.{uuid.uuid4().hex[:8]}.tmp"
    )
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=1)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except Exception:
                pass
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


def _load_manifest_from_dir(work_dir: str) -> Optional[Dict[str, Any]]:
    manifest_path = os.path.join(work_dir, "manifest.json")
    try:
        with open(manifest_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if data.get("version") != MANIFEST_VERSION:
        return None
    if not isinstance(data.get("pages"), list):
        return None
    return data


class WorkspaceLock:
    """Advisory cross-process lock; released automatically if process dies."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self._handle = None

    def acquire(self) -> bool:
        with _ACTIVE_LOCKS_GUARD:
            if self.path in _ACTIVE_LOCKS:
                return False
            _ACTIVE_LOCKS.add(self.path)
        handle = None
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            handle = open(self.path, "a+", encoding="utf-8")
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            elif msvcrt is not None:  # pragma: no cover - Windows
                handle.write(" ")
                handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            handle.seek(0)
            handle.truncate()
            handle.write(f"{os.getpid()} {time.time():.3f}\n")
            handle.flush()
            self._handle = handle
            return True
        except Exception:
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
            with _ACTIVE_LOCKS_GUARD:
                _ACTIVE_LOCKS.discard(self.path)
            return False

    def release(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is not None:
            try:
                if fcntl is not None:
                    try:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                    except Exception:
                        pass
                elif msvcrt is not None:  # pragma: no cover - Windows
                    try:
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    except Exception:
                        pass
            finally:
                try:
                    handle.close()
                except Exception:
                    pass
        with _ACTIVE_LOCKS_GUARD:
            _ACTIVE_LOCKS.discard(self.path)


# ==========================================
# VALIDATION
# ==========================================
def _validate_manifest(
    workspace: "Workspace",
    target_language: str,
    source_language: str,
    mutate: bool,
) -> Optional[Dict[str, Any]]:
    manifest = workspace.manifest
    if not isinstance(manifest, dict):
        return None
    if manifest.get("version") != MANIFEST_VERSION:
        return None
    if manifest.get("kind") != workspace.kind:
        return None
    input_info = manifest.get("input") or {}
    if not isinstance(input_info, dict):
        return None
    if os.path.abspath(str(input_info.get("path") or "")) != workspace.input_path:
        return None
    ident = workspace.identity
    for key in ("size", "mtime_ns", "fingerprint"):
        if input_info.get(key) != ident.get(key):
            return None

    pages = manifest.get("pages")
    if not isinstance(pages, list) or not pages:
        return None

    current_hash = settings_hash(target_language, source_language)
    workspace.target_language = str(target_language or "Indonesian")
    workspace.source_language = str(source_language or "English")
    workspace.settings_hash = current_hash

    valid_indices = set()
    source_invalid = set()
    runtime: List[Dict[str, Any]] = []
    changed = False
    now = round(time.time(), 3)
    filter_names = sfx_exclude.revision_names()

    for idx, page in enumerate(pages):
        if not isinstance(page, dict):
            return None
        inner_rel = str(page.get("inner_rel") or "").replace("\\", "/")
        if (
            not inner_rel
            or os.path.isabs(inner_rel)
            or inner_rel == ".."
            or inner_rel.startswith("../")
        ):
            return None
        source_rel = str(page.get("source_rel") or "")
        source_abs = _safe_join(workspace.dir, source_rel) if source_rel else None
        if source_abs is None:
            return None
        source_root_abs = os.path.abspath(workspace.source_dir)
        try:
            if os.path.commonpath([source_root_abs, source_abs]) != source_root_abs:
                return None
            if os.path.relpath(source_abs, source_root_abs).replace(
                os.sep, "/"
            ) != inner_rel:
                return None
        except Exception:
            return None

        recorded_source_size = _as_int(page.get("source_size"), -2)
        recorded_source_mtime = _as_int(page.get("source_mtime_ns"), -2)
        recorded_source_hash = page.get("source_hash")
        if (
            recorded_source_size == -2
            or recorded_source_mtime == -2
            or not isinstance(recorded_source_hash, str)
            or not recorded_source_hash
        ):
            return None

        # --- source page validation (per page) ---
        # A missing/changed extracted source only invalidates that page; the
        # translator re-extracts that source page from the unchanged input
        # before resuming, while other rendered pages stay valid.
        source_dirty = False
        source_stat = None
        if not os.path.isfile(source_abs):
            source_dirty = True
        else:
            try:
                source_stat = os.stat(source_abs)
                source_size = int(source_stat.st_size)
                source_mtime_ns = int(source_stat.st_mtime_ns)
            except Exception:
                source_dirty = True
        if not source_dirty:
            if source_size != recorded_source_size:
                source_dirty = True
            elif recorded_source_mtime == source_mtime_ns:
                pass  # verified previously; size matches and mtime unchanged
            else:
                try:
                    if _sha256_file(source_abs) != recorded_source_hash:
                        source_dirty = True
                except Exception:
                    source_dirty = True
                if not source_dirty and mutate:
                    page["source_mtime_ns"] = source_mtime_ns
                    changed = True

        sfx_name = scoped_sfx_name(
            workspace.input_path, workspace.source_dir, source_abs
        )
        filter_rev = sfx_exclude.revision(sfx_name, names=filter_names)
        current_output_rel = output_rel_for(
            inner_rel, target_language, os.path.splitext(inner_rel)[1]
        )
        old_output_rel = str(page.get("output_rel") or "")
        output_abs = _safe_join(workspace.dir, current_output_rel)

        # --- output page validation ---
        is_valid = False
        if (
            not source_dirty
            and page.get("status") == "rendered"
            and page.get("settings_hash") == current_hash
            and page.get("filter_revision") == filter_rev
            and old_output_rel == current_output_rel
            and output_abs is not None
            and page.get("output_hash")
        ):
            try:
                output_stat = os.stat(output_abs)
                if output_stat.st_size == _as_int(page.get("output_size"), -1):
                    if (
                        page.get("verified")
                        and _as_int(page.get("output_mtime_ns"), -1)
                        == int(output_stat.st_mtime_ns)
                    ):
                        is_valid = True
                    else:
                        if _sha256_file(output_abs) == page.get("output_hash"):
                            is_valid = True
                            if mutate:
                                page["output_mtime_ns"] = int(
                                    output_stat.st_mtime_ns
                                )
                                page["verified"] = True
                                changed = True
            except Exception:
                is_valid = False

        runtime.append({
            "index": idx,
            "inner_rel": inner_rel,
            "source_path": source_abs,
            "output_rel": current_output_rel,
            "output_path": output_abs,
            "sfx_name": sfx_name,
            "filter_revision": filter_rev,
            "valid": is_valid,
            "source_invalid": source_dirty,
        })

        if is_valid:
            valid_indices.add(idx)
            continue
        if source_dirty:
            source_invalid.add(idx)

        if mutate:
            # Remove stale/corrupt outputs so they can never be silently
            # skipped by the legacy "output exists" shortcut in the batch.
            # Only paths inside this workspace's language output folder may
            # be deleted; a corrupt manifest must not point at source pages
            # or manifest.json itself.
            lang_prefix = lang_folder(workspace.target_language)
            for rel_candidate in {old_output_rel, current_output_rel}:
                if not rel_candidate:
                    continue
                normalized = str(rel_candidate).replace("\\", "/").lstrip("/")
                parts = [part for part in normalized.split("/") if part not in ("", ".")]
                if not parts or parts[0] != lang_prefix or ".." in parts:
                    continue
                stale_abs = _safe_join(workspace.dir, normalized)
                if stale_abs and os.path.isfile(stale_abs):
                    try:
                        os.remove(stale_abs)
                    except Exception:
                        pass
            new_state = {
                "status": "pending",
                "output_rel": current_output_rel,
                "output_hash": "",
                "output_size": 0,
                "output_mtime_ns": 0,
                "verified": False,
                "settings_hash": current_hash,
                "filter_revision": filter_rev,
                "error": (
                    "sumber halaman berubah atau hilang"
                    if source_dirty
                    else ""
                ),
                "updated_at": now,
            }
            for key, value in new_state.items():
                if page.get(key) != value:
                    page[key] = value
                    changed = True

    return {
        "total": len(pages),
        "completed": len(valid_indices),
        "pending": len(pages) - len(valid_indices),
        "valid_indices": valid_indices,
        "source_invalid": source_invalid,
        "runtime": runtime,
        "changed": changed,
        "settings_hash": current_hash,
    }


# ==========================================
# WORKSPACE
# ==========================================
class Workspace:
    def __init__(self, input_path: str, kind: Optional[str] = None):
        self.input_path = os.path.abspath(str(input_path))
        self.kind = kind or kind_for_path(self.input_path)
        if self.kind not in ("archive", "pdf"):
            raise ValueError("workspace hanya untuk arsip atau PDF")
        self.identity = compute_identity(self.input_path)
        name = f"{_slug_from_path(self.input_path)}-{self.identity['key']}"
        self.dir = os.path.join(work_root(), name)
        self.source_dir = os.path.join(self.dir, "source")
        self.manifest_path = os.path.join(self.dir, "manifest.json")
        self.lock = WorkspaceLock(os.path.join(self.dir, ".lock"))
        self._manifest_guard = threading.RLock()
        self.manifest: Optional[Dict[str, Any]] = None
        self.pages: List[Dict[str, Any]] = []
        self.valid_indices = set()
        self.source_invalid_indices = set()
        self.target_language = "Indonesian"
        self.source_language = "English"
        self.settings_hash = settings_hash(self.target_language, self.source_language)
        self._destroyed = False

    @classmethod
    def for_input(cls, input_path: str, kind: Optional[str] = None) -> "Workspace":
        return cls(input_path, kind)

    # --- lifecycle ---
    def acquire(self) -> bool:
        return self.lock.acquire()

    def release(self) -> None:
        self.lock.release()

    def load_manifest(self) -> Optional[Dict[str, Any]]:
        self.manifest = _load_manifest_from_dir(self.dir)
        return self.manifest

    def has_manifest(self) -> bool:
        return self.manifest is not None and os.path.isfile(self.manifest_path)

    def _save_manifest(self) -> None:
        if self.manifest is None:
            return
        with self._manifest_guard:
            self.manifest["updated_at"] = round(time.time(), 3)
            _atomic_write_json(self.manifest_path, self.manifest)

    def _cleanup_tmp_files(self) -> None:
        try:
            for root, dirs, files in os.walk(self.dir):
                for name in files:
                    if name.startswith(".") and ".tmp" in name:
                        try:
                            os.remove(os.path.join(root, name))
                        except Exception:
                            pass
                for name in list(dirs):
                    if name.startswith(".repair-") and ".tmp" in name:
                        try:
                            shutil.rmtree(os.path.join(root, name), ignore_errors=True)
                        except Exception:
                            pass
                        try:
                            dirs.remove(name)
                        except ValueError:
                            pass
        except Exception:
            pass

    def reset_contents(self) -> None:
        os.makedirs(self.dir, exist_ok=True)
        for name in os.listdir(self.dir):
            if name == ".lock":
                continue
            path = os.path.join(self.dir, name)
            try:
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.remove(path)
            except Exception:
                pass
        os.makedirs(self.source_dir, exist_ok=True)
        self.manifest = None
        self.pages = []
        self.valid_indices = set()
        self.source_invalid_indices = set()

    def delete_workspace(self) -> bool:
        """Remove workspace safely while the lock is held.

        On POSIX the whole directory is first renamed to a unique tombstone
        while locked, so another process can never acquire the old lock file
        and race with deletion; the tombstone is then removed after releasing
        the lock.  On platforms that refuse the rename the contents are
        removed under the lock with the manifest removed last.  Returns True
        only when the workspace data is actually gone.
        """
        removed = True
        try:
            if os.path.exists(self.dir):
                removed = _delete_directory_locked(self.dir, self.lock)
            else:
                self.release()
        except Exception:
            self.release()
            removed = False
        self.manifest = None
        self.pages = []
        self.valid_indices = set()
        self.source_invalid_indices = set()
        self._destroyed = True
        return bool(removed)

    # --- prepare existing workspace ---
    def prepare_existing(
        self,
        target_language: str = "Indonesian",
        source_language: str = "English",
    ) -> Optional[Dict[str, Any]]:
        self._cleanup_tmp_files()
        if self.manifest is None:
            self.manifest = _load_manifest_from_dir(self.dir)
        if self.manifest is None:
            return None
        try:
            result = _validate_manifest(
                self, target_language, source_language, mutate=True
            )
        except Exception:
            return None
        if result is None:
            return None
        self.pages = result["runtime"]
        self.valid_indices = set(result["valid_indices"])
        self.source_invalid_indices = set(result.get("source_invalid") or ())
        if result["changed"]:
            self._save_manifest()
        return result

    def refresh_source_identity(self, index: int) -> bool:
        """Refresh one repaired source page's size/hash/mtime in manifest."""
        if self.manifest is None:
            return False
        pages = self.manifest.get("pages")
        if not isinstance(pages, list):
            return False
        try:
            idx = int(index)
        except (TypeError, ValueError):
            return False
        if not (0 <= idx < len(pages)) or not isinstance(pages[idx], dict):
            return False
        page = pages[idx]
        source_rel = str(page.get("source_rel") or "")
        source_abs = _safe_join(self.dir, source_rel) if source_rel else None
        if source_abs is None:
            return False
        source_root_abs = os.path.abspath(self.source_dir)
        try:
            if os.path.commonpath([source_root_abs, source_abs]) != source_root_abs:
                return False
            if os.path.relpath(source_abs, source_root_abs).replace(
                os.sep, "/"
            ) != str(page.get("inner_rel") or "").replace("\\", "/"):
                return False
        except Exception:
            return False
        if not os.path.isfile(source_abs):
            return False
        try:
            stat = os.stat(source_abs)
            digest = _sha256_file(source_abs)
        except Exception:
            return False
        with self._manifest_guard:
            page["source_size"] = int(stat.st_size)
            page["source_hash"] = digest
            page["source_mtime_ns"] = int(stat.st_mtime_ns)
            page["error"] = ""
            page["updated_at"] = round(time.time(), 3)
            if 0 <= idx < len(self.pages):
                self.pages[idx]["source_path"] = source_abs
            self.source_invalid_indices.discard(idx)
            self._save_manifest()
        return True

    # --- initialize fresh workspace ---
    def initialize_pages(
        self,
        image_paths: List[str],
        target_language: str = "Indonesian",
        source_language: str = "English",
    ) -> None:
        self.target_language = str(target_language or "Indonesian")
        self.source_language = str(source_language or "English")
        self.settings_hash = settings_hash(
            self.target_language, self.source_language
        )
        now = round(time.time(), 3)
        pages: List[Dict[str, Any]] = []
        source_root_abs = os.path.abspath(self.source_dir)
        filter_names = sfx_exclude.revision_names()
        for idx, image_path in enumerate(image_paths):
            source_abs = os.path.abspath(str(image_path))
            try:
                inner_rel = os.path.relpath(source_abs, source_root_abs)
                source_rel = os.path.relpath(source_abs, self.dir)
            except Exception as exc:
                raise ValueError(f"source page di luar workspace: {exc}")
            inner_rel = inner_rel.replace("\\", "/")
            source_rel = source_rel.replace("\\", "/")
            try:
                if (
                    os.path.commonpath([source_root_abs, source_abs])
                    != source_root_abs
                ):
                    raise ValueError
            except ValueError:
                raise ValueError("source page di luar folder source workspace")
            if (
                inner_rel == ".."
                or inner_rel.startswith("../")
                or os.path.isabs(inner_rel)
            ):
                raise ValueError("source page di luar folder source workspace")
            stat = os.stat(source_abs)
            sfx_name = scoped_sfx_name(
                self.input_path, self.source_dir, source_abs
            )
            filter_rev = sfx_exclude.revision(sfx_name, names=filter_names)
            output_rel = output_rel_for(
                inner_rel, self.target_language, os.path.splitext(inner_rel)[1]
            )
            pages.append({
                "index": idx,
                "inner_rel": inner_rel,
                "source_rel": source_rel,
                "source_size": int(stat.st_size),
                "source_hash": _sha256_file(source_abs),
                "source_mtime_ns": int(stat.st_mtime_ns),
                "output_rel": output_rel,
                "output_hash": "",
                "output_size": 0,
                "output_mtime_ns": 0,
                "verified": False,
                "status": "pending",
                "settings_hash": self.settings_hash,
                "filter_revision": filter_rev,
                "error": "",
                "updated_at": now,
            })
        self.manifest = {
            "version": MANIFEST_VERSION,
            "kind": self.kind,
            "created_at": now,
            "updated_at": now,
            "input": {
                "path": self.identity["path"],
                "size": self.identity["size"],
                "mtime_ns": self.identity["mtime_ns"],
                "fingerprint": self.identity["fingerprint"],
                "key": self.identity["key"],
            },
            "source_language": self.source_language,
            "target_language": self.target_language,
            "settings_hash": self.settings_hash,
            "pages": pages,
        }
        self.pages = []
        self.valid_indices = set()
        self.source_invalid_indices = set()
        for idx, page in enumerate(pages):
            source_abs = _safe_join(self.dir, page["source_rel"])
            output_abs = _safe_join(self.dir, page["output_rel"])
            self.pages.append({
                "index": idx,
                "inner_rel": page["inner_rel"],
                "source_path": source_abs,
                "output_rel": page["output_rel"],
                "output_path": output_abs,
                "sfx_name": scoped_sfx_name(
                    self.input_path, self.source_dir, source_abs
                ),
                "filter_revision": page["filter_revision"],
                "valid": False,
            })
        self._save_manifest()
    def output_paths(self) -> Dict[str, str]:
        return {
            page["source_path"]: page["output_path"]
            for page in self.pages
            if page.get("source_path") and page.get("output_path")
        }

    def source_paths(self) -> List[str]:
        return [page["source_path"] for page in self.pages]

    def sfx_names(self) -> Dict[str, str]:
        return {
            page["source_path"]: page["sfx_name"]
            for page in self.pages
            if page.get("source_path") and page.get("sfx_name")
        }

    def lang_dir(self) -> str:
        return os.path.join(self.dir, lang_folder(self.target_language))

    def arcname_for_output(self, output_path: str) -> str:
        base = os.path.abspath(self.lang_dir())
        output_abs = os.path.abspath(str(output_path))
        try:
            rel = os.path.relpath(output_abs, base)
        except Exception:
            rel = os.path.basename(output_abs)
        if rel.startswith("..") or os.path.isabs(rel):
            rel = os.path.basename(output_abs)
        return rel.replace("\\", "/")

    # --- per-page checkpoints ---
    def handle_page_status(
        self,
        index: int,
        status: str,
        output_path: Optional[str] = None,
        reason: str = "",
        sfx_name: Optional[str] = None,
    ) -> None:
        if self.manifest is None:
            return
        pages = self.manifest.get("pages")
        if not isinstance(pages, list) or not (0 <= int(index) < len(pages)):
            return
        idx = int(index)
        page = pages[idx]
        with self._manifest_guard:
            if status == "rendered":
                if not output_path or not os.path.isfile(output_path):
                    return
                output_abs = os.path.abspath(str(output_path))
                try:
                    rel = os.path.relpath(output_abs, self.dir)
                    if rel.startswith("..") or os.path.isabs(rel):
                        return
                    rel_norm = rel.replace("\\", "/")
                    parts = [
                        part for part in rel_norm.split("/")
                        if part not in ("", ".")
                    ]
                    if (
                        not parts
                        or parts[0] != lang_folder(self.target_language)
                        or ".." in parts
                    ):
                        return
                    stat = os.stat(output_abs)
                    output_hash = _sha256_file(output_abs)
                except Exception:
                    return
                if not sfx_name:
                    if 0 <= idx < len(self.pages):
                        sfx_name = self.pages[idx].get("sfx_name")
                    if not sfx_name:
                        source_abs = _safe_join(self.dir, page.get("source_rel", ""))
                        if source_abs:
                            sfx_name = scoped_sfx_name(
                                self.input_path, self.source_dir, source_abs
                            )
                filter_rev = (
                    sfx_exclude.revision(sfx_name)
                    if sfx_name
                    else page.get("filter_revision", "")
                )
                now = round(time.time(), 3)
                page.update({
                    "status": "rendered",
                    "output_rel": rel.replace("\\", "/"),
                    "output_size": int(stat.st_size),
                    "output_hash": output_hash,
                    "output_mtime_ns": int(stat.st_mtime_ns),
                    "verified": True,
                    "settings_hash": self.settings_hash,
                    "filter_revision": filter_rev,
                    "error": "",
                    "updated_at": now,
                })
                if 0 <= idx < len(self.pages):
                    self.pages[idx]["output_path"] = output_abs
                    self.pages[idx]["output_rel"] = rel.replace("\\", "/")
                    self.pages[idx]["valid"] = True
                self.valid_indices.add(idx)
                self._save_manifest()
                return

            if status == "rendering":
                if page.get("status") in ("rendered", "rendering"):
                    return
                page["status"] = "rendering"
                page["error"] = ""
                page["updated_at"] = round(time.time(), 3)
                self._save_manifest()
                return

            if status == "failed":
                page.update({
                    "status": "failed",
                    "output_rel": page.get("output_rel", ""),
                    "output_hash": "",
                    "output_size": 0,
                    "output_mtime_ns": 0,
                    "verified": False,
                    "error": str(reason or "gagal")[:500],
                    "updated_at": round(time.time(), 3),
                })
                self.valid_indices.discard(idx)
                self._save_manifest()
                return

            if status == "skipped":
                if page.get("status") == "rendered":
                    return
                new_reason = str(reason or "")[:500]
                if page.get("status") == "pending" and page.get("error", "") == new_reason:
                    return
                page.update({
                    "status": "pending",
                    "output_rel": page.get("output_rel", ""),
                    "output_hash": "",
                    "output_size": 0,
                    "output_mtime_ns": 0,
                    "verified": False,
                    "error": new_reason,
                    "updated_at": round(time.time(), 3),
                })
                self.valid_indices.discard(idx)
                self._save_manifest()


# ==========================================
# PUBLIC INSPECTION / DELETION / CLEANUP
# ==========================================
def inspect_existing(
    input_path: str,
    kind: Optional[str] = None,
    target_language: str = "Indonesian",
    source_language: str = "English",
) -> Optional[Dict[str, Any]]:
    """Return resume info for an existing manifest without mutating it."""
    try:
        ws = Workspace.for_input(input_path, kind)
    except Exception:
        return None
    manifest = _load_manifest_from_dir(ws.dir)
    if manifest is None:
        return None
    ws.manifest = manifest
    try:
        result = _validate_manifest(
            ws, target_language, source_language, mutate=False
        )
    except Exception:
        return None
    if result is None:
        return None
    return {
        "exists": True,
        "workspace_dir": ws.dir,
        "input_path": ws.input_path,
        "kind": ws.kind,
        "total": result["total"],
        "completed": result["completed"],
        "pending": result["pending"],
        "valid_indices": result["valid_indices"],
        "updated_at": _as_float(manifest.get("updated_at"), 0.0),
    }


def delete_for_input(
    input_path: str, kind: Optional[str] = None
) -> Tuple[bool, str]:
    """Explicitly delete the saved workspace for one input."""
    try:
        ws = Workspace.for_input(input_path, kind)
    except Exception as exc:
        return False, str(exc)
    if not os.path.isdir(ws.dir):
        return False, "no workspace"
    if not ws.acquire():
        return False, "busy"
    try:
        removed = ws.delete_workspace()
    finally:
        ws.release()
    if not removed:
        return False, "gagal menghapus folder workspace"
    return True, "deleted"


def _dir_size(path: str) -> int:
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    continue
    except Exception:
        pass
    return total


def _delete_directory_locked(path: str, lock: WorkspaceLock) -> bool:
    """Delete a workspace directory while holding its advisory lock.

    Renaming to a unique tombstone under the lock closes the window where a
    second process could acquire the old ``.lock`` inode just before removal.
    The fallback path (notably Windows, where an open locked file can block a
    directory rename) removes contents under the lock and removes the manifest
    last so a partial failure stays visible to cleanup.
    """
    path_abs = os.path.abspath(path)
    if not os.path.lexists(path_abs):
        lock.release()
        return True
    tomb = None
    try:
        if os.path.isdir(path_abs) and not os.path.islink(path_abs):
            parent = os.path.dirname(path_abs)
            base = os.path.basename(path_abs)
            candidate = os.path.join(
                parent, f".deleting-{base}-{uuid.uuid4().hex[:8]}"
            )
            try:
                os.replace(path_abs, candidate)
                tomb = candidate
            except Exception:
                tomb = None
        else:
            try:
                os.remove(path_abs)
            except Exception:
                lock.release()
                return False
            lock.release()
            return not os.path.lexists(path_abs)

        if tomb is not None:
            lock.release()
            shutil.rmtree(tomb, ignore_errors=True)
            return not os.path.lexists(tomb)

        manifest_path = os.path.join(path_abs, "manifest.json")
        try:
            names = os.listdir(path_abs)
        except Exception:
            lock.release()
            return False
        failed = False
        for name in names:
            if name in (".lock", "manifest.json"):
                continue
            item = os.path.join(path_abs, name)
            try:
                if os.path.isdir(item) and not os.path.islink(item):
                    shutil.rmtree(item)
                else:
                    os.remove(item)
            except Exception:
                failed = True
        if failed and os.path.exists(path_abs):
            lock.release()
            return False
        try:
            if os.path.isfile(manifest_path):
                os.remove(manifest_path)
        except Exception:
            lock.release()
            return False
        lock.release()
        try:
            shutil.rmtree(path_abs, ignore_errors=True)
        except Exception:
            pass
        return not os.path.lexists(path_abs)
    finally:
        lock.release()


def _remove_dir_under_lock(path: str, lock: WorkspaceLock) -> bool:
    return _delete_directory_locked(path, lock)


def cleanup_work_root(
    current_dir: Optional[str] = None,
    max_age_days: float = RESUME_MAX_AGE_DAYS,
    max_total_bytes: int = RESUME_MAX_TOTAL_BYTES,
    force: bool = False,
) -> int:
    """Age/disk cleanup for saved workspaces.

    Only directories containing a valid manifest are considered; unknown
    folders (including legacy ``archive_temp_*``) are never touched.  The
    currently active workspace and locked workspaces are always skipped.
    """
    root = os.path.abspath(work_root())
    if not os.path.isdir(root):
        return 0
    with _CLEANUP_GUARD:
        if not force and root in _CLEANUP_DONE:
            return 0
        _CLEANUP_DONE.add(root)

    current_abs = os.path.abspath(current_dir) if current_dir else None
    now = time.time()
    entries = []
    try:
        names = os.listdir(root)
    except Exception:
        return 0

    for name in names:
        path = os.path.join(root, name)
        if not os.path.isdir(path) or os.path.islink(path):
            continue
        if current_abs and os.path.abspath(path) == current_abs:
            continue
        manifest = _load_manifest_from_dir(path)
        if manifest is None:
            continue
        lock = WorkspaceLock(os.path.join(path, ".lock"))
        if not lock.acquire():
            continue
        try:
            updated = _as_float(
                manifest.get("updated_at") or manifest.get("created_at"), 0.0
            )
            if updated <= 0:
                updated = os.path.getmtime(path)
            size = _dir_size(path)
            entries.append({"path": path, "updated": updated, "size": size, "lock": lock})
        except Exception:
            lock.release()

    removed = 0
    victims = []
    age_limit = max(0.0, float(max_age_days)) * 86400.0
    for entry in entries:
        if age_limit and now - entry["updated"] > age_limit:
            victims.append(entry)
    victim_paths = {entry["path"] for entry in victims}
    total_bytes = sum(
        entry["size"] for entry in entries if entry["path"] not in victim_paths
    )
    if max_total_bytes and total_bytes > max_total_bytes:
        keep_candidates = [
            entry
            for entry in entries
            if entry["path"] not in victim_paths
        ]
        keep_candidates.sort(key=lambda item: item["updated"])
        for entry in keep_candidates:
            if total_bytes <= max_total_bytes:
                break
            victims.append(entry)
            victim_paths.add(entry["path"])
            total_bytes -= entry["size"]

    for entry in entries:
        if entry["path"] in victim_paths:
            if _remove_dir_under_lock(entry["path"], entry["lock"]):
                removed += 1
        else:
            entry["lock"].release()
    return removed
