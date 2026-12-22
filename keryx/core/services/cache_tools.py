"""Disposable cache helpers shared by the GUI "Bersihkan cache" action.

Every directory listed here only holds data that the app can rebuild on the
next run: page detections, translations, LaMa inpaint results and debug mask
images.  Source pages and already rendered outputs are never touched.

Saved resume workspaces (``keryx_cache/work``) are deliberately **not** part
of this list: they are resumable job progress, not disposable cache.  They are
removed after a complete export, by the explicit resume dialog, or by the
age/disk cleanup in ``services.workspace``.
"""
import os

from keryx.core import config
from keryx.core.services import detect_cache, inpaint_service, translation_cache


def _data_dir() -> str:
    data_dir = getattr(getattr(config, "config_manager", None), "data_dir", "")
    if not data_dir:
        data_dir = os.path.join(config.ROOT_DIR, "data")
    return data_dir


def cache_dirs():
    """Every directory the app writes rebuildable cache data to."""
    return [
        detect_cache.cache_dir(),
        translation_cache.cache_dir(),
        inpaint_service._cache_dir(),
        os.path.join(_data_dir(), "cache", "debug_masks"),
    ]


def summary():
    """Return ``(file_count, total_bytes)`` for all cache directories."""
    files = 0
    size = 0
    for directory in cache_dirs():
        if not os.path.isdir(directory):
            continue
        for name in os.listdir(directory):
            path = os.path.join(directory, name)
            if not os.path.isfile(path):
                continue
            try:
                size += os.path.getsize(path)
            except OSError:
                continue
            files += 1
    return files, size


def clear_all():
    """Delete every cache file. Returns ``(removed_files, bytes_freed)``."""
    files = 0
    size = 0
    detect_dir = os.path.abspath(detect_cache.cache_dir())
    for directory in cache_dirs():
        if not os.path.isdir(directory):
            continue
        if os.path.abspath(directory) == detect_dir:
            for name in os.listdir(directory):
                path = os.path.join(directory, name)
                if not os.path.isfile(path):
                    continue
                try:
                    size += os.path.getsize(path)
                except OSError:
                    continue
            files += detect_cache.clear()
            continue
        for name in os.listdir(directory):
            path = os.path.join(directory, name)
            if not os.path.isfile(path):
                continue
            try:
                file_size = os.path.getsize(path)
                os.remove(path)
            except OSError:
                continue
            files += 1
            size += file_size
    return files, size
