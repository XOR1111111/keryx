"""Status pool API key: key mana yang kena limit dan kapan pulih.

Disimpan di ``<data_dir>/api_pool_state.json`` supaya proses translate
berikutnya tidak memakai key yang masih limit. Kunci disimpan sebagai
fingerprint SHA-256 (bukan API key aslinya).
"""
import hashlib
import json
import os
import threading
import time

import keryx.core.config as config

_LOCK = threading.Lock()


def key_fingerprint(api_key: str) -> str:
    return hashlib.sha256(str(api_key or "").encode("utf-8")).hexdigest()[:16]


def _path() -> str:
    data_dir = getattr(config.config_manager, "data_dir", "") or ""
    if not data_dir:
        return ""
    return os.path.join(data_dir, "api_pool_state.json")


def _read() -> dict:
    path = _path()
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write(data: dict) -> None:
    path = _path()
    if not path:
        return
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except Exception:
        pass


def mark(provider: str, api_key: str, status: str, until: float, note: str = "") -> None:
    """Catat bahwa satu key kena limit sampai ``until`` (epoch detik)."""
    with _LOCK:
        data = _read()
        bucket = data.setdefault(str(provider), {})
        bucket[key_fingerprint(api_key)] = {
            "status": str(status),
            "until": float(until),
            "note": str(note),
        }
        _write(data)


def clear(provider: str, api_key: str) -> None:
    with _LOCK:
        data = _read()
        bucket = data.get(str(provider))
        if not bucket:
            return
        bucket.pop(key_fingerprint(api_key), None)
        if not bucket:
            data.pop(str(provider), None)
        _write(data)


def clear_provider(provider: str) -> None:
    with _LOCK:
        data = _read()
        if data.pop(str(provider), None) is not None:
            _write(data)


def get(provider: str, api_key: str) -> dict:
    """Status key yang masih berlaku, atau ``{}`` kalau sudah pulih."""
    with _LOCK:
        data = _read()
    entry = (data.get(str(provider)) or {}).get(key_fingerprint(api_key)) or {}
    if not entry:
        return {}
    if float(entry.get("until", 0.0)) <= time.time():
        return {}
    return entry


def status(provider: str, api_keys) -> list:
    """Status semua key dalam urutan pool."""
    now = time.time()
    with _LOCK:
        data = _read()
    bucket = data.get(str(provider)) or {}
    hasil = []
    for nomor, key in enumerate(api_keys, start=1):
        entry = bucket.get(key_fingerprint(key)) or {}
        until = float(entry.get("until", 0.0))
        if entry and until > now:
            hasil.append({
                "nomor": nomor,
                "status": entry.get("status", "limit"),
                "sisa": until - now,
                "until": until,
                "note": entry.get("note", ""),
            })
        else:
            hasil.append({
                "nomor": nomor, "status": "siap", "sisa": 0.0,
                "until": 0.0, "note": "",
            })
    return hasil


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds}s"
    menit, detik = divmod(seconds, 60)
    if menit < 60:
        return f"{menit}m {detik}s"
    jam, menit = divmod(menit, 60)
    if jam < 24:
        return f"{jam}j {menit}m"
    hari, jam = divmod(jam, 24)
    return f"{hari}h {jam}j"


def format_clock(until: float) -> str:
    try:
        return time.strftime("%H:%M", time.localtime(until))
    except Exception:
        return "-"
