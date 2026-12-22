"""Daftar exclude SFX per-gambar (filter otomatis sebagai saran + pilah manual).

Alur:
1. Filter otomatis (``is_sfx_box`` / ``buang_kotak_sfx_dan_gambar``) hanya
   **menandai** kandidat SFX: crop-nya disimpan ke galeri Debug Filter dan
   koordinat box-nya dicatat di sini.
2. Saat halaman diproses, box yang masih tercatat exclude akan dibuang sebelum
   dikirim ke LLM (hemat request, tidak digambar).
3. Pengguna bisa **memulihkan** kandidat dari galeri:
   - tombol "PULIHKAN" -> ``restore()``
   - menghapus file crop -> terdeteksi otomatis (crop hilang = pulihkan),
     dan ``promote_missing_crops()`` menulis timestamp restore supaya halaman
     lama dipaksa render ulang (efeknya sama dengan tombol PULIHKAN).

Berkas disimpan per gambar di ``<DATA_DIR>/keryx_cache/sfx_exclude/<stem>.json``
sehingga keputusan bertahan lintas run (re-run tidak perlu pilah ulang).
"""

import hashlib
import json
import os
import re
import threading
import time

import keryx.core.config as config

_LOCK = threading.Lock()
# Kunci cache: ``<stem>--<12 hex>`` dengan akhiran opsional ``_wNN`` /
# ``_splitN``.  Digest berasal dari identitas sumber lengkap (path absolut file
# atau dokumen+path relatif di dalam arsip/PDF), bukan hanya nama file.
_KEY_RE = re.compile(
    r"^(?P<base>[A-Za-z0-9._-]+?)--(?P<digest>[0-9a-f]{12})"
    r"(?P<suffix>(?:_w\d{2}|_split\d+)*)$"
)
_SCOPE_CLAIM_CACHE = {}


def _data_root():
    base = getattr(config, "DATA_DIR", None) or getattr(config, "ROOT_DIR", ".")
    return str(base)


def exclude_root():
    return os.path.join(_data_root(), "keryx_cache", "sfx_exclude")


def debug_dir():
    """Folder galeri Debug Filter (sama dengan ``image_service.debug_filter_dir``)."""
    return os.path.join(_data_root(), "keryx_cache", "debug_filter_sfx")


def _sanitize_stem(stem):
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", str(stem)).strip("._")
    return stem or "image"


def image_stem(image_name):
    """Stem lama (tanpa hash) untuk kompatibilitas nama file/cache lama."""
    return legacy_image_stem(image_name)


def legacy_image_stem(image_name):
    """Nama file lama (basename tanpa hash) turunan dari nama/key baru."""
    text = str(image_name or "image").replace("\\", "/")
    if "::" in text:
        text = text.split("::", 1)[0]
    base_name = os.path.basename(text)
    match = _KEY_RE.match(base_name)
    if match:
        # Kunci baru: buang digest, pertahankan akhiran _wNN/_splitN agar
        # file cache lama (mis. ``22_w01.json``) tetap bisa ditemukan.
        return _sanitize_stem(match.group("base")) + match.group("suffix")
    stem, _ext = os.path.splitext(base_name)
    return _sanitize_stem(stem)


def is_cache_key(value):
    text = str(value or "")
    return bool(
        _KEY_RE.match(text)
        and "/" not in text
        and "\\" not in text
        and "::" not in text
    )


def cache_key(image_name):
    """Kunci unik stabil per sumber gambar.

    Nama file yang sama dari dua folder/arsip berbeda harus punya cache
    terpisah.  Identitas sumber dilengkapi path absolut (atau dokumen absolut
    untuk halaman arsip/PDF) lalu di-hash; hasilnya aman untuk nama file dan
    tidak menimpa cache sumber lain.
    """
    text = str(image_name or "image").strip() or "image"
    if is_cache_key(text):
        return text
    if "::" in text:
        label_part, ref_part = text.split("::", 1)
        try:
            ref_norm = os.path.abspath(os.path.normpath(ref_part)) if ref_part else ""
        except Exception:
            ref_norm = ref_part
        identity = f"{label_part}::{ref_norm}"
        base_source = label_part
    else:
        try:
            identity = os.path.abspath(os.path.normpath(text))
        except Exception:
            identity = text
        base_source = text
    stem, _ext = os.path.splitext(os.path.basename(base_source))
    # Titik tidak dipakai di kunci baru supaya nama crop/debug tidak perlu
    # diubah dan tetap bisa diparse balik oleh galeri.
    stem = _sanitize_stem(stem).replace(".", "_")
    digest = hashlib.sha1(identity.encode("utf-8", "replace")).hexdigest()[:12]
    return f"{stem}--{digest}"


def webtoon_part_key(image_name, index):
    """Kunci unik untuk satu segmen webtoon dari kunci halaman dasarnya."""
    return f"{cache_key(image_name)}_w{int(index):02d}"


def image_label(image_name):
    """Nama ramah untuk ditampilkan di galeri/index debug."""
    text = str(image_name or "image")
    if "::" in text:
        text = text.split("::", 1)[0]
    base_name = os.path.basename(text)
    match = _KEY_RE.match(base_name)
    if match:
        return f"{match.group('base')}{match.group('suffix')}.png"
    return base_name or "image"


def _legacy_path_for(image_name):
    return os.path.join(exclude_root(), legacy_image_stem(image_name) + ".json")


def path_for(image_name):
    return os.path.join(exclude_root(), cache_key(image_name) + ".json")


def box_key(box):
    """Kunci stabil dari koordinat box: ``"x1,y1,x2,y2"``."""
    try:
        x1, y1, x2, y2 = [int(v) for v in box]
    except Exception:
        return ""
    return f"{x1},{y1},{x2},{y2}"


def _load_data_file(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    data.setdefault("excluded", {})
    data.setdefault("restored", {})
    if not isinstance(data["excluded"], dict):
        data["excluded"] = {}
    if not isinstance(data["restored"], dict):
        data["restored"] = {}
    return data


def _scope_claim_map():
    """Peta stem lama -> input pemilik menurut berkas ``_scope``.

    Hanya dipakai saat membaca cache lama tanpa hash.  Bila beberapa input
    berbeda mengklaim stem lama yang sama, file lama itu ambigu dan tidak
    boleh dibaca oleh salah satunya (mencegah keputusan gambar A bocor ke B).
    """
    root = exclude_root()
    scope_dir = os.path.join(root, "_scope")
    try:
        entries = os.listdir(scope_dir)
        stat = os.stat(scope_dir)
        signature = (stat.st_mtime_ns, len(entries))
    except Exception:
        _SCOPE_CLAIM_CACHE[root] = (None, {})
        return {}
    cached = _SCOPE_CLAIM_CACHE.get(root)
    if cached and cached[0] == signature:
        return cached[1]
    claims = {}
    for name in entries:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(scope_dir, name), "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        input_path = str(data.get("input") or "").strip()
        stems = data.get("stems")
        if not input_path or not isinstance(stems, list):
            continue
        try:
            input_abs = os.path.abspath(input_path)
        except Exception:
            input_abs = input_path
        for stem in stems:
            text = str(stem or "")
            if not text or _KEY_RE.match(text):
                continue
            claims.setdefault(text, set()).add(input_abs)
    _SCOPE_CLAIM_CACHE[root] = (signature, claims)
    return claims


def _input_matches_source(input_path, image_name):
    text = str(image_name or "")
    try:
        input_abs = os.path.abspath(str(input_path))
    except Exception:
        return False
    if "::" in text:
        ref = text.split("::", 1)[1]
        try:
            return os.path.normcase(input_abs) == os.path.normcase(
                os.path.abspath(ref)
            )
        except Exception:
            return False
    try:
        page_abs = os.path.abspath(os.path.normpath(text))
    except Exception:
        return False
    if os.path.normcase(input_abs) == os.path.normcase(page_abs):
        return True
    try:
        if os.path.isdir(input_abs):
            return (
                os.path.commonpath([input_abs, page_abs]) == input_abs
                and os.path.normcase(input_abs) != os.path.normcase(page_abs)
            )
    except Exception:
        return False
    return False


def legacy_fallback_allowed(image_name):
    stem = legacy_image_stem(image_name)
    all_claims = _scope_claim_map()
    claims = all_claims.get(stem)
    if not claims:
        # Scope lama menyimpan stem halaman dasar; segmen webtoon
        # (``<stem>_w01``) dan potongan lebar (``<stem>_split1``) mewarisi
        # kepemilikan dari stem dasarnya.
        inherited = set()
        for claimed_stem, owners in all_claims.items():
            if stem.startswith(claimed_stem + "_"):
                inherited.update(owners)
        claims = inherited
    if not claims:
        return True
    matched = [
        input_path for input_path in claims
        if _input_matches_source(input_path, image_name)
    ]
    # Hanya aman bila stem lama jelas milik satu input dan input itu adalah
    # sumber yang sedang dibaca.  Klaim ganda = file lama ambigu.
    return len(claims) == 1 and bool(matched)


def _read(image_name, legacy=False):
    path = _legacy_path_for(image_name) if legacy else path_for(image_name)
    data = _load_data_file(path)
    if not legacy and not os.path.exists(path):
        # Kompatibilitas cache lama: file <stem>.json sebelum namespacing tetap
        # dibaca bila file berkunci baru belum ada DAN kepemilikannya jelas.
        # Penulisan berikutnya selalu ke file baru, jadi file lama tidak
        # pernah ditimpa.
        old_path = _legacy_path_for(image_name)
        if (
            old_path != path
            and os.path.exists(old_path)
            and legacy_fallback_allowed(image_name)
        ):
            data = _load_data_file(old_path)
    return data


def _write(image_name, data, legacy=False):
    path = _legacy_path_for(image_name) if legacy else path_for(image_name)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
        return True
    except Exception:
        return False


def register(image_name, box, crop="", reason="", legacy=False):
    """Catat box kandidat SFX. Tidak menimpa status ``restored``/``pinned``."""
    key = box_key(box)
    if not key:
        return False
    with _LOCK:
        data = _read(image_name, legacy=legacy)
        if key in data["restored"]:
            return False
        existing = data["excluded"].get(key) or {}
        data["excluded"][key] = {
            "box": [int(v) for v in box],
            "crop": os.path.basename(str(crop or "")) or existing.get("crop", ""),
            "reason": str(reason or "") or existing.get("reason", ""),
            "pinned": bool(existing.get("pinned")),
            "time": existing.get("time") or round(time.time(), 3),
        }
        _write(image_name, data, legacy=legacy)
    return True


def pin(image_name, box, legacy=False):
    """Tandai tetap dibuang walau file crop-nya dihapus (bersih-bersih galeri)."""
    key = box_key(box)
    if not key:
        return False
    with _LOCK:
        data = _read(image_name, legacy=legacy)
        entry = data["excluded"].get(key)
        if entry is None:
            return False
        entry["pinned"] = True
        _write(image_name, data, legacy=legacy)
    return True


def restore(image_name, box, legacy=False):
    """Batalkan exclude: box kembali diterjemahkan sebagai dialog.

    Box yang ditandai ``pinned`` (lewat "Hapus semua" di galeri) sengaja
    tidak bisa dipulihkan: pin berarti box tetap dibuang walau file crop-nya
    sudah dihapus.
    """
    key = box_key(box)
    if not key:
        return False
    with _LOCK:
        data = _read(image_name, legacy=legacy)
        entry = data["excluded"].get(key)
        if entry is not None and entry.get("pinned"):
            return False
        data["excluded"].pop(key, None)
        data["restored"][key] = round(time.time(), 3)
        _write(image_name, data, legacy=legacy)
    return True


def restore_by_crop(image_name, crop_name, legacy=False):
    """Pulihkan berdasarkan nama file crop (dipakai GUI)."""
    key_found = None
    with _LOCK:
        data = _read(image_name, legacy=legacy)
        for key, entry in data["excluded"].items():
            if entry.get("crop") == os.path.basename(str(crop_name)):
                if entry.get("pinned"):
                    return False
                key_found = key
                break
        if key_found is None:
            return False
        data["excluded"].pop(key_found, None)
        data["restored"][key_found] = round(time.time(), 3)
        _write(image_name, data, legacy=legacy)
    return True


def decision(image_name, box, legacy=False):
    """Status kandidat: ``"unknown"``, ``"excluded"``, atau ``"restored"``.

    Crop yang sudah dihapus dari galeri dianggap dipulihkan, kecuali box
    ditandai ``pinned`` (galeri dibersihkan lewat tombol "Hapus semua").
    """
    key = box_key(box)
    if not key:
        return "unknown"
    data = _read(image_name, legacy=legacy)
    entry = data["excluded"].get(key)
    if entry is None:
        return "restored" if key in data["restored"] else "unknown"
    if entry.get("pinned"):
        return "excluded"
    crop = entry.get("crop") or ""
    if crop and not os.path.exists(os.path.join(debug_dir(), crop)):
        # File PNG dihapus pengguna -> pulihkan.
        restore(image_name, box, legacy=legacy)
        return "restored"
    return "excluded"


def is_excluded(image_name, box, legacy=False):
    """True bila box masih harus dibuang."""
    return decision(image_name, box, legacy=legacy) == "excluded"


def _keys_from_data(data):
    """Set kunci box yang masih exclude dari data satu gambar."""
    keys = set()
    for key, entry in data["excluded"].items():
        if entry.get("pinned"):
            keys.add(key)
            continue
        crop = entry.get("crop") or ""
        if crop and not os.path.exists(os.path.join(debug_dir(), crop)):
            continue
        keys.add(key)
    return keys


def excluded_keys(image_name, legacy=False):
    """Set kunci box yang masih exclude pada gambar ini."""
    return _keys_from_data(_read(image_name, legacy=legacy))


def stats(image_name, legacy=False):
    data = _read(image_name, legacy=legacy)
    return {
        "excluded": len(data["excluded"]),
        "restored": len(data["restored"]),
    }


def promote_missing_crops(image_name, legacy=False):
    """Pulihkan box yang file crop-nya sudah dihapus manual dari galeri.

    Menghapus crop lewat file manager (bukan tombol PULIHKAN) memang membuat
    box tidak lagi ter-exclude, tetapi tidak menulis timestamp ``restored``.
    Akibatnya halaman yang hasil terjemahannya sudah ada bisa di-skip lebih
    dulu, sehingga teks yang dipulihkan tidak pernah digambar ulang.

    Fungsi ini menyamakan efek hapus-file manual dengan tombol PULIHKAN:
    setiap box yang tidak ``pinned`` dan crop-nya sudah tidak ada dipulihkan
    sekarang juga, dan timestamp ``restored`` ditulis agar pipeline memaksa
    render ulang halaman tersebut sekali.

    Returns:
        True bila ada box yang dipulihkan (halaman perlu dirender ulang).
    """
    with _LOCK:
        data = _read(image_name, legacy=legacy)
        changed = False
        for key, entry in list(data["excluded"].items()):
            if entry.get("pinned"):
                continue
            crop = entry.get("crop") or ""
            if crop and not os.path.exists(os.path.join(debug_dir(), crop)):
                data["excluded"].pop(key, None)
                data["restored"][key] = round(time.time(), 3)
                changed = True
        if changed:
            _write(image_name, data, legacy=legacy)
        return changed


def latest_restore_time(image_name, legacy=False):
    """Timestamp ``restore`` terbaru untuk gambar ini (0.0 bila belum ada).

    Dipakai pipeline untuk memaksa render ulang halaman yang hasil output-nya
    lebih tua daripada keputusan "pulihkan" terakhir.  Tanpa ini, halaman
    dengan output lama bisa di-skip dan teks yang baru dipulihkan tidak pernah
    dibersihkan/diterjemahkan.
    """
    data = _read(image_name, legacy=legacy)
    latest = 0.0
    for value in data["restored"].values():
        try:
            ts = float(value or 0.0)
        except (TypeError, ValueError):
            continue
        if ts > latest:
            latest = ts
    return latest


def _revision_single(image_name, legacy=False):
    """Ringkasan keputusan efektif (exclude/pulihkan) untuk satu gambar.

    Yang di-hash hanya box yang benar-benar masih dibuang setelah aturan
    ``pinned`` dan keberadaan file crop diperhitungkan.  Mengubah mode filter,
    memulihkan box, menambah exclude, atau menghapus crop akan mengubah nilai
    ini; pekerjaan yang tidak mengubah keputusan efektif tidak memicu render
    ulang.
    """
    data = _read(image_name, legacy=legacy)
    keys = sorted(_keys_from_data(data))
    try:
        active = 1 if bool(getattr(config, "FILTER_SFX_AKTIF", True)) else 0
    except Exception:
        active = 1
    try:
        source = str(getattr(config, "SOURCE_LANGUAGE", "English") or "English").strip().lower()
    except Exception:
        source = "english"
    try:
        mode = str(getattr(config, "FILTER_SFX_MODE", "ringan") or "ringan").strip().lower()
    except Exception:
        mode = "ringan"
    payload = "|".join(("wsfilter-v1", str(active), source, mode, *keys))
    return hashlib.sha1(payload.encode("utf-8", "replace")).hexdigest()[:16]


def revision_names():
    """Satu kali listing folder exclude untuk validasi banyak halaman."""
    try:
        return sorted(os.listdir(exclude_root()))
    except Exception:
        return []


def revision(image_name, names=None):
    """Revisi keputusan filter SFX untuk satu halaman (termasuk segmen webtoon).

    Dipakai workspace resume untuk memvalidasi halaman tanpa membaca ulang
    seluruh arsip: bila keputusan filter pada halaman berubah, halaman itu
    dirender ulang; halaman lain tetap valid.  ``names`` boleh diisi hasil
    ``revision_names()`` agar validasi ratusan halaman tidak melakukan
    ``os.listdir`` berulang kali.
    """
    parts = ["base:" + _revision_single(image_name)]
    try:
        cache_prefix = cache_key(image_name) + "_w"
        if names is None:
            names = revision_names()
        stems = [
            name[:-5] for name in names if name.endswith(".json")
        ]
        legacy_stem = legacy_image_stem(image_name)
        legacy_prefix = legacy_stem + "_w" if legacy_stem else ""
        # Only resolve legacy ownership when a legacy segment file actually
        # exists; otherwise resume validation would scan _scope for every page.
        has_legacy = bool(
            legacy_prefix
            and any(stem.startswith(legacy_prefix) for stem in stems)
            and legacy_fallback_allowed(image_name)
        )
        if not has_legacy:
            legacy_prefix = ""
        for stem in stems:
            if stem.startswith(cache_prefix):
                parts.append(f"{stem}:{_revision_single(stem)}")
            elif legacy_prefix and stem.startswith(legacy_prefix):
                parts.append(
                    f"legacy:{stem}:{_revision_single(stem, legacy=True)}"
                )
    except Exception:
        pass
    payload = "|".join(sorted(parts))
    return hashlib.sha1(payload.encode("utf-8", "replace")).hexdigest()[:16]


def pending_total(prefixes=None):
    """Jumlah kandidat yang masih dibuang (belum dipilah).

    ``prefixes`` membatasi hitungan ke gambar tertentu (stem tanpa ekstensi).
    Halaman lebar memakai nama ``<stem>_splitN``, jadi awalan juga dicocokkan.
    """
    try:
        names = os.listdir(exclude_root())
    except Exception:
        return 0
    total = 0
    for name in names:
        if not name.endswith(".json"):
            continue
        stem = name[:-5]
        if prefixes and not any(
            stem == p or stem.startswith(p + "_") for p in prefixes
        ):
            continue
        # Baca berkasnya langsung: ``stem`` bisa mengandung titik
        # (mis. "page.01"), sehingga jangan diumpankan ke ``text_path`` lagi.
        try:
            with open(
                os.path.join(exclude_root(), name), "r", encoding="utf-8"
            ) as handle:
                data = json.load(handle)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        data.setdefault("excluded", {})
        if not isinstance(data["excluded"], dict):
            continue
        total += len(_keys_from_data(data))
    return total


def reset(image_name, legacy=False):
    """Hapus seluruh catatan untuk satu gambar (dipakai saat uji/reset)."""
    try:
        path = _legacy_path_for(image_name) if legacy else path_for(image_name)
        os.remove(path)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- scope input
# PDF/arsip diekstrak ke folder sementara acak, jadi nama halaman tidak bisa
# ditebak dari path input.  Saat Scan Filter, daftar stem halaman disimpan per
# path input agar tombol Terjemahkan bisa menghitung kandidat yang belum
# dipilah tanpa mengekstrak ulang.

def _scope_root():
    return os.path.join(exclude_root(), "_scope")


def _scope_key(input_path):
    import hashlib

    raw = os.path.abspath(str(input_path)).encode("utf-8", "replace")
    return hashlib.sha1(raw).hexdigest()[:20]


def set_scope(input_path, stems):
    """Simpan daftar stem halaman milik satu input (file/folder/PDF/arsip)."""
    if not input_path:
        return False
    try:
        os.makedirs(_scope_root(), exist_ok=True)
        path = os.path.join(_scope_root(), _scope_key(input_path) + ".json")
        payload = {
            "input": os.path.abspath(str(input_path)),
            "stems": sorted({str(s) for s in stems if s}),
            "time": round(time.time(), 3),
        }
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
        return True
    except Exception:
        return False


def scope_stems(input_path):
    """Daftar stem halaman yang tercatat untuk input ini (bisa kosong)."""
    if not input_path:
        return []
    path = os.path.join(_scope_root(), _scope_key(input_path) + ".json")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return []
    stems = data.get("stems") if isinstance(data, dict) else None
    if not isinstance(stems, list):
        return []
    return [str(s) for s in stems if s]


def pending_for_input(input_path):
    """Jumlah kandidat SFX yang masih dibuang untuk input tertentu.

    Urutan: pakai daftar stem dari Scan Filter bila ada; kalau tidak, hitung
    dari file/folder gambar langsung.  PDF/arsip tanpa scan tidak dihitung
    (tidak mungkin tanpa ekstraksi ulang).
    """
    stems = scope_stems(input_path)
    if not stems:
        try:
            if os.path.isdir(input_path):
                supported = getattr(
                    config, "SUPPORTED_IMAGE_EXTENSIONS", (".png", ".jpg", ".jpeg")
                )
                stems = [
                    cache_key(os.path.join(input_path, name))
                    for name in os.listdir(input_path)
                    if name.lower().endswith(supported)
                ]
            elif str(input_path).lower().endswith(
                getattr(
                    config, "SUPPORTED_IMAGE_EXTENSIONS", (".png", ".jpg", ".jpeg")
                )
            ):
                stems = [cache_key(input_path)]
        except Exception:
            stems = []
    if not stems:
        return 0
    return pending_total(stems)
