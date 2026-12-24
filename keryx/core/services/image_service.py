"""
keryx/core/services/image_service.py
✦ Image Processing Service — Crop, mask, filter, and render translated text~ ♪ ✦

Single Responsibility: all OpenCV/PIL image manipulation for speech bubble
detection post-processing, masking, and typography rendering.
"""
import base64
import ctypes
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata
from functools import lru_cache
from typing import List, Tuple, Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import keryx.core.config as config
from keryx.core.services import sfx_exclude
from keryx.core.services.font_service import (
    font_has_glyph,
    get_font_for_text,
    get_symbol_fonts,
    has_non_latin,
)


# ==========================================
# ✦ OVERLAP SHIFT SPILL LIMIT ✦
# ==========================================

# Luberan maksimum baris yang digeser solver overlap, tanpa mengubah font.
_MAX_SPILL_OVERLAP = 6.0


# ==========================================
# ✦ IMAGE I/O UTILITIES ✦
# ==========================================

def image2base64(image: Image.Image) -> str:
    """Convert `PIL.Image.Image` image into Base64 string with UTF-8 encoding."""
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def image2jpeg_bytes(image: Image.Image, quality: int = 92) -> bytes:
    """Encode image as JPEG bytes (q92, 4:4:4) for size-limited APIs."""
    buffered = io.BytesIO()
    image.convert("RGB").save(
        buffered,
        format="JPEG",
        quality=int(quality),
        subsampling=0,
        optimize=True,
    )
    return buffered.getvalue()


def image2base64_jpeg(image: Image.Image, quality: int = 92) -> str:
    """Convert image into Base64 JPEG (q92, 4:4:4) for size-limited APIs."""
    return base64.b64encode(image2jpeg_bytes(image, quality)).decode("utf-8")


def align_memory_buffer(buffer: bytes, offset: int) -> bytes:
    """Aligns buffer memory alignment to avoid performance overhead in C++ wrappers."""
    arr = np.frombuffer(buffer, dtype=np.uint8).copy()
    arr ^= offset
    return arr.tobytes()


def imwrite_safe(path: str, img: np.ndarray) -> bool:
    """Write an image to path supporting Unicode characters on Windows."""
    try:
        _, ext = os.path.splitext(path)
        if not ext:
            ext = ".png"
        success, encoded_img = cv2.imencode(ext, img)
        if success:
            with open(path, "wb") as f:
                f.write(encoded_img.tobytes())
            return True
    except Exception:
        pass
    return False


# ==========================================
# ✦ BUBBLE CHUNKING (Max 20 Bubbles per Request) ✦
# ==========================================

def chunk_crop_list(
    crop_list: List[Tuple[str, Image.Image]],
    max_bubbles_per_chunk: int = 20
) -> List[List[Tuple[str, Image.Image]]]:
    """
    Partitions a list of (num_str, PIL_crop) tuples into chunks of at most
    `max_bubbles_per_chunk` items (default 20).
    Ensures long pages with many bubbles are split into safe batch sizes.
    """
    if not crop_list:
        return []
    if max_bubbles_per_chunk <= 0:
        max_bubbles_per_chunk = 20

    chunks = []
    for i in range(0, len(crop_list), max_bubbles_per_chunk):
        chunks.append(crop_list[i : i + max_bubbles_per_chunk])
    return chunks


# ==========================================
# ✦ BOX GEOMETRY HELPERS ✦
# ==========================================

def _area_box(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def _irisan_box(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    return max(0, ix2 - ix1) * max(0, iy2 - iy1)


def _perlu_digabung(a, b):
    area_a = _area_box(a)
    area_b = _area_box(b)

    if area_a == 0 or area_b == 0:
        return False

    inter = _irisan_box(a, b)
    if inter == 0:
        return False

    iou = inter / float(area_a + area_b - inter)
    cover_kotak_kecil = inter / float(min(area_a, area_b))

    if iou >= 0.28:
        return True
    if cover_kotak_kecil >= 0.82:
        return True
    return False


def _overlap_1d(a1, a2, b1, b2):
    return max(0, min(a2, b2) - max(a1, b1))


def crop_has_readable_text(crop, min_letters=12, min_row=4):
    """Heuristic: does this crop look like a block of lettering rather than artwork/SFX?

    English dialogue has many small, similarly-sized connected components arranged in
    rows. The old SFX filter only measured edge density, which also matches dense English
    text, so large dialogue boxes were discarded before they ever reached the LLM.
    """
    if crop is None or getattr(crop, "size", 0) == 0:
        return False

    if crop.ndim == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop

    h, w = gray.shape[:2]
    if h < 12 or w < 12:
        return False

    if max(h, w) < 240:
        scale = 2.0
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
        31, 12,
    )

    H, W = bw.shape[:2]
    total, _labels, stats, _centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)

    letters = []
    for i in range(1, total):
        x, y, cw, ch, area = stats[i]
        if area < 8 or area > W * H * 0.02:
            continue
        if ch < 5 or ch > H * 0.35:
            continue
        if cw < 2 or cw > ch * 4.5:
            continue
        if cw > W * 0.20:
            continue
        if x <= 1 or y <= 1 or x + cw >= W - 1 or y + ch >= H - 1:
            continue
        fill = area / float(cw * ch)
        if fill < 0.06 or fill > 0.95:
            continue
        letters.append((x, y, cw, ch))

    if len(letters) < min_letters:
        return False

    rows = []
    for x, y, cw, ch in sorted(letters, key=lambda b: b[1] + b[3] / 2.0):
        cy = y + ch / 2.0
        for row in rows:
            if abs(row["cy"] - cy) <= max(3.0, row["h"] * 0.55):
                row["items"].append((x, y, cw, ch))
                row["cy"] = sum(it[1] + it[3] / 2.0 for it in row["items"]) / len(row["items"])
                row["h"] = sum(it[3] for it in row["items"]) / len(row["items"])
                break
        else:
            rows.append({"cy": cy, "h": float(ch), "items": [(x, y, cw, ch)]})

    return max(len(row["items"]) for row in rows) >= min_row


def dark_text_letter_count(crop):
    """Measure white-on-black lettering inside a crop.

    ``crop_has_readable_text`` is tuned for small lettering inside white
    bubbles; narration strips use much larger type, so their letters are
    rejected as "too big". This counts bright components directly and returns
    ``(letters, dark_ratio, white_ratio)``.
    """
    if crop is None or getattr(crop, "size", 0) == 0:
        return 0, 0.0, 0.0

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    height, width = gray.shape[:2]
    if height < 12 or width < 12:
        return 0, 0.0, 0.0

    bright = (gray > 190).astype(np.uint8)
    dark_ratio = float((gray < 90).sum()) / float(gray.size)
    white_ratio = float(bright.sum()) / float(gray.size)
    if not bright.any():
        return 0, dark_ratio, white_ratio

    total, _labels, stats, _centroids = cv2.connectedComponentsWithStats(bright, connectivity=8)
    letters = 0
    for i in range(1, total):
        x, y, cw, ch, area = stats[i]
        if area < 12 or area > width * height * 0.05:
            continue
        if ch < 6 or ch > height * 0.45:
            continue
        if cw < 2 or cw > ch * 5.0:
            continue
        if x <= 0 or y <= 0 or x + cw >= width or y + ch >= height:
            continue
        letters += 1
    return letters, dark_ratio, white_ratio


def looks_like_dark_text_box(crop, min_letters=6, min_dark=0.50, max_white=0.45):
    """True when a crop is a dark narration box filled with bright lettering.

    Dark artwork fails the ``min_dark`` ratio or produces too few letter-like
    bright blobs; white bubbles fail it as well, so this gate is safe to run on
    every inverted-detection candidate.
    """
    letters, dark_ratio, white_ratio = dark_text_letter_count(crop)
    return letters >= min_letters and dark_ratio >= min_dark and white_ratio <= max_white


# ==========================================
# ✦ BOX FILTERING ✦
# ==========================================

def buang_kotak_raksasa_palsu(boxes):
    if not boxes:
        return []

    boxes_with_area = [(b, _area_box(b)) for b in boxes]
    boxes_with_area.sort(key=lambda x: x[1], reverse=True)

    keep = [True] * len(boxes_with_area)

    for i in range(len(boxes_with_area)):
        if not keep[i]:
            continue
        box_i, area_i = boxes_with_area[i]

        for j in range(i + 1, len(boxes_with_area)):
            if not keep[j]:
                continue
            box_j, area_j = boxes_with_area[j]

            if area_i > 2.5 * area_j:
                inter = _irisan_box(box_i, box_j)
                if inter >= 0.8 * area_j:
                    keep[i] = False
                    break

    return [boxes_with_area[i][0] for i in range(len(boxes_with_area)) if keep[i]]


def gabung_kotak_tumpang_tindih(boxes):
    if not boxes:
        return []

    boxes = [list(map(int, b)) for b in boxes]
    boxes.sort(key=lambda b: b[0])

    berubah = True

    while berubah:
        berubah = False
        hasil = []
        dipakai = [False] * len(boxes)

        for i in range(len(boxes)):
            if dipakai[i]:
                continue

            x1, y1, x2, y2 = boxes[i]

            for j in range(i + 1, len(boxes)):
                if dipakai[j]:
                    continue
                if boxes[j][0] > x2:
                    break

                if _perlu_digabung([x1, y1, x2, y2], boxes[j]):
                    ox1, oy1, ox2, oy2 = boxes[j]
                    x1 = min(x1, ox1)
                    y1 = min(y1, oy1)
                    x2 = max(x2, ox2)
                    y2 = max(y2, oy2)
                    dipakai[j] = True
                    berubah = True

            hasil.append([x1, y1, x2, y2])
            dipakai[i] = True

        boxes = hasil

    return sorted(boxes, key=lambda b: (b[1], b[0]))


def buang_kotak_ngawur(boxes, lebar_img, tinggi_img, img=None):
    hasil = []
    luas_gambar = max(1, lebar_img * tinggi_img)

    for box in boxes:
        x1, y1, x2, y2 = box
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)

        rasio = w / float(h)
        luas_ratio = (w * h) / float(luas_gambar)

        terlalu_lebar = rasio >= 3.2 and w >= lebar_img * 0.35
        terlalu_gepeng_besar = w >= lebar_img * 0.50 and h <= tinggi_img * 0.16
        terlalu_besar_tipis = luas_ratio >= 0.035 and rasio >= 2.8

        if terlalu_lebar or terlalu_gepeng_besar or terlalu_besar_tipis:
            if img is not None:
                crop = img[max(0, y1):min(tinggi_img, y2), max(0, x1):min(lebar_img, x2)]
                if crop_has_readable_text(crop):
                    hasil.append(box)
                    continue
            continue

        hasil.append(box)

    return hasil


_DEBUG_INDEX_LOCK = threading.Lock()
_DEBUG_INDEX_FILE = "index.jsonl"


def debug_filter_dir():
    """Folder tempat crop yang difilter disimpan (dipakai GUI Debug Filter)."""
    return os.path.join(config.DATA_DIR, "keryx_cache", "debug_filter_sfx")


def _clean_reason(alasan):
    """Nama alasan aman untuk nama file (huruf kecil, tanpa pemisah)."""
    text = re.sub(r"[^a-z0-9]+", "", str(alasan or "sfx").lower())
    return text or "sfx"


def simpan_debug_crop_filter(image_name, crop, box, alasan="sfx", mode=""):
    """Simpan crop yang difilter + catat metadatanya ke ``index.jsonl``.

    Crop disimpan sebagai PNG bernama
    ``<gambar>_<alasan>_<x1>_<y1>_<x2>_<y2>.png`` (format lama tetap sama),
    sedangkan index JSONL menyimpan alasan, mode, ukuran, dan waktunya agar
    GUI Debug Filter bisa menampilkan keterangan lengkap.

    Returns:
        Nama file crop yang disimpan, atau ``None`` bila gagal.  Nama file ini
        dipakai ``sfx_exclude`` agar galeri bisa memetakan crop ke box aslinya.
    """
    debug_dir = debug_filter_dir()
    try:
        os.makedirs(debug_dir, exist_ok=True)
    except Exception:
        return None

    safe_name = sfx_exclude.cache_key(image_name)
    try:
        x1, y1, x2, y2 = [int(v) for v in box]
    except Exception:
        return None

    reason = _clean_reason(alasan)
    # Crop SFX disimpan sebagai WebP (jauh lebih kecil daripada PNG; cukup
    # untuk galeri & pemulihan). Pemulihan memakai nama file, jadi format
    # bebas — selama nama konsisten antara save, exclude JSON, dan galeri.
    filename = f"{safe_name}_{reason}_{x1}_{y1}_{x2}_{y2}.webp"
    path = os.path.join(debug_dir, filename)

    # WebP lossy q=90: jauh lebih kecil daripada PNG/lossless untuk crop
    # galeri, tetap tajam untuk dilihat. Pemulihan tak peduli format.
    try:
        _, encoded = cv2.imencode(
            ".webp", crop, [cv2.IMWRITE_WEBP_QUALITY, int(getattr(config, "FILTER_CROP_WEBP_QUALITY", 90))]
        )
        if encoded is None:
            return None
        with open(path, "wb") as fh:
            fh.write(encoded.tobytes())
    except Exception:
        return None

    try:
        tinggi, lebar = crop.shape[:2]
    except Exception:
        tinggi, lebar = 0, 0

    entry = {
        "file": filename,
        "image": sfx_exclude.image_label(image_name),
        "image_key": safe_name,
        "reason": reason,
        "box": [x1, y1, x2, y2],
        "size": [int(lebar), int(tinggi)],
        "mode": str(mode or getattr(config, "FILTER_SFX_MODE", "") or ""),
        "time": round(time.time(), 3),
    }

    try:
        with _DEBUG_INDEX_LOCK:
            with open(
                os.path.join(debug_dir, _DEBUG_INDEX_FILE), "a", encoding="utf-8"
            ) as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass

    return filename


# ==========================================
# ✦ SFX / ONOMATOPE HELPERS ✦
# ==========================================
# Mode (bahasa Indonesia, konsisten dgn artinya):
#   "ringan" = PALING SEDIKIT dibuang (dialog paling aman). Onomatope <= 4 huruf.
#   "sedang" = seimbang.                                       Onomatope <= 6 huruf.
#   "berat"  = PALING BANYAK dibuang (paling agresif).          Onomatope <= 8 huruf.
# Nama lama (relaxed/balanced/strict) tetap diterima agar settings lama
# tidak error; "strict" lama = paling agresif (= berat), "relaxed" lama =
# paling longgar (= ringan).

_SFX_MODE_PARAMS = {
    # mode_id: (black_thr, edge_thr, white_safe, max_letter_blobs)
    # Semantik: ringan = PALING SEDIKIT dibuang (dialog paling aman),
    #            berat   = PALING BANYAK dibuang (paling agresif).
    #
    # Setelah pemakaian nyata, skala digeser: parameter "berat" yang lama
    # dijadikan "ringan" (itu tingkat yang terasa "cukup"), sedang & berat
    # dibuat JAUH lebih agresif (crop lebih banyak yang difilter).
    #
    # "ringan":  (0.13, 0.09, 0.68, 8)  <- bekas berat lama
    # "sedang":  (0.10, 0.07, 0.72, 13) <- lebih luas, lepas readable/OCR
    # "berat":   (0.07, 0.05, 0.76, 17) <- paling luas, lepas readable/OCR penuh
    "ringan": (0.13, 0.09, 0.68, 8),
    "sedang": (0.10, 0.07, 0.72, 13),
    "berat": (0.07, 0.05, 0.76, 17),
}

# OCR & readable-text berlaku sebagai penyelamat di SEMUA mode (ringan, sedang,
# berat): begitu crop terbaca sebagai blok teks rapi ATAU OCR menemukan kata
# dialog, ia dianggap dialog dan tidak difilter.  Perbedaan antar mode hanya
# pada plafon onomatope (berapa banyak gumpalan huruf yang masih dianggap SFX).

_SFX_MODE_ALIASES = {
    # pemetaan nama lama -> nama baru (semantik agresivitas)
    "relaxed": "ringan", "longgar": "ringan",
    "balanced": "sedang", "seimbang": "sedang",
    "strict": "berat", "ketat": "berat",
}


def sfx_mode_params(mode):
    """Kembalikan (black_thr, edge_thr, white_safe, max_letters) utk sebuah mode."""
    key = str(mode or "ringan").strip().lower()
    key = _SFX_MODE_ALIASES.get(key, key)
    return _SFX_MODE_PARAMS.get(key, _SFX_MODE_PARAMS["ringan"])


_TESSERACT_BIN = shutil.which("tesseract")
# Backend OCR ensemble. "auto" (default) mencoba libtesseract in-process
# (persisten, jauh lebih cepat dari spawn subprocess per pass), lalu jatuh
# ke binary tesseract bila library/data tidak tersedia. Nilai lain:
# "lib" (paksa in-process, None bila gagal) atau "subprocess" (perilaku lama).
_OCR_BACKEND = os.environ.get("KERYX_OCR_BACKEND", "auto").strip().lower()


def _ocr_lib_usable():
    """True bila libtesseract + tessdata eng bisa dipakai in-process."""
    try:
        return _get_ocr_api() is not None
    except Exception:
        return False


def _ocr_tesseract_available():
    """True bila OCR bisa dijalankan (lib in-process atau binary)."""
    if _OCR_BACKEND == "subprocess":
        return bool(_TESSERACT_BIN)
    if _ocr_lib_usable():
        return True
    return bool(_TESSERACT_BIN)


# ---------------------------------------------------------------------------
# Backend libtesseract in-process (persisten per thread)
# ---------------------------------------------------------------------------
# Memanggil `tesseract` sebagai subprocess untuk setiap pass (4x per crop)
# menghabiskan ~150 ms/pass untuk spawn + load eng.traineddata, padahal
# komputasi OCR-nya hanya puluhan ms.  Instance TessBaseAPI yang dipakai
# ulang (satu per thread; API C-nya tidak thread-safe) memangkas biaya itu
# sambil menghasilkan TSV yang identik dengan jalur subprocess.
_OCR_LIB_API = None
_OCR_LIB_FAILED = False
_OCR_LIB_INIT_DONE = False
_OCR_LIB_FUNCS = None
_OCR_LIB_INIT_LOCK = threading.Lock()
_OCR_LIB_CALL_LOCK = threading.Lock()
_CTYPES_VOIDP = ctypes.c_void_p


def _load_libtesseract():
    """Muat libtesseract + binding ctypes minimal; None bila tidak ada.

    Harus dipanggil dengan ``_OCR_LIB_INIT_LOCK`` sudah dipegang (dipakai
    dari ``_get_ocr_api``), atau dari ``_ocr_lib_usable`` yang memegangnya.
    """
    global _OCR_LIB_INIT_DONE, _OCR_LIB_FUNCS
    if _OCR_LIB_INIT_DONE:
        return _OCR_LIB_FUNCS
    _OCR_LIB_INIT_DONE = True
    try:
        try:
            lib = ctypes.CDLL("libtesseract.so.5")
        except OSError:
            lib = ctypes.CDLL("libtesseract.so")

        lib.TessBaseAPICreate.restype = ctypes.c_void_p
        lib.TessBaseAPIInit3.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p
        ]
        lib.TessBaseAPIInit3.restype = ctypes.c_int
        lib.TessBaseAPIDelete.argtypes = [ctypes.c_void_p]
        lib.TessBaseAPISetPageSegMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.TessBaseAPISetImage.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.TessBaseAPIRecognize.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.TessBaseAPIRecognize.restype = ctypes.c_int
        lib.TessBaseAPIGetTsvText.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.TessBaseAPIGetTsvText.restype = ctypes.c_void_p
        lib.TessDeleteText.argtypes = [ctypes.c_void_p]
        lib.TessBaseAPISetVariable.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p
        ]
        _OCR_LIB_FUNCS = lib
    except Exception:
        _OCR_LIB_FUNCS = None
    return _OCR_LIB_FUNCS


def _get_ocr_api():
    """Ambil (atau buat) satu TessBaseAPI global; None bila gagal.

    API C tesseract tidak thread-safe, jadi satu instance dipakai bersama
    dan aksesnya diserialisasi dengan ``_OCR_LIB_CALL_LOCK``.  Membagi satu
    instance memastikan ``eng.traineddata`` hanya dimuat sekali per proses
    (bukan per thread).
    """
    global _OCR_LIB_API, _OCR_LIB_FAILED
    if _OCR_LIB_API:
        return _OCR_LIB_API
    if _OCR_LIB_FAILED:
        return None
    with _OCR_LIB_INIT_LOCK:
        if _OCR_LIB_API:
            return _OCR_LIB_API
        if _OCR_LIB_FAILED:
            return None
        lib = _load_libtesseract()
        if lib is None:
            _OCR_LIB_FAILED = True
            return None
        try:
            api = lib.TessBaseAPICreate()
            rc = lib.TessBaseAPIInit3(api, None, b"eng")
            if rc != 0:
                lib.TessBaseAPIDelete(api)
                _OCR_LIB_FAILED = True
                return None
            # Jangan biarkan tesseract menulis "Estimating resolution" ke stderr.
            lib.TessBaseAPISetVariable(api, b"debug_file", b"/dev/null")
            _OCR_LIB_API = api
            return api
        except Exception:
            _OCR_LIB_FAILED = True
            return None


def _ocr_tsv_inprocess(gray, psm):
    """Satu pass TSV via TessBaseAPI persisten. None bila gagal."""
    lib = _OCR_LIB_FUNCS
    api = _get_ocr_api()
    if lib is None or api is None or gray is None or gray.size == 0:
        return None
    try:
        g = np.ascontiguousarray(gray)
        h, w = g.shape[:2]
        with _OCR_LIB_CALL_LOCK:
            lib.TessBaseAPISetPageSegMode(api, int(psm))
            lib.TessBaseAPISetImage(
                api, g.ctypes.data_as(_CTYPES_VOIDP), int(w), int(h), 1, int(w),
            )
            rc = lib.TessBaseAPIRecognize(api, None)
            if rc != 0:
                return None
            ptr = lib.TessBaseAPIGetTsvText(api, 0)
            if not ptr:
                return None
            try:
                return ctypes.string_at(ptr).decode("utf-8", "ignore")
            finally:
                lib.TessDeleteText(ptr)
    except Exception:
        return None

_DIALOG_WORDS = {
    "I", "I'M", "IM", "A", "AN", "AS", "AT", "AND", "OR", "BUT", "THE", "BY",
    "BE", "IS", "ARE", "WAS", "WERE", "OF", "ON", "IN", "TO", "SO", "IF", "IT",
    "MY", "ME", "NO", "NOT", "HE", "SHE", "HIS", "HER", "YOU", "YES", "ALL",
    "CAN", "FOR", "GET", "HAD", "HAS", "HOW", "WHAT", "WHY", "WHO", "THIS",
    "THAT", "THAT'S", "THATS", "WITH", "FROM", "HAVE", "WILL", "JUST", "LIKE",
    "THEN", "THAN", "THEM", "THEY", "THERE", "HERE", "WHEN", "WHERE", "WHILE",
    "BECAUSE", "THOUGH", "THINK", "KNOW", "WANT", "DON'T", "DONT", "CAN'T",
    "CANT", "WE", "US", "OUR", "OUT", "UP", "DO", "DID", "GO", "GOT", "SEE",
    "WAIT",
}

# Kata yang artinya sama / dipahami di bahasa Indonesia sehingga tidak perlu
# diterjemahkan (hemat API).  Crop yang OCR-nya HANYA berisi kata-kata ini
# dianggap kandidat SFX -> dibuang dari proses terjemahan dan masuk galeri
# Debug Filter (bisa dipulihkan bila sebenarnya perlu).
# CATATAN: kata seperti SURE / NO / SO / WELL / YES / NOPE dianggap DIALOG
# dan TIDAK disertakan di sini (jangan difilter).
_SKIP_TRANSLATE_WORDS = {
    "OK", "OKAY", "YEAH", "YEP", "NAH", "HI", "HEY",
    "MM", "HM", "AH", "OH", "EH", "HMM", "HEH", "MMM", "HUH",
}

# Pola onomatope murni yang eksplisit. TIDAK memakai plafon panjang
# ("[A-Z]{1,3}") karena plafon itu ikut menelan kata dialog pendek seperti
# BUT / THE / AND / YOU / YES / MOM / NOT.
_ONO_WORDS = {
    "AH", "AHH", "AAH", "AAA", "AAAH", "AHHH", "AHA", "AHAM",
    "EH", "EHH", "EEH", "EEH", "HMM", "HMMM", "HM", "HMPH", "MMM", "MM",
    "OH", "OHH", "OHO", "OOH", "OOHH",
    "UH", "UHH", "UUH", "UGH", "UGHH", "UGH",
    "HA", "HAA", "HAAH", "HAHA", "HAHAHA", "HAH", "HYA", "HYAH",
    "GAH", "GAHH", "GAAH", "GEH", "GUEH", "GUH", "GRR", "GRRR", "GRAH",
    "PUH", "PFF", "PFFT", "CHA", "CHAH", "SHH", "SHHH", "PSH", "PSST",
    "HM", "HMM", "HMPH", "AHEM", "BAM", "BANG", "CRASH", "BANG",
    "WAA", "WAAH", "WAH", "WAHH", "HUH", "HUH", "HO", "HOO", "HOH",
    "TCH", "TCHH", "TSK", "TSK", "NGH", "NGHH", "NGGH", "URGH", "ARGH",
    "KYA", "KYAA", "KYAAH", "GYA", "GYAA", "GYAAH",
    # Onomatope umum (efek suara) yang sebelumnya lolos via aturan len>=2.
    "GAS", "BOOM", "KABOOM", "SLAM", "BAM", "POW", "POP", "WHAM", "SPLAT",
    "ZOOM", "VROOM", "GULP", "SQUEAK", "SWISH", "WHIZ", "BUMP", "THUD",
    "PLOP", "GLUG", "CLANG", "DING", "RING", "CLICK", "TICK", "TOK", "KRAK",
    "SKREECH", "BZZZ", "RRR", "PUFF", "HUFF", "SIGH", "GROAN", "KNOCK",
    "SNIFF", "SOB", "YAWN", "CLAP",
}


def count_letter_blobs(crop):
    """Hitung jumlah gumpalan huruf kecil (algoritma sama dgn crop_has_readable_text)."""
    if crop is None or getattr(crop, "size", 0) == 0:
        return 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = gray.shape[:2]
    if h < 12 or w < 12:
        return 0
    if max(h, w) < 240:
        gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12
    )
    H, W = bw.shape[:2]
    total, _labels, stats, _c = cv2.connectedComponentsWithStats(bw, connectivity=8)
    count = 0
    for i in range(1, total):
        x, y, cw, ch, area = stats[i]
        if area < 8 or area > W * H * 0.02:
            continue
        if ch < 5 or ch > H * 0.35:
            continue
        if cw < 2 or cw > ch * 4.5:
            continue
        if cw > W * 0.20:
            continue
        if x <= 1 or y <= 1 or x + cw >= W - 1 or y + ch >= H - 1:
            continue
        fill = area / float(cw * ch)
        if fill < 0.06 or fill > 0.95:
            continue
        count += 1
    return count


def ocr_looks_like_dialog(crop):
    """OCR crop via binary tesseract; True bila ada kata dialog/bermakna.

    Bila tesseract tidak tersedia, kembalikan None (sinyal "tidak diketahui")
    agar pemanggil jatuh ke heuristik biasa.
    """
    if not _TESSERACT_BIN or crop is None or getattr(crop, "size", 0) == 0:
        return None
    try:
        img = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        fd, tmp = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        cv2.imwrite(tmp, gray)
        out = subprocess.run(
            [_TESSERACT_BIN, tmp, "stdout", "--psm", "6"],
            capture_output=True, text=True, timeout=10
        )
        os.remove(tmp)
        raw = " ".join(out.stdout.split())
        raw = re.sub(r"[^A-Za-z' ]", "", raw).upper()
        if not raw:
            return False
        words = raw.split()
        # Kumpulkan status: ada kata dialog nyata? semua kata cuma skip/onomatope?
        ada_dialog = False
        semua_skip = True
        for w in words:
            if w in _DIALOG_WORDS:
                ada_dialog = True
                continue
            if w in _SKIP_TRANSLATE_WORDS:
                continue  # kata yang tak perlu diterjemah -> kandidat filter
            if w in _ONO_WORDS:
                continue  # onomatope murni
            # Kata asli yang bukan onomatope -> dialog.
            if len(w) >= 2:
                ada_dialog = True
                continue
            # Kata 1 huruf tak dikenal -> jangan pastikan skip.
            semua_skip = False
        if ada_dialog:
            return True
        if semua_skip:
            # Hanya onomatope / kata skip ("OK", "AH", "HMM", ...) -> kandidat filter.
            return "skip"
        # Tanpa kata bermakna yang jelas.
        return False
    except Exception:
        return None


# Di atas ini dianggap blok kalimat penuh (caption/narasi), bukan onomatope.
_MAX_ONO_BLOBS_CEILING = 24

# Variasi kontraksi umum yang huruf apostrofnya hilang/tidak ikut terbaca.
_NON_WORD_HINT_WORDS = {
    "ILL", "IVE", "IM", "ID", "ITS", "THATS", "WHATS", "WHOS", "HES",
    "SHES", "WERE", "YOURE", "DONT", "CANT", "DIDNT", "ISNT", "ARENT", "WONT",
}

# Ensemble ringan OCR: beberapa skala & psm supaya huruf tebal/ber-outline
# terbaca konsisten (mis. "HAA" yang di satu pass terbaca "(ncAl").
_OCR_ENSEMBLE_PASSES = ((3, 6), (3, 11), (4, 11), (4, 6))
_OCR_CONF_ONO = 40.0
_OCR_CONF_DIALOG_LONG = 78.0
_OCR_CONF_DIALOG_READABLE = 50.0
_OCR_CONF_DIALOG_SHORT = 88.0
_OCR_CONF_DIALOG_SHORT_STRONG = 70.0
_OCR_CONF_STRONG = 60.0


def _ocr_parse_tsv(out, scale, psm):
    """Parse output TSV tesseract -> daftar token {norm, conf, scale, psm}."""
    tokens = []
    for line in out.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        raw = parts[11].strip()
        if not raw or not any(ch.isalpha() for ch in raw):
            continue
        try:
            conf = float(parts[10])
        except Exception:
            conf = 0.0
        norm = raw.upper().replace("\u2019", "'")
        norm = re.sub(r"[^A-Z']", "", norm).strip("'")
        if not norm:
            continue
        tokens.append({"norm": norm, "conf": conf, "scale": scale, "psm": psm})
    return tokens


def _ocr_gray_resized(crop, scale):
    """Resize + grayscale satu kali (dipakai semua pass untuk crop ini)."""
    img = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _ocr_pass_tokens(crop, scale, psm, gray=None):
    """Satu pass OCR -> token huruf (dinormalisasi) + konfidens.

    ``gray`` opsional: hasil ``_ocr_gray_resized(crop, scale)`` yang bisa
    dipakai ulang antar pass pada skala yang sama (ensemble memakai tiap
    skala 2x dengan PSM berbeda).

    Memakai libtesseract in-process (persisten) bila tersedia; bila tidak,
    subprocess ``tesseract`` seperti sebelumnya.  Hasil TSV kedua jalur
    diuji identik.
    """
    if crop is None or getattr(crop, "size", 0) == 0:
        return None
    if gray is None:
        gray = _ocr_gray_resized(crop, scale)
    if _OCR_BACKEND != "subprocess" and _ocr_lib_usable():
        try:
            out = _ocr_tsv_inprocess(gray, psm)
            if out is not None:
                return _ocr_parse_tsv(out, scale, psm)
        except Exception:
            pass
        if _OCR_BACKEND == "lib":
            return None
    if not _TESSERACT_BIN:
        return None
    try:
        fd, tmp = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            cv2.imwrite(tmp, gray)
            out = subprocess.run(
                [_TESSERACT_BIN, tmp, "stdout", "--psm", str(psm), "tsv"],
                capture_output=True, text=True, timeout=10,
            ).stdout
        finally:
            try:
                os.remove(tmp)
            except Exception:
                pass
    except Exception:
        return None
    return _ocr_parse_tsv(out, scale, psm)


def _ocr_group_tokens(tokens):
    grouped = {}
    for tok in tokens:
        grouped.setdefault(tok["norm"], []).append(tok)
    return grouped


def _ocr_word_credible(obs, is_ono, readable):
    """Kredibilitas satu kata dari konsensus antar-pass OCR.

    Kata pendek (<=2 huruf) seperti IF/IN mudah muncul dari salah baca tanda
    baca ("AAH!!" -> "AAH If"), jadi butuh confidence/konsensus lebih tinggi.
    """
    word = obs[0]["norm"]
    max_conf = max(t["conf"] for t in obs)
    strong_passes = sum(1 for t in obs if t["conf"] >= _OCR_CONF_STRONG)
    if is_ono:
        return max_conf >= _OCR_CONF_ONO
    if len(word) <= 2:
        return (
            max_conf >= _OCR_CONF_DIALOG_SHORT
            or (strong_passes >= 3 and max_conf >= _OCR_CONF_DIALOG_SHORT_STRONG)
        )
    if word in _DIALOG_WORDS:
        # Kata dialog baku yang muncul konsisten di >=2 pass walau hurufnya
        # tebal/ber-outline (mis. "WAIT!!" conf 46 di psm6), atau terbaca
        # sangat yakin di >=1 pass (mis. "WHO'S" conf 82) -> dialog.
        if len(obs) >= 2 and max_conf >= 45.0:
            return True
        if strong_passes >= 1 and max_conf >= _OCR_CONF_DIALOG_LONG:
            return True
    if readable:
        return max_conf >= _OCR_CONF_DIALOG_READABLE
    return max_conf >= _OCR_CONF_DIALOG_LONG and strong_passes >= 2


def _classify_ocr_tokens(tokens, readable):
    """Pisahkan token OCR menjadi (dialog_hits, ono_hits, unknown_hits)."""
    dialog_hits = []
    ono_hits = []
    unknown_hits = []
    for word, obs in _ocr_group_tokens(tokens).items():
        best = max(obs, key=lambda t: t["conf"])
        if word in _ONO_WORDS:
            if _ocr_word_credible(obs, True, readable):
                ono_hits.append(best)
            else:
                unknown_hits.append(best)
        elif word in _DIALOG_WORDS or word in _NON_WORD_HINT_WORDS:
            if _ocr_word_credible(obs, False, readable):
                dialog_hits.append(best)
            else:
                unknown_hits.append(best)
        elif len(word) >= 3:
            # Kata di luar daftar: harus lolos aturan konsensus penuh (bukan
            # sekadar "readable"), supaya salah baca seperti "EWSEU"/"NCAL"
            # tidak lolos sebagai dialog.
            if _ocr_word_credible(obs, False, False):
                dialog_hits.append(best)
            else:
                unknown_hits.append(best)
        else:
            unknown_hits.append(best)
    dialog_hits.sort(key=lambda t: -t["conf"])
    ono_hits.sort(key=lambda t: -t["conf"])
    return dialog_hits, ono_hits, unknown_hits


def _sfx_ink_stats(crop):
    """Rasio tinta gelap & komponen besar untuk fallback tanpa kata OCR.

    SFX artwork/kana besar punya tinta gelap padat; blok dialog Inggris nyaris
    selalu menghasilkan kata OCR, jadi heuristik ini hanya dipakai saat OCR
    tidak menemukan kata apa pun.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12
    )
    dark_ratio = float((gray < 100).sum()) / float(max(1, gray.size))
    total, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        bw, connectivity=8
    )
    big = 0
    ink_area = 0
    for i in range(1, total):
        x, y, cw, ch, area = stats[i]
        if area < 12:
            continue
        ink_area += area
        if (
            ch >= max(12, h * 0.12)
            or cw >= max(12, w * 0.18)
            or area >= h * w * 0.015
        ):
            big += 1
    return {
        "dark_ratio": dark_ratio,
        "ink_ratio": ink_area / float(max(1, h * w)),
        "big_components": big,
    }


def is_sfx_box(crop, mode):
    """True bila crop dianggap SFX/onomatope yang layak dibuang.

    Aturan:
      1. Blok teks panjang (gumpalan > plafon) -> dialog, tidak difilter.
      2. OCR ensemble 4 pass (3x/4x, psm 6/11):
         - ada kata dialog kredibel -> dialog (tidak difilter);
         - hanya onomatope/skip kredibel ("HAA", "AAH", "AH", "HUH", "HM",
           "OK", ...) -> filter.
      3. OCR tidak menemukan kata -> fallback tinta (artwork/kana padat =
         filter) lalu plafon blob per mode (ringan 8 / sedang 13 / berat 17).
      4. Tanpa tesseract -> heuristik lama (blob + readable-text).

    ``blobs == 0`` tidak lagi otomatis dianggap "bukan SFX": pada crop teks
    ketat (mis. "HAA") huruf besar bisa tertolak ambang 2% luas crop, padahal
    OCR mampu membacanya.
    """
    if crop is None or getattr(crop, "size", 0) == 0:
        return False

    mode = str(mode or "ringan").strip().lower()
    mode = _SFX_MODE_ALIASES.get(mode, mode)

    _black, _edge, _white, max_letters = sfx_mode_params(mode)
    blobs = count_letter_blobs(crop)

    # 1) Gumpalan huruf TERLALU BANYAK = kalimat/caption -> dialog.
    if blobs > _MAX_ONO_BLOBS_CEILING:
        return False

    readable = crop_has_readable_text(crop)

    if _ocr_tesseract_available():
        tokens = []
        had_pass = False
        gray_by_scale = {}
        for scale, psm in _OCR_ENSEMBLE_PASSES:
            gray = gray_by_scale.get(scale)
            if gray is None:
                gray = _ocr_gray_resized(crop, scale)
                gray_by_scale[scale] = gray
            pass_tokens = _ocr_pass_tokens(crop, scale, psm, gray=gray)
            if pass_tokens is None:
                continue
            had_pass = True
            tokens.extend(pass_tokens)
            dialog_hits, _ono_hits, _unknown = _classify_ocr_tokens(tokens, readable)
            # Kata dialog kredibel sudah cukup -> aman, tidak perlu pass lain.
            if dialog_hits:
                return False
        if had_pass:
            dialog_hits, ono_hits, _unknown = _classify_ocr_tokens(tokens, readable)
            if dialog_hits:
                return False
            if ono_hits:
                return True
            # OCR tidak menemukan kata: pakai heuristik tinta/blob.
            ink = _sfx_ink_stats(crop)
            if ink["dark_ratio"] >= 0.12 or (
                ink["big_components"] >= 2 and ink["ink_ratio"] >= 0.045
            ):
                return True
            if blobs == 0 and ink["ink_ratio"] < 0.02:
                return False
            if blobs <= max_letters and not readable:
                return True
            return False

    # Tesseract tidak tersedia/gagal: perilaku lama sebagai fallback.
    if blobs == 0:
        return False
    if readable:
        return False
    if blobs <= max_letters:
        return True
    return False


def buang_kotak_sfx_dan_gambar(img, boxes, image_name="image"):
    if not config.FILTER_SFX_AKTIF:
        return boxes

    mode = getattr(config, "FILTER_SFX_MODE", "ringan")
    mode = str(mode or "ringan").strip().lower()
    mode = _SFX_MODE_ALIASES.get(mode, mode)
    hasil = []

    def _drop_or_restore(box, crop, alasan):
        """Catat kandidat; buang bila belum dipulihkan pengguna."""
        if sfx_exclude.decision(image_name, box) == "restored":
            return False
        crop_name = simpan_debug_crop_filter(
            image_name=image_name,
            crop=crop,
            box=box,
            alasan=alasan,
            mode=mode,
        )
        sfx_exclude.register(image_name, box, crop_name, alasan)
        return sfx_exclude.is_excluded(image_name, box)

    tinggi_img, lebar_img = img.shape[:2]
    luas_img = max(1, tinggi_img * lebar_img)

    _black_thr, _edge_thr, _white_safe, _max_letters = sfx_mode_params(mode)
    black_thr, edge_thr, white_safe = _black_thr, _edge_thr, _white_safe

    # Legacy detector tidak menyimpan hints teks; crop filter dibuat semirip
    # mungkin dengan crop vision (padding + hindari tetangga + masking + skala).
    semua_box = [[int(v) for v in b] for b in boxes]
    crop_pads = pad_crop_dari_teks(
        [{"box": b, "hints": []} for b in semua_box],
        config.PAD_X_RATIO,
        config.PAD_Y_RATIO,
        min_pad=config.MIN_PAD,
    )

    for box_idx, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        luas_ratio = (w * h) / float(luas_img)
        rasio = w / float(h)

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        pad_x, pad_y = crop_pads[box_idx]
        # Filter SFX menilai crop yang sama dengan yang dikirim ke API vision;
        # heuristik gambar di bawah tetap memakai crop kotak balon mentah.
        vision_crop = buat_crop_seperti_vision(
            img, [x1, y1, x2, y2], [], semua_box, pad_x, pad_y
        )
        if vision_crop is not None and vision_crop.size == 0:
            vision_crop = None

        # Onomatope pendek / SFX kecil: difilter bila terbukti bukan dialog.
        if is_sfx_box(vision_crop, mode):
            if _drop_or_restore(box, vision_crop, "onomatope"):
                continue
            hasil.append(box)
            continue

        # Dialog terbaca -> simpan (tidak pernah dibuang).  Berlaku di SEMUA
        # mode; OCR/readable-text jadi penyelamat agar dialog tidak ke-filter.
        if crop_has_readable_text(crop):
            hasil.append(box)
            continue

        box_kecil = (
            w < lebar_img * 0.18
            and h < tinggi_img * 0.18
            and luas_ratio < 0.020
        )

        if box_kecil:
            hasil.append(box)
            continue

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        _, black_mask = cv2.threshold(gray, 79, 255, cv2.THRESH_BINARY_INV)
        black_ratio = float(cv2.countNonZero(black_mask) / float(gray.size))

        _, white_mask = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)
        white_ratio = float(cv2.countNonZero(white_mask) / float(gray.size))

        edges = cv2.Canny(gray, 80, 160)
        edge_ratio = float(cv2.countNonZero(edges) / float(gray.size))

        if white_ratio >= white_safe:
            hasil.append(box)
            continue

        sfx_atau_gambar = (
            luas_ratio > 0.018
            and black_ratio > black_thr
            and edge_ratio > edge_thr
        )
        gepeng_mencurigakan = (
            rasio > 2.2
            and w > lebar_img * 0.30
            and edge_ratio > max(0.07, edge_thr - 0.03)
            and white_ratio < white_safe
        )
        gambar_besar_mencurigakan = (
            luas_ratio > 0.045
            and white_ratio < 0.55
            and edge_ratio > 0.075
        )

        if sfx_atau_gambar or gepeng_mencurigakan or gambar_besar_mencurigakan:
            if _drop_or_restore(box, crop, "gambar"):
                continue
            hasil.append(box)
            continue

        hasil.append(box)

    return hasil


# ==========================================
# ✦ CROP & MASK ✦
# ==========================================

# Sisa ruang minimal antar-crop ketika dua balon bertumpuk/diagonal.
_EDGE_MARGIN = 6

# Margin kecil di sekitar kotak teks saat crop diambil dari teks, bukan balon.
# Cukup untuk menampung tepi huruf yang terpotong 1-2 px, tidak cukup untuk
# menyentuh teks balon sebelah.
_CROP_TEKS_MARGIN = 3


def kotak_crop_dari_hints(hints, lebar_img, tinggi_img, margin=_CROP_TEKS_MARGIN):
    """Kotak crop = gabungan kotak TEKS unit ini, bukan kotak balonnya.

    Crop berbasis balon selalu memuat teks balon tetangga begitu dua balon
    bertumpuk -- padding tidak bisa memperbaikinya karena kotak dasarnya
    memang balon. Kotak teks hanya memuat huruf milik unit ini, sehingga
    yang dibaca model sama dengan area yang nanti dihapus/diganti.
    """
    x1 = min(int(h[0]) for h in hints) - margin
    y1 = min(int(h[1]) for h in hints) - margin
    x2 = max(int(h[2]) for h in hints) + margin
    y2 = max(int(h[3]) for h in hints) + margin
    return (
        max(0, x1),
        max(0, y1),
        min(lebar_img, x2),
        min(tinggi_img, y2),
    )


def pad_crop_dari_teks(units, pad_x_ratio, pad_y_ratio, min_pad=4, cap_ratio=0.08):
    """Hitung (pad_x, pad_y) per unit dari UKURAN TEKS, bukan kotak balon.

    Balon kecil berisi "ah!" tidak boleh mendapat padding sebesar balon
    yang berisi kalimat panjang: padding berbasis kotak balon membuat crop
    menyerobot teks balon tetangga.  Padding berbasis ``hints`` (kotak teks
    hasil deteksi) mengikuti isi yang sebenarnya.

    ``hints`` kosong -> fallback ke kotak balon seperti perilaku lama.
    Batas keras ``cap_ratio`` (8%) mencegah crop melar walau teks panjang.
    """
    hasil = []
    for unit in units or []:
        box = [int(v) for v in unit.get("box", [0, 0, 0, 0])]
        bw = max(1, box[2] - box[0])
        bh = max(1, box[3] - box[1])
        cap = max(2, int(cap_ratio * min(bw, bh)))

        hints = unit.get("hints") or []
        if hints:
            tw = max(1, max(int(h[2]) for h in hints) - min(int(h[0]) for h in hints))
            th = max(1, max(int(h[3]) for h in hints) - min(int(h[1]) for h in hints))
            px = max(min_pad, int(tw * pad_x_ratio))
            py = max(min_pad, int(th * pad_y_ratio))
        else:
            px = max(min_pad, int(bw * pad_x_ratio * 0.5))
            py = max(min_pad, int(bh * pad_y_ratio * 0.5))

        hasil.append((min(cap, px), min(cap, py)))
    return hasil


def buat_crop_lega_tapi_tidak_nyamber(box, semua_box, lebar_img, tinggi_img, pad_x, pad_y):
    """Perluas crop dengan padding, tetapi jangan menyerobot box tetangga.

    Padding boleh memakai ruang kosong di sekitar box.  Kalau ruang itu ternyata
    berisi box lain, sisi crop yang menghadap tetangga ditarik kembali sampai
    berhenti ``_EDGE_MARGIN`` px sebelum tetangga, dan tidak pernah lebih sempit
    dari box itu sendiri.

    Pemeriksaan dilakukan pada **crop yang sudah dipadding**, bukan pada box
    mentah: dua balon yang terpisah 10-15 px sering tidak beririsan sama sekali,
    tetapi padding 20 px tetap akan menyentuh teks balon sebelah.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    crop_x1 = max(0, x1 - pad_x)
    crop_y1 = max(0, y1 - pad_y)
    crop_x2 = min(lebar_img, x2 + pad_x)
    crop_y2 = min(tinggi_img, y2 + pad_y)

    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    batas = float(getattr(config, "OVERLAP_BATAS_CROP", 0.35) or 0.0)
    margin = max(1, int(_EDGE_MARGIN))

    for other in semua_box:
        if other == box:
            continue
        try:
            ox1, oy1, ox2, oy2 = [int(v) for v in other]
        except (TypeError, ValueError):
            continue
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        if (ox1, oy1, ox2, oy2) == (x1, y1, x2, y2):
            continue
        other_w = max(1, ox2 - ox1)
        other_h = max(1, oy2 - oy1)

        # Tetangga di kiri/kanan: batasi sisi horizontal crop hanya bila
        # irisan vertikal cukup besar (bukan sekadar sudut diagonal).
        overlap_y = _overlap_1d(y1, y2, oy1, oy2) / float(min(box_h, other_h))
        if overlap_y >= batas:
            if ox1 >= x2:  # tetangga di kanan
                if crop_x2 > ox1 - margin:
                    crop_x2 = max(x2, ox1 - margin)
            elif ox2 <= x1:  # tetangga di kiri
                if crop_x1 < ox2 + margin:
                    crop_x1 = min(x1, ox2 + margin)

        # Tetangga di atas/bawah: batasi sisi vertikal crop bila irisan
        # horizontal cukup besar.
        overlap_x = _overlap_1d(x1, x2, ox1, ox2) / float(min(box_w, other_w))
        if overlap_x >= batas:
            if oy1 >= y2:  # tetangga di bawah
                if crop_y2 > oy1 - margin:
                    crop_y2 = max(y2, oy1 - margin)
            elif oy2 <= y1:  # tetangga di atas
                if crop_y1 < oy2 + margin:
                    crop_y1 = min(y1, oy2 + margin)

    # Jaga agar pembatasan tidak membuat crop lebih sempit dari box sendiri.
    crop_x1 = max(0, min(crop_x1, x1))
    crop_y1 = max(0, min(crop_y1, y1))
    crop_x2 = min(lebar_img, max(crop_x2, x2))
    crop_y2 = min(tinggi_img, max(crop_y2, y2))

    return int(crop_x1), int(crop_y1), int(crop_x2), int(crop_y2)


def mask_luar_box_utama(potongan, crop_x1, crop_y1, x1, y1, x2, y2):
    if not config.MASK_AREA_LUAR_BOX:
        return potongan

    local_x1 = x1 - crop_x1
    local_y1 = y1 - crop_y1
    local_x2 = x2 - crop_x1
    local_y2 = y2 - crop_y1

    mask_x1 = max(0, local_x1 - config.MASK_MARGIN)
    mask_y1 = max(0, local_y1 - config.MASK_MARGIN)
    mask_x2 = min(potongan.shape[1], local_x2 + config.MASK_MARGIN)
    mask_y2 = min(potongan.shape[0], local_y2 + config.MASK_MARGIN)

    potongan_masked = 255 * np.ones_like(potongan)
    potongan_masked[mask_y1:mask_y2, mask_x1:mask_x2] = potongan[mask_y1:mask_y2, mask_x1:mask_x2]

    return potongan_masked


def buat_crop_seperti_vision(img, box, unit_hints, semua_box, pad_x, pad_y):
    """Potong crop yang sama persis dengan yang dikirim ke API vision.

    Ada hints -> kotak teks (margin 3 px). Tanpa hints -> padding + hindari
    box tetangga + masking luar box utama. Lalu diskalakan
    ``SKALA_POTONGAN_MOSAIK`` dengan LANCZOS seperti crop vision.

    Dipakai oleh filter SFX supaya penilaian filter melihat citra yang sama
    dengan model vision, bukan kotak balon mentah yang bisa memuat teks
    tetangga atau terlalu longgar.
    """
    tinggi_img, lebar_img = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    hints = [[int(v) for v in h] for h in (unit_hints or [])]
    crop_dari_teks = bool(hints)
    if crop_dari_teks:
        crop_x1, crop_y1, crop_x2, crop_y2 = kotak_crop_dari_hints(
            hints, lebar_img, tinggi_img
        )
    else:
        crop_x1, crop_y1, crop_x2, crop_y2 = buat_crop_lega_tapi_tidak_nyamber(
            [x1, y1, x2, y2], semua_box, lebar_img, tinggi_img, pad_x, pad_y
        )

    crop = img[crop_y1:crop_y2, crop_x1:crop_x2].copy()
    if crop.size == 0:
        return crop
    if not crop_dari_teks:
        crop = mask_luar_box_utama(crop, crop_x1, crop_y1, x1, y1, x2, y2)
    skala = float(getattr(config, "SKALA_POTONGAN_MOSAIK", 1) or 1)
    if skala != 1:
        crop = cv2.resize(
            crop,
            None,
            fx=skala,
            fy=skala,
            interpolation=cv2.INTER_LANCZOS4,
        )
    return crop



# ==========================================
# ✦ BUBBLE SHAPE DETECTION ✦
# ==========================================

def detect_bubble_shape(image_pil: Image.Image, x1: int, y1: int, x2: int, y2: int,
                        mask=None) -> str:
    """Deteksi oval/rect dari kontur interior bubble (bukan dari kecerahan sudut).

    Bubble yang benar-benar oval punya kontur interior yang mengisi ~78% dari
    bounding box-nya (π/4); kotak/rounded-rect mengisi ≥ 88%. Ambang kecerahan
    absolut (cara lama, 220) sudah tidak dipakai lagi karena kertas manga dan
    screentone bernilai 180-215 sehingga semua bubble dianggap "gelap".

    Returns:
        "oval"  — bubble bulat/oval
        "rect"  — kotak narasi / kotak pikiran
    """
    # A segmentation mask is a much stronger shape cue than brightness
    # thresholding.  The mask passed here is already cropped to this box.
    if mask is not None:
        try:
            local = np.asarray(mask)
            if local.ndim == 3:
                local = local[:, :, 0]
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            if local.shape[:2] == (bh, bw):
                binary = (local > 0).astype(np.uint8) * 255
                contours, _ = cv2.findContours(
                    binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if contours:
                    contour = max(contours, key=cv2.contourArea)
                    area = float(cv2.contourArea(contour))
                    _mx, _my, cw, ch = cv2.boundingRect(contour)
                    bbox_area = float(max(1, cw * ch))
                    if area >= bbox_area * 0.25:
                        return "oval" if (area / bbox_area) < 0.88 else "rect"
        except Exception:
            pass

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    if bw <= 12 or bh <= 12:
        return "rect"

    region = image_pil.crop((
        max(0, x1), max(0, y1),
        min(image_pil.width, x2), min(image_pil.height, y2),
    ))
    if region.width <= 12 or region.height <= 12:
        return "rect"

    gray = cv2.cvtColor(np.asarray(region.convert("RGB")), cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    crop_area = float(gray.shape[0] * gray.shape[1])
    kernel = np.ones((5, 5), dtype=np.uint8)

    best_ratio = None
    best_area = -1.0
    for polarity in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        _, binary = cv2.threshold(gray, 0, 255, polarity + cv2.THRESH_OTSU)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area < crop_area * 0.25 or area <= best_area:
            continue
        _bx, _by, cw, ch = cv2.boundingRect(contour)
        bbox_area = float(max(1, cw * ch))
        if bbox_area < crop_area * 0.50:
            continue
        best_area = area
        best_ratio = area / bbox_area

    if best_ratio is None:
        return "rect"
    return "oval" if best_ratio < 0.88 else "rect"


# ==========================================
# ✦ LIGHTWEIGHT LOCAL BALLOON MASKS ✦
# ==========================================

def _local_hint_mask(box, hints):
    """Union of text-hint rectangles, local to ``box``."""
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = max(1, y2 - y1), max(1, x2 - x1)
    mask = np.zeros((h, w), np.uint8)
    for hb in hints or []:
        try:
            hx1, hy1, hx2, hy2 = [int(v) for v in hb]
        except (TypeError, ValueError):
            continue
        hx1, hy1 = max(0, hx1 - x1), max(0, hy1 - y1)
        hx2, hy2 = min(w, hx2 - x1), min(h, hy2 - y1)
        if hx2 > hx1 and hy2 > hy1:
            mask[hy1:hy2, hx1:hx2] = 255
    return mask


def _flood_paper_pocket(gray, box, hints):
    """Paper region connected to the text hint inside one balloon crop.

    Adaptive threshold turns ink (letters + balloon outline) into walls, then
    the connected paper component seeded from a ring around the text hint is
    filled.  This is the light, model-free stand-in for a segmentation mask.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(gray.shape[1], x2), min(gray.shape[0], y2)
    h, w = y2 - y1, x2 - x1
    if h < 12 or w < 12:
        return None
    crop = gray[y1:y2, x1:x2]
    if cv2.mean(crop)[0] < 90:
        return None  # dark narration strip: not a light balloon
    bw = cv2.adaptiveThreshold(
        crop, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    paper = cv2.bitwise_not(bw)
    hint = _local_hint_mask((x1, y1, x2, y2), hints)
    if cv2.countNonZero(hint) < 8:
        return None
    ring = cv2.dilate(hint, np.ones((9, 9), np.uint8))
    ring = cv2.bitwise_and(ring, cv2.bitwise_not(hint))
    seeds = cv2.bitwise_and(ring, paper)
    if cv2.countNonZero(seeds) < 20:
        seeds = cv2.bitwise_and(hint, paper)
    if cv2.countNonZero(seeds) < 8:
        return None
    _total, labels = cv2.connectedComponents(paper, connectivity=8)
    keep = {int(v) for v in np.unique(labels[seeds > 0]) if v != 0}
    if not keep:
        return None
    pocket = np.isin(labels, list(keep)).astype(np.uint8) * 255
    if cv2.countNonZero(pocket) < 0.05 * w * h:
        return None
    contours, _ = cv2.findContours(pocket, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(pocket)
    cv2.drawContours(solid, contours, -1, 255, -1)
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return solid


def _refine_flood_mask(image_bgr, box, hints, prior, iters=3, maxdim=192):
    """Trim a flood pocket with GrabCut, seeded by the pocket itself.

    The flood can spill through a broken outline.  GrabCut at a small working
    size restores the paper/ink edge using colour, which is far cheaper than a
    second segmentation model.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    height, width = image_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    h, w = y2 - y1, x2 - x1
    if h < 12 or w < 12 or prior is None:
        return None
    crop = image_bgr[y1:y2, x1:x2].copy()
    hint = _local_hint_mask((x1, y1, x2, y2), hints)
    if cv2.countNonZero(hint) < 8:
        return None
    scale = min(1.0, maxdim / max(h, w))
    if scale < 1.0:
        cw, ch = max(8, int(w * scale)), max(8, int(h * scale))
        small = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_AREA)
        hs = cv2.resize(hint, (cw, ch), interpolation=cv2.INTER_NEAREST)
        ps = cv2.resize(prior, (cw, ch), interpolation=cv2.INTER_NEAREST)
    else:
        small, hs, ps, cw, ch = crop, hint, prior, w, h
    if cv2.countNonZero(ps) < 20:
        ps = cv2.resize(prior, (cw, ch), interpolation=cv2.INTER_NEAREST)
    gc = np.full((ch, cw), cv2.GC_PR_BGD, np.uint8)
    gc[ps > 0] = cv2.GC_PR_FGD
    gc[hs > 0] = cv2.GC_FGD
    border = max(1, int(min(cw, ch) * 0.02))
    if ch > 2 * border and cw > 2 * border:
        gc[:border, :] = cv2.GC_BGD
        gc[-border:, :] = cv2.GC_BGD
        gc[:, :border] = cv2.GC_BGD
        gc[:, -border:] = cv2.GC_BGD
    bg = np.zeros((1, 65), np.float64)
    fg = np.zeros((1, 65), np.float64)
    # GrabCut's GMM initialisation uses OpenCV's RNG, so without a fixed seed the
    # same page can produce a slightly different balloon each run.  A constant
    # seed keeps the light flood mask reproducible.
    cv2.setRNGSeed(0x5EEDF100)
    try:
        cv2.grabCut(small, gc, None, bg, fg, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    fgmask = np.where(
        (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)
    total, labels, stats, _ = cv2.connectedComponentsWithStats(fgmask, connectivity=8)
    keep = np.zeros_like(fgmask)
    for i in range(1, total):
        comp = labels == i
        if int((comp & (hs > 0)).sum()) > 0 or stats[i, cv2.CC_STAT_AREA] > 0.15 * cw * ch:
            keep[comp] = 255
    if cv2.countNonZero(keep) < 30:
        return None
    contours, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(keep)
    cv2.drawContours(solid, contours, -1, 255, -1)
    if scale < 1.0:
        solid = cv2.resize(solid, (w, h), interpolation=cv2.INTER_NEAREST)
    solid = cv2.erode(solid, np.ones((3, 3), np.uint8), iterations=1)
    if cv2.countNonZero(solid) < 40:
        return None
    return solid


def detect_flood_bubble_mask(image_bgr, box, hints):
    """Model-free balloon contour for one unit, or ``None`` when unsure.

    Combines :func:`_flood_paper_pocket` with :func:`_refine_flood_mask`.
    The result is a box-sized mask, matching the shape contract used by the
    MangaLens ``hybrid`` path, so ``build_inpaint_masks`` can clip the lettering
    mask to the balloon interior without any segmentation model.
    """
    if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        return None
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(width, x2), min(height, y2)
    if cx2 - cx1 < 12 or cy2 - cy1 < 12:
        return None
    clipped = (cx1, cy1, cx2, cy2)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    prior = _flood_paper_pocket(gray, clipped, hints)
    if prior is None:
        return None
    mask = _refine_flood_mask(image_bgr, clipped, hints, prior)
    if mask is None:
        mask = prior
    if mask is None:
        return None
    # A small dilation keeps the rim lettering inside the erase boundary; the
    # guard in ``build_inpaint_masks`` then trims it back off the ink outline.
    dilate = int(getattr(config, "flood_mask_dilate", 4) or 0)
    if dilate > 0:
        mask = cv2.dilate(
            mask, np.ones((3, 3), np.uint8), iterations=min(8, dilate)
        )
    box_h, box_w = max(1, y2 - y1), max(1, x2 - x1)
    if mask.shape[:2] != (box_h, box_w):
        canvas = np.zeros((box_h, box_w), np.uint8)
        ox, oy = cx1 - x1, cy1 - y1
        hh = min(mask.shape[0], box_h - oy)
        ww = min(mask.shape[1], box_w - ox)
        if hh > 0 and ww > 0:
            canvas[oy:oy + hh, ox:ox + ww] = mask[:hh, :ww]
        mask = canvas
    if cv2.countNonZero(mask) < 40:
        return None
    return np.ascontiguousarray(mask)


# ==========================================
# ✦ TEXT RENDERING ✦
# ==========================================


def bersihkan_json_dari_gemini(teks_mentah):
    teks = teks_mentah.strip()
    if teks.startswith("```json"):
        teks = teks[7:].strip()
    if teks.startswith("```"):
        teks = teks[3:].strip()
    if teks.endswith("```"):
        teks = teks[:-3].strip()
    awal = teks.find("{")
    akhir = teks.rfind("}")
    if awal != -1 and akhir != -1 and akhir > awal:
        teks = teks[awal:akhir + 1]
    return teks.strip()


_TEXT_MEASURE_LOCAL = threading.local()


def _measure_draw():
    draw = getattr(_TEXT_MEASURE_LOCAL, "draw", None)
    if draw is None:
        draw = ImageDraw.Draw(Image.new("RGB", (1, 1), (255, 255, 255)))
        _TEXT_MEASURE_LOCAL.draw = draw
    return draw


@lru_cache(maxsize=65536)
def _measure_text_bbox_cached(font, value, spacing, align, stroke_width):
    return _measure_draw().textbbox(
        (0, 0), value, font=font, spacing=spacing, align=align,
        stroke_width=stroke_width,
    )


def _measure_text_bbox(font, value, spacing=4, align="left", stroke_width=0):
    """Memoised ``textbbox((0, 0), ...)`` for repeated font fitting passes.

    Fitting a single bubble tests dozens of font sizes and re-measures the
    same words/prefixes over and over; the editor preview re-renders the same
    page on every edit, so caching these pure measurements removes most of
    the CPU cost while keeping the exact same glyph metrics.
    """
    try:
        return _measure_text_bbox_cached(
            font, value, spacing, align, int(stroke_width or 0)
        )
    except TypeError:
        return _measure_draw().textbbox(
            (0, 0), value, font=font, spacing=spacing, align=align,
            stroke_width=int(stroke_width or 0),
        )


# ---------------------------------------------------------------------------
# Fast approximate text metrics for font fitting
# ---------------------------------------------------------------------------
# Exact single-line metrics in Pillow walk every glyph in C (and are ~10-20x
# slower than ``font.getlength``).  Font fitting measures hundreds of candidate
# words/lines per bubble, so we compute a per-glyph union from cached single
# glyph metrics instead.  The predicted box is within ~1px of Pillow's exact
# box; callers only use it when the answer is clearly on one side of a
# threshold and fall back to the exact measurement near boundaries.  Decisions
# therefore stay identical to the exact path.

@lru_cache(maxsize=65536)
def _glyph_metrics_cached(font, char):
    bbox = font.getbbox(char)
    return (bbox[0], bbox[1], bbox[2], bbox[3], font.getlength(char))


@lru_cache(maxsize=65536)
def _predict_line_bbox(font, value):
    """Return predicted ``(left, top, right, bottom, advance)`` for one line."""
    value = str(value)
    if not value:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    pen = 0.0
    left = right = top = bottom = None
    for char in value:
        gl, gt, gr, gb, advance = _glyph_metrics_cached(font, char)
        x0 = pen + gl
        x1 = pen + gr
        if left is None:
            left, right, top, bottom = x0, x1, gt, gb
        else:
            if x0 < left:
                left = x0
            if x1 > right:
                right = x1
            if gt < top:
                top = gt
            if gb > bottom:
                bottom = gb
        pen += advance
    return (left, top, right, bottom, pen)


def _predict_margin(font):
    """Conservative slack around a predicted metric (sub-pixel rounding)."""
    try:
        size = float(getattr(font, "size", 0) or 0)
    except Exception:
        size = 0.0
    return 2.0 + size * 0.01


def _teks_muat(draw, value, font, limit):
    """Return ``_lebar_teks(draw, value, font) <= limit`` with a fast path."""
    limit = float(limit)
    left, _top, right, _bottom, _advance = _predict_line_bbox(font, value)
    predicted = right - left
    margin = _predict_margin(font)
    if predicted + margin <= limit:
        return True
    if predicted - margin > limit:
        return False
    return _lebar_teks(draw, value, font) <= limit


def _teks_kanan_muat(font, value, limit):
    """Return ``_measure_text_bbox(font, value)[2] <= limit`` with a fast path."""
    limit = float(limit)
    _left, _top, right, _bottom, _advance = _predict_line_bbox(font, value)
    margin = _predict_margin(font)
    if right + margin <= limit:
        return True
    if right - margin > limit:
        return False
    return _measure_text_bbox(font, value)[2] <= limit


def _predict_multiline_bbox(font, value, spacing, align="center"):
    """Fast approximation of ``textbbox`` for multi-line text (no stroke)."""
    lines = str(value).split("\n")
    if len(lines) == 1:
        return _predict_line_bbox(font, lines[0])[:4]
    try:
        line_height = _glyph_metrics_cached(font, "A")[3]
    except Exception:
        line_height = float(getattr(font, "size", 0) or 0)
    line_spacing = float(line_height) + int(spacing)
    line_metrics = [_predict_line_bbox(font, line) for line in lines]
    widths = [item[4] for item in line_metrics]
    max_width = max(widths) if widths else 0.0
    left = right = top = bottom = None
    for idx, (l, t, r, b, _advance) in enumerate(line_metrics):
        if align == "center":
            offset = (max_width - widths[idx]) / 2.0
        elif align == "right":
            offset = max_width - widths[idx]
        else:
            offset = 0.0
        l += offset
        r += offset
        y = idx * line_spacing
        t += y
        b += y
        if left is None:
            left, right, top, bottom = l, r, t, b
        else:
            if l < left:
                left = l
            if r > right:
                right = r
            if t < top:
                top = t
            if b > bottom:
                bottom = b
    return (left, top, right, bottom)


def _lebar_teks(draw, value, font):
    bbox = _measure_text_bbox(font, value)
    return bbox[2] - bbox[0]


# A word may stick out of the bubble by at most this many letters without
# being hyphenated.  A small spill (1-2 letters) reads better as one whole
# word than as a hyphenated scrap; hyphenation only triggers when 3 or more
# letters would overflow.  This constant is the maximum tolerated overflow,
# so hyphenation starts at _BATAS_HURUF_MELUBER + 1 letters.
_BATAS_HURUF_MELUBER = 2


def _hitung_huruf_meluber(draw, word, font, limit):
    """Hitung glyph yang keluar dari ``limit`` (termasuk tanda baca/simbol).

    Prefix terpanjang yang muat dicari, lalu semua glyph yang terlihat di
    sisanya dihitung (bukan hanya alfanumerik), sehingga "..." dan simbol
    seperti hati ikut dianggap luberan.
    """
    word = str(word)
    fit = 0
    for idx in range(1, len(word) + 1):
        if _teks_muat(draw, word[:idx], font, limit):
            fit = idx
        else:
            break
    return sum(1 for ch in word[fit:] if not ch.isspace())


def potong_kata_panjang(draw, word, font, max_w, allow_hyphen=None, split_w=None):
    """Split one over-wide word into hyphenated chunks that fit ``max_w``.

    Manga lettering accepts hyphenated line breaks ("PERTANDINGAN-" /
    "NYA"), which is far better than collapsing the whole bubble to the
    minimum font just because a single word is wider than the line.

    When hyphenation is disabled we never produce a single-letter column
    (that becomes an unreadable vertical stack on a narrow bubble).  Instead
    the word is returned whole so the caller can let it overflow
    horizontally rather than chop it into 1-letter lines.

    A small overflow of 1-2 trailing letters is also kept whole (allowed to
    spill slightly past the bubble); hyphenation only runs when at least 3
    letters would be outside.

    ``split_w`` is the width at which a word is ALLOWED to be broken (usually
    the balloon width).  Without it, ``max_w`` (the narrow design column) is
    used, which breaks many words that actually still fit inside the balloon.
    Chunks are also fitted to ``split_w`` so a long word is cut into as few
    pieces as possible.

    ``allow_hyphen`` overrides ``config.larang_potong_per_huruf`` for one
    call.  The font sizer uses it to test "whole words only" versus
    "split as needed" without mutating global config.
    """
    word = str(word)
    if not word:
        return [""]
    limit = float(max_w if split_w is None else split_w)
    if _teks_muat(draw, word, font, limit):
        return [word]

    if allow_hyphen is None:
        allow_hyphen = not bool(getattr(config, "larang_potong_per_huruf", False))

    # Anti "H-1-2-3" vertical stack: keep the whole word so it can overflow
    # (readable) instead of being split per character.
    if not allow_hyphen:
        return [word]

    # Small spill: let the whole word overflow instead of hyphenating.
    if _hitung_huruf_meluber(draw, word, font, limit) <= _BATAS_HURUF_MELUBER:
        return [word]

    chunks = []
    remaining = word
    while remaining:
        if (
            _teks_muat(draw, remaining, font, limit)
            or _hitung_huruf_meluber(draw, remaining, font, limit)
            <= _BATAS_HURUF_MELUBER
        ):
            chunks.append(remaining)
            break

        def _letters(value):
            return sum(1 for ch in value if ch.isalnum())

        # Utamakan titik potong pada tanda hubung yang SUDAH ada (mis.
        # "TERUS-TERUSAN..." -> "TERUS-" / "TERUSAN...") supaya tidak
        # menghasilkan tanda hubung ganda ("TERUS-T-").
        best = 0
        for pos in range(len(remaining) - 1, 0, -1):
            if remaining[pos - 1] != "-":
                continue
            if _letters(remaining[pos:]) < 4:
                continue
            if _teks_muat(draw, remaining[:pos], font, limit):
                best = pos
                break

        if best < 1:
            # Prefix terpanjang yang muat. Pemenggalan otomatis tidak
            # menambahkan tanda hubung '-'; '-' yang sudah ada di teks tetap
            # dihitung karena ikut dipertahankan.
            lo, hi = 1, len(remaining) - 1
            best = 1
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = remaining[:mid]
                if mid < len(remaining) and remaining[mid] == "-":
                    cand = remaining[:mid + 1]
                if _teks_muat(draw, cand, font, limit):
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1

            # Never leave a scrap (1-3 letters) on the following line: a lone
            # "R." makes the bubble look full and is harder to read than a whole
            # word.  Step back to a split point that leaves >= 4 letters.
            while best >= 1 and _letters(remaining[best:]) < 4:
                best -= 1
        if best < 1:
            # Cannot split without a scrap: keep the remaining tail whole
            # instead of throwing away the chunks already split off.
            chunks.append(remaining)
            break

        chunk = remaining[:best]
        rest = remaining[best:]
        # Pertahankan '-' yang memang sudah ada di teks; pemenggalan otomatis
        # tidak menambah tanda hubung baru.
        if rest.startswith("-"):
            chunk += "-"
            rest = rest[1:]
        chunks.append(chunk)
        remaining = rest
    return chunks


def pecah_kata_hyphen_jika_panjang(
    draw, word, font, max_w, allow_hyphen=None, split_w=None
):
    word = str(word)
    limit = float(max_w if split_w is None else split_w)
    if _teks_muat(draw, word, font, limit):
        return [word]

    if allow_hyphen is None:
        allow_hyphen = not bool(getattr(config, "larang_potong_per_huruf", False))

    if (
        allow_hyphen
        and _hitung_huruf_meluber(draw, word, font, limit)
        <= _BATAS_HURUF_MELUBER
    ):
        return [word]

    # Keep hyphenation that the model already produced ("GU-LISAH",
    # "SE-MUANYA"), and hyphenate any part that is still too wide.
    if "-" in word:
        parts = [part for part in word.split("-") if part]
        if not parts:
            return [word]
        tokens = []
        for i, part in enumerate(parts):
            suffix = "-" if i < len(parts) - 1 else ""
            if _teks_muat(draw, part + suffix, font, limit):
                tokens.append(part + suffix)
                continue
            if suffix:
                # Reserve room for the trailing hyphen so the final chunk
                # still fits after the hyphen is appended.
                hyphen_w = _lebar_teks(draw, "-", font)
                broken = potong_kata_panjang(
                    draw, part, font, limit - hyphen_w,
                    allow_hyphen=allow_hyphen,
                )
                if not broken[-1].endswith("-"):
                    broken[-1] += "-"
            else:
                broken = potong_kata_panjang(
                    draw, part, font, limit, allow_hyphen=allow_hyphen
                )
            tokens.extend(broken)
        return tokens

    return potong_kata_panjang(
        draw, word, font, limit, allow_hyphen=allow_hyphen
    )


_ELIPSIS_RE = re.compile(r"(?<=[A-Za-z0-9])(?:\.{3,}|…)(?=[A-Za-z0-9])")


def _pecah_kata_pada_elipsis(word):
    """Split a word that runs into the next clause after an ellipsis.

    Indonesian translations sometimes arrive as ``BEGITULAH...SEBALIKNYA``
    without a space after ``...``.  Treated as one word, the wrapper cannot
    break there and the two clauses are glued into one long line.  Keep the
    ellipsis attached to the preceding word, but force a new line before the
    next segment.  ``TUNGGU...?`` is left intact because the ellipsis is
    followed by punctuation, not by another word.

    Returns ``[(piece, force_break_before), ...]``.
    """
    word = str(word)
    matches = list(_ELIPSIS_RE.finditer(word))
    if not matches:
        return [(word, False)]

    segments = []
    start = 0
    for match in matches:
        end = match.end()
        if end <= start:
            continue
        segments.append((word[start:end], bool(segments)))
        start = end
    if start < len(word):
        segments.append((word[start:], True))
    return segments or [(word, False)]


def bungkus_teks_per_kata(
    draw, text, font, max_w, stats=None, allow_hyphen=None, split_w=None
):
    text = str(text)

    if " " not in text and has_non_latin(text):
        raw_words = list(text)
        word_sep = ""
    else:
        raw_words = text.split()
        word_sep = " "

    if not raw_words:
        if stats is not None:
            stats["split_words"] = 0
        return ""

    # Each entry is (piece, separator-before-piece). Chunks of a hyphenated
    # word are glued with "" so they never gain a stray space on the line.
    # ``\n`` is a forced break after an ellipsis, so the next clause does not
    # get glued onto the same long line.
    pieces = []
    split_words = 0
    for word in raw_words:
        segments = (
            _pecah_kata_pada_elipsis(word) if word_sep == " " else [(word, False)]
        )
        for segment, force_break in segments:
            chunks = pecah_kata_hyphen_jika_panjang(
                draw, segment, font, max_w, allow_hyphen=allow_hyphen,
                split_w=split_w,
            )
            # ``len(chunks) > 1`` means this word had to be broken (hyphenated)
            # to fit max_w.  The font-size picker uses this to prefer a size
            # that keeps whole words intact instead of bloating the font and
            # chopping many words into jagged vertical fragments.
            if len(chunks) > 1:
                split_words += 1
            for i, chunk in enumerate(chunks):
                if i == 0:
                    if force_break:
                        separator = "\n"
                    else:
                        separator = word_sep if pieces else ""
                else:
                    separator = ""
                pieces.append((chunk, separator))

    lines = []
    current = ""
    for piece, separator in pieces:
        if separator == "\n":
            if current:
                lines.append(current)
            current = piece
            continue
        candidate = current + separator + piece if current else piece
        if _teks_muat(draw, candidate, font, max_w):
            current = candidate
        else:
            if current:
                lines.append(current)
            current = piece

    if current:
        lines.append(current)

    if stats is not None:
        stats["split_words"] = split_words

    return "\n".join(lines)


def hitung_bbox_multiline(draw, text, font, spacing, stroke_width=0):
    # ``stroke_width`` wajib ikut diukur: PIL menambah tinggi tiap baris
    # sebesar 2 x stroke, jadi tanpa ini teks ber-outline tampak "muat"
    # padahal tinta aslinya lebih tinggi dan bisa menembus balon.
    return _measure_text_bbox(
        font, text, spacing=spacing, align="center",
        stroke_width=int(stroke_width or 0),
    )


def pilih_setting_teks(box_width, box_height, text):
    text_bersih = str(text).replace(" ", "").replace("\n", "")
    jumlah_char = len(text_bersih)
    area = max(1, box_width * box_height)

    # Continuous sizing: interpolate between the small-bubble preset and the
    # big-bubble preset by bubble area, then nudge by text length. No hard
    # thresholds, so a bubble just below the old 150x130 boundary no longer
    # jumps to a much more conservative layout.
    area_min, area_max = 6000.0, 30000.0
    t_area = max(0.0, min(1.0, (area - area_min) / (area_max - area_min)))
    t_len = max(0.0, min(1.0, 1.0 - jumlah_char / 60.0))

    skala_w = 0.76 + (0.85 - 0.76) * t_area + 0.02 * t_len
    skala_h = 0.76 + (0.78 - 0.76) * t_area
    font_scale = 0.92 + (0.95 - 0.92) * t_area
    spacing_ratio = 0.075 + (0.055 - 0.075) * t_area
    # The area term saturates at 30k px, so a 500x500 balloon used to keep the
    # same ~90px ceiling as a 200x200 one and short text looked tiny inside it.
    # Tie the ceiling to the balloon's smaller side as well; small/normal
    # balloons keep the old value (76-90px) because the max() ignores the
    # boost below ~145px.  Cap at 200px so a full-page panel cannot explode.
    base_max = 76 + (90 - 76) * t_area
    dim_ceiling = min(200.0, min(box_width, box_height) * 0.55)
    max_font = max(base_max, dim_ceiling) + 4 * t_len
    min_font = 8 + (10 - 8) * t_area

    return {
        "skala_w": skala_w, "skala_h": skala_h, "font_scale": font_scale,
        "spacing_ratio": spacing_ratio, "max_font": int(max_font), "min_font": int(min_font),
    }


@lru_cache(maxsize=4096)
def _pick_font_size_cached(
    text, target_language, max_w, max_h, fit_w,
    max_font_size, min_font_size, spacing_ratio,
    shape, width_fn, font_manga_key, whole_words,
):
    """Brute-force font-size search, memoised per bubble layout.

    The same bubble is fitted twice per render (measure pass + draw pass) and
    again on every editor preview.  The result only depends on the text, box
    geometry and typography settings, so caching it removes the repeated
    ~80-size wrapping loop while keeping the exact same chosen size/wrap.
    """
    draw = _measure_draw()
    profile = width_fn or _shape_width_profile(shape)
    hyphenation_on = not whole_words

    def _fits_shape(wrapped_text, font, width_limit=None):
        limit = fit_w if width_limit is None else width_limit
        lines = [ln for ln in str(wrapped_text).split("\n") if ln.strip()]
        if not lines:
            return True
        count = len(lines)
        for idx, line in enumerate(lines):
            t = (idx + 0.5) / count
            allowed = limit * float(profile(t))
            if not _teks_kanan_muat(font, line, allowed * 1.02):
                return False
        return True

    best_font_size = min_font_size
    best_wrap = text
    best_spacing = 1
    best_score = -1
    best_fit = None
    best_filled = None
    best_nohyphen = None

    for f_size in range(max_font_size, 5, -1):
        if best_fit is not None:
            if f_size < best_fit[0] * 0.6:
                break
            if (
                best_filled is not None
                and (best_nohyphen is not None or not hyphenation_on)
            ):
                break
        font = get_font_for_text(text, f_size, target_language)
        spacing = max(1, int(f_size * spacing_ratio))
        wrap_stats = {}
        wrapped_text = bungkus_teks_per_kata(
            draw, text, font, max_w, stats=wrap_stats, allow_hyphen=False
        )
        margin = _predict_margin(font)
        pbbox = _predict_multiline_bbox(font, wrapped_text, spacing)
        ptw = pbbox[2] - pbbox[0]
        pth = pbbox[3] - pbbox[1]
        tw = th = None

        fit_possible = not (
            ptw - margin > fit_w or pth - margin > max_h
        )
        is_fit = False
        if fit_possible:
            dims_certain = ptw + margin <= fit_w and pth + margin <= max_h
            if dims_certain:
                is_fit = _fits_shape(wrapped_text, font)
            else:
                bbox = hitung_bbox_multiline(draw, wrapped_text, font, spacing)
                tw = bbox[2] - bbox[0]
                th = bbox[3] - bbox[1]
                is_fit = (
                    tw <= fit_w and th <= max_h
                    and _fits_shape(wrapped_text, font)
                )
        if is_fit:
            max_w_safe = max(1, max_w)
            # ``isi_w`` is only used for the >= 0.70 fill heuristic; avoid an
            # exact multiline bbox unless the predicted ratio is near it.
            if tw is None:
                if abs(ptw / max_w_safe - 0.70) <= margin / max_w_safe:
                    bbox = hitung_bbox_multiline(
                        draw, wrapped_text, font, spacing
                    )
                    tw = bbox[2] - bbox[0]
                    isi_w = tw / max_w_safe
                else:
                    isi_w = ptw / max_w_safe
            else:
                isi_w = tw / max_w_safe
            if best_fit is None:
                best_fit = (f_size, wrapped_text, spacing, isi_w)
            if wrap_stats.get("split_words", 0) == 0 and best_nohyphen is None:
                best_nohyphen = (f_size, wrapped_text, spacing, isi_w)
            if isi_w >= 0.70 and best_filled is None:
                best_filled = (f_size, wrapped_text, spacing, isi_w)
        elif f_size > best_font_size * 1.5:
            # The overflow fallback only accepts ratio <= 1.12; skip the exact
            # bbox when the predicted size is clearly beyond that.
            could_overflow = not (
                ptw - margin > fit_w * 1.12
                or pth - margin > max_h * 1.12
            )
            if could_overflow:
                if tw is None:
                    bbox = hitung_bbox_multiline(
                        draw, wrapped_text, font, spacing
                    )
                    tw = bbox[2] - bbox[0]
                    th = bbox[3] - bbox[1]
                overflow_ratio = max(
                    tw / max(1, fit_w), th / max(1, max_h)
                )
                if overflow_ratio <= 1.12 and _fits_shape(wrapped_text, font):
                    isi_w = tw / max(1, max_w)
                    isi_h = th / max(1, max_h)
                    score = (f_size * 10) + (isi_w + isi_h) - (overflow_ratio * 50)
                    if score > best_score:
                        best_score = score
                        best_font_size = f_size
                        best_wrap = wrapped_text
                        best_spacing = spacing

    return (
        best_font_size, best_wrap, best_spacing,
        best_fit, best_filled, best_nohyphen,
    )


def _outline_width(font_size, free_text=False):
    """Ketebalan outline teks dalam piksel.

    Teks bebas (di luar balon) duduk di atas artwork, jadi butuh garis lebih
    tebal supaya tetap terbaca. Teks di dalam balon latarnya kertas putih,
    jadi cukup tipis-sedang: jangan terlalu tebal sampai hurufnya termakan,
    jangan terlalu tipis sampai hilang di tepi balon.
    """
    size = max(1, int(font_size))
    if free_text:
        # Teks bebas di atas artwork: outline lebih tebal supaya kontras.
        return max(3, min(7, int(size / 9.0 + 0.5)))
    # Teks di dalam balon: lebih tebal dari sebelumnya (dulu 1-3px).
    return max(2, min(5, int(size / 10.0 + 0.5)))


def tulis_teks_jepang_vertikal(draw, text, font_func, x1, y1, x2, y2, setting,
                               outline=True, free_text=False):
    text = text.replace(" ", "").replace("\n", "")
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)

    max_w = box_width * setting["skala_w"]
    max_h = box_height * setting["skala_h"]

    min_font_size = setting["min_font"]
    max_font_size = setting["max_font"]

    best_font_size = min_font_size
    best_columns = []

    for f_size in range(max_font_size, 5, -1):
        char_h = f_size
        char_w = f_size
        chars_per_col = max(1, int(max_h // char_h))
        columns = [text[i:i + chars_per_col] for i in range(0, len(text), chars_per_col)]
        total_w = len(columns) * char_w

        if total_w <= max_w:
            best_font_size = f_size
            best_columns = columns
            break

    if not best_columns:
        chars_per_col = max(1, int(max_h // min_font_size))
        best_columns = [text[i:i + chars_per_col] for i in range(0, len(text), chars_per_col)]

    best_font_size = max(int(setting.get("font_floor", 6)), int(best_font_size * setting["font_scale"]))
    font = font_func(text, best_font_size, "japanese")

    actual_w = len(best_columns) * best_font_size
    actual_h = max(len(col) for col in best_columns) * best_font_size if best_columns else 0

    start_x = x1 + (box_width + actual_w) / 2 - best_font_size
    start_y = y1 + (box_height - actual_h) / 2

    stroke_w = _outline_width(best_font_size, free_text) if outline else 0

    for col in best_columns:
        curr_y = start_y
        for char in col:
            offset_x, offset_y = 0, 0
            if char in ['。', '、', '.']:
                offset_x, offset_y = best_font_size * 0.6, -best_font_size * 0.6
            elif char == 'ー':
                char = '︱'

            char_x = start_x + offset_x
            char_y = curr_y + offset_y

            draw.text(
                (char_x, char_y), char, font=font,
                fill=(255, 255, 255, 255), stroke_width=stroke_w,
                stroke_fill=(255, 255, 255, 255)
            )
            draw.text(
                (char_x, char_y), char, font=font,
                fill=(0, 0, 0, 255)
            )
            curr_y += best_font_size
        start_x -= best_font_size


_VERTICAL_TEXT_MIN_CHARS = 4
_VERTICAL_TEXT_MAX_CHARS = 6
_VERTICAL_TEXT_MAX_WIDTH = 120


def teks_vertikal_cocok(text, box_width, box_height, free_text=False,
                        balloon_box=None):
    """True when a short word should be stacked vertically in a narrow balloon.

    Only genuinely narrow, tall balloons qualify (actual balloon width <=
    WIDEN_NARROW_MAX_WIDTH and height > 2x width).  Normal bubbles, free text,
    multi-word lines, non-Latin text and long words keep the existing
    horizontal renderer unchanged.
    """
    if free_text:
        return False
    if not bool(getattr(config, "WIDEN_NARROW_BOX", True)):
        return False
    raw = str(text or "").strip()
    if not raw or has_non_latin(raw):
        return False
    tokens = raw.split()
    if len(tokens) != 1:
        return False
    compact = tokens[0]
    if not (_VERTICAL_TEXT_MIN_CHARS <= len(compact) <= _VERTICAL_TEXT_MAX_CHARS):
        return False
    if not compact.isascii() or not any(ch.isalnum() for ch in compact):
        return False
    draw_w = max(1, int(box_width))
    draw_h = max(1, int(box_height))
    if balloon_box:
        bw = max(1, int(balloon_box[2]) - int(balloon_box[0]))
        bh = max(1, int(balloon_box[3]) - int(balloon_box[1]))
    else:
        bw, bh = draw_w, draw_h
    max_w = int(getattr(config, "WIDEN_NARROW_MAX_WIDTH", 120) or 120)
    max_w = max(1, min(max_w, _VERTICAL_TEXT_MAX_WIDTH))
    if bw > max_w or bh <= bw * 2:
        return False
    # The actual draw area must also be tall/narrow enough for a column.
    if draw_h <= draw_w * 1.5:
        return False
    return True


def tulis_teks_vertikal_latin(draw, text, x1, y1, x2, y2, setting,
                              target_language, text_color, stroke_color,
                              outline=True, free_text=False, balloon_box=None,
                              measure_only=False, return_lines=False,
                              line_shifts=None):
    """Render one short Latin word as a centred vertical column (tategaki).

    Used only for genuinely narrow balloons where horizontal layout would
    either hyphen-split the word ("H-1-2-3") or widen the box and shrink the
    font.  Supports the same measure/shift protocol as the horizontal path so
    misplaced-line collision handling still works.
    """
    text = str(text).upper()
    chars = [ch for ch in text if not ch.isspace()]
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)
    max_w = box_width * setting["skala_w"]
    max_h = box_height * setting["skala_h"]
    max_font_size = int(setting.get("max_font", 76))
    min_font_size = int(setting.get("min_font", 8))
    floor_size = int(setting.get("font_floor", 6))
    balloon = [int(v) for v in balloon_box] if balloon_box else None

    def _measure(f_size):
        font = get_font_for_text(text, f_size, target_language)
        gap = max(0, int(round(f_size * 0.04)))
        stroke_w = _outline_width(f_size, free_text) if outline else 0
        widest = 0
        for ch in chars:
            bb = draw.textbbox((0, 0), ch, font=font)
            widest = max(widest, bb[2] - bb[0])
        widest += 2 * stroke_w
        tall = len(chars) * (f_size + gap) - gap + 2 * stroke_w
        return font, gap, stroke_w, widest, tall

    best = None
    for f_size in range(max(6, max_font_size), 5, -1):
        font, gap, stroke_w, width, height = _measure(f_size)
        if width <= max_w and height <= max_h:
            best = (f_size, font, gap, stroke_w, width, height)
            break
    if best is None:
        f_size = max(6, min(min_font_size, max(6, max_font_size)))
        font, gap, stroke_w, width, height = _measure(f_size)
        best = (f_size, font, gap, stroke_w, width, height)

    f_size, font, gap, stroke_w, width, height = best
    if f_size < floor_size:
        alt = _measure(floor_size)
        if alt[3] <= max_w and alt[4] <= max_h:
            f_size, font, gap, stroke_w, width, height = (
                floor_size, alt[0], alt[1], alt[2], alt[3], alt[4]
            )

    cell = f_size + gap
    center_x = x1 + box_width / 2.0
    top_y = y1 + (box_height - height) / 2.0 + stroke_w
    line_items = []
    for idx, ch in enumerate(chars):
        glyph_bb = draw.textbbox((0, 0), ch, font=font)
        gw = glyph_bb[2] - glyph_bb[0]
        gh = glyph_bb[3] - glyph_bb[1]
        cell_top = top_y + idx * cell
        gx = center_x - gw / 2.0 - glyph_bb[0]
        gy = cell_top + (f_size - gh) / 2.0 - glyph_bb[1]
        dx = 0 if not line_shifts else int(line_shifts.get(idx, 0))
        px = gx + dx
        bbox = draw.textbbox(
            (px, gy), ch, font=font, anchor="la", stroke_width=stroke_w
        )
        line_items.append({
            "i": idx, "text": ch, "x": px, "y": gy, "anchor": "la",
            "bbox": [int(v) for v in bbox],
            "font": int(f_size), "balloon": balloon,
        })

    if not measure_only:
        for item in line_items:
            draw.text(
                (item["x"], item["y"]), item["text"], font=font,
                fill=text_color, anchor="la", stroke_width=stroke_w,
                stroke_fill=stroke_color,
            )
    if measure_only or return_lines:
        return line_items
    return (
        int(center_x - width / 2.0),
        int(y1 + (box_height - height) / 2.0),
        int(center_x + width / 2.0),
        int(y1 + (box_height + height) / 2.0),
    )


def _shape_width_profile(shape):
    """Available width fraction of the box at a relative height (0=top, 1=bottom).

    Oval balloons taper towards the top/bottom, so a line of text that fills the
    box width would poke through the curve. A rectangle keeps its full width.
    """
    key = str(shape or "rect").lower()

    def profile(t):
        t = max(0.0, min(1.0, float(t)))
        if key.startswith(("oval", "round", "circle")):
            u = 2.0 * t - 1.0
            return max(0.32, (1.0 - u * u) ** 0.5) * 0.94
        # The wrap width already excludes the balloon edge via ``skala_w``;
        # returning 1.0 here keeps the fit check in sync with the wrapper.
        return 1.0

    return profile


# ==========================================
# ✦ EMOTICON / SYMBOL FALLBACK ✦
# ==========================================
# Characters the manga font cannot draw are substituted with plain ASCII when
# no fallback font has them either, so the page never shows tofu boxes.
# Heart/emotion glyphs.  Only these (plus _FALLBACK_EMOJI_CHARS) are allowed to
# come from the one fallback font (NotoEmoji-Regular).  Heart variants collapse to "♥".
_HEART_CHARS = {"♥", "❤", "♡"}
_FALLBACK_EMOJI_CHARS = {"💦", "💢", "✨", "💧"}
_EMOJI_HEART_TO_ASCII = {
    "💕": "♥", "💖": "♥", "💗": "♥", "💓": "♥", "💞": "♥",
    "💘": "♥", "💝": "♥", "❣": "♥",
}

# Characters the manga font cannot draw are substituted with plain ASCII when
# they are not in the emoji-only fallback font, so the page never shows tofu
# boxes and a foreign font never leaks into normal dialogue.
_EMOTICON_ASCII_SUBSTITUTES = {
    "♪": "~", "♫": "~", "🎵": "~", "🎶": "~",
    "★": "*", "☆": "*", "✦": "*", "✧": "*", "✨": "*", "🌟": "*", "⭐": "*",
    "→": "->", "⇒": "->", "➜": "->", "➡": "->", "←": "<-", "⇐": "<-",
    "—": "-", "–": "-", "―": "-", "＿": "_",
    "|": "/", "¦": "/", "{": "(", "}": ")", "«": '"', "»": '"', "‹": "'", "›": "'",
    "¡": "!", "¿": "?", "€": "EUR", "£": "GBP", "¥": "JPY", "¢": "c", "¤": "c",
    "✓": "*", "✔": "*", "✗": "*", "✘": "*", "©": "(c)", "®": "(R)", "™": "(tm)",
    "°": "-", "…": "...", "·": ".",
}
_DROP_CODEPOINTS = {0x200D, 0x20E3, 0xFE0E, 0xFE0F}


def _is_heart(char: str) -> bool:
    return char in _HEART_CHARS


def sanitize_render_text(text, primary_font, fallback_fonts):
    """Normalise text so only the manga font (+ the emoji fallback) is used.

    Per user request: everything renders in ONE font (the manga/primary font)
    except hearts (♥ ❤ ♡ -> ♥) and allowed emoji (💦 💢 💧) which come from
    the single emoji fallback font (NotoEmoji-Regular).
    - Heart variants collapse to "♥".
    - Unsupported characters are mapped to plain ASCII; accents are decomposed.
    - Anything still unsupported is dropped.  No foreign font leaks into text.
    """
    out = []
    for char in str(text):
        codepoint = ord(char)
        if codepoint in _DROP_CODEPOINTS or 0x1F3FB <= codepoint <= 0x1F3FF:
            continue
        if char in _HEART_CHARS or char in _EMOJI_HEART_TO_ASCII:
            out.append("♥")
            continue
        if char in _FALLBACK_EMOJI_CHARS and any(
            font_has_glyph(f, char) for f in (fallback_fonts or ())
        ):
            out.append(char)
            continue
        if char in ("~", "〜") and any(
            font_has_glyph(f, char) for f in (fallback_fonts or ())
        ):
            out.append("〜")
            continue
        if char in " \t\r\n" or font_has_glyph(primary_font, char):
            out.append(char)
            continue
        # Dashes: ASCII "-" sebelum fallback glyph.
        if char in "—–―":
            out.append("-")
            continue
        # Symbol non-Latin dari font fallback (♪ ★ →), bukan huruf CJK.
        if (
            not has_non_latin(char)
            and any(font_has_glyph(f, char) for f in (fallback_fonts or ()))
        ):
            out.append(char)
            continue
        mapped = _EMOTICON_ASCII_SUBSTITUTES.get(char, "")
        if mapped:
            for replacement in mapped:
                if font_has_glyph(primary_font, replacement):
                    out.append(replacement)
            continue
        out.append(char)
    result = "".join(out)
    # NFKD + buang combining mark / glyph yang tidak ada di font.
    result = unicodedata.normalize("NFKD", result)
    kept = []
    for char in result:
        if unicodedata.combining(char):
            continue
        if (
            char in _HEART_CHARS
            or char in _FALLBACK_EMOJI_CHARS
            or char in " \t\r\n"
            or font_has_glyph(primary_font, char)
            or (
                not has_non_latin(char)
                and any(
                    font_has_glyph(f, char)
                    for f in (fallback_fonts or ())
                )
            )
        ):
            kept.append(char)
        elif char.isascii():
            kept.append(char)
    result = "".join(kept)
    # Pembersihan tanda baca.
    cleaned_lines = []
    for line in result.split("\n"):
        line = re.sub(r"\.{3,}", "...", line)
        line = re.sub(r"[-―–—]+", "-", line)
        line = re.sub(r"(-\s*){2,}", "-", line)
        line = re.sub(r"[~〜](?:\s*[~〜])+", "〜", line)
        line = re.sub(r"[~〜]{2,}", "〜", line)
        line = re.sub(r"-+[ \t]*$", "", line).rstrip()
        line = re.sub(r"(?:\.\s*){2,}", "...", line)
        line = re.sub(r"(?<=[0-9])\s*-\s*(?=[0-9])", "-", line)
        line = re.sub(r"\s*-\s*-+", "-", line)
        line = re.sub(r"\s+(?=\.{3}|-|~)", "", line)
        line = re.sub(r"(?<=-)\s+(?=[A-Za-z0-9])", "", line)
        line = re.sub(r"(?<=[-~〜])\s+(?=[0-9])", "", line)
        line = re.sub(r"(?<=[.!?])\s*\.{3}", "...", line)
        line = re.sub(r">\s*\.{3}", "...", line)
        line = re.sub(r"-(?=\.{3})", "", line)
        line = re.sub(r"-{2,}", "-", line)
        line = re.sub(r"[ \t]{2,}", " ", line).strip()
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _needs_fallback_drawing(text, primary_font, fallback_fonts):
    for char in str(text):
        if char in " \t\r\n":
            continue
        if not font_has_glyph(primary_font, char) and any(
            font_has_glyph(font, char) for font in fallback_fonts
        ):
            return True
    return False


def _fallback_line_layouts(draw, text, primary_font, fallback_fonts,
                           left_x, top_y, text_width, text_height,
                           spacing, stroke_w):
    """Lay out centred fallback multiline text, one entry per source line.

    Each layout stores absolute run positions plus its unshifted stroke-aware
    bbox, so the overlap resolver measures lines with the same mixed fonts
    used by the final fallback renderer.
    """
    lines = str(text).split("\n")
    ascent, _descent = primary_font.getmetrics()
    line_h = sum(primary_font.getmetrics())
    total_h = len(lines) * line_h + max(0, len(lines) - 1) * spacing
    block_center_x = left_x + text_width / 2.0
    y = top_y + max(0.0, (text_height - total_h) / 2.0)

    layouts = []
    for idx, line in enumerate(lines):
        runs = []
        for char in line:
            run_font = primary_font if (
                char in " \t" or font_has_glyph(primary_font, char)
            ) else None
            if run_font is None:
                for candidate in fallback_fonts:
                    if font_has_glyph(candidate, char):
                        run_font = candidate
                        break
            if run_font is None:
                continue
            if runs and runs[-1][1] is run_font:
                runs[-1][0].append(char)
            else:
                runs.append(([char], run_font))

        widths = [
            draw.textlength("".join(chars), font=run_font)
            for chars, run_font in runs
        ]
        start_x = block_center_x - sum(widths) / 2.0
        baseline = y + ascent
        run_boxes = []
        bbox = None
        x = start_x
        for (chars, run_font), width in zip(runs, widths):
            run_text = "".join(chars)
            run_boxes.append((x, run_text, run_font))
            rb = draw.textbbox(
                (x, baseline), run_text, font=run_font,
                anchor="ls", stroke_width=stroke_w,
            )
            if bbox is None:
                bbox = [rb[0], rb[1], rb[2], rb[3]]
            else:
                bbox = [
                    min(bbox[0], rb[0]), min(bbox[1], rb[1]),
                    max(bbox[2], rb[2]), max(bbox[3], rb[3]),
                ]
            x += width
        if bbox is None:
            bbox = [start_x, y, start_x, y + line_h]
        layouts.append({
            "i": idx,
            "text": line,
            "start_x": start_x,
            "baseline": baseline,
            "runs": run_boxes,
            "bbox": [int(v) for v in bbox],
        })
        y += line_h + spacing
    return layouts


def _fallback_line_items(layouts, line_shifts, font_size, balloon_box,
                         shifted=False):
    """Build the per-line item shape used by the overlap resolver/tests."""
    balloon = [int(v) for v in balloon_box] if balloon_box else None
    items = []
    for layout in layouts:
        dx = 0 if not line_shifts else line_shifts.get(layout["i"], 0)
        bbox = list(layout["bbox"])
        draw_bbox = [bbox[0] + dx, bbox[1], bbox[2] + dx, bbox[3]]
        item = {
            "i": layout["i"],
            "text": layout["text"],
            "x": layout["start_x"],
            "y": layout["baseline"],
            "anchor": "ls",
            "bbox": bbox,
            "font": int(font_size),
            "balloon": balloon,
        }
        if shifted:
            item["draw_bbox"] = [int(v) for v in draw_bbox]
        items.append(item)
    return items


def _fallback_runs_for(draw, text, primary_font, fallback_fonts):
    runs = []
    for ch in str(text):
        rf = primary_font
        if ch not in " \t" and not font_has_glyph(primary_font, ch):
            rf = None
            for cand in fallback_fonts:
                if font_has_glyph(cand, ch):
                    rf = cand
                    break
            if rf is None:
                rf = primary_font
        if runs and runs[-1][1] is rf:
            runs[-1][0].append(ch)
        else:
            runs.append(([ch], rf))
    return [("".join(chars), f) for chars, f in runs]


def _fallback_measure_piece(draw, text, primary_font, fallback_fonts):
    total = 0.0
    for t, f in _fallback_runs_for(draw, text, primary_font, fallback_fonts):
        total += draw.textlength(t, font=f)
    return total


def _fallback_hyphen_word(draw, word, limit, primary_font, fallback_fonts):
    """Pecah satu kata yang butuh tempat, sadar font fallback.

    Menghormati tanda hubung yang sudah ada dan tidak menghasilkan "-"
    ganda.
    """
    def W(s):
        return _fallback_measure_piece(draw, s, primary_font, fallback_fonts)

    if W(word) <= limit:
        return [word]
    chunks = []
    remaining = word
    while remaining:
        if W(remaining) <= limit:
            chunks.append(remaining)
            break
        best = 0
        for pos in range(len(remaining) - 1, 0, -1):
            if remaining[pos - 1] != "-":
                continue
            if sum(1 for c in remaining[pos:] if c.isalnum()) < 4:
                continue
            if W(remaining[:pos]) <= limit:
                best = pos
                break
        if best < 1:
            lo, hi = 1, len(remaining) - 1
            best = 1
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = remaining[:mid]
                if mid < len(remaining) and remaining[mid] == "-":
                    cand = remaining[:mid + 1]
                if W(cand) <= limit:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            while best >= 1 and sum(1 for c in remaining[best:] if c.isalnum()) < 4:
                best -= 1
        if best < 1:
            # Tidak bisa dipecah lagi tanpa meninggalkan potongan <4 huruf:
            # biarkan sisa ini utuh sebagai potongan terakhir.
            chunks.append(remaining)
            break
        chunk = remaining[:best]
        rest = remaining[best:]
        # Pertahankan '-' yang memang sudah ada di teks; pemenggalan otomatis
        # tidak menambah tanda hubung baru.
        if rest.startswith("-"):
            chunk += "-"
            rest = rest[1:]
        chunks.append(chunk)
        remaining = rest
    return chunks or [word]


def _fallback_split_line(draw, text, limit, primary_font, fallback_fonts):
    def W(s):
        return _fallback_measure_piece(draw, s, primary_font, fallback_fonts)

    text = str(text)
    if W(text) <= limit:
        return [text]
    # Aturan luberan: hitung semua glyph terlihat yang tidak muat.
    fit = 0
    for idx in range(1, len(text) + 1):
        if W(text[:idx]) <= limit:
            fit = idx
        else:
            break
    if sum(1 for c in text[fit:] if not c.isspace()) <= _BATAS_HURUF_MELUBER:
        return [text]

    tokens = text.split()
    if len(tokens) <= 1:
        if len([c for c in text if c.isalnum()]) <= 4:
            return [text]
        return _fallback_hyphen_word(draw, text, limit, primary_font, fallback_fonts)
    lines, cur = [], ""
    for tok in tokens:
        cand = (cur + " " + tok).strip()
        if W(cand) <= limit:
            cur = cand
            continue
        if cur:
            lines.append(cur)
            cur = ""
        if W(tok) <= limit:
            cur = tok
        elif len([c for c in tok if c.isalnum()]) <= 4:
            if cur:
                lines.append(cur)
                cur = ""
            lines.append(tok)
        else:
            pieces = _fallback_hyphen_word(draw, tok, limit, primary_font, fallback_fonts)
            lines.extend(pieces[:-1])
            cur = pieces[-1]
    if cur:
        lines.append(cur)
    return lines or [text]


def _plan_fallback_row(draw, text, primary_font, fallback_fonts, center_x,
                       baseline, stroke_w):
    """Susun satu baris (bisa campur font) di tengah ``center_x``.

    Mengembalikan (x_awal, runs, bbox) tanpa menggambar, supaya posisi semua
    baris bisa dikoreksi vertikal sebelum digambar.
    """
    runs = _fallback_runs_for(draw, text, primary_font, fallback_fonts)
    widths = [draw.textlength(t, font=f) for t, f in runs]
    total = sum(widths)
    x = center_x - total / 2.0
    rx = x
    placed = []
    bbox = None
    for (run_text, run_font), width in zip(runs, widths):
        placed.append((rx, run_text, run_font))
        rb = draw.textbbox(
            (rx, baseline), run_text, font=run_font, anchor="ls",
            stroke_width=stroke_w,
        )
        if bbox is None:
            bbox = [rb[0], rb[1], rb[2], rb[3]]
        else:
            bbox = [
                min(bbox[0], rb[0]), min(bbox[1], rb[1]),
                max(bbox[2], rb[2]), max(bbox[3], rb[3]),
            ]
        rx += width
    if bbox is None:
        bbox = [x, baseline, x, baseline]
    return x, placed, [int(v) for v in bbox]


def _draw_fallback_with_shifts(draw, layouts, line_shifts, primary_font,
                               fallback_fonts, balloon_box, spacing,
                               fill, stroke_w, stroke_fill):
    """Gambar teks fallback + aturan hyphen saat baris keluar balon.

    - Geseran per baris di-clamp ke dalam balon bila barisnya sebenarnya muat,
      sehingga baris tidak terdorong keluar / tidak sejajar tengah.
    - Jika baris memang lebih lebar dari balon, pecah di titik hyphen yang
      wajar lalu setiap potongan dipusatkan di dalam balon (bukan menempel
      tepi kiri/kanan).
    - Blok yang bertambah tinggi digeser ke atas seperlunya agar tetap masuk
      balon secara vertikal.
    """
    balloon = [int(v) for v in balloon_box] if balloon_box else None
    ascent, descent = primary_font.getmetrics()
    line_step = ascent + descent + spacing
    inner_l = inner_r = None
    inner_width = None
    if balloon:
        inner_l = balloon[0] + 1
        inner_r = balloon[2] - 1
        inner_width = max(1, inner_r - inner_l)
    block_center_x = None
    if balloon:
        block_center_x = (balloon[0] + balloon[2]) / 2.0
    elif layouts:
        block_center_x = (
            layouts[0]["bbox"][0] + layouts[0]["bbox"][2]
        ) / 2.0

    rows = []
    extra_y = 0.0
    for layout in layouts:
        base_bb = layout["bbox"]
        base_width = base_bb[2] - base_bb[0]
        dx = 0 if not line_shifts else int(line_shifts.get(layout["i"], 0))

        # Saat solver overlap memberi line_shifts, hormati dx-nya: jangan
        # pusatkan ulang dan jangan pecah baris lagi. Baris tanpa shift tetap
        # di layout aslinya. Tanpa line_shifts, perilaku clamp balon lama
        # dipertahankan.
        if balloon:
            if not line_shifts:
                if base_width <= inner_width:
                    lo = inner_l - base_bb[0]
                    hi = inner_r - base_bb[2]
                    if lo <= hi and not (lo <= dx <= hi):
                        # Geseran yang membuat baris keluar balon diabaikan;
                        # baris kembali ke posisi tengah layout-nya.
                        dx = 0 if lo <= 0 <= hi else max(lo, min(hi, dx))
                else:
                    # Baris sudah lebih lebar dari balon: pusatkan di balon.
                    dx = int(round(
                        block_center_x - (base_bb[0] + base_bb[2]) / 2.0
                    ))
            else:
                # Clamp tidak membatalkan shift: geseran solver tetap dipakai,
                # hanya dibatasi agar luberan <= _MAX_SPILL_OVERLAP.
                # Font tidak diubah.
                spill = _MAX_SPILL_OVERLAP
                lo = int(math.ceil(
                    (balloon[0] - spill) - base_bb[0]
                ))
                hi = int(math.floor(
                    (balloon[2] + spill) - base_bb[2]
                ))
                if lo <= hi:
                    dx = max(lo, min(hi, int(dx)))
                else:
                    # Baris sendiri lebih lebar dari balon + toleransi:
                    # pilih posisi yang meminimalkan luberan (tengah balon).
                    dx = int(round(
                        block_center_x - (base_bb[0] + base_bb[2]) / 2.0
                    ))

        pieces = None
        if balloon and base_width > inner_width and not line_shifts:
            # Baris memang lebih lebar dari balon: pecah, lalu pusatkan tiap
            # potongan di balon (bukan menempel di tepi tempat baris tergeser).
            split_w = max(8.0, inner_width - 2.0 * max(1.0, float(stroke_w)))
            pieces = _fallback_split_line(
                draw, layout["text"], split_w, primary_font, fallback_fonts
            )
            if len(pieces) <= 1:
                pieces = None

        if pieces:
            yy = layout["baseline"] + extra_y
            for k, piece in enumerate(pieces):
                _, runs, bbox = _plan_fallback_row(
                    draw, piece, primary_font, fallback_fonts,
                    block_center_x, yy, stroke_w,
                )
                # Jaga potongan yang lebih kecil tetap dekat posisi baris asal
                # namun tidak keluar dari balon.
                if balloon:
                    w = bbox[2] - bbox[0]
                    cx = block_center_x
                    if w <= inner_width:
                        cx = max(inner_l + w / 2.0,
                                 min(inner_r - w / 2.0, cx))
                    if abs(cx - block_center_x) > 0.01:
                        _, runs, bbox = _plan_fallback_row(
                            draw, piece, primary_font, fallback_fonts,
                            cx, yy, stroke_w,
                        )
                rows.append({
                    "layout_i": layout["i"], "text": piece,
                    "baseline": yy, "runs": runs, "bbox": bbox,
                    "start_x": runs[0][0] if runs else block_center_x,
                })
                if k < len(pieces) - 1:
                    yy += line_step
            extra_y += (len(pieces) - 1) * line_step
        else:
            yy = layout["baseline"] + extra_y
            runs = [
                (x + dx, run_text, run_font)
                for x, run_text, run_font in layout["runs"]
            ]
            bb = [
                int(base_bb[0] + dx), int(base_bb[1] + extra_y),
                int(base_bb[2] + dx), int(base_bb[3] + extra_y),
            ]
            rows.append({
                "layout_i": layout["i"], "text": layout["text"],
                "baseline": yy, "runs": runs, "bbox": bb,
                "start_x": layout["start_x"] + dx,
            })

    # Koreksi vertikal: bila baris tambahan mendorong blok keluar bawah balon,
    # geser seluruh blok ke atas sejauh ruang yang masih tersedia.
    if balloon and rows:
        min_y = min(r["bbox"][1] for r in rows)
        max_y = max(r["bbox"][3] for r in rows)
        if max_y > balloon[3] - 1:
            over = max_y - (balloon[3] - 1)
            room_up = max(0, min_y - (balloon[1] + 1))
            dy = -min(over, room_up)
            if dy:
                for r in rows:
                    r["baseline"] += dy
                    r["bbox"] = [
                        r["bbox"][0], r["bbox"][1] + int(dy),
                        r["bbox"][2], r["bbox"][3] + int(dy),
                    ]

    drawn = []
    for r in rows:
        for x, run_text, run_font in r["runs"]:
            draw.text(
                (x, r["baseline"]), run_text, font=run_font,
                fill=fill, anchor="ls", stroke_width=stroke_w,
                stroke_fill=stroke_fill,
            )
        bb = [int(v) for v in r["bbox"]]
        drawn.append({
            "i": r["layout_i"], "text": r["text"],
            "x": r["start_x"], "y": r["baseline"],
            "anchor": "ls", "bbox": bb, "draw_bbox": bb,
            "font": int(getattr(primary_font, "size", 0)),
            "balloon": balloon,
        })
    return drawn


def _draw_multiline_with_fallback(draw, text, primary_font, fallback_fonts,
                                  left_x, top_y, text_width, text_height,
                                  spacing, fill, stroke_w, stroke_fill,
                                  line_shifts=None, layouts=None):
    """Draw centred multiline text, switching fonts per unsupported glyph."""
    if layouts is None:
        layouts = _fallback_line_layouts(
            draw, text, primary_font, fallback_fonts,
            left_x, top_y, text_width, text_height, spacing, stroke_w,
        )
    for layout in layouts:
        dx = 0 if not line_shifts else line_shifts.get(layout["i"], 0)
        for x, run_text, run_font in layout["runs"]:
            draw.text(
                (x + dx, layout["baseline"]), run_text, font=run_font,
                fill=fill, anchor="ls", stroke_width=stroke_w,
                stroke_fill=stroke_fill,
            )


def tulis_teks_di_balon(draw, text, x1, y1, x2, y2, target_language=None,
                        text_color=(0, 0, 0), stroke_color=(255, 255, 255),
                        shape="rect", width_fn=None, outline=True, min_font_size=None,
                        strict_min_font=False, free_text=False, max_line_width=None,
                        balloon_box=None, quiet=False,
                        measure_only=False, return_lines=False, line_shifts=None,
                        forced_font_size=None, text_align="center",
                        rewrap_lines=None):
    text = str(text).strip()
    align = str(text_align or "center").strip().lower()
    if align not in ("left", "center", "right"):
        align = "center"
    forced_size = None
    if forced_font_size is not None:
        try:
            forced_size = max(6, int(forced_font_size))
        except (TypeError, ValueError):
            forced_size = None
    lang_key = target_language.lower() if target_language else ""
    if lang_key == "jepang":
        lang_key = "japanese"
    if text:
        base_font = get_font_for_text(text, 32, target_language)
        # The vertical Japanese renderer draws with one font only, so symbols
        # it cannot render are replaced/dropped instead of mixed in.
        fallbacks = [] if lang_key == "japanese" else get_symbol_fonts(32)
        text = sanitize_render_text(text, base_font, fallbacks)
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)
    setting = pilih_setting_teks(box_width, box_height, text)

    if min_font_size:
        floor = max(6, int(min_font_size))
        if strict_min_font:
            # The GUI minimum cannot exceed the automatic maximum for the bubble.
            floor = min(floor, int(setting["max_font"]))
        else:
            # Never let the floor exceed what the bubble can physically hold.
            cap = max(8, int(min(box_width, box_height) * 0.25))
            floor = min(floor, cap)
        setting["min_font"] = max(setting["min_font"], floor)
        setting["font_floor"] = floor

    lang_key = target_language.lower() if target_language else ""
    if lang_key == "jepang":
        lang_key = "japanese"

    if lang_key == "japanese":
        tulis_teks_jepang_vertikal(draw, text, get_font_for_text, x1, y1, x2, y2, setting,
                                   outline=outline, free_text=free_text)
        return

    if forced_size is None and teks_vertikal_cocok(
        text, box_width, box_height, free_text=free_text,
        balloon_box=balloon_box,
    ):
        return tulis_teks_vertikal_latin(
            draw, text, x1, y1, x2, y2, setting, target_language,
            text_color, stroke_color, outline=outline, free_text=free_text,
            balloon_box=balloon_box, measure_only=measure_only,
            return_lines=return_lines, line_shifts=line_shifts,
        )

    if not has_non_latin(text):
        # Per user request: ALL Latin text is uppercase so the glyphs always
        # come from the single manga font (the font's lowercase can differ and
        # the model may return mixed case).  CJK/non-Latin is untouched.
        text = text.upper()

    max_w = box_width * setting["skala_w"]
    max_h = box_height * setting["skala_h"]

    # "Kata utuh, boleh sedikit keluar": ukuran font SELALU dihitung dengan
    # kata utuh, baik hyphenation menyala maupun mati.  Dengan begitu font
    # tidak ikut mengecil hanya karena satu kata panjang.  Hyphenation (kalau
    # diaktifkan) hanya dipakai untuk memotong kata yang BENAR-BENAR keluar
    # dari balon; kata yang masih muat tetap utuh.
    whole_words = bool(getattr(config, "larang_potong_per_huruf", False))
    boleh_potong = not whole_words
    luber = max(1.0, float(getattr(config, "faktor_meluber_teks", 1.5) or 1.5))
    # Ukuran font diuji terhadap lebar penerimaan yang lebih longgar
    # (area teks × faktor meluber), sehingga teks boleh sedikit keluar dari
    # balon alih-alih menjadi kecil.
    fit_w = max_w * luber
    # Batas lebar untuk MEMOTONG kata: hanya kata yang lebih lebar dari
    # BALON yang dipotong.  Kata yang masih muat di balon tetap utuh walau
    # melewati kolom desain yang lebih sempit.
    # Toleransi 2%: kata yang hanya menyentuh tepi balon TIDAK dipotong;
    # hanya kata yang benar-benar keluar dari balon yang dipecah.
    if balloon_box:
        hyphen_w = max(
            1.0, (float(balloon_box[2]) - float(balloon_box[0])) * 1.02
        )
    else:
        hyphen_w = max(1.0, float(box_width) * 1.02)
    # Neighbour-aware cap: never let a long word spill onto the balloon next
    # door.  The caller passes the widest line that still fits in the empty
    # space beside this bubble (page edge / other balloons included).  We
    # never cap below the normal text area, so tight layouts behave exactly
    # as before.
    if max_line_width is not None:
        fit_w = max(max_w, min(fit_w, float(max_line_width)))
    profile = width_fn or _shape_width_profile(shape)

    def _fits_shape(wrapped_text, font, width_limit=None):
        limit = fit_w if width_limit is None else width_limit
        lines = [ln for ln in str(wrapped_text).split("\n") if ln.strip()]
        if not lines:
            return True
        count = len(lines)
        for idx, line in enumerate(lines):
            # Y position of this line inside the box (0..1).
            t = (idx + 0.5) / count
            allowed = limit * float(profile(t))
            line_w = _measure_text_bbox(font, line)[2]
            if line_w > allowed * 1.02:
                return False
        return True

    min_font_size = setting["min_font"]
    max_font_size = setting["max_font"]
    hyphenation_on = not whole_words

    (
        best_font_size, best_wrap, best_spacing,
        best_fit, best_filled, best_nohyphen,
    ) = _pick_font_size_cached(
        text, target_language, max_w, max_h, fit_w,
        max_font_size, min_font_size, float(setting["spacing_ratio"]),
        shape, width_fn, str(getattr(config, "FONT_MANGA", "") or ""),
        whole_words,
    )

    # Hyphenation aktif (larang_potong_per_huruf=False): utamakan ukuran font
    # yang membuat SETIAP kata muat utuh (tanpa dipenggal). Dengan begitu teks
    # pendek di balon besar tetap satu baris besar (mengikuti balon) alih-alih
    # dipecah jadi kolom kecil. Hanya turun ke pemenggalan kalau satu kata
    # sangat panjang sehingga font utuh jauh lebih kecil (< 60% dari yang
    # paling besar yang muat), supaya teks tidak jadi kekecilan.
    use_nohyphen = (
        hyphenation_on
        and best_nohyphen is not None
        and (best_fit is None or best_nohyphen[0] >= best_fit[0] * 0.6)
    )

    if use_nohyphen:
        best_font_size, best_wrap, best_spacing = best_nohyphen[:3]
    elif best_fit is not None:
        if (
            best_filled is not None
            and best_filled[0] >= best_fit[0] * 0.6
        ):
            # Font terbesar yang muat ternyata bikin kolom sempit (1-2 kata
            # per baris). Turun ke font yang masih wajar (>= 60% ukurannya)
            # tapi mengisi lebar balon >= 70%, biar teks tidak memanjang
            # vertikal di balon yang lebar.
            best_font_size, best_wrap, best_spacing = best_filled[:3]
        else:
            best_font_size, best_wrap, best_spacing = best_fit[:3]

    def _layout(size, wrap_width=None):
        """Susun ulang teks untuk satu ukuran font (wrap + ukuran nyata)."""
        batas = max_w if wrap_width is None else wrap_width
        _font = get_font_for_text(text, size, target_language)
        _spacing = max(1, int(size * setting["spacing_ratio"]))
        # Di sini hyphenation boleh aktif, tetapi hanya memotong kata yang
        # lebih lebar dari balon (hyphen_w). Kata lain tetap utuh.
        _wrap = bungkus_teks_per_kata(
            draw, text, _font, batas,
            allow_hyphen=boleh_potong, split_w=hyphen_w,
        )
        _bbox = hitung_bbox_multiline(
            draw, _wrap, _font, _spacing,
            _outline_width(size, free_text) if outline else 0,
        )
        return _font, _spacing, _wrap, _bbox[2] - _bbox[0], _bbox[3] - _bbox[1]

    def _muat(w, h, wrapped, fnt, width_limit=None, height_limit=None):
        return (
            w <= (fit_w if width_limit is None else width_limit)
            and h <= (max_h if height_limit is None else height_limit)
            and _fits_shape(wrapped, fnt, width_limit)
        )

    floor_size = int(setting.get("font_floor", 6))
    if forced_size is not None:
        floor_size = forced_size
        best_font_size = forced_size
        font, best_spacing, best_wrap, text_width, text_height = _layout(
            forced_size
        )
    else:
        best_font_size = max(floor_size, int(best_font_size * setting["font_scale"]))
        font, best_spacing, best_wrap, text_width, text_height = _layout(best_font_size)

    # Toleransi 2%: teks boleh menyentuh tepi balon sedikit (beberapa piksel)
    # tanpa dianggap meluber, supaya balon yang sebelumnya sudah rapi tidak
    # ikut dikecilkan hanya karena selisih 1-3px.
    _TOLERANSI_BALON = 0.02

    def _di_luar_balon(w, h, toleransi=None):
        """True kalau teks (di tengah kotak gambar) keluar dari kotak BALON.

        Margin desain (skala_w/skala_h) hanya 76-78% kotak gambar, jadi teks
        yang melewati margin itu belum tentu keluar balon.  Yang harus
        diperbaiki hanya teks yang benar-benar menembus balon; kalau masih di
        dalam, biarkan ukuran font apa adanya.
        """
        if not balloon_box:
            return w > box_width or h > box_height
        tol = _TOLERANSI_BALON if toleransi is None else float(toleransi)
        bx1, by1, bx2, by2 = [float(v) for v in balloon_box]
        gx = (bx2 - bx1) * tol
        gy = (by2 - by1) * tol
        lx = x1 + (box_width - w) / 2.0
        ty = y1 + (box_height - h) / 2.0
        return (
            lx < bx1 - gx or ty < by1 - gy
            or lx + w > bx2 + gx or ty + h > by2 + gy
        )

    def _di_luar_balon_vertikal(h, toleransi=None):
        """True kalau teks keluar balon secara ATAS/BAWAH saja.

        Dipakai saat pemenggalan kata dimatikan (whole words): kata utuh
        boleh melebar ke samping seperti sebelumnya, yang penting teks tidak
        menembus atas/bawah balon.
        """
        if not balloon_box:
            return h > box_height
        tol = _TOLERANSI_BALON if toleransi is None else float(toleransi)
        by1, by2 = float(balloon_box[1]), float(balloon_box[3])
        gy = (by2 - by1) * tol
        ty = y1 + (box_height - h) / 2.0
        return ty < by1 - gy or ty + h > by2 + gy

    # "Paksa teks masuk balon" (mode ikuti balloon).  FONT MINIMAL adalah
    # preferensi, bukan hak mutlak: kalau narasi panjang jatuh di kolom sempit,
    # font minimum membuat teks meluber keluar balon.  Saat itu terjadi, cari
    # ukuran terbesar yang benar-benar MUAT di dalam balon -- walau harus turun
    # di bawah font minimal.  Balon yang teksnya masih di dalam TIDAK ikut
    # dikecilkan.
    #
    # Lebar TIDAK dipakai sebagai syarat mengecilkan font: kata utuh boleh
    # melebar (dan kata yang benar-benar keluar balon sudah dipotong oleh
    # hyphenation).  Yang perlu diperbaiki hanya luberan ATAS/BAWAH.
    perlu_paksa = (
        forced_size is None and _di_luar_balon_vertikal(text_height)
    )
    if perlu_paksa:
        # Ruang normal (skala_w/skala_h) terlalu sempit untuk teks sepanjang
        # ini.  Longgarkan lebar ke 95% kotak gambar, tetapi lebar/tinggi tetap
        # dibatasi kotak BALON (97%) supaya teks tidak keluar balon.
        if balloon_box:
            batas_w = (float(balloon_box[2]) - float(balloon_box[0])) * (
                1.0 + _TOLERANSI_BALON
            )
            batas_h = (float(balloon_box[3]) - float(balloon_box[1])) * (
                1.0 + _TOLERANSI_BALON
            )
        else:
            batas_w = box_width * 1.20
            batas_h = box_height * 1.20
        luas_w = min(box_width * 0.95, batas_w)
        luas_h = batas_h
        if balloon_box:
            # Sisakan margin ~2% dari tinggi balon supaya baris terakhir tidak
            # menempel/menembus garis balon.
            luas_h = (float(balloon_box[3]) - float(balloon_box[1])) * 0.98
        pilihan = None
        for size in range(min(best_font_size, max_font_size) - 1, 10, -1):
            kandidat = _layout(size, luas_w)
            # Hanya tinggi yang dibatasi; kata utuh boleh melebar.
            cocok = (
                kandidat[4] <= luas_h
                and not _di_luar_balon_vertikal(kandidat[4], 0.0)
            )
            if cocok:
                pilihan = (size,) + kandidat
                break
        if pilihan is None and best_fit is not None and int(best_fit[0]) < best_font_size:
            # Area longgar pun tidak muat: pakai ukuran yang muat di area normal,
            # tetapi tetap dibatasi minimal 11px.
            fallback_size = max(11, int(best_fit[0]))
            if fallback_size < best_font_size:
                pilihan = (fallback_size,) + _layout(fallback_size)
        if pilihan is not None:
            best_font_size = pilihan[0]
            font, best_spacing, best_wrap = pilihan[1], pilihan[2], pilihan[3]
            text_width, text_height = pilihan[4], pilihan[5]
            if not quiet:
                print(
                    f"  [Font] teks dipaksa masuk balon: {best_font_size}px, "
                    f"{text_height}/{int(box_height)}px tinggi "
                    f"(font minimal {floor_size}px tidak muat)."
                )

    if strict_min_font and (
        text_width > box_width * 1.25 or text_height > box_height * 1.25
    ):
        if not quiet:
            print(
                f"  [Font] teks {best_font_size}px lebih besar dari kotak "
                f"({text_width / box_width:.0%} x {text_height / box_height:.0%}); "
                "font minimal dipertahankan, luberan diterima."
            )

    # Pecah baris tertentu menjadi beberapa potong tanpa mengubah font.
    # Dilakukan sebelum line_items dibuat agar solver overlap melihat
    # potongan yang sama dengan yang akhirnya digambar.
    if rewrap_lines:
        _rw_stroke = _outline_width(best_font_size, free_text) if outline else 0
        _rw_lines = str(best_wrap).split("\n")
        _rw_changed = False
        for _raw_idx, _raw_w in sorted(
            ((int(k), float(v)) for k, v in dict(rewrap_lines).items()),
            key=lambda kv: -kv[0],
        ):
            if _raw_idx < 0 or _raw_idx >= len(_rw_lines):
                continue
            _line = _rw_lines[_raw_idx]
            _target = max(8.0, _raw_w)
            if _teks_muat(draw, _line, font, _target):
                continue

            def _force_split(_word):
                # Utamakan pemenggalan di batas sufiks umum agar hasil lebih
                # terbaca (mis. PADA/MU!, TINGGAL/KAN, SENDIRI/AN).
                # Dipakai hanya bila kedua potongan muat dalam lebar target.
                _m = re.match(
                    r"^([^\W\d_]+)([^\w\s]*)$", str(_word), re.UNICODE
                )
                if _m:
                    _base, _tail = _m.group(1), _m.group(2)
                    if _base.upper() == "MENUNGGU":
                        return [_word]
                    for _suf in ("KAN", "NYA", "LAH", "KU", "MU", "AN"):
                        if (
                            len(_base) > len(_suf) + 3
                            and _base.upper().endswith(_suf)
                        ):
                            _prefix = _base[:-len(_suf)]
                            _suffix = _base[-len(_suf):] + _tail
                            if (
                                _teks_muat(draw, _prefix, font, _target)
                                and _teks_muat(draw, _suffix, font, _target)
                            ):
                                return [_prefix, _suffix]
                if "-" not in str(_word):
                    return [_word]
                _pieces = potong_kata_panjang(
                    draw, _word, font, _target, allow_hyphen=True
                )
                return _pieces

            _tokens = _line.split()
            if len(_tokens) <= 1:
                _pieces = _force_split(_line)
            else:
                _pieces = []
                _cur = ""
                for _tok in _tokens:
                    _cand = (_cur + " " + _tok).strip()
                    if _teks_muat(draw, _cand, font, _target):
                        _cur = _cand
                        continue
                    if _cur:
                        _pieces.append(_cur)
                        _cur = ""
                    if _teks_muat(draw, _tok, font, _target):
                        _cur = _tok
                    else:
                        _tok_pieces = _force_split(_tok)
                        _pieces.extend(_tok_pieces[:-1])
                        _cur = _tok_pieces[-1]
                if _cur:
                    _pieces.append(_cur)
            if len(_pieces) > 1:
                if not quiet:
                    print(
                        f"  [Rewrap] baris {_raw_idx + 1} {_line!r} -> "
                        f"{_pieces!r} (lebar target {_target:.0f}px)."
                    )
                _rw_lines[_raw_idx:_raw_idx + 1] = _pieces
                _rw_changed = True
        if _rw_changed:
            best_wrap = "\n".join(_rw_lines)
            _rw_bbox = hitung_bbox_multiline(
                draw, best_wrap, font, best_spacing, _rw_stroke
            )
            text_width = _rw_bbox[2] - _rw_bbox[0]
            text_height = _rw_bbox[3] - _rw_bbox[1]

    center_x = x1 + (box_width - text_width) / 2
    center_y = y1 + (box_height - text_height) / 2

    # Stroke: mengikuti ukuran font. Teks bebas (di luar balon) lebih tebal
    # karena latarnya artwork; teks dalam balon cukup tipis-sedang.
    stroke_w = _outline_width(best_font_size, free_text) if outline else 0

    # Exact per-line boxes, matching the final renderer's line layout.  Needed
    # when only the lines that collide should be shifted, and to measure them.
    fallback_fonts = get_symbol_fonts(best_font_size)
    uses_fallback = _needs_fallback_drawing(best_wrap, font, fallback_fonts)
    fallback_layouts = None
    line_items = None
    if measure_only or return_lines or line_shifts or uses_fallback or align != "center":
        if uses_fallback:
            fallback_layouts = _fallback_line_layouts(
                draw, best_wrap, font, fallback_fonts,
                center_x, center_y, text_width, text_height, best_spacing,
                stroke_w,
            )
            if align != "center" and fallback_layouts:
                for layout in fallback_layouts:
                    if align == "left":
                        adx = x1 - layout["bbox"][0]
                    else:
                        adx = x2 - layout["bbox"][2]
                    if not adx:
                        continue
                    layout["start_x"] += adx
                    layout["runs"] = [
                        (rx + adx, rt, rf)
                        for rx, rt, rf in layout["runs"]
                    ]
                    lb = layout["bbox"]
                    layout["bbox"] = [
                        lb[0] + adx, lb[1], lb[2] + adx, lb[3]
                    ]
            if measure_only:
                return _fallback_line_items(
                    fallback_layouts, None, best_font_size, balloon_box
                )
            if return_lines:
                line_items = _fallback_line_items(
                    fallback_layouts, None, best_font_size, balloon_box
                )
        else:
            from PIL import ImageText
            image_text = ImageText.Text(
                best_wrap, font, draw.mode, best_spacing, None, None, None
            )
            if stroke_w:
                image_text.stroke(stroke_w, stroke_color)
            parts = image_text._split((center_x, center_y), None, "center")
            if align != "center":
                aligned_parts = []
                for part in parts:
                    pbb = draw.textbbox(
                        (part.x, part.y), part.text, font=font,
                        anchor=part.anchor, stroke_width=stroke_w,
                    )
                    if align == "left":
                        adx = x1 - pbb[0]
                    else:
                        adx = x2 - pbb[2]
                    aligned_parts.append(
                        part._replace(x=part.x + adx) if adx else part
                    )
                parts = aligned_parts
            line_items = []
            for idx, part in enumerate(parts):
                bbox = draw.textbbox(
                    (part.x, part.y), part.text, font=font,
                    anchor=part.anchor, stroke_width=stroke_w,
                )
                line_items.append({
                    "i": idx, "text": part.text, "x": part.x, "y": part.y,
                    "anchor": part.anchor, "bbox": [int(v) for v in bbox],
                    "font": int(best_font_size),
                    "balloon": [int(v) for v in balloon_box] if balloon_box else None,
                })
            if measure_only:
                return line_items

    if uses_fallback:
        drawn_fb = _draw_fallback_with_shifts(
            draw, fallback_layouts, line_shifts, font, fallback_fonts,
            balloon_box, best_spacing, text_color, stroke_w, stroke_color,
        )
        if return_lines:
            line_items = drawn_fb
    elif line_items is not None:
        balloon = [int(v) for v in balloon_box] if balloon_box else None
        ascent, descent = font.getmetrics()
        _ys = [it["y"] for it in line_items]
        _diffs = sorted(b - a for a, b in zip(_ys, _ys[1:]) if b - a > 0)
        line_h = (_diffs[len(_diffs) // 2] if _diffs
                  else ascent + descent + int(best_spacing))

        def _word_len(tok):
            return len(str(tok).strip(".,!?;:\u2026-"))

        def _split_line(word, width):
            """Hyphenate one line so every piece fits ``width`` pixels.

            Only words longer than 4 characters may be hyphenated; shorter
            words stay whole (they may stick out a little instead of being
            chopped into scraps).
            """
            tokens = str(word).split()
            if len(tokens) <= 1:
                if _word_len(word) <= 4:
                    return [str(word)]
                return potong_kata_panjang(
                    draw, str(word), font, max(8.0, width),
                    allow_hyphen=True,
                )
            lines, cur = [], ""
            for tok in tokens:
                cand = (cur + " " + tok).strip()
                if draw.textlength(cand, font=font) <= width:
                    cur = cand
                    continue
                if cur:
                    lines.append(cur)
                    cur = ""
                if draw.textlength(tok, font=font) <= width:
                    cur = tok
                elif _word_len(tok) <= 4:
                    if cur:
                        lines.append(cur)
                        cur = ""
                    lines.append(tok)
                else:
                    pieces = potong_kata_panjang(
                        draw, tok, font, max(8.0, width), allow_hyphen=True
                    )
                    lines.extend(pieces[:-1])
                    cur = pieces[-1]
            if cur:
                lines.append(cur)
            return lines or [str(word)]

        inner_l = inner_r = inner_width = None
        if balloon:
            inner_l = balloon[0] + 1
            inner_r = balloon[2] - 1
            inner_width = max(1, inner_r - inner_l)
        block_cx = (balloon[0] + balloon[2]) / 2.0 if balloon else center_x

        rows = []
        extra_y = 0
        for item in line_items:
            base_bb = item["bbox"]
            base_width = base_bb[2] - base_bb[0]
            dx = 0 if not line_shifts else line_shifts.get(item["i"], 0)

            # Saat solver overlap memberi line_shifts, hormati dx-nya: jangan
            # pusatkan ulang dan jangan pecah baris lagi. Baris tanpa shift
            # tetap di layout aslinya. Tanpa line_shifts, perilaku clamp balon
            # lama dipertahankan.
            if balloon:
                if not line_shifts:
                    if base_width <= inner_width:
                        lo = inner_l - base_bb[0]
                        hi = inner_r - base_bb[2]
                        if lo <= hi and not (lo <= dx <= hi):
                            # Geseran yang mendorong baris keluar balon
                            # diabaikan agar baris tetap sejajar tengah.
                            dx = 0 if lo <= 0 <= hi else max(lo, min(hi, dx))
                    else:
                        # Baris sudah lebih lebar dari balon: pusatkan.
                        dx = int(round(
                            block_cx - (base_bb[0] + base_bb[2]) / 2.0
                        ))
                else:
                    # Clamp tidak membatalkan shift: geseran solver tetap
                    # dipakai, hanya dibatasi agar luberan <= max spill.
                    spill = _MAX_SPILL_OVERLAP
                    lo = int(math.ceil(
                        (balloon[0] - spill) - base_bb[0]
                    ))
                    hi = int(math.floor(
                        (balloon[2] + spill) - base_bb[2]
                    ))
                    if lo <= hi:
                        dx = max(lo, min(hi, int(dx)))
                    else:
                        # Baris lebih lebar dari balon + toleransi: posisikan
                        # di tengah agar luberan kiri/kanan seimbang.
                        dx = int(round(
                            block_cx - (base_bb[0] + base_bb[2]) / 2.0
                        ))

            pieces = None
            if balloon and base_width > inner_width and not line_shifts:
                # Baris memang lebih lebar dari balon: pecah lalu pusatkan tiap
                # potongan (jangan menempel tepi kiri/kanan bekas posisi geser).
                split_w = max(
                    8.0, inner_width - 2.0 * max(1.0, float(stroke_w))
                )
                pieces = _split_line(item["text"], split_w)
                if len(pieces) <= 1:
                    pieces = None

            if pieces:
                yy = item["y"] + extra_y
                for k, piece in enumerate(pieces):
                    pbb = draw.textbbox(
                        (block_cx, yy), piece, font=font, anchor="ma",
                        stroke_width=stroke_w,
                    )
                    pbb = [int(v) for v in pbb]
                    rows.append({
                        "kind": "piece", "text": piece,
                        "cx": block_cx, "top": yy, "bbox": pbb,
                        "item": {
                            "i": item["i"], "text": piece,
                            "bbox": pbb, "draw_bbox": pbb,
                            "font": int(best_font_size),
                            "balloon": balloon,
                        },
                    })
                    if k < len(pieces) - 1:
                        yy += line_h
                extra_y += (len(pieces) - 1) * line_h
            else:
                yy = item["y"] + extra_y
                tx = item["x"] + dx
                bb = draw.textbbox(
                    (tx, yy), item["text"], font=font, anchor=item["anchor"],
                    stroke_width=stroke_w,
                )
                bb = [int(v) for v in bb]
                new_item = dict(item)
                new_item["draw_bbox"] = bb
                rows.append({
                    "kind": "normal", "text": item["text"],
                    "x": tx, "top": yy, "anchor": item["anchor"],
                    "bbox": bb, "item": new_item,
                })

        # Koreksi vertikal: bila baris tambahan mendorong blok keluar bawah
        # balon, geser seluruh blok ke atas seperlunya.
        if balloon and rows:
            min_y = min(r["bbox"][1] for r in rows)
            max_y = max(r["bbox"][3] for r in rows)
            if max_y > balloon[3] - 1:
                over = max_y - (balloon[3] - 1)
                room_up = max(0, min_y - (balloon[1] + 1))
                dy = -min(over, room_up)
                if dy:
                    dy_i = int(dy)
                    for r in rows:
                        r["top"] += dy_i
                        r["bbox"] = [
                            r["bbox"][0], r["bbox"][1] + dy_i,
                            r["bbox"][2], r["bbox"][3] + dy_i,
                        ]
                        r["item"]["bbox"] = list(r["bbox"])
                        if "draw_bbox" in r["item"]:
                            r["item"]["draw_bbox"] = list(r["bbox"])

        drawn_lines = []
        for r in rows:
            if r["kind"] == "piece":
                draw.text(
                    (r["cx"], r["top"]), r["text"], font=font,
                    fill=text_color, anchor="ma",
                    stroke_width=stroke_w, stroke_fill=stroke_color,
                )
            else:
                draw.text(
                    (r["x"], r["top"]), r["text"], font=font,
                    fill=text_color, anchor=r["anchor"],
                    stroke_width=stroke_w, stroke_fill=stroke_color,
                )
            drawn_lines.append(r["item"])
        line_items = drawn_lines
    else:
        draw.multiline_text(
            (center_x, center_y), best_wrap,
            fill=text_color, font=font, align="center", spacing=best_spacing,
            stroke_width=stroke_w, stroke_fill=stroke_color
        )

    if return_lines:
        return line_items
    return (
        int(center_x), int(center_y),
        int(center_x + text_width), int(center_y + text_height),
    )
