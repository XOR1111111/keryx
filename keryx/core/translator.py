import os
import cv2
import time
import json
import math
import re
import fitz
import zipfile
import shutil
import threading
import uuid
import concurrent.futures
import numpy as np
try:
    import rarfile
except ImportError:
    rarfile = None
from PIL import Image, ImageDraw, ImageFont
Image.init()

from keryx.core.yolo_onnx import YOLOONNX as YOLO
from keryx.core.providers.base import ProviderError
import keryx.core.config as config
from keryx.core.services import translation_cache, detect_cache, sfx_exclude, workspace
from keryx.core.services import editor_store
from keryx.core.services import api_pool_state
from keryx.core.services.rate_limiter import rate_limiter, QuotaExhaustedError
from keryx.core.services.image_service import (
    bersihkan_json_dari_gemini,
    buang_kotak_raksasa_palsu,
    gabung_kotak_tumpang_tindih, buang_kotak_ngawur, buang_kotak_sfx_dan_gambar,
    buat_crop_lega_tapi_tidak_nyamber, mask_luar_box_utama, tulis_teks_di_balon,
    pad_crop_dari_teks, kotak_crop_dari_hints, buat_crop_seperti_vision,
    imwrite_safe, chunk_crop_list, crop_has_readable_text,
    detect_bubble_shape, looks_like_dark_text_box,
    is_sfx_box, simpan_debug_crop_filter,
    teks_vertikal_cocok,
)


def _crop_shape_masks(boxes, page_mask):
    """Crop a full-page balloon mask to each unit box (key = int box)."""
    hints = {}
    if page_mask is None:
        return hints
    height, width = page_mask.shape[:2]
    for box in boxes:
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        local = page_mask[y1:y2, x1:x2]
        # Any ink is enough: plain and inverted balloons both qualify.
        if local.size and np.any(local):
            hints[(x1, y1, x2, y2)] = np.ascontiguousarray(local)

    return hints


def _unit_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-9, union)


def _unit_containment(inner, outer):
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    return inter / max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def _paper_ratio(image_bgr, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    crop = image_bgr[max(0, y1):y2, max(0, x1):x2]
    if crop is None or crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v, s = hsv[:, :, 2], hsv[:, :, 1]
    return float(((v > 170) & (s < 55)).mean())


def _no_skip_for(source_language) -> bool:
    """Japanese/Chinese sources never skip by "it is only a sound".

    The SFX skip logic exists for English, where the leftover text is already
    readable.  Kana/hanzi always need a translation, so every bubble of those
    sources is sent and a SKIP answer is retried until the model answers
    (meaningful interjections like Ah/Hmm stay, pure mechanical SFX may still
    end up SKIP).
    """
    return str(source_language or "").strip().lower() in ("japanese", "chinese")


def _assemble_translation_units(dets, image_bgr, mask_source="hybrid", image_name="image"):
    priority = {1: 3, 0: 2, 2: 1}
    keep = []
    for det in dets:
        cls = det.get("cls")
        if cls not in priority:
            continue
        clash = [
            other for other in keep
            if other["cls"] != cls and _unit_iou(other["box"], det["box"]) > 0.55
        ]
        if clash and priority[cls] <= priority[clash[0]["cls"]]:
            continue
        if clash:
            keep = [other for other in keep if other not in clash]
        keep.append(det)

    bubbles = [d for d in keep if d["cls"] == 0]
    texts = [d for d in keep if d["cls"] == 1]
    frees = [d for d in keep if d["cls"] == 2]

    units = []
    used_text = set()

    def _free_like(text_box, kind):
        x1, y1, x2, y2 = [int(v) for v in text_box]
        pad = max(4, int(min(x2 - x1, y2 - y1) * 0.06))
        return {
            "box": [max(0, x1 - pad), max(0, y1 - pad), x2 + pad, y2 + pad],
            "mode": "free",
            "kind": kind,
            "hints": [],
        }

    for tb in texts:
        parent = None
        best = 0.5
        for bubble in bubbles:
            score = _unit_containment(tb["box"], bubble["box"])
            if score > best:
                best = score
                parent = bubble
        if parent is None:
            continue
        used_text.add(id(tb))
        crop = image_bgr[
            max(0, tb["box"][1]):tb["box"][3],
            max(0, tb["box"][0]):tb["box"][2],
        ]
        if _paper_ratio(image_bgr, tb["box"]) < 0.35 and not looks_like_dark_text_box(crop):
            units.append(_free_like(tb["box"], "speech"))
        else:
            units.append({
                "box": list(parent["box"]),
                "mode": "bubble",
                "kind": "speech",
                "hints": [list(tb["box"])],
            })

    for tb in texts:
        if id(tb) in used_text:
            continue
        crop = image_bgr[
            max(0, tb["box"][1]):tb["box"][3],
            max(0, tb["box"][0]):tb["box"][2],
        ]
        if _paper_ratio(image_bgr, tb["box"]) < 0.35 and not looks_like_dark_text_box(crop):
            units.append(_free_like(tb["box"], "narration"))
        else:
            x1, y1, x2, y2 = [int(v) for v in tb["box"]]
            padx = max(10, int((x2 - x1) * 0.15))
            pady = max(8, int((y2 - y1) * 0.15))
            units.append({
                "box": [x1 - padx, y1 - pady, x2 + padx, y2 + pady],
                "mode": "bubble",
                "kind": "narration",
                "hints": [list(tb["box"])],
            })

    page_area = max(1, image_bgr.shape[1]) * max(1, image_bgr.shape[0])
    big_marked = 0
    for free in frees:
        fx1, fy1, fx2, fy2 = [int(v) for v in free["box"]]
        fx1, fy1 = max(0, fx1), max(0, fy1)
        fx2 = min(image_bgr.shape[1], fx2)
        fy2 = min(image_bgr.shape[0], fy2)
        # Box free-text yang menutupi lebih dari 30% halaman hampir pasti
        # artwork / noise yang keliru terdeteksi sebagai teks (bukan balon
        # maupun narasi).  Tandai dulu ke galeri Debug Filter + sfx_exclude
        # supaya pengguna bisa memilah (pulihkan bila ternyata panel narasi
        # besar yang sah) -- pembuangan sebenarnya terjadi di ``_dedupe_units``
        # (kalah overlap) dan/atau saat exclude list diterapkan.
        is_huge = (fx2 - fx1) * (fy2 - fy1) > 0.30 * page_area
        huge_restored = False
        if is_huge:
            crop = image_bgr[fy1:fy2, fx1:fx2]
            if crop.size:
                state = sfx_exclude.decision(image_name, (fx1, fy1, fx2, fy2))
                if state == "restored":
                    huge_restored = True
                else:
                    crop_name = simpan_debug_crop_filter(
                        image_name=image_name,
                        crop=crop,
                        box=(fx1, fy1, fx2, fy2),
                        alasan="besar",
                        mode="free",
                    )
                    sfx_exclude.register(
                        image_name, (fx1, fy1, fx2, fy2), crop_name, "besar"
                    )
                    big_marked += 1
        units.append({
            "box": list(free["box"]),
            "mode": "free",
            "kind": "free",
            "hints": [],
            # ``huge`` = box free-text >30% halaman (artwork/noise kandidat).
            # ``huge_restored`` = pengguna memulihkannya di galeri, jadi harus
            # benar-benar diterjemahkan (jangan dibuang oleh _dedupe_units).
            "huge": is_huge,
            "huge_restored": huge_restored,
        })

    for unit in units:
        # Integer key shared by coordinate_map, the mask maps and the renderer.
        unit["_key"] = tuple(int(v) for v in unit["box"])
    units, _dropped = _dedupe_units(units)
    units = _merge_same_balloon_units(units)

    # SFX / onomatope filter (class-aware path).  The legacy detector applied
    # ``buang_kotak_sfx_dan_gambar`` to every box, but RT-DETR units bypassed it,
    # so short "AH"/SFX crops reached the LLM.  Here we only *mark* the
    # candidates (crop saved to the Debug Filter gallery + box recorded in the
    # per-image exclude list).  The actual drop happens in ``_detect_page_units``
    # so it also applies to units restored from the detection cache, and a box
    # the user restored is sent to the LLM again.
    #
    # The filter is English-only.  Japanese/Chinese lettering is never dropped
    # automatically: every unit goes to the LLM and the prompt decides what is
    # meaningful dialogue (Ah/Hmm) versus pure mechanical SFX.
    filter_sfx = bool(getattr(config, "FILTER_SFX_AKTIF", True))
    src_lang = getattr(config, "SOURCE_LANGUAGE", "English")
    if filter_sfx and _no_skip_for(src_lang):
        filter_sfx = False
        print(
            f"  [Detect] sumber {src_lang}: filter SFX diabaikan, "
            "semua unit dikirim ke AI."
        )
    if filter_sfx:
        mode = getattr(config, "FILTER_SFX_MODE", "ringan")
        marked_units = 0
        semua_box = [[int(v) for v in u["box"]] for u in units]
        crop_pads = pad_crop_dari_teks(
            units,
            config.PAD_X_RATIO,
            config.PAD_Y_RATIO,
            min_pad=config.MIN_PAD,
        )
        for unit_idx, unit in enumerate(units):
            bx1, by1, bx2, by2 = [int(v) for v in unit["box"]]
            bx1, by1 = max(0, bx1), max(0, by1)
            bx2 = min(image_bgr.shape[1], bx2)
            by2 = min(image_bgr.shape[0], by2)
            if bx2 <= bx1 or by2 <= by1:
                continue
            pad_x, pad_y = (
                crop_pads[unit_idx]
                if unit_idx < len(crop_pads)
                else (max(config.MIN_PAD, int((bx2 - bx1) * config.PAD_X_RATIO)),
                      max(config.MIN_PAD, int((by2 - by1) * config.PAD_Y_RATIO)))
            )
            # Crop filter = crop yang dikirim ke API vision (teks/hints + skala).
            crop = buat_crop_seperti_vision(
                image_bgr,
                [bx1, by1, bx2, by2],
                unit.get("hints") or [],
                semua_box,
                pad_x,
                pad_y,
            )
            if crop.size and is_sfx_box(crop, mode):
                state = sfx_exclude.decision(image_name, (bx1, by1, bx2, by2))
                if state == "restored":
                    # Pengguna sudah memulihkan box ini: jangan tawar lagi.
                    continue
                crop_name = simpan_debug_crop_filter(
                    image_name=image_name,
                    crop=crop,
                    box=(bx1, by1, bx2, by2),
                    alasan="onomatope",
                    mode=mode,
                )
                sfx_exclude.register(
                    image_name, (bx1, by1, bx2, by2), crop_name, "onomatope"
                )
                marked_units += 1
        if marked_units:
            print(
                f"  [Detect] {marked_units} kandidat SFX/onomatope ditandai "
                f"(mode {mode}); buang kecuali dipulihkan di galeri debug."
            )

    # Hybrid masking is attached *after* dedupe, so a discarded duplicate can
    # never leave a stale mask behind (and never reach the renderer).
    for unit in units:
        unit["mask"] = None
    if mask_source in ("hybrid", "flood") and units:
        masks = _attach_balloon_masks(units, image_bgr)
        for unit in units:
            unit["mask"] = masks.get(unit["_key"])
    if big_marked:
        print(
            f"  [Detect] {big_marked} kandidat box-besar (>30% halaman) "
            "ditandai; buang kecuali dipulihkan di galeri debug."
        )
    return units


_KIND_PRIORITY = {"speech": 3, "narration": 2, "free": 1}


def _sfx_filter_active() -> bool:
    """True when the SFX filter may drop crops.

    The filter only exists for English: Japanese/Chinese lettering is never
    dropped automatically, whatever the saved setting says.
    """
    if not bool(getattr(config, "FILTER_SFX_AKTIF", True)):
        return False
    return not _no_skip_for(getattr(config, "SOURCE_LANGUAGE", "English"))


def _hint_rect(hint):
    try:
        return (int(hint[0]), int(hint[1]), int(hint[2]), int(hint[3]))
    except (TypeError, ValueError, IndexError):
        return None


def _hints_conflict(a, b, min_gap=4) -> bool:
    """True when two units carry clearly different lettering boxes.

    Overlapping badges can share one balloon (``text_bubble`` hints next to each
    other, or one full box plus a smaller slice).  Those units must all survive
    dedupe even when their balloon boxes overlap: dropping one loses its line.
    Hint boxes within ``min_gap`` px are treated as the same text.
    """
    ha = [_hint_rect(h) for h in (a.get("hints") or [])]
    hb = [_hint_rect(h) for h in (b.get("hints") or [])]
    ha = [h for h in ha if h]
    hb = [h for h in hb if h]
    if not ha or not hb:
        return False
    for (ax1, ay1, ax2, ay2) in ha:
        for (bx1, by1, bx2, by2) in hb:
            if (abs(ax1 - bx1) <= min_gap and abs(ay1 - by1) <= min_gap
                    and abs(ax2 - bx2) <= min_gap and abs(ay2 - by2) <= min_gap):
                return False
    return True


def _merge_same_balloon_units(units):
    """Combine every text box that belongs to one balloon into a single unit.

    RT-DETR reports a balloon's lettering several times: ``text_bubble`` boxes
    (one per line group, a full block plus one line) and parent-less narration
    boxes padded around the same words.  Each became its own unit with a
    slightly different box.  Downstream code keys the text hints by box, so
    those duplicates collapsed onto one hint: the other lines were never
    cropped, never erased, and the same translation was drawn on the same spot
    several times -- leftover English plus overlapping text.

    Units whose boxes belong to the same balloon (IoU/containment as in
    ``_dedupe_units``) are merged here instead of dropped: every hint rect is
    kept, so the crop, the erase mask and the placement box cover the whole
    lettering block, while the balloon still gets exactly one translation and
    one draw.  ``free`` units live outside any balloon and are never merged.
    """
    def _area(box):
        return max(1, box[2] - box[0]) * max(1, box[3] - box[1])

    def _same_balloon(box, other):
        return (
            _unit_iou(box, other) > 0.60
            or _unit_containment(box, other) > 0.90
            or _unit_containment(other, box) > 0.90
        )

    merged = []
    for unit in units:
        if unit.get("mode") == "free":
            merged.append(unit)
            continue

        box = [int(v) for v in unit["box"]]
        target = None
        for group in merged:
            if group.get("mode") == "free":
                continue
            if _same_balloon(box, [int(v) for v in group["box"]]):
                target = group
                break

        if target is None:
            copy = dict(unit)
            copy["box"] = list(box)
            copy["hints"] = [
                [int(v) for v in hb] for hb in (unit.get("hints") or [])
            ]
            merged.append(copy)
            continue

        hints = target["hints"]
        for hb in unit.get("hints") or []:
            rect = [int(v) for v in hb]
            if rect not in hints:
                hints.append(rect)
        if _KIND_PRIORITY.get(unit.get("kind"), 0) > _KIND_PRIORITY.get(
            target.get("kind"), 0
        ):
            target["kind"] = unit["kind"]
        target["huge_restored"] = bool(
            target.get("huge_restored") or unit.get("huge_restored")
        )
        target["huge"] = bool(target.get("huge") and unit.get("huge"))

        # Keep the largest box: that is the real balloon boundary.  A mask only
        # applies to the box it was cut for, so never borrow a smaller one.
        if _area(box) > _area(target["box"]):
            target["box"] = list(box)
            target["_key"] = tuple(box)
            target["mask"] = unit.get("mask")

    return merged


def _hints_by_box(boxes, hints):
    """Map balloon box -> text hints, unioning hints of duplicate boxes.

    ``_merge_same_balloon_units`` already removes duplicate boxes, but this map
    is the single link between crops, erase masks and placement.  If a future
    detector stage ever emits two units for one box again, the union keeps every
    line visible instead of silently dropping all but the last hint.
    """
    mapping = {}
    for box, unit_hints in zip(boxes, hints or []):
        key = tuple(int(v) for v in box)
        bucket = mapping.setdefault(key, [])
        for hb in unit_hints or []:
            rect = [int(v) for v in hb]
            if rect not in bucket:
                bucket.append(rect)
    return mapping


def _dedupe_units(units):
    """One translation per balloon: drop units that repeat a bigger unit.

    Detectors emit class conflicts and clipped duplicates (a bubble plus the
    same text as ``text_free``, a caption caught twice).  Sending both to the
    AI doubles the request and the inpaint, so the ranking is bubble units
    first, then IoU / containment, and the loser is removed without ever being
    rendered -- that is why ``coordinate_map`` never sees it.
    """
    kept = []
    dropped = []
    def _sort_key(unit):
        # Bubble: area TERBESAR didahulukan (``+area`` dengan ``reverse=True``).
        # Detektor sering memecah satu balon/narasi panjang jadi beberapa box
        # bersarang (box penuh + potongan per paragraf).  Dengan urutan ini box
        # penuh disimpan lebih dulu, lalu semua potongan di dalamnya dibuang oleh
        # cek containment (>0.90) -- tanpa ini, urutan terkecil-dulu membuat box
        # penuh tidak pernah dianggap duplikat dan semua potongan ikut digambar
        # sehingga teksnya bertumpuk.
        # Free text: area terkecil didahulukan -- saat dua free-text overlap,
        # box kecil (teks sah) menang dan box besar (biasanya noise) dibuang.
        # Pengecualian: box free-text besar yang DIPULIHKAN pengguna di galeri
        # (``huge_restored``) didahulukan, supaya ia diterjemahkan utuh dan box
        # kecil yang tertutup penuh olehnya dibuang.
        area = (unit["box"][2] - unit["box"][0]) * (unit["box"][3] - unit["box"][1])
        bubble_rank = 1 if unit["mode"] == "bubble" else 0
        huge_restored = 1 if unit.get("huge_restored") else 0
        if unit["mode"] == "free":
            return (bubble_rank, huge_restored, _KIND_PRIORITY.get(unit["kind"], 0), -area)
        return (bubble_rank, huge_restored, _KIND_PRIORITY.get(unit["kind"], 0), area)

    ranked = sorted(units, key=_sort_key, reverse=True)
    for unit in ranked:
        duplicate = False
        for other in kept:
            if not unit.get("huge_restored") and not _hints_conflict(unit, other) and (
                _unit_iou(unit["box"], other["box"]) > 0.60
                or _unit_containment(unit["box"], other["box"]) > 0.90
            ):
                duplicate = True
                break
            if unit["mode"] == "free" and other["mode"] == "free":
                # Box free-text besar yang DIPULIHKAN (``huge_restored``) harus
                # diterjemahkan utuh.  Box kecil lain yang tertutup penuh olehnya
                # dibuang supaya tidak bertumpuk; box besar itu sendiri tidak
                # pernah dibuang karena overlap.
                if unit.get("huge_restored"):
                    continue
                if other.get("huge_restored") and _unit_containment(
                    unit["box"], other["box"]
                ) > 0.80:
                    duplicate = True
                    break
                # Dua free-text yang saling tumpang tindih dirender ganda di
                # tempat yang sama dengan ukuran beda -> teks sama tampil
                # berulang.  Sorting sudah mendahulukan unit free yang lebih
                # kecil (teks sah), jadi di sini ``unit`` cenderung yang lebih
                # besar; buang bila overlap melebihi ambang IoU ATAU salah satu
                # containment (bukan hanya saat centernya di dalam box lain,
                # yang dulu lolos untuk overlap tipis).
                if (
                    _unit_iou(unit["box"], other["box"]) > 0.25
                    or _unit_containment(unit["box"], other["box"]) > 0.35
                    or _unit_containment(other["box"], unit["box"]) > 0.35
                ):
                    duplicate = True
                    break
                cx = (unit["box"][0] + unit["box"][2]) / 2.0
                cy = (unit["box"][1] + unit["box"][3]) / 2.0
                ox1, oy1, ox2, oy2 = other["box"]
                if ox1 <= cx <= ox2 and oy1 <= cy <= oy2:
                    duplicate = True
                    break
        if not duplicate:
            kept.append(unit)
        else:
            dropped.append(unit)
    return kept, dropped


_HYBRID_SEG_CONF = 0.10
_HYBRID_SEG_IOU = 0.65
# A segmented balloon explains a unit when it intersects the unit box at all
# (RT-DETR often trims the box to the lettering) and the shapes agree: either
# direction contains the other, the IoU is high enough, or it covers the text
# hint.  A pure containment test was too strict on page 047 (1 of 10 masks).
_HYBRID_MIN_SCORE = 0.30


def _intersection_area(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return float(iw * ih)


def _hybrid_match_score(unit_box, hint_boxes, balloon_box):
    inter = _intersection_area(unit_box, balloon_box)
    if inter <= 0:
        return 0.0
    unit_area = max(1.0, (unit_box[2] - unit_box[0]) * (unit_box[3] - unit_box[1]))
    balloon_area = max(
        1.0, (balloon_box[2] - balloon_box[0]) * (balloon_box[3] - balloon_box[1])
    )
    score = max(
        _unit_iou(unit_box, balloon_box),
        inter / min(unit_area, balloon_area),
        inter / unit_area,
    )
    for hint in hint_boxes or []:
        hint = [int(v) for v in hint]
        hint_area = max(1.0, (hint[2] - hint[0]) * (hint[3] - hint[1]))
        covered = _intersection_area(hint, balloon_box) / hint_area
        if covered > 0.5:
            score = max(score, covered)
    return score


_HYBRID_SEG_DETECTOR = None
_HYBRID_SEG_LOCK = threading.Lock()


def _detect_balloon_masks(img):
    """Segmentation pass for balloon contours (MangaLens PyTorch).

    RT-DETR decides *what* is a unit and what class it has; MangaLens only
    supplies a real balloon outline so letters-only cleanup can stop at the
    ink line instead of at a rectangle.  Any failure is non-fatal: units then
    fall back to the rectangular inset guard.
    """
    global _HYBRID_SEG_DETECTOR
    from keryx.core.detectors import create_detector

    try:
        with _HYBRID_SEG_LOCK:
            if _HYBRID_SEG_DETECTOR is None:
                _HYBRID_SEG_DETECTOR = create_detector(
                    "mangalens", auto_download=False, allow_fallback=False
                )
            seg = _HYBRID_SEG_DETECTOR
        results = seg.predict(
            source=img,
            conf=_HYBRID_SEG_CONF,
            iou=_HYBRID_SEG_IOU,
            verbose=False,
        )
    except Exception as exc:
        print(f"  [Detect] mask mangalens tidak tersedia ({exc}); pakai inset kotak.")
        return [], None

    balloons = []
    page_mask = None
    for box in results[0].boxes:
        mask = getattr(box, "mask", None)
        if mask is None:
            continue
        bx1, by1, bx2, by2 = [int(v) for v in box.xyxy[0]]
        balloons.append([bx1, by1, bx2, by2])
        if page_mask is None:
            page_mask = np.zeros(mask.shape[:2], dtype=np.uint8)
        if page_mask.shape == mask.shape:
            np.maximum(page_mask, mask, out=page_mask)
    return balloons, page_mask


def _attach_balloon_masks(units, img):
    """Attach a balloon contour to every bubble unit.

    ``hybrid`` uses the bundled MangaLens segmentation model; ``flood`` builds
    the same kind of box-local contour from the local paper flood instead, so
    no segmentation model is loaded.  ``free`` units and unmatched bubbles stay
    ``None`` so ``build_inpaint_masks`` keeps using the rectangular stages.
    """
    if not units:
        return {}
    mode = str(getattr(config, "BUBBLE_MASK_SOURCE", "hybrid") or "hybrid").lower()
    if mode == "flood":
        from keryx.core.services.image_service import detect_flood_bubble_mask

        masks = {}
        for unit in units:
            masks[unit["_key"]] = None
            if unit["mode"] != "bubble":
                continue
            local = detect_flood_bubble_mask(
                img, unit["box"], unit.get("hints")
            )
            if local is not None and np.any(local):
                masks[unit["_key"]] = np.ascontiguousarray(local)
        return masks
    if mode != "hybrid":
        return {unit["_key"]: None for unit in units}

    balloons, page_mask = _detect_balloon_masks(img)
    if page_mask is None or not balloons:
        return {unit["_key"]: None for unit in units}

    height, width = img.shape[:2]
    masks = {}
    for unit in units:
        masks[unit["_key"]] = None
        if unit["mode"] != "bubble":
            continue
        best_score, best_box = 0.0, None
        for balloon in balloons:
            score = _hybrid_match_score(unit["box"], unit["hints"], balloon)
            if score > best_score:
                best_score, best_box = score, balloon
        if best_box is None or best_score < _HYBRID_MIN_SCORE:
            continue
        x1, y1, x2, y2 = [int(v) for v in unit["box"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        local = page_mask[y1:y2, x1:x2]
        # Any ink is enough: plain and inverted balloons both qualify.
        if local.size and np.any(local):
            masks[unit["_key"]] = np.ascontiguousarray(local)
    return masks


def _collect_class_aware_dets(temp_results):
    """Flatten class-aware detections from one predict() call."""
    dets = []
    for box in temp_results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        dets.append({
            "box": [x1, y1, x2, y2],
            "cls": getattr(box, "class_id", None),
            "score": getattr(box, "score", None),
        })
    return dets


def _release_detector(detector):
    """Unload the detector (and hybrid segmenter) before the AI inpainter runs.

    On a 2 GB card RT-DETR/MangaLens and LaMa do not co-reside. Detection happens
    once per wave, so the weights (and their CUDA memory) are given back before
    the first inpaint call; the caller reloads them lazily if more pages arrive.
    """
    for target in (detector, _HYBRID_SEG_DETECTOR):
        if target is None:
            continue
        unload = getattr(target, "unload", None)
        if not callable(unload):
            continue
        try:
            unload()
        except Exception as exc:
            print(f"  [Detect] gagal melepas detektor: {exc}")
    print("  [Detect] detektor dilepas (VRAM dikembalikan).")


def _reset_inpaint_cache_stats():
    try:
        from keryx.core.services.inpaint_service import reset_inpaint_cache_stats

        reset_inpaint_cache_stats()
    except Exception:
        pass


def _print_inpaint_cache_summary():
    try:
        from keryx.core.services.inpaint_service import get_inpaint_cache_stats

        stats = get_inpaint_cache_stats()
    except Exception:
        return
    hits = int(stats.get("hits", 0) or 0)
    misses = int(stats.get("misses", 0) or 0)
    if not hits and not misses:
        return
    if hits and not misses:
        print(
            f"  [Inpaint] {hits} halaman dari cache "
            "(model tidak dimuat)."
        )
        return
    parts = []
    if hits:
        parts.append(f"{hits} halaman dari cache")
    if misses:
        parts.append(f"{misses} halaman di-inpaint")
    print(f"  [Inpaint] {', '.join(parts)}.")


def _cleanup_processing_models(detector):
    unload = getattr(detector, "unload", None)
    if callable(unload):
        try:
            unload()
        except Exception:
            pass
    try:
        from keryx.core.services.inpaint_service import unload_inpaint_models

        if unload_inpaint_models():
            print("  [Inpaint] model dilepas (VRAM dikembalikan).")
    except Exception as exc:
        print(f"  [Inpaint] gagal melepas model: {exc}")


def _mark_detection_pass(detector):
    """Remember that this detector already served its pages in the batch.

    ``process_image_batch`` detects every page first and unloads once, so
    the inverted narration pass runs inside that phase.  The legacy path
    below calls it after ``_release_detector``; the flag then keeps it from
    re-loading the whole model just for one throw-away inference.
    """
    if detector is not None and hasattr(detector, "dark_pass_done"):
        detector.dark_pass_done = True


def _manga_reading_order_indices(boxes):
    """Return indices of boxes in manga reading order (top->bottom, right->left).

    Bubbles whose vertical centres are within a row tolerance are treated as
    one row so side-by-side balloons stay in order before moving down.
    """
    items = []
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(v) for v in box]
        items.append((
            idx,
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0,
            max(1, y2 - y1),
        ))
    if not items:
        return []

    heights = sorted(it[3] for it in items)
    median_h = heights[len(heights) // 2]
    row_tol = max(45.0, median_h * 0.55)

    items.sort(key=lambda it: (it[2], -it[1]))
    rows = []
    for it in items:
        if rows and abs(it[2] - rows[-1][0]) <= row_tol:
            rows[-1][1].append(it)
        else:
            rows.append([it[2], [it]])
    order = []
    for _cy, row in rows:
        row.sort(key=lambda it: -it[1])
        order.extend(it[0] for it in row)
    return order


def _sort_units_reading_order(units):
    """Reorder translation units (dicts with ``box``) into reading order."""
    if not units:
        return units
    order = _manga_reading_order_indices([u["box"] for u in units])
    return [units[i] for i in order]


def _detect_page_units(img, yolo_model, image_name):
    """Detect bubbles and return boxes plus per-box masking metadata.

    Class-aware detectors (RT-DETR) go through unit assembly; legacy detectors
    keep the old box filters and every box is a plain balloon.
    """
    img_height, img_width = img.shape[:2]

    if getattr(yolo_model, "is_class_aware", False):
        mask_source = str(
            getattr(config, "BUBBLE_MASK_SOURCE", "hybrid") or "hybrid"
        ).lower()
        model_id = getattr(yolo_model, "model_id", "rtdetr_v2")
        revision = getattr(getattr(yolo_model, "spec", None), "revision", "") or ""

        # Detection is deterministic for one page, so an identical page can
        # reuse the units instead of loading the detector again.
        cached_units = None
        page_signature = ""
        if detect_cache.is_enabled():
            page_signature = detect_cache.image_signature(img)
            cached_units = detect_cache.lookup(
                page_signature, model_id, revision, mask_source
            )

        if cached_units is not None:
            units = cached_units
            print(f"  [Detect] {len(units)} unit dari cache deteksi.")
        else:
            # One pass is enough: RT-DETR already returns class-labelled boxes.
            # Re-running at lower thresholds would duplicate the same balloon
            # and break the one-unit-per-balloon rule.
            with yolo_lock:
                temp_results = yolo_model.predict(
                    source=img,
                    conf=float(getattr(config, "DETECT_CONF", 0.25) or 0.25),
                    iou=float(getattr(config, "DETECT_IOU", 0.5) or 0.5),
                    verbose=False,
                )
            units = _assemble_translation_units(
                _collect_class_aware_dets(temp_results), img, mask_source, image_name
            )
            if page_signature and units:
                detect_cache.remember(
                    page_signature, model_id, revision, mask_source, units
                )

        # Older caches (and the assembly above) can still hold several units
        # for one balloon; normalise them here so every path -- cached or fresh
        # -- sees exactly one unit with all of that balloon's text hints.
        units = _merge_same_balloon_units(units)
        # Give every unit a stable manga reading-order ID (top->bottom,
        # right->left) before crops are cut and chunked.
        units = _sort_units_reading_order(units)

        # Apply the per-image SFX exclude list.  Candidates stay excluded until
        # the user restores them in the Debug Filter gallery, so this also works
        # for units replayed from the detection cache.  English-only for the same
        # reason as the marking pass above.
        if units and _sfx_filter_active():
            # Hapus crop manual = pulihkan (sama seperti tombol PULIHKAN).
            # Selalu normalisasi dulu supaya box yang crop-nya sudah tidak ada
            # tidak lagi dianggap ter-exclude pada run ini.
            try:
                sfx_exclude.promote_missing_crops(image_name)
            except Exception:
                pass
            excluded_keys = sfx_exclude.excluded_keys(image_name)
            if excluded_keys:
                kept = [
                    unit for unit in units
                    if sfx_exclude.box_key(unit.get("box")) not in excluded_keys
                ]
                dropped = len(units) - len(kept)
                if dropped:
                    print(
                        f"  [Detect] {dropped} kandidat SFX dibuang "
                        "(belum dipulihkan di galeri debug)."
                    )
                units = kept

        filtered_boxes = [list(unit["box"]) for unit in units]
        modes = [unit["mode"] for unit in units]
        hints = [unit["hints"] for unit in units]
        kinds = [unit["kind"] for unit in units]
        # Hybrid masking: RT-DETR supplies the units, MangaLens supplies the
        # balloon contours used as the cleanup boundary.  The masks are built
        # inside the unit assembly so cached units can be stored with them.
        # The inverted narration pass has just run on this page, so mark the
        # detector as done: the uniform low-conf pass below still needs the
        # resident weights, and a repeat inverted pass would cost a reload.
        _mark_detection_pass(yolo_model)

        count = len(filtered_boxes)

        shape_masks = {
            unit["_key"]: unit["mask"] for unit in units if unit.get("mask") is not None
        }
        if not filtered_boxes:
            print("  [Detect] tidak ada unit teks.")
            return filtered_boxes, {}, modes, hints, kinds
        masked = len(shape_masks)
        if mask_source == "hybrid":
            print(f"  [Detect] mask balon: {masked}/{len(units)} unit (hybrid).")
        elif mask_source == "flood":
            print(f"  [Detect] mask balon: {masked}/{len(units)} unit (flood lokal).")
        return (
            filtered_boxes,
            shape_masks,
            modes,
            hints,
            kinds,
        )

    # Legacy / non-class-aware detectors (eyecyre, MangaLens) run several
    # prediction stages plus the inverted dark-narration pass, which makes a
    # cache miss expensive (and may trigger a CUDA OOM retry on CPU).  Cache
    # their post-filtered boxes and balloon masks the same way as RT-DETR.
    mask_source = "legacy"
    model_id = getattr(yolo_model, "model_id", "") or "legacy"
    revision = getattr(getattr(yolo_model, "spec", None), "revision", "") or ""
    cached_units = None
    page_signature = ""
    if detect_cache.is_enabled():
        page_signature = detect_cache.image_signature(img)
        cached_units = detect_cache.lookup(
            page_signature, model_id, revision, mask_source
        )

    if cached_units is not None:
        print(f"  [Detect] {len(cached_units)} unit dari cache deteksi.")
        filtered_boxes = [
            [int(v) for v in unit["box"][:4]] for unit in cached_units
        ]
        shape_masks = {
            tuple(int(v) for v in unit["box"][:4]): unit["mask"]
            for unit in cached_units
            if unit.get("mask") is not None
        }
        count = len(filtered_boxes)
        return (
            filtered_boxes,
            shape_masks,
            ["bubble"] * count,
            [[] for _ in range(count)],
            ["speech"] * count,
        )

    prediction_stages = [
        {"conf": 0.28, "iou": 0.45},
        {"conf": 0.18, "iou": 0.55},
        {"conf": 0.10, "iou": 0.65},
    ]

    raw_boxes = []
    page_mask = None
    for stage in prediction_stages:
        with yolo_lock:
            temp_results = yolo_model.predict(
                source=img,
                conf=stage["conf"],
                iou=stage["iou"],
                verbose=False,
            )
        for box in temp_results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            raw_boxes.append([x1, y1, x2, y2])
            box_mask = getattr(box, "mask", None)
            if box_mask is not None:
                if page_mask is None:
                    page_mask = np.zeros(box_mask.shape[:2], dtype=np.uint8)
                if page_mask.shape == box_mask.shape:
                    np.maximum(page_mask, box_mask, out=page_mask)

    filtered_boxes = buang_kotak_raksasa_palsu(raw_boxes)
    filtered_boxes = gabung_kotak_tumpang_tindih(filtered_boxes)
    filtered_boxes = buang_kotak_ngawur(filtered_boxes, img_width, img_height, img=img)
    filtered_boxes = buang_kotak_sfx_dan_gambar(
        img=img, boxes=filtered_boxes, image_name=image_name
    )

    dark_boxes = _detect_dark_text_boxes(img, yolo_model)
    if dark_boxes:
        print(f"  [Detect] dark narration boxes recovered: {len(dark_boxes)}")
        filtered_boxes = _merge_dark_text_boxes(filtered_boxes, dark_boxes)

    if filtered_boxes:
        order = _manga_reading_order_indices(filtered_boxes)
        filtered_boxes = [filtered_boxes[i] for i in order]

    count = len(filtered_boxes)
    sorted_masks = _crop_shape_masks(filtered_boxes, page_mask)

    if page_signature and filtered_boxes:
        units = []
        for box in filtered_boxes:
            clean_box = [int(v) for v in box[:4]]
            units.append({
                "box": clean_box,
                "mode": "bubble",
                "kind": "speech",
                "hints": [],
                "mask": sorted_masks.get(tuple(clean_box)),
            })
        detect_cache.remember(
            page_signature, model_id, revision, mask_source, units
        )

    return (
        filtered_boxes,
        sorted_masks,
        ["bubble"] * count,
        [[] for _ in range(count)],
        ["speech"] * count,
    )


def natural_sort_key(s):
    """
    Key for natural numerical sorting (e.g. page1.png, page2.png, page10.png).
    Splits string into text and integer components.
    """
    filename = os.path.basename(str(s))
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', filename)]


def _get_lang_code(target_language):
    """Get language code from target language name."""
    lang_str = str(target_language) if target_language else "Indonesian"
    return config.LANG_CODES.get(lang_str.lower(), lang_str[:2].lower())


def _page_output_ext(source_ext=None) -> str:
    """Per-page extension from config.

    'auto' follows the source file (webp stays webp, jpg stays jpg, png stays
    png); 'png' (default) and 'webp' force the format.
    """
    fmt = str(getattr(config, "OUTPUT_IMAGE_FORMAT", "png")).strip().lower()
    if fmt == "webp":
        return ".webp"
    if fmt == "auto" and source_ext in (".jpg", ".jpeg", ".png", ".webp"):
        return source_ext
    return ".png"


def _save_output_page(image, path, source_path=None):
    """Save one translated page atomically, honouring the image format.

    Writes to a hidden ``.tmp`` sibling with the real extension, decodes it
    back to verify integrity, then atomically replaces the destination.  A
    crash can never leave a half-written page that later looks complete.

    Rules:
    - format 'png'  -> PNG (unchanged default behaviour).
    - format 'webp' -> WEBP at config quality; a WEBP source is re-saved at
      quality 100 so an already-lossy page is never compressed again.
    - format 'auto' -> follow the source extension with the same rule.
    """
    fmt = str(getattr(config, "OUTPUT_IMAGE_FORMAT", "png")).strip().lower()
    src_ext = ""
    if source_path:
        src_ext = os.path.splitext(str(source_path))[1].lower()
    if fmt == "auto":
        fmt = {
            "jpg": "jpeg", "jpeg": "jpeg", "webp": "webp",
        }.get(src_ext.lstrip("."), "png")
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    base = os.path.basename(path)
    ext = os.path.splitext(base)[1]
    tmp_path = os.path.join(
        directory, f".{base}.{uuid.uuid4().hex[:8]}.tmp{ext}"
    )
    try:
        try:
            if fmt == "webp":
                quality = (
                    100 if src_ext == ".webp"
                    else int(getattr(config, "OUTPUT_WEBP_QUALITY", 90) or 90)
                )
                image.save(tmp_path, format="WEBP", quality=quality, method=6)
            elif fmt == "jpeg":
                image.save(tmp_path, format="JPEG", quality=90)
            else:
                image.save(tmp_path, format="PNG")
        except Exception:
            # Fallback: let PIL infer the format from the extension (same
            # behaviour as the old direct save), still via an atomic temp.
            image.save(tmp_path)
        with Image.open(tmp_path) as check:
            check.load()
        os.replace(tmp_path, path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        raise


def _make_output_path(input_path, target_language, output_ext=None):
    """Generate output path with language-code subfolder.

    Example: manga/page1.png -> manga/ID/page1.png
    """
    lang_code = _get_lang_code(target_language)
    lang_code_upper = lang_code.upper()

    dir_name = os.path.dirname(input_path)
    base_name = os.path.basename(input_path)
    name_without_ext = os.path.splitext(base_name)[0]

    output_dir = os.path.join(dir_name, lang_code_upper)
    os.makedirs(output_dir, exist_ok=True)

    ext = output_ext if output_ext is not None else _page_output_ext(os.path.splitext(input_path)[1].lower())
    return os.path.join(output_dir, f"{name_without_ext}{ext}")


def _editor_render_pending(img_path, target_language, source_language,
                           output_path):
    """True when manual editor edits are newer than the existing output."""
    try:
        if not output_path or not os.path.exists(output_path):
            return False
        img = cv2.imdecode(
            np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if img is None:
            return False
        sig = translation_cache.image_signature(img)
        if not sig:
            return False
        record = editor_store.load_record(sig, target_language, source_language)
        if not record:
            return False
        updated = float(record.get("updated_at") or 0.0)
        if updated <= 0:
            updated = editor_store.latest_mtime(
                sig, target_language, source_language
            )
        return updated > os.path.getmtime(output_path) + 1e-6
    except Exception:
        return False


def _resolve_batch_output_path(img_path, target_language, output_paths=None):
    """Output path override for workspace jobs, else the classic language dir."""
    if output_paths:
        mapped = output_paths.get(img_path)
        if mapped:
            parent = os.path.dirname(mapped)
            if parent:
                os.makedirs(parent, exist_ok=True)
            return mapped
    return _make_output_path(img_path, target_language)


# ==========================================
# ✦ WEBTOON / TALL STRIP HANDLING ✦
# ==========================================
# A manhwa/webtoon page is one very tall image (e.g. 720x16000).  Feeding it
# whole to RT-DETR shrinks the lettering to a few pixels, so it is cut into
# page-sized segments, translated independently, then stitched back into one
# image with the original dimensions.
WEBTOON_MIN_RATIO = 2.5
_BATCH_WAVE_MEMORY_MB = 1024.0


def _read_image_size(path):
    """Return ``(width, height)`` from the file header, or ``(0, 0)``."""
    try:
        with Image.open(path) as im:
            return int(im.width), int(im.height)
    except Exception:
        return 0, 0


def _is_webtoon_size(width, height) -> bool:
    """True when a page is a tall strip that should be segmented."""
    if not bool(getattr(config, "WEBTOON_SPLIT", True)):
        return False
    try:
        width, height = int(width), int(height)
    except (TypeError, ValueError):
        return False
    if width <= 0 or height <= 0:
        return False
    return height >= width * WEBTOON_MIN_RATIO


def _webtoon_cut_rows(img):
    """Return segment ranges ``[(y0, y1), ...]`` covering the whole page.

    Cuts are snapped to quiet horizontal gaps (full-width uniform rows) so a
    speech bubble is not sliced in half.  When the strip has no full-width
    gutter near the target, the cut is placed on the quietest horizontal band
    (low contrast + low edge activity) instead of the exact target height.
    That keeps bubbles intact even on webtoons whose panels have no white
    gutter between them.
    """
    if img is None or getattr(img, "size", 0) == 0:
        return [(0, 0)]
    height, width = img.shape[:2]
    target = max(600, int(getattr(config, "WEBTOON_SEGMENT_HEIGHT", 1600) or 1600))
    if height <= target * 1.3:
        return [(0, height)]

    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    except Exception:
        gray = None

    centers = []
    band_energy = None
    if gray is not None:
        try:
            # A gutter is a row whose pixels share one colour across the full
            # width; artwork rows always have some contrast.
            row_std = gray.std(axis=1)
            blank = row_std <= 12.0
            run_start = None
            for y, is_blank in enumerate(blank):
                if is_blank and run_start is None:
                    run_start = y
                elif not is_blank and run_start is not None:
                    if y - run_start >= 8:
                        centers.append((run_start + y - 1) // 2)
                    run_start = None
            if run_start is not None and height - run_start >= 8:
                centers.append((run_start + height - 1) // 2)

            # Fallback score for strips without a full-width gutter.  Text
            # rows have sharp edges (strokes/balloon outline), while a calm
            # background band is smooth.  Averaging over a band avoids
            # picking a single quiet row between two text lines inside one
            # balloon.
            try:
                sx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
                edge = np.abs(sx).mean(axis=1).astype(np.float32)
            except Exception:
                edge = np.zeros(height, dtype=np.float32)
            row_energy = row_std.astype(np.float32) + 2.0 * edge
            band = 20
            band_energy = cv2.blur(
                row_energy.reshape(-1, 1), (1, band * 2 + 1),
                borderType=cv2.BORDER_REPLICATE,
            ).ravel()
        except Exception:
            centers = []
            band_energy = None

    cuts = [0]
    y = 0
    min_tail = int(target * 0.35)
    while height - y > target * 1.3:
        desired = y + target
        lo = max(y + int(target * 0.55), desired - int(target * 0.40))
        hi = min(height - min_tail, desired + int(target * 0.40))
        candidates = [c for c in centers if lo <= c <= hi]
        if candidates:
            cut = min(candidates, key=lambda c: abs(c - desired))
        elif band_energy is not None and hi > lo:
            window = band_energy[lo:hi + 1]
            min_score = float(window.min())
            # Several rows can be equally calm; prefer the one nearest the
            # target so segment sizes stay balanced.
            near = np.flatnonzero(window <= min_score + max(1.0, min_score * 0.02))
            cut = lo + int(near[np.argmin(np.abs((lo + near) - desired))])
        else:
            cut = desired
        cut = max(cut, y + int(target * 0.55))
        cut = min(cut, height - min_tail)
        if cut <= y:
            cut = min(desired, height - min_tail)
        cuts.append(int(cut))
        y = int(cut)
    cuts.append(height)

    ranges = [(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]
    return ranges or [(0, height)]


def _webtoon_part_sfx_name(base_sfx_name, index):
    """Deterministic SFX/debug name for one webtoon segment.

    ``<key>_w01`` keeps the existing ``pending_total`` prefix rule working:
    a segment belongs to the page whose cache key is its prefix.
    """
    return sfx_exclude.webtoon_part_key(base_sfx_name, index)


def _write_webtoon_parts(img_path, img, work_dir, base_sfx_name):
    """Write segment files for one tall page and return their metadata."""
    ranges = _webtoon_cut_rows(img)
    if len(ranges) <= 1:
        return []
    try:
        os.makedirs(work_dir, exist_ok=True)
    except Exception:
        return []
    stem = os.path.splitext(os.path.basename(img_path))[0]
    parts = []
    for index, (y0, y1) in enumerate(ranges, start=1):
        part_path = os.path.join(work_dir, f"{stem}_w{index:02d}.png")
        try:
            imwrite_safe(part_path, img[y0:y1])
        except Exception:
            continue
        parts.append({
            "path": part_path,
            "sfx_name": _webtoon_part_sfx_name(base_sfx_name, index),
            "y0": int(y0),
            "y1": int(y1),
        })
    if len(parts) <= 1:
        return []
    return parts


def _latest_restore_time_for_sfx(sfx_name):
    """Latest restore timestamp for a page and all of its webtoon segments."""
    try:
        latest = sfx_exclude.latest_restore_time(sfx_name)
    except Exception:
        latest = 0.0
    try:
        new_prefix = sfx_exclude.cache_key(sfx_name) + "_w"
        legacy_stem = sfx_exclude.legacy_image_stem(sfx_name)
        legacy_prefix = ""
        if legacy_stem and sfx_exclude.legacy_fallback_allowed(sfx_name):
            # Transisi cache lama: segmen dulu tersimpan sebagai <stem>_wNN.
            legacy_prefix = legacy_stem + "_w"
        for name in os.listdir(sfx_exclude.exclude_root()):
            if not name.endswith(".json"):
                continue
            stem = name[:-5]
            if stem.startswith(new_prefix):
                try:
                    latest = max(latest, sfx_exclude.latest_restore_time(stem))
                except Exception:
                    continue
            elif legacy_prefix and stem.startswith(legacy_prefix):
                try:
                    latest = max(
                        latest,
                        sfx_exclude.latest_restore_time(stem, legacy=True),
                    )
                except Exception:
                    continue
    except Exception:
        pass
    return latest


def _merge_webtoon_segment_images(paths, width=0, height=0):
    """Stitch rendered segments back into one image, in order."""
    images = []
    try:
        for path in paths:
            im = Image.open(path)
            im.load()
            images.append(im.convert("RGB"))
        if not images:
            return None
        if any(im.width != images[0].width for im in images):
            return None
        total = sum(im.height for im in images)
        canvas = Image.new("RGB", (images[0].width, total))
        y = 0
        for im in images:
            canvas.paste(im, (0, y))
            y += im.height
        if height and total != int(height):
            print(
                f"  [!] Webtoon: tinggi gabungan {total} px, "
                f"seharusnya {height} px."
            )
        return canvas
    finally:
        for im in images:
            try:
                im.close()
            except Exception:
                pass


yolo_lock = threading.Lock()

_lama_hint_shown = False


def _pick_text_colors(image_pil, x1, y1, x2, y2):
    """Pick readable text colors for the bubble background (Chisa-style).

    After inpainting, narration boxes can be solid black, so black lettering
    would disappear. Sample the inner area and flip to white-on-black when the
    background is dark.
    """
    try:
        box_w = max(1, x2 - x1)
        box_h = max(1, y2 - y1)
        inset_x = max(1, int(box_w * 0.18))
        inset_y = max(1, int(box_h * 0.18))
        region = image_pil.crop(
            (x1 + inset_x, y1 + inset_y, max(x1 + inset_x + 1, x2 - inset_x), max(y1 + inset_y + 1, y2 - inset_y))
        ).convert("L")
        arr = np.asarray(region)
        if arr.size and float(np.median(arr)) < 110:
            return (255, 255, 255), (0, 0, 0)
    except Exception:
        pass
    return (0, 0, 0), (255, 255, 255)


def _hex_to_rgb(hex_color) -> tuple:
    """Convert an RRGGBB hex string to an (R, G, B) tuple."""
    try:
        h = str(hex_color or "").strip().lstrip("#")
        if len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        if len(h) == 3:
            return (int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16))
    except Exception:
        pass
    return (0, 0, 0)


def _resolve_text_colors(image_pil, x1, y1, x2, y2, is_free):
    """Return (text_color, stroke_color) honoring the GUI colour settings.

    Bubble text always uses the automatic readable colour (sampled from the
    cleaned background).  Only FREE text can be set to a manual colour pair in
    the GUI; otherwise it also falls back to the automatic behaviour.
    """
    if is_free:
        mode = str(getattr(config, "FREE_TEXT_COLOR_MODE", "auto") or "auto").lower()
        if mode == "manual":
            return (
                _hex_to_rgb(getattr(config, "FREE_TEXT_COLOR", "000000")),
                _hex_to_rgb(getattr(config, "FREE_STROKE_COLOR", "FFFFFF")),
            )
    return _pick_text_colors(image_pil, x1, y1, x2, y2)


def _min_font_placement():
    """Floor font (px) for narrow boxes that PlacementBox had to widen.

    Read at draw time so a change in Advanced Settings applies without a
    restart.  Auto mode (``-1``) keeps this floor proportional to the normal
    "FONT MINIMAL" floor: the long-standing default pair was 14 / 8 (a
    difference of 6), so 14 -> 8, 15 -> 9, 18 -> 12.  Any value >= 0 is used as-is.
    """
    placement = int(getattr(config, "placement_min_font", -1))
    if placement < 0:
        normal = int(getattr(config, "lama_min_font", 14))
        placement = max(4, normal - 6)
    return max(4, placement)


def _prepare_smart_balloon_render(coordinate_map, translations, hint_map,
                                  mode_map, kind_map, protected_ids=None):
    """Prepare render-only units for smart balloon placement.

    Only mode ``balloon`` changes: when one cached translation covers several
    lettering hints and the text splits cleanly one piece per hint, draw each
    piece on its own hint box.  Detection, crops, mosaic, API requests and
    translation-cache keys remain untouched.
    """
    placement_mode = str(
        getattr(config, "TEXT_PLACEMENT", "balloon") or "balloon"
    ).lower()
    if placement_mode != "balloon":
        return coordinate_map, translations, None

    protected = {str(v) for v in (protected_ids or ())}
    render_translations = {}
    render_coordinate_map = dict(coordinate_map)
    unit_hint_overrides = {}
    for num, text in translations.items():
        if num not in coordinate_map:
            render_translations[num] = text
            continue
        if str(num) in protected:
            render_translations[num] = text
            continue
        box_key = tuple(int(v) for v in coordinate_map[num])
        hints_for_unit = (hint_map or {}).get(box_key, [])
        pieces = None
        if (
            not _is_skip_value(text)
            and len(hints_for_unit) > 1
            and (kind_map or {}).get(box_key, "speech") != "free"
            and (mode_map or {}).get(box_key, "bubble") != "free"
        ):
            pieces = _split_translation_for_hints(text, hints_for_unit)
        if not pieces:
            render_translations[num] = text
            continue
        for piece_idx, (piece_text, hint) in enumerate(pieces, start=1):
            child = f"{num}:{piece_idx}"
            render_translations[child] = piece_text
            render_coordinate_map[child] = coordinate_map[num]
            unit_hint_overrides[child] = [hint]
        print(
            f"  [Placement] Balon {num} dipecah ke {len(pieces)} petunjuk teks: "
            + " / ".join(f'"{piece}"' for piece, _hint in pieces)
        )
    return (
        render_coordinate_map,
        render_translations,
        unit_hint_overrides or None,
    )


def _split_translation_for_hints(text, hints):
    """Split one cached translation across a multi-hint balloon.

    A multi-line balloon is sometimes detected as one unit with several
    lettering hints and therefore cached as one translation string.  When the
    translation has one sentence-like piece per hint, match each piece to its
    own hint (top-to-bottom) so every piece can be placed at the original
    lettering position.  Return ``None`` when the piece count does not match,
    keeping the unmodified single-unit layout.
    """
    cleaned = str(text or "").strip()
    if not cleaned or not hints or len(hints) < 2:
        return None
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]
    if len(parts) != len(hints):
        return None
    ordered_hints = sorted(
        hints,
        key=lambda h: (int(h[1]), int(h[0]), int(h[3]), int(h[2])),
    )
    return list(zip(parts, ordered_hints))


def _composite_translations(main_image_pil, main_draw, coordinate_map, translations,
                            img_width, img_height, target_language, shape_masks=None,
                            box_modes=None, text_hints=None, box_kinds=None,
                            unit_hint_overrides=None, layout_overrides=None,
                            precleaned_pil=None, cleaned_sink=None):
    """Draw translated text back onto the page, skipping SKIP/empty and odd boxes.

    Text removal:

    - "lama" → LaMa inpainting for the whole page; keep the cleaned artwork and
               draw only outlined text.  When the model is unavailable, a
               model-free OpenCV fallback is used so the translation is never
               drawn on top of the original lettering.
    - "off"  → keep the original lettering; only overlay the translation.
    """
    current_layouts = {
        str(k): v for k, v in (layout_overrides or {}).items() if isinstance(v, dict)
    }

    def _layout_for(num):
        return current_layouts.get(str(num)) or {}

    active = []
    for num, text in translations.items():
        if num not in coordinate_map:
            continue
        if text.upper() == "SKIP" and text.strip() != "":
            continue
        if text.strip() == "":
            continue
        active.append((num, text))

    if not active:
        return

    def _meta(mapping, box, default):
        if not mapping:
            return default
        return mapping.get(tuple(int(v) for v in box), default)

    # Per-unit masking metadata from class-aware detectors (RT-DETR).
    # ``bubble`` units keep the letters-only mask; ``free`` units are text
    # printed over artwork and need a full-box mask.
    unit_modes = [
        _meta(box_modes, coordinate_map[num], "bubble") for num, _text in active
    ]
    unit_hints = [
        (
            [tuple(int(v) for v in h) for h in unit_hint_overrides[num]]
            if unit_hint_overrides and num in unit_hint_overrides
            else (_meta(text_hints, coordinate_map[num], []) or [])
        )
        for num, _text in active
    ]
    unit_kinds = [
        _meta(box_kinds, coordinate_map[num], "speech") for num, _text in active
    ]
    clean_mode = str(getattr(config, "CLEAN_MODE", "lama")).strip().lower()
    page_cleaned = False
    if precleaned_pil is not None and clean_mode != "off":
        # Caller (the editor preview) already has the erased page for this
        # exact set of active bubbles, so only the text layout/draw pass runs.
        main_image_pil.paste(precleaned_pil, (0, 0))
        main_draw = ImageDraw.Draw(main_image_pil)
        page_cleaned = True
    else:
        # === Stage 0: hapus teks asli (AI Inpaint) ===
        shape_cache = {}
        for num, _text in active:
            bx1, by1, bx2, by2 = coordinate_map[num]
            hint_mask = (shape_masks or {}).get((int(bx1), int(by1), int(bx2), int(by2)))
            shape_cache[num] = detect_bubble_shape(
                main_image_pil, bx1, by1, bx2, by2, mask=hint_mask
            )

    index_of = {num: i for i, (num, _text) in enumerate(active)}
    text_of = {num: text for num, text in active}

    def _is_shared_balloon(num):
        """True when several render units use this same balloon box.

        This includes a multi-hint balloon whose cached translation was split
        into one render unit per text hint: those units deliberately share the
        detected balloon box while each carries its own hint override.
        """
        box_key = tuple(int(v) for v in coordinate_map[num])
        return sum(
            1 for other, _t in active
            if tuple(int(v) for v in coordinate_map[other]) == box_key
        ) > 1

    def _placement_box(num):
        """Where the translated text is drawn for one unit.

        Class-aware detectors report the lettering box (``text_bubble``) next
        to the balloon box.  Drawing inside the lettering box keeps the
        translation exactly where the original text was, so two balloons whose
        bounding boxes overlap can no longer stack their translations on top of
        each other.  Legacy detectors report no hints, so their box is used
        unchanged.

        When the resulting draw box is very tall and narrow (height/width > 2,
        typical for a vertical JP lettering column), it is automatically
        widened so that the translated horizontal text does not collapse into
        a single-letter vertical stack ("H-1-2-3").
        """
        box = coordinate_map[num]
        bx1_raw, by1_raw, bx2_raw, by2_raw = [int(v) for v in box]
        ball_w_raw = max(1, bx2_raw - bx1_raw)
        ball_h_raw = max(1, by2_raw - by1_raw)

        manual_box = _layout_for(num).get("draw_box")
        if manual_box:
            try:
                mx1, my1, mx2, my2 = [int(v) for v in manual_box[:4]]
            except Exception:
                mx1 = my1 = mx2 = my2 = 0
            if mx2 > mx1 and my2 > my1:
                mx1 = max(0, min(img_width, mx1))
                my1 = max(0, min(img_height, my1))
                mx2 = max(0, min(img_width, mx2))
                my2 = max(0, min(img_height, my2))
                if mx2 - mx1 >= 4 and my2 - my1 >= 4:
                    return (mx1, my1, mx2, my2, False)

        hints = unit_hints[index_of[num]] or []
        if not hints or unit_kinds[index_of[num]] == "free":
            rx1, ry1, rx2, ry2 = bx1_raw, by1_raw, bx2_raw, by2_raw
        else:
            try:
                hx1 = min(int(h[0]) for h in hints)
                hy1 = min(int(h[1]) for h in hints)
                hx2 = max(int(h[2]) for h in hints)
                hy2 = max(int(h[3]) for h in hints)
            except (TypeError, ValueError, IndexError):
                rx1, ry1, rx2, ry2 = bx1_raw, by1_raw, bx2_raw, by2_raw
                hx1 = hx2 = hy1 = hy2 = None
            else:
                if hx2 - hx1 < 16 or hy2 - hy1 < 16:
                    rx1, ry1, rx2, ry2 = bx1_raw, by1_raw, bx2_raw, by2_raw
                    hx1 = hx2 = hy1 = hy2 = None
                else:
                    hint_w = max(1, hx2 - hx1)
                    hint_h = max(1, hy2 - hy1)

                    # Two placement strategies (configurable in the GUI):
                    #   - "balloon" (default): size the draw area from the balloon itself,
                    #     so the Indonesian translation fills the real bubble width and is
                    #     not squeezed into the narrow lettering column (avoids clipping).
                    #   - "original": size from the detected lettering box (hint), the old
                    #     behaviour which could leave translated text cut off.
                    #
                    # User rule (C/B): the draw area must follow the BALLOON whenever
                    # this balloon holds only one translated unit.  A small lettering
                    # box at the top of a tall bubble otherwise makes the font tiny
                    # even though the bubble is large.  The per-unit hint box is kept
                    # only when several units share one balloon (two texts inside the
                    # same bubble, including a split multi-hint translation), where
                    # using the full balloon would overlap them.
                    shared_balloon = _is_shared_balloon(num)
                    # Smart balloon placement applies to shared/multi-text
                    # balloons; normal single-text balloons keep the old area.
                    # Original mode already used hint boxes for shared boxes.
                    if not shared_balloon:
                        target_w = int(ball_w_raw * 0.83)
                        target_h = int(ball_h_raw * 0.85)
                        pad_x = max(2, int(target_w * 0.04))
                        pad_y = max(2, int(target_h * 0.04))
                    else:
                        target_w = max(hint_w, min(int(ball_w_raw * 0.78), int(hint_w * 1.55)))
                        target_h = max(hint_h, min(int(ball_h_raw * 0.78), int(hint_h * 1.35)))
                        pad_x = max(2, int(hint_w * 0.08))
                        pad_y = max(2, int(hint_h * 0.08))
                    target_w += 2 * pad_x
                    target_h += 2 * pad_y

                    cx = (hx1 + hx2) / 2.0
                    cy = (hy1 + hy2) / 2.0
                    nx1 = int(round(cx - target_w / 2.0))
                    ny1 = int(round(cy - target_h / 2.0))
                    nx2 = nx1 + int(target_w)
                    ny2 = ny1 + int(target_h)

                    # Never drift more than ~10% outside the balloon box.
                    tol_x = max(2, int(ball_w_raw * 0.10))
                    tol_y = max(2, int(ball_h_raw * 0.10))
                    nx1 = max(bx1_raw - tol_x, nx1)
                    ny1 = max(by1_raw - tol_y, ny1)
                    nx2 = min(bx2_raw + tol_x, nx2)
                    ny2 = min(by2_raw + tol_y, ny2)
                    if nx2 - nx1 < 16 or ny2 - ny1 < 16:
                        rx1, ry1, rx2, ry2 = bx1_raw, by1_raw, bx2_raw, by2_raw
                    else:
                        rx1, ry1, rx2, ry2 = nx1, ny1, nx2, ny2

        # --- Auto-handle narrow vertical boxes (configurable) ---
        # A box that is much taller than it is wide (height/width > 2) is
        # typical of a vertical JP/CN lettering column or a narrow free-text
        # strip.  Short single words (4-6 ASCII chars) in a genuinely narrow
        # balloon are stacked vertically inside the bubble by the renderer.
        # Longer translated text would collapse into a 1-letter-per-line stack,
        # so the box is widened to 65% of its height AND its height shrunk to
        # ~1.2x the new width (roughly square), centred on the original box and
        # clamped to image bounds.  This stops the font engine from picking an
        # enormous font to fill a now-wide-but-still-tall box.  Can be disabled
        # via ``widen_narrow_box`` (GUI "Tangani kotak sempit").
        if getattr(config, "WIDEN_NARROW_BOX", True):
            rw = max(1, rx2 - rx1)
            rh = max(1, ry2 - ry1)
            # Short single words in genuinely narrow balloons are rendered as
            # a vertical column inside the bubble instead of widening it (which
            # would shrink the font or let text spill outside the balloon).
            if teks_vertikal_cocok(
                text_of.get(num, ""), rw, rh,
                free_text=(unit_kinds[index_of[num]] == "free"),
                balloon_box=(bx1_raw, by1_raw, bx2_raw, by2_raw),
            ):
                return (rx1, ry1, rx2, ry2, False)
            # Only widen boxes that are BOTH much taller than wide (ratio > 2)
            # AND genuinely narrow in absolute width.  A box like 245x557 has
            # ratio 2.27 but is already 245px wide, so horizontal text fits
            # fine without widening; only slim columns (e.g. 50x130, 60x170,
            # 45x139) actually collapse into a vertical stack and need it.
            max_w = int(getattr(config, "WIDEN_NARROW_MAX_WIDTH", 120) or 120)
            if rh > rw * 2 and rw <= max_w:
                new_w = max(rw, int(rh * 0.65))
                new_h = min(rh, max(rw * 2, 50))
                if new_w > rw:
                    cx = (rx1 + rx2) / 2.0
                    cy = (ry1 + ry2) / 2.0
                    half_w = new_w / 2.0
                    half_h = new_h / 2.0
                    rx1 = max(0, int(round(cx - half_w)))
                    rx2 = min(img_width, rx1 + new_w)
                    if rx2 - rx1 < new_w:
                        rx1 = max(0, rx2 - new_w)
                    ry1 = max(0, int(round(cy - half_h)))
                    ry2 = min(img_height, ry1 + new_h)
                    if ry2 - ry1 < new_h:
                        ry1 = max(0, ry2 - new_h)
                    print(
                        f"  [PlacementBox] Kotak sempit {rw}×{rh}px terdeteksi "
                        f"(rasio {rh/rw:.1f}:1) — diperlebar ke {rx2 - rx1}×{ry2 - ry1}px "
                        "agar teks horizontal tidak jadi kolom vertikal."
                    )
                    return (rx1, ry1, rx2, ry2, True)

        return (rx1, ry1, rx2, ry2, False)


    # Pre-compute each unit's draw box once.  Besides avoiding repeated work,
    # it lets the overflow limiter below know the real area of every unit
    # (important when two texts share one balloon).
    placement_boxes = {num: _placement_box(num) for num, _text in active}

    def _line_width_limit(num):
        """Max line width (px) so text never spills onto a neighbouring balloon.

        "Kata utuh + boleh sedikit keluar" lets the font grow by using the free
        space beside the bubble.  Without a limit that can overlap the bubble
        next door.  Here we measure the horizontal gap to the nearest OTHER
        balloon (and the page edge) on both sides and only allow the text to
        use that empty space, keeping a small safety margin.
        """
        x1, y1, x2, y2, _widened = placement_boxes[num]
        own_key = tuple(int(v) for v in coordinate_map[num])
        left_free = float(x1)
        right_free = float(max(1, img_width - x2))
        for other, _text in active:
            if other == num:
                continue
            if tuple(int(v) for v in coordinate_map[other]) == own_key:
                # Same balloon (two texts in one bubble): not a neighbour that
                # can be overlapped, the hint-based boxes already separate them.
                continue
            ox1, oy1, ox2, oy2 = [int(v) for v in coordinate_map[other]]
            if oy2 <= y1 or oy1 >= y2:
                continue  # no vertical overlap -> cannot collide horizontally
            if ox2 <= x1:
                left_free = min(left_free, x1 - ox2)
            elif ox1 >= x2:
                right_free = min(right_free, ox1 - x2)
        gap = max(0.0, min(left_free, right_free))
        return (x2 - x1) + int(2.0 * gap * 0.85)


    def _lama_clean(nums):
        """Erase the given units with LaMa, honouring per-unit mask mode."""
        if not nums:
            return None
        boxes = [coordinate_map[num] for num in nums]
        shapes = [shape_cache[num] for num in nums]
        erase_masks = [
            (shape_masks or {}).get(tuple(int(v) for v in coordinate_map[num]))
            for num in nums
        ]
        if not any(mask is not None for mask in erase_masks):
            erase_masks = None
        modes = [unit_modes[index_of[num]] for num in nums]
        hints = [unit_hints[index_of[num]] for num in nums]
        from keryx.core.services.inpaint_service import clean_page
        return clean_page(
            main_image_pil, boxes, shapes=shapes, masks=erase_masks,
            box_modes=modes, text_hints=hints,
        )

    def _cv2_clean(nums):
        """Model-free fallback: OpenCV inpaint with the same lettering mask."""
        if not nums:
            return None
        boxes = [coordinate_map[num] for num in nums]
        shapes = [shape_cache[num] for num in nums]
        erase_masks = [
            (shape_masks or {}).get(tuple(int(v) for v in coordinate_map[num]))
            for num in nums
        ]
        if not any(mask is not None for mask in erase_masks):
            erase_masks = None
        modes = [unit_modes[index_of[num]] for num in nums]
        hints = [unit_hints[index_of[num]] for num in nums]
        from keryx.core.services.inpaint_service import inpaint_page_cv2
        return inpaint_page_cv2(
            main_image_pil, boxes, shapes=shapes, masks=erase_masks,
            box_modes=modes, text_hints=hints,
        )

    if precleaned_pil is not None and clean_mode != "off":
        pass  # cleaned page was pasted above
    elif clean_mode == "off":
        # Keep the original lettering and only overlay the translation.
        page_cleaned = True
        print("  [Erase] disabled (CLEAN_MODE=off): original text kept.")
    else:
        # AI Inpaint erases every unit.  If the selected model is unavailable,
        # the model-free OpenCV path keeps the page from showing translated
        # text on top of the original lettering.
        erase_nums = [num for num, _text in active]
        if erase_nums:
            cleaned_image = None
            try:
                cleaned_image = _lama_clean(erase_nums)
            except Exception as exc:
                print(f"  [!] LaMa inpaint gagal ({exc}); coba fallback OpenCV.")

            if cleaned_image is None:
                try:
                    cleaned_image = _cv2_clean(erase_nums)
                except Exception as exc:
                    print(f"  [!] Fallback OpenCV inpaint gagal ({exc}).")

            if cleaned_image is not None:
                main_image_pil.paste(cleaned_image, (0, 0))
                main_draw = ImageDraw.Draw(main_image_pil)
                page_cleaned = True
                if cleaned_sink is not None:
                    try:
                        cleaned_sink["pil"] = cleaned_image
                    except Exception:
                        pass
            else:
                global _lama_hint_shown
                if not _lama_hint_shown:
                    _lama_hint_shown = True
                    from keryx.core.inpaint_models import inpaint_spec, resolve_inpaint_path

                    spec = inpaint_spec(
                        getattr(config, "INPAINT_MODEL", "lama_manga_torch")
                    )
                    print(
                        f"  [!] {spec.label} tidak tersedia di "
                        f"{resolve_inpaint_path(spec.model_id)} atau mask teks kosong. "
                        "Jika model belum diunduh:\n"
                        f"      python -m keryx.core.inpaint_models --download {spec.model_id}"
                    )

    if page_cleaned and clean_mode != "off":
        print("  [Render] halaman bersih; teks ber-outline saja.")

    # ---- Draw translations: shift only the lines that collide -------------
    # The font is never shrunk.  Every unit is laid out once on a scratch
    # canvas to get its exact per-line boxes; then, when two units overlap,
    # only the intruding unit's lines that actually touch the neighbour are
    # moved sideways.  Lines that do not collide keep their original position.
    def _draw_args(num, is_free):
        x1, y1, x2, y2, widened = placement_boxes[num]
        layout = _layout_for(num)
        manual_placement = bool(layout.get("draw_box"))
        smart_shared = (
            str(getattr(config, "TEXT_PLACEMENT", "balloon") or "balloon").lower() == "balloon"
            and _is_shared_balloon(num)
        )
        vertical = teks_vertikal_cocok(
            text_of.get(num, ""), x2 - x1, y2 - y1, free_text=is_free,
            balloon_box=coordinate_map[num],
        )
        text_color, stroke_color = _resolve_text_colors(
            main_image_pil, x1, y1, x2, y2, is_free
        )
        forced_font = None
        try:
            forced_font = int(layout.get("font_size") or 0) or None
        except Exception:
            forced_font = None
        text_align = str(layout.get("align") or "center").strip().lower()
        if text_align not in ("left", "center", "right"):
            text_align = "center"
        if manual_placement:
            line_limit = max(1, x2 - x1)
        elif smart_shared and not is_free:
            line_limit = max(1, x2 - x1)
        else:
            line_limit = _line_width_limit(num)
        return dict(
            target_language=target_language,
            text_color=text_color, stroke_color=stroke_color,
            shape="rect",
            outline=True,
            # Floor font: never smaller than "FONT MINIMAL"; boxes widened by
            # PlacementBox (and vertical short-word columns) use the smaller
            # proportional floor.
            min_font_size=(
                _min_font_placement()
                if (manual_placement or widened or vertical)
                else getattr(config, "LAMA_MIN_FONT", 14)
            ),
            strict_min_font=True,
            free_text=is_free,
            max_line_width=line_limit,
            balloon_box=(
                None if (manual_placement or is_free or widened or smart_shared)
                else coordinate_map[num]
            ),
            forced_font_size=forced_font,
            text_align=text_align,
        )

    info = {}
    for num, text in active:
        is_free = unit_kinds[index_of[num]] == "free"
        info[num] = {"free": is_free, "args": _draw_args(num, is_free)}

    scratch = Image.new("RGB", (img_width, img_height), (255, 255, 255))
    scratch_draw = ImageDraw.Draw(scratch)
    line_map = {}
    block_box = {}
    for num, text in active:
        x1, y1, x2, y2, _widened = placement_boxes[num]
        lines = tulis_teks_di_balon(
            scratch_draw, text, x1, y1, x2, y2,
            measure_only=True, return_lines=True, quiet=True,
            **info[num]["args"],
        ) or []
        line_map[num] = lines
        if lines:
            block_box[num] = [
                min(ln["bbox"][0] for ln in lines),
                min(ln["bbox"][1] for ln in lines),
                max(ln["bbox"][2] for ln in lines),
                max(ln["bbox"][3] for ln in lines),
            ]

    def _letter_box(unit):
        hints = unit_hints[index_of[unit]] or []
        if hints and unit_kinds[index_of[unit]] != "free":
            try:
                lx1 = min(int(h[0]) for h in hints)
                ly1 = min(int(h[1]) for h in hints)
                lx2 = max(int(h[2]) for h in hints)
                ly2 = max(int(h[3]) for h in hints)
            except (TypeError, ValueError, IndexError):
                pass
            else:
                if lx2 - lx1 >= 8 and ly2 - ly1 >= 8:
                    return (lx1, ly1, lx2, ly2)
        return tuple(int(v) for v in coordinate_map[unit])

    # Which unit intrudes into which?  Decided once, from the default layout,
    # using the source lettering boxes (never pushes the unit underneath).
    letter_boxes = {num: _letter_box(num) for num, _t in active}

    def _is_fixed(num):
        return bool(_layout_for(num).get("draw_box"))

    def _compute_pairs():
        out = []
        for i, (num, _t) in enumerate(active):
            if num not in block_box:
                continue
            for other, _o in active[i + 1:]:
                if other not in block_box:
                    continue
                if _intersection_area(block_box[num], block_box[other]) <= 150:
                    continue
                if (block_box[num][0] + block_box[num][2]) <= (
                    block_box[other][0] + block_box[other][2]
                ):
                    left, right = num, other
                else:
                    left, right = other, num
                lb_l, lb_r = letter_boxes[left], letter_boxes[right]
                intrude_left = max(0, block_box[left][2] - lb_r[0])
                intrude_right = max(0, lb_l[2] - block_box[right][0])
                if intrude_left > intrude_right:
                    mover = left
                elif intrude_right > intrude_left:
                    mover = right
                else:
                    room_l = block_box[left][0]
                    room_r = img_width - block_box[right][2]
                    mover = left if room_l >= room_r else right
                victim = right if mover == left else left
                # Bila unit yang dipilih sebagai penggeser ternyata manual
                # draw_box (tidak boleh digeser), geser unit otomatis lainnya.
                if _is_fixed(mover) and not _is_fixed(victim):
                    mover, victim = victim, mover
                elif not _is_fixed(mover) and not _is_fixed(victim):
                    # Pilih penggeser yang punya ruang paling lega di sisi
                    # dalamnya (menghindari mendorong baris keluar balon).
                    def _inner_room(u):
                        b = info[u]["args"].get("balloon_box")
                        if not b:
                            return float(img_width)
                        ub = block_box[u]
                        return float(ub[0] - b[0] + (b[2] - ub[2]))
                    if _inner_room(victim) > _inner_room(mover):
                        mover, victim = victim, mover
                if mover in line_map and line_map[mover]:
                    if not _is_fixed(mover):
                        out.append((mover, victim))
        return out

    pairs = _compute_pairs()

    _REWRAP_SPILL = 6.0

    def _solver_effective_line(num, ln, shifts_map):
        """Posisi baris setelah shift solver dibatasi luberan 6px (seperti draw)."""
        bb = ln["bbox"]
        u_shifts = shifts_map.get(num) or {}
        if not u_shifts:
            return list(bb)
        raw = int(u_shifts.get(ln["i"], 0))
        balloon = info[num]["args"].get("balloon_box")
        spill = _REWRAP_SPILL
        if not balloon:
            return [bb[0] + raw, bb[1], bb[2] + raw, bb[3]]
        lo = int(math.ceil((float(balloon[0]) - spill) - bb[0]))
        hi = int(math.floor((float(balloon[2]) + spill) - bb[2]))
        if lo <= hi:
            dx = max(lo, min(hi, raw))
        else:
            cx = (float(balloon[0]) + float(balloon[2])) / 2.0
            dx = int(round(cx - (bb[0] + bb[2]) / 2.0))
        return [bb[0] + dx, bb[1], bb[2] + dx, bb[3]]

    def _solve_line_shifts(effective=False):
        _GAP = 0
        shifts = {num: {} for num, _t in active}

        def _lines_now(num):
            out = []
            for ln in line_map.get(num, []):
                dx = shifts[num].get(ln["i"], 0)
                out.append((ln["i"], [
                    ln["bbox"][0] + dx, ln["bbox"][1],
                    ln["bbox"][2] + dx, ln["bbox"][3],
                ]))
            if effective:
                out = [
                    (
                        li,
                        _solver_effective_line(
                            num,
                            {"i": li, "bbox": bb},
                            shifts,
                        ),
                    )
                    for li, bb in out
                ]
            return out

        def _right_room(num, bb):
            balloon = info[num]["args"].get("balloon_box")
            if balloon:
                return max(0.0, float(balloon[2]) + _REWRAP_SPILL - bb[2])
            return max(0.0, float(img_width - bb[2]))

        def _left_room(num, bb):
            balloon = info[num]["args"].get("balloon_box")
            if balloon:
                return max(0.0, bb[0] - (float(balloon[0]) - _REWRAP_SPILL))
            return max(0.0, float(bb[0]))

        skip = set()
        for _round in range(60):
            worst = None
            for pi, (mover, victim) in enumerate(pairs):
                if pi in skip:
                    continue
                for li, lb in _lines_now(mover):
                    for lj, vb in _lines_now(victim):
                        area = _intersection_area(lb, vb)
                        if area > 30 and (worst is None or area > worst[0]):
                            worst = (
                                area, pi, mover, li, victim, lj, vb, lb
                            )
            if worst is None:
                break
            _area, pi, mover, li, victim, lj, vb, lb = worst
            move_right = (
                block_box[mover][0] + block_box[mover][2]
            ) >= (
                block_box[victim][0] + block_box[victim][2]
            )
            # Selalu coba menggeser teks asli (mover) dulu; bila ruangnya
            # tidak cukup, coba arah lawan yang punya lebih banyak ruang.
            if move_right:
                opts_raw = (
                    ("right", mover, li, lb, vb),
                    ("left", victim, lj, vb, lb),
                )
            else:
                opts_raw = (
                    ("left", mover, li, lb, vb),
                    ("right", victim, lj, vb, lb),
                )
            opts = []
            for side, num, idx, my_bb, other_bb in opts_raw:
                if _is_fixed(num):
                    continue
                if side == "right":
                    room = _right_room(num, my_bb)
                    need = max(0.0, other_bb[2] + _GAP - my_bb[0])
                else:
                    room = _left_room(num, my_bb)
                    need = max(0.0, my_bb[2] + _GAP - other_bb[0])
                opts.append((side, num, idx, room, need))
            if not opts:
                skip.add(pi)
                continue
            chosen = None
            for side, num, line_idx, room, need in opts:
                if num == mover and room + 1e-6 >= need:
                    chosen = (side, num, line_idx, room, need, True)
                    break
            if chosen is None:
                chosen = None
                for side, num, line_idx, room, need in opts:
                    if num != mover and room + 1e-6 >= need:
                        chosen = (side, num, line_idx, room, need, True)
                        break
            if chosen is None:
                # Bila tak ada arah yang cukup, pilih arah yang memberi ruang
                # paling besar agar sisa tabrakan minimal.
                chosen = (
                    max(opts, key=lambda o: o[3])[0:5] + (False,)
                )
            side, num, line_idx, room, need, fully = chosen
            dx = int(round(min(need, room)))
            if side == "left":
                dx = -dx
            if dx == 0:
                skip.add(pi)
                continue
            shifts[num][line_idx] = shifts[num].get(line_idx, 0) + dx
            if not fully or abs(dx) < need:
                skip.add(pi)
        return shifts

    line_shift = _solve_line_shifts()

    # Hanya baris dengan tabrakan parah yang dipecah ulang.
    # Toleransi: tabrakan ringan (hanya menyentuh/menumpuk 1-2 huruf) dibiarkan
    # apa adanya; rewrap baru dilakukan bila cukup parah (kira-kira 3 huruf
    # tertutup, lebar tumpang tindih >= 20px pada font 25-45px).
    _REWRAP_MIN_X = 20
    _REWRAP_MIN_AREA = 120
    rewrap_maps = {}
    if line_shift:
        # Pertimbangkan semua pasangan unit: solusi geser bisa memunculkan
        # tabrakan baru dengan tetangga lain.
        related = {}
        for ai, (a, _ta) in enumerate(active):
            for b, _tb in active[ai + 1:]:
                related.setdefault(a, set()).add(b)
                related.setdefault(b, set()).add(a)

        def _overlap_status(use_shift):
            """Total luas tabrakan parah + modus feasible per baris."""
            tmp = {num: {} for num, _t in active}
            total_area = 0
            for num, _text in active:
                for ln in line_map.get(num, []):
                    if use_shift:
                        bb = _solver_effective_line(num, ln, line_shift)
                    else:
                        bb = list(ln["bbox"])
                    tmp[num][ln["i"]] = bb
            for num, _text in active:
                for victim in related.get(num, ()):
                    for li, lb in tmp[num].items():
                        for vln in line_map.get(victim, []):
                            vb = tmp[victim].get(vln["i"])
                            if vb is None:
                                continue
                            y_ov = min(lb[3], vb[3]) - max(lb[1], vb[1])
                            x_ov = min(lb[2], vb[2]) - max(lb[0], vb[0])
                            if y_ov <= 0 or x_ov <= 0:
                                continue
                            if x_ov < _REWRAP_MIN_X or y_ov * x_ov <= _REWRAP_MIN_AREA:
                                continue
                            total_area += y_ov * x_ov
            return total_area, tmp

        total_before, tmp_before = _overlap_status(use_shift=False)
        if total_before <= 0:
            # Tabrakan parah baru muncul setelah shift solver; itu efek samping
            # geseran yang dihormati. Untuk sementara biarkan shift (cap 6px),
            # jangan rewrap seluruh unit.
            total_after = None
        else:
            total_after, tmp_after = _overlap_status(use_shift=True)
        if total_before > 0 and total_after is not None:
            # Kumpulkan baris yang tabrakannya parah sebelum shift dan masih
            # ada setelah shift; hanya baris ini yang kandidat rewrap.
            def _severe_pairs(tmp):
                out = {}
                for num, _text in active:
                    for victim in related.get(num, ()):
                        for li, lb in tmp[num].items():
                            for vln in line_map.get(victim, []):
                                vb = tmp[victim].get(vln["i"])
                                if vb is None:
                                    continue
                                y_ov = min(lb[3], vb[3]) - max(lb[1], vb[1])
                                x_ov = min(lb[2], vb[2]) - max(lb[0], vb[0])
                                if (
                                    y_ov <= 0 or x_ov <= 0
                                    or x_ov < _REWRAP_MIN_X
                                    or y_ov * x_ov <= _REWRAP_MIN_AREA
                                ):
                                    continue
                                key = (num, li)
                                old = out.get(key)
                                area = y_ov * x_ov
                                if old is None or area > old[0]:
                                    out[key] = (area, victim)
                return out
            before_pairs = _severe_pairs(tmp_before)
            after_pairs = _severe_pairs(tmp_after)
            for (num, li), (_area, victim) in after_pairs.items():
                if (num, li) not in before_pairs:
                    continue
                args = info[num]["args"]
                balloon = args.get("balloon_box")
                if not balloon:
                    continue
                bx1, by1, bx2, by2 = [int(v) for v in balloon]
                w_bb = bx2 - bx1
                move_right = (
                    block_box[num][0] + block_box[num][2]
                ) >= (
                    block_box[victim][0] + block_box[victim][2]
                )
                slot = None
                for vln in line_map.get(victim, []):
                    vb = tmp_after[victim].get(vln["i"])
                    if vb is None:
                        continue
                    y_ov = min(tmp_after[num][li][3], vb[3]) - max(tmp_after[num][li][1], vb[1])
                    x_ov = min(tmp_after[num][li][2], vb[2]) - max(tmp_after[num][li][0], vb[0])
                    if y_ov <= 0 or x_ov <= 0:
                        continue
                    s = ((bx2 + _REWRAP_SPILL) - vb[2]) if move_right else (vb[0] - (bx1 - _REWRAP_SPILL))
                    if slot is None or s < slot:
                        slot = s
                if slot is None or slot < 8:
                    slot = max(16.0, w_bb * 0.72)
                # Jangan rewrap bila slot target tidak jauh lebih sempit dari
                # baris sekarang: split tidak akan membantu dan hanya membuat
                # pemenggalan jelek.
                cur_w = tmp_after[num][li][2] - tmp_after[num][li][0]
                if slot >= cur_w - 18:
                    continue
                target = max(8.0, slot - 6.0)
                rewrap_maps.setdefault(num, {})[li] = target

    if rewrap_maps:
        for num, map_lines in rewrap_maps.items():
            text = text_of.get(num, "")
            x1, y1, x2, y2, _widened = placement_boxes[num]
            old_args = info[num]["args"]
            old_lines = line_map.get(num, [])
            old_box = block_box.get(num)
            args = dict(old_args)
            args["rewrap_lines"] = map_lines
            info[num]["args"] = args
            lines = tulis_teks_di_balon(
                scratch_draw, text, x1, y1, x2, y2,
                measure_only=True, return_lines=True, quiet=False,
                **args,
            ) or []
            # Tolak rewrap yang membuat blok vertikal keluar balon; lebih
            # baik biarkan solver/cap menangani daripada baris menumpuk
            # melewati tepi atas/bawah balon. Toleransi 3px untuk error
            # pembulatan posisi baris.
            balloon = old_args.get("balloon_box")
            if lines and balloon and old_box:
                by1, by2 = int(balloon[1]), int(balloon[3])
                ny1 = min(ln["bbox"][1] for ln in lines)
                ny2 = max(ln["bbox"][3] for ln in lines)
                oy1, oy2 = int(old_box[1]), int(old_box[3])
                over = max(0, ny2 - by2) + max(0, by1 - ny1)
                base_over = max(0, oy2 - by2) + max(0, by1 - oy1)
                if over > 3 and over > base_over + 1:
                    print(
                        f"  [Rewrap] unit {num} ditolak: tinggi blok "
                        f"{ny1}..{ny2} keluar balon {by1}..{by2}."
                    )
                    info[num]["args"] = old_args
                    continue
            line_map[num] = lines
            if lines:
                block_box[num] = [
                    min(ln["bbox"][0] for ln in lines),
                    min(ln["bbox"][1] for ln in lines),
                    max(ln["bbox"][2] for ln in lines),
                    max(ln["bbox"][3] for ln in lines),
                ]
            else:
                block_box[num] = old_box
            print(
                f"  [Rewrap] unit {num}: baris "
                + ", ".join(
                    f"{i + 1}->{w:.0f}px" for i, w in sorted(map_lines.items())
                )
                + "."
            )
        accepted = any(
            info[num]["args"].get("rewrap_lines") for num in rewrap_maps
        )
        if accepted:
            pairs = _compute_pairs()
            line_shift = _solve_line_shifts(effective=True)

    for num, text in active:
        x1, y1, x2, y2, _widened = placement_boxes[num]
        shifts = line_shift.get(num) or None
        if shifts:
            print(
                f"  [Placement] teks unit {num} digeser per baris: "
                + ", ".join(f"baris {i + 1} {dx:+d}px" for i, dx in sorted(shifts.items()))
                + "."
            )
        tulis_teks_di_balon(
            main_draw, text, x1, y1, x2, y2,
            line_shifts=shifts, **info[num]["args"]
        )


def _normalize_prompt_style(prompt_style=None) -> str:
    raw = str(prompt_style or getattr(config, "PROMPT_STYLE", "adult") or "adult").strip().lower()
    if raw in ("romance", "romansa"):
        return "romance"
    return "adult"


EMOTICON_CHARS = "♥💦💢✨"
_EMOTICON_RE = re.compile(f"[{EMOTICON_CHARS}]")


def limit_emoticons_in_result(data, max_total=2):
    """Safety net: keep at most `max_total` emoticons across one translated batch."""
    if not isinstance(data, dict):
        return data

    def _key(k):
        return int(k) if str(k).isdigit() else 0

    used = 0
    for key in sorted(data, key=_key):
        item = data[key]
        if not isinstance(item, dict):
            continue
        text = item.get("translated")
        if not isinstance(text, str):
            continue
        found = _EMOTICON_RE.findall(text)
        if not found:
            continue
        clean = _EMOTICON_RE.sub("", text)
        clean = re.sub(r"[ \t]+", " ", clean).strip()
        if used < max_total:
            item["translated"] = f"{clean} {found[0]}"
            used += 1
        else:
            item["translated"] = clean
    return data


def _indonesian_style_rules(style: str, src_str: str) -> tuple[str, str]:
    """Return (style_rules, example_block) tuned for Indonesian manga translation."""
    source_examples = {
        "english": ("Hello!", "Halo!"),
        "japanese": ("Hello!", "Halo!"),
        "chinese": ("Hello!", "Halo!"),
    }
    original_example, translated_example = source_examples.get(
        src_str.lower(), source_examples["english"]
    )
    example_block = (
        f' Example: {{"1":{{"type":"speech","original":"{original_example}",'
        f'"translated":"{translated_example}"}}}}'
    )

    if style == "romance":
        rules = (
            "- Use natural, expressive contemporary Indonesian romance comic dialogue—never stiff or literal machine-like phrasing.\n"
            "- Translate the MEANING and TONE, not word-for-word.\n"
            "- Capture emotional nuance, chemistry, banter, hesitation, jealousy, tenderness, and unspoken subtext.\n"
            "- Choose pronouns from the wording and context that are actually visible. Prefer aku/kamu for natural casual dialogue; use kau/aku only when the character's voice or dramatic tone supports it, and saya/Anda for genuinely formal speech. "
            "Do not invent intimacy or a relationship that the text does not establish.\n"
            "- Preserve flustered/blushing pacing, stutters, and pauses (e.g., 'B-bukan gitu!', 'Eh—', '...') "
            "and use natural Indonesian particles (kok, sih, deh, kan, dong, nih) sparingly where they fit the speaker's voice.\n"
            "- Keep the same intensity as the source. Do not add lines or reactions that are not there.\n"
            "\n## EMOTICON RULES (strict)\n"
            "- Default is NO emoticon. Treat the whole request as ONE batch.\n"
            "- Add a symbol only when the emotion is clearly supported by the visible wording or expression. Do not infer an unseen confession, climax, or emotional peak. "
            "At most one symbol across the entire batch; using none is normal.\n"
            "- Never add an emoticon to ordinary dialogue, narration, questions, or sound effects.\n"
            "- Allowed symbols: '♥' sweet/romantic peak, '💢' real anger, '💦' flustered panic, '✨' sparkle. "
            "Never more than one symbol per bubble.\n"
            "- Draw the symbol from the emotion you actually rendered; the examples below are shapes, not lines to copy.\n"
            "- If the original already has ♥ or ♡, keep it and add nothing else. Never add '♥' to non-romantic lines.\n"
            "- When in doubt, leave it out.\n"
            "\n## FAMILY TERMS\n"
            "- Translate family terms consistently: always render 'mother' as 'ibu' (never 'mama'/'bunda') "
            "and 'father' as 'ayah' (never 'papa'/'abah'), and likewise keep a single form for every other "
            "character's title across the whole chapter (e.g. always 'kakak', never mixing kakak/kak/mas).\n"
            "- Keep inner monologues heartfelt and natural, and keep phrasing compact so it fits the bubble cleanly.\n"
            "\n## EXAMPLES\n"
            "- WITHOUT emoticon (almost every line): 'Kamu manis banget deh...', 'Dasar resek!!', "
            "'A-aku nggak gugup kok...', 'Cantiknya... berkilau banget.'.\n"
            "- WITH emoticon (only at a real peak): 'Aku... suka sama kamu! ♥'.\n"
        )
        return rules, example_block

    en_kinship = (
        "- If the English source uses 'big sis', 'sis', 'older sister' for an older sister, write 'Onee-chan'. "
        "If it uses 'big bro', 'bro', 'older brother' for an older brother, write 'Onii-chan'. "
        "Do not guess if the relationship is unclear; translate the word plainly into Indonesian instead.\n"
    ) if src_str.lower() == "english" else ""

    is_jp = src_str.strip().lower() == "japanese"
    is_cn = src_str.strip().lower() == "chinese"
    if is_jp or is_cn:
        if is_jp:
            only_sounds = (
                "a vocal sound written in kana (e.g. あっ, んっ, はぁ, ふふ, ふぅ, はぁはぁ)"
            )
        else:
            only_sounds = (
                "an interjection or vocal sound (e.g. 嗯, 啊, 哈, 嗯哼, 呃, 哇, 啊嗯, 哈啊)"
            )
        moan_rule = (
            f"- A bubble that contains ONLY {only_sounds} is dialogue, must NOT be SKIP, "
            "and must not be left as a bare fragment without a vowel. "
            "Render it as the sound itself, aimed at an adult reader: a short syllable built from the real "
            "airflow and mouth shape of that sound (soft nasal hum, open gasp, shaky inhale, breathy exhale, giggle), "
            "with a vowel that reads naturally in Indonesian. "
            "Keep the length, softness, and heat of the original: a sigh stays a sigh, a laugh stays a laugh, "
            "a whimper stays a whimper, a held-back tone stays held back. "
            "If the sound repeats, repeat it at most twice so the line still fits the bubble. "
            "Use '~', '...', '!' only where the original has that pacing. Do not add words or emoticons.\n"
            "- Worded short lines are dialogue, not sounds: translate them naturally from the meaning and scene, "
            "in the same living voice; this includes short lines like a protest, a plea, or a compliment.\n"
            "- When real words appear in the same bubble, translate the whole bubble and keep the sound inside it.\n"
        )
        skip_example = (
            "- Sound-only bubbles are still read and voiced, never SKIP and never copied raw. "
            "SKIP only mechanical SFX with no spoken meaning (impact, drip, door, footsteps) and unreadable text.\n"
        )
    else:
        moan_rule = (
            "- A bubble that contains ONLY a moan, gasp, laugh, or interjection (Ah, Ahh, Ah ha, Ha, Haa, Nn, Mmh, Hmm, Hng, Hn, Ngh, Ugh) must be SKIP, never translated.\n"
            "- Only when real words appear in the same bubble, translate the whole bubble and keep the moan inside it (e.g., 'Ahh~ pelan-pelan...').\n"
        )
        skip_example = (
            "- SKIP (no real words): 'Ah', 'Ahh!', 'Ah ha', 'Haa...', 'Nn', 'Mmh', 'Hmm', 'Hng', 'Hn', 'Ugh', 'Fufu'.\n"
        )

    rules = (
"Translate the visible text into natural, everyday Indonesian. Preserve the original meaning, tone, vulgarity, intimacy, and level of explicitness. Match the emotions and character traits only when supported by the wording and visible context; never invent personality traits, intentions, or unseen circumstances. Do not sanitize, soften, or obscure adult content. Avoid stiff, robotic, overly literal, or unnatural translations.\n"
"Follow the required JSON output structure; put the translation only in the translated field.\n"
"- Keep these in romaji, NEVER translate them into 'Kak', 'Kakak', 'Abang', 'Mbak', 'Nona', etc.: "
"nee-san / onee-san / onee-chan / nee-chan and nii-san / onii-san / onii-chan / nii-chan.\n"
"- Use this exact spelling every time: 'Onee-chan', 'Onee-san', 'Onii-chan', 'Onii-san'.\n"
"- Keep -san, -kun, -chan, -sama, sensei, senpai as-is when attached to a name.\n"
"- okaa-san -> 'Ibu' ; otou-san -> 'Ayah'.\n"
+ en_kinship +
"- 'boobs/breasts/tits' -> 'payudara' or 'dada', depending on context, tone, and level of vulgarity.\n"
"- 'dick/cock' -> 'penis' or 'kontol', depending on context, tone, and level of vulgarity.\n"
"- 'vagina/pussy' → 'vagina' Never use 'memek or puki'.\n"
"Use a possessive expression only when possession is actually implied by the original sentence; do not insert 'milikku' or 'milikmu' automatically.\n"
"'cum' as an action -> use a natural Indonesian verb expressing the action, such as 'keluar' or 'muncrat', depending on context and tone.\n"
"'cum' as a substance in dialogue -> 'sperma'. Never use 'semen'.\n"
"DO NOT translate common adult/sexual act terms such as 'blowjob', 'handjob', 'paizuri', 'titjob', 'cumshot', "
"'creampie', 'deepthroat', 'footjob', 'rimjob', 'anal', 'threesome', etc.—keep their original spelling as written in the source. "
"Do not use euphemisms or formal sexual terminology when the source uses direct or vulgar language.\n"
"Use 'ngeseks' for casual sexual references and 'ngentot' for crude or vulgar contexts.\n"
"NEVER USE!!: Never use: 'berhubungan intim', 'bersetubuh', 'berbuat intim', 'ML', 'senggama', 'bersenggama' or 'bersenggamaan'.\n"
"DO NOT replace explicit vocabulary with vague or indirect expressions.\n"
+ moan_rule +
"Add a symbol only when the emotion is clearly supported by the visible wording or expression. Never infer an unseen orgasm, confession, or emotional peak.\n"
"Add at most one new symbol across the entire batch; using none is normal.\n"
"NEVER ADD!! symbols to ordinary dialogue, moans, narration, questions, or sound effects.\n"
"Allowed symbols: ♥ (deep pleasure/affection), 💦 (climax only), 💢 (genuine anger), ✨ (sparkle).\n"
"Choose symbols based on the actual emotion conveyed, not examples.\n"
"- Pick the symbol from the emotion you actually rendered, not from these examples: "
"'Hmph~ aku suka banget... ♥', 'H-heh... jangan dilihat terus ah~', "
"'Mmm~ pelan-pelan aja... enak banget... 💦', 'Ah... ahh~ disanaa keluarkan di rahimkuu...!',"
"'Ehehe... aku nggak bisa berhenti...', 'Nnn~ Enak bangett.. aku suka sekali analmuu~'.\n"
"Preserve existing ♥ or ♡ exactly as they appear. Do not add another symbol to a line that already contains either one. Never add ♥ to non-romantic lines.\n"
"Choose pronouns from the wording and context that are actually visible. Prefer aku/kamu for natural casual dialogue; use kau/aku only when the character's voice or dramatic tone supports it, and saya/Anda for genuinely formal speech.\n"
"- Prefer natural Indonesian possessive forms using -ku, -mu, and -nya when grammatically appropriate. For example, use \"pantatmu\" instead of \"pantat kamu\", \"rumahku\" instead of \"rumah aku\", and \"namanya\" instead of \"nama dia\". Avoid unnecessarily separating possessive pronouns from nouns, but retain separate pronouns when needed for emphasis, contrast, or natural conversational rhythm.\n"
"- Rewrite awkward or unnatural phrasing into fluent, idiomatic Indonesian rather than preserving the source's original sentence structure. Preserve the intended meaning, emotional nuance, and character voice without adding information or changing the author's intent.\n"
"- Treat translation as meaning-based adaptation, not word-for-word conversion. Freely restructure sentences, adjust word order, and use natural Indonesian expressions when needed, while preserving the original meaning, explicitness, emotional nuance, and character voice. Never introduce details, implications, or intimacy that are not supported by the source.\n"
"Keep dialogue concise and natural while preserving complete words and sentences. Never abbreviate, truncate, or replace words with initials or incomplete fragments.\n"
"Preserve all meaningful content, emotion, hesitation, emphasis, and character voice. Shorten only through natural rephrasing, never by omitting meaning.\n"
        + skip_example
    )
    return rules, example_block



def _skip_rule(src_str) -> str:
    """Rule 6: when to return SKIP.

    SKIP is an English safeguard (readable left-over lettering).  Japanese and
    Chinese always carry meaning, so interjections are kept and only mechanical
    SFX / unreadable art may be skipped.
    """
    src = str(src_str or "").strip().lower()
    if src in ("japanese", "chinese"):
        return (
            "6. Return SKIP only for mechanical sound effects with no spoken meaning (impact, drip, door, footsteps, heartbeat), "
            "unreadable text, or art without text. Interjections and vocal sounds are dialogue, not SFX: they must NOT be SKIP, "
            "must not be left as the raw source character, and must not lose the heat of the original. "
            "Render each one as the sound itself: a short syllable built from its real airflow and mouth shape "
            "(soft nasal hum, open gasp, shaky inhale, breathy exhale, giggle), with a vowel that reads naturally in Indonesian, "
            "keeping the original length, softness, and emotion. If it repeats, repeat it at most twice. "
            "Short worded lines (a protest, a plea, a compliment) are ordinary dialogue: translate them naturally from meaning and scene. "
            "If a bubble mixes words with a sound, translate the whole bubble and keep the sound.\n"
        )
    return (
        "6. Return SKIP for any bubble that has NO real words: sound effects (SFX), onomatopoeia, and pure vocal sounds such as moans, gasps, laughs, grunts, "
        "or interjections (e.g., Ah, Ahh, Ah ha, Ha, Haha, Hah, Haa, Nn, Mmh, Hmm, Hng, Hn, Ngh, Ugh, Kya, Fufu, Heh). Never translate or romanize these. "
        "Also SKIP unreadable text or art without text. "
        "If a bubble mixes real words with a moan (e.g., 'Ah... stop...'), translate the whole bubble and keep the moan.\n"
    )


def _build_translation_prompt(target_language, single_bubble=False,
                              source_language="English", expected_ids=None,
                              prompt_style=None):
    """Build the manga OCR and translation prompt for a crop mosaic."""
    lang_str = str(target_language or "Indonesian")
    lang_key = lang_str.lower()
    src_str = str(source_language or "English")
    style = _normalize_prompt_style(prompt_style)
    scope = (
        "one speech-bubble or text-box crop with badge ID 1"
        if single_bubble else
        "speech-bubble, narration, or sign crops arranged in a grid, each with a red ID badge"
    )

    ids_rule = ""
    if expected_ids:
        ids_rule = (
            "Return every listed ID exactly once, with no extra IDs: "
            + ", ".join(str(item) for item in expected_ids)
            + ". If text is unreadable, return SKIP for that ID.\n"
        )

    if lang_key == "indonesian":
        style_rules, example_block = _indonesian_style_rules(style, src_str)
    else:
        style_rules = f"Use natural {style} manga dialogue and match the speaker's register.\n"
        example_block = ""

    role_line = (
        "You are an expert adult-manga OCR reader and uncensored literary localizer."
        if style == "adult" else
        "You are an expert romance-manga OCR reader and literary localizer."
    )

    return (
f"{role_line}\n"
f"SOURCE: {src_str}. TARGET: {lang_str}.\n"
f"Translate all text in {scope}. Badge IDs are labels, not dialogue.\n"
f"{ids_rule}"
"RULES:\n"
f"1. Read the source as {src_str}; translate legible text into {lang_str} (except terms explicitly marked to keep as-is).\n"
"2. Read accurately: English is left-to-right; Japanese manga may be vertical right-to-left; "
"for Chinese, follow the text layout shown.\n"
"3. Translate dialogue, thoughts, narration, signs, UI, and background text.\n"
"4. NEVER censor, soften, omit, or sanitize adult/sexual content, dirty talk, moans, profanity, "
"insults, violence, or sensitive themes. Do not moralize, refuse, or add disclaimers.\n"
"5. Treat every numbered crop as a separate output unit: never merge bubbles or move text between IDs. You may use other crops in the same submitted mosaic as limited context only when their visual or dialogue connection is clear. "
"Do not assume consecutive IDs share a speaker or form one continuous conversation; do not rely on previous/following requests, pages, or unseen panels. "
"Preserve sentence continuity across bubbles only when the split is clear, while keeping each part under its original ID. Do not invent missing subjects, speaker identities, gender, relationships, or events; preserve ambiguity when the visible text allows multiple readings. "
"Japanese often omits subjects, pronouns, and objects: preserve those omissions when natural in Indonesian instead of inserting unsupported ones. "
"Distinguish spoken dialogue, inner thoughts, narration, and sound effects. Preserve tone, jokes, slang, punctuation, and formatting.\n"
f"{_skip_rule(src_str)}"
"6. Classify each crop as speech, thought, narration, sfx, or sign. Copy the source text exactly as original; "
"use an empty original only when unreadable. If the source has an obvious spelling/OCR typo, preserve its visible "
"form in original, but silently correct the intended word in translated before translating. Use image details and "
"sentence context; do not guess when uncertain, or alter names, slang, dialect, stylized spellings, or intentional "
"wordplay.\n"
"Also return `original` as the visible source characters and `translated` as the target-language translation.\n"
f"{style_rules}"
"Return only valid JSON, with string ID keys and object values containing exactly type, original, translated. "
"Never wrap the JSON in code fences or add text before/after it. "
"Inside the JSON strings never use double quotes: use a single quote or a dash instead. "
f"Use translated={lang_str} text or SKIP.{example_block}"
    )




def _auto_close_json(text: str) -> str:
    """Close dangling quotes/objects/arrays in a truncated answer.

    Output that stops mid-JSON ("stop" with an empty tail, or a dropped
    response) can be salvaged: walk the text, track quote state and the
    bracket stack, then append what is missing. Returns the input unchanged
    when nothing needs closing.
    """
    in_string = False
    escaped = False
    stack = []
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]":
            if stack and stack[-1] == char:
                stack.pop()

    tail = ""
    if in_string:
        tail += '"'
    # A dangling "key": with no value would still be invalid; drop it first.
    probe = text + tail
    resume = re.sub(r',?\s*"[^"]*"\s*:\s*$', "", probe)
    tail = resume[len(text):] if resume.startswith(text) else tail
    return text + tail + "".join(reversed(stack))


def _merge_json_objects(cleaned: str) -> dict:
    """Parse several JSON objects printed one after another into one dict."""
    merged = {}
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for index, char in enumerate(cleaned):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}":
            depth = max(0, depth - 1)
            if depth == 0 and start >= 0:
                try:
                    blob = json.loads(cleaned[start:index + 1])
                except Exception:
                    blob = None
                if isinstance(blob, dict):
                    merged.update(blob)
                start = -1
    return merged


def _parse_translation_payload(raw_text, expected_ids=None):
    """Parse the model JSON, repairing common damage instead of losing the whole chunk."""
    if not raw_text:
        return {}

    cleaned = bersihkan_json_dari_gemini(raw_text)
    candidates = [
        cleaned,
        re.sub(r",\s*([}\]])", r"\1", cleaned),
        re.sub(r"(\d+)\s*:", r'"\1":', cleaned),
    ]

    data = None
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            break
        except Exception:
            continue

    if data is None:
        repaired = _auto_close_json(cleaned)
        for candidate in (
            repaired,
            re.sub(r",\s*([}\]])", r"\1", repaired),
            re.sub(r"(\d+)\s*:", r'"\1":', repaired),
        ):
            try:
                data = json.loads(candidate)
                break
            except Exception:
                continue

    if data is None:
        merged = _merge_json_objects(cleaned)
        if not merged:
            merged = _merge_json_objects(_auto_close_json(cleaned))
        if merged:
            data = merged

    if data is None:
        recovered = {}
        # New schema: "3": {"type": "...", "original": "...", "translated": "..."}
        for key, blob in re.findall(r'"(\d+)"\s*:\s*\{([^{}]*)\}', cleaned):
            match = re.search(
                r'"(?:translated|translation|text)"\s*:\s*"((?:[^"\\]|\\.)*)"', blob
            )
            if not match:
                continue
            try:
                recovered[key] = json.loads(f'"{match.group(1)}"')
            except Exception:
                recovered[key] = match.group(1)
        # Legacy schema: "3": "..."
        for key, value in re.findall(r'"(\d+)"\s*:\s*"((?:[^"\\]|\\.)*)"', cleaned):
            if key in recovered:
                continue
            try:
                recovered[key] = json.loads(f'"{value}"')
            except Exception:
                recovered[key] = value
        if recovered and expected_ids:
            wanted = [str(item) for item in expected_ids]
            missing = [item for item in wanted if item not in recovered]
            print(
                f"  [!] JSON repair: recovered {len(recovered)}/{len(wanted)} "
                f"translations; missing IDs: {', '.join(missing) or '-'}."
            )
        elif recovered:
            print(
                f"  [!] JSON repair: recovered {len(recovered)} translation(s)."
            )
        data = recovered

    if isinstance(data, dict):
        for wrapper in ("translations", "translation", "result", "results", "data"):
            inner = data.get(wrapper)
            if isinstance(inner, dict):
                data = inner
                break

    if not isinstance(data, dict):
        return {}

    normalized = {}
    for key, value in data.items():
        if isinstance(value, dict):
            # Chisa schema: {"type": ..., "original": ..., "translated": ...}
            value = next(
                (
                    value[field]
                    for field in ("translated", "translation", "text", "value", "result")
                    if isinstance(value.get(field), (str, int, float))
                    and str(value.get(field)).strip()
                ),
                None,
            )
        if isinstance(value, (str, int, float)) and str(value).strip():
            normalized[str(key)] = str(value).strip()
    return normalized


# Common English function words.  Short ones ("a", "i", "oh", "me") are also
# normal Indonesian interjections/particles, so they only feed the density
# ratio; at least two *strong* (3+ letter) matches are required to flag text.
_EN_FUNCTION_WORDS = frozenset({
    "the", "you", "and", "is", "it", "that", "i", "was", "he", "she",
    "are", "for", "with", "this", "but", "not", "have", "do", "said",
    "a", "in", "to", "of", "we", "my", "me", "your", "his", "her",
    "they", "them", "our", "be", "has", "had", "at", "on", "or", "an",
    "so", "if", "no", "can", "will", "just", "out", "get", "got", "one",
    "what", "how", "who", "why", "when", "then", "than", "too", "up",
    "him", "its", "us", "did", "as", "about", "there", "would", "could",
    "should", "right", "well", "yeah", "hey", "oh", "ok", "wait",
    # Contractions of the words above, so normal dialogue still counts.
    "don't", "doesn't", "didn't", "can't", "won't", "isn't", "aren't",
    "wasn't", "weren't", "couldn't", "wouldn't", "shouldn't", "haven't",
    "hasn't", "hadn't", "i'm", "i've", "i'll", "i'd", "you're", "you've",
    "you'll", "we're", "we've", "we'd", "they're", "they've", "they'd",
    "it's", "that's", "there's", "let's", "he's", "she's", "he'd", "she'd",
    "what's", "who's", "how's",
})

# Interjections that exist in Indonesian too — never proof of English.
_EN_INTERJECTIONS = frozenset({
    "oh", "ok", "okay", "yeah", "yep", "hey", "hi", "hmm", "huh", "wow",
    "ah", "eh", "hah", "haha", "wait", "well", "right", "so", "no", "yes",
})

# Common Indonesian words: seeing two of them means the model did translate.
_ID_WORDS = frozenset({
    "ini", "itu", "aku", "kamu", "kau", "saya", "kami", "kita", "engkau",
    "dia", "mereka", "yang", "dan", "atau", "tapi", "tetapi", "tidak", "tak",
    "bukan", "sudah", "belum", "sedang", "lagi", "akan", "mau", "ingin",
    "bisa", "harus", "ada", "adalah", "dengan", "untuk", "dari", "pada",
    "dalam", "karena", "kalau", "jika", "saat", "ketika", "setelah",
    "sebelum", "sangat", "sekali", "juga", "hanya", "saja", "semua",
    "banyak", "apa", "siapa", "kapan", "dimana", "bagaimana", "kenapa",
    "mengapa", "iya", "nggak", "gak", "enggak", "udah", "sepertinya",
    "kayaknya", "mungkin", "memang", "masih", "terus", "lalu", "kemudian",
    "sekarang", "nanti", "tadi", "sini", "sana", "situ", "jangan", "boleh",
    "perlu", "sama", "punya", "orang", "waktu", "hari", "aku", "kau",
})


def _looks_like_untranslated_english(text: str, target_language: str = "Indonesian",
                                     source_language: str = "English") -> bool:
    """Return True if the text looks like it was left in English instead of being translated.

    Only meaningful for English source pages (the leftover would be readable
    as-is).  Japanese/Chinese lettering is never checked here: their kana/hanzi
    output is already non-Latin, and the SKIP-retry path covers them instead.

    Conservative heuristic: needs two 3+ letter English function words, at
    least 40% English function-word density, no Indonesian words, and more
    than four words (so short titles like "Chapter 12" are left alone).
    """
    if not text or len(text.strip()) < 3:
        return False
    # If target is English, anything is fine
    if str(target_language).lower() in ("english", "en"):
        return False
    # Only English sources can leave an English leftover worth retrying.
    if str(source_language or "").strip().lower() not in ("english", "en"):
        return False
    # Non-Latin scripts are definitely NOT English leftovers
    non_latin = re.search(r'[\u3040-\u9fff\uac00-\ud7af\u0e00-\u0e7f\u0400-\u04ff\u0600-\u06ff]', text)
    if non_latin:
        return False
    words = [w for w in re.sub(r"[^a-z\s']", "", text.lower()).split() if w]
    if not words:
        return False
    # Titles/short labels ("Chapter 12", "Just go") stay as they are.
    if len(words) <= 4 and not re.search(r"[.?!]", text):
        return False
    if len(set(words) & _ID_WORDS) >= 2:
        return False
    matched = set(words) & _EN_FUNCTION_WORDS
    strong = {w for w in matched if len(w.replace("'", "")) >= 3}
    strong -= _EN_INTERJECTIONS
    if len(strong) < 2:
        return False
    # Function words dominate real English prose; a stray "the" does not.
    return len(matched) / len(words) >= 0.40




def style_is_limited(prompt_style=None) -> bool:
    """Emoticon cap applies to both styles; kept as a hook for future tuning."""
    return True


def translate_mosaic(mosaic_image_pil, provider, target_language="Indonesian", max_retry=3,
                     single_bubble=False, source_language="English", expected_ids=None,
                     prompt_style=None):
    """Send one mosaic (or one retried crop) to the LLM with rate limiting and JSON repair."""
    if not provider.validate_api_key():
        print(f"\n[!] API key for {provider.provider_name} is missing or empty!")
        return {}

    prompt = _build_translation_prompt(
        target_language,
        single_bubble=single_bubble,
        source_language=source_language,
        expected_ids=expected_ids,
        prompt_style=prompt_style,
    )

    def do_call():
        raw_text = provider.translate_image(mosaic_image_pil, prompt)
        if not raw_text:
            raise ValueError("Empty response from provider")
        parsed = _parse_translation_payload(raw_text, expected_ids=expected_ids)
        if not parsed:
            raise ValueError("Provider response did not contain a JSON translation map")
        return parsed

    try:
        result = rate_limiter.execute_with_retry(
            api_call=do_call,
            provider_name=provider.provider_name,
            max_retries=max_retry,
        )
        result = result or {}
        if style_is_limited(prompt_style):
            # Keep the post-processing cap aligned with the prompt: one symbol total per batch.
            limit_emoticons_in_result(result, max_total=1)
        return result
    except QuotaExhaustedError:
        raise
    except ProviderError:
        print(f"\n[!] API key for {provider.provider_name} is expired or invalid.")
        return {}
    except Exception as e:
        print(f"\n[!] {provider.provider_name} request failed: {e}")
        return {}


_MOSAIC_PAD = 12
_MOSAIC_GAP_X = 30
_MOSAIC_GAP_Y = 24
_MOSAIC_BADGE_H = 34
_MOSAIC_ITEM_GAP = 12
_MOSAIC_INNER_PAD = 16
_MOSAIC_MIN_COL_W = 120
_MOSAIC_MAX_COLS = 4
_MOSAIC_BORDER_COLOR = (195, 195, 195)
_MOSAIC_BORDER_W = 2


def _mosaic_layout(crops, assignment, ncols):
    """Return ``(width, height, columns, col_widths)`` for one packing."""
    cols = [[] for _ in range(ncols)]
    for item, col in zip(crops, assignment):
        cols[col].append(item)
    cols = [col for col in cols if col]
    col_widths = []
    col_heights = []
    for col in cols:
        col_w = max(
            max(_MOSAIC_MIN_COL_W, crop.width) + _MOSAIC_INNER_PAD
            for _num, crop in col
        )
        col_h = sum(
            _MOSAIC_BADGE_H + crop.height + _MOSAIC_ITEM_GAP
            for _num, crop in col
        ) + _MOSAIC_GAP_Y * (len(col) - 1)
        col_widths.append(col_w)
        col_heights.append(col_h)
    total_w = (
        _MOSAIC_PAD * 2
        + sum(col_widths)
        + _MOSAIC_GAP_X * max(0, len(cols) - 1)
    )
    total_h = _MOSAIC_PAD * 2 + max(col_heights)
    return total_w, total_h, cols, col_widths


def _mosaic_layout_score(width, height):
    """Prefer the smallest canvas (less white space = sharper text after resize)."""
    ratio = max(width, height) / max(1.0, min(width, height))
    return width * height * (1.0 + 0.05 * max(0.0, ratio - 1.6))


def _mosaic_greedy_assignment(crops, ncols):
    """Balance column heights by placing tallest crops first in the shortest column."""
    order = sorted(
        range(len(crops)),
        key=lambda i: crops[i][1].height,
        reverse=True,
    )
    heights = [0.0] * ncols
    widths = [0.0] * ncols
    assignment = [0] * len(crops)
    for idx in order:
        _num, crop = crops[idx]
        block_h = (
            _MOSAIC_BADGE_H + crop.height + _MOSAIC_ITEM_GAP + _MOSAIC_GAP_Y
        )
        block_w = max(_MOSAIC_MIN_COL_W, crop.width) + _MOSAIC_INNER_PAD
        best_col = 0
        best_val = None
        for col in range(ncols):
            new_h = heights[col] + block_h
            new_w = max(widths[col], block_w)
            val = new_h + 2.5 * (new_w - widths[col])
            if best_val is None or val < best_val:
                best_val = val
                best_col = col
        assignment[idx] = best_col
        heights[best_col] += block_h
        widths[best_col] = max(widths[best_col], block_w)
    return assignment


def _mosaic_improve_assignment(crops, assignment, ncols, budget=3000):
    """Hill-climb column assignment (move/swap items) to shrink the canvas."""
    assignment = list(assignment)
    width, height, _cols, _cw = _mosaic_layout(crops, assignment, ncols)
    best_score = _mosaic_layout_score(width, height)
    count = len(crops)
    evaluations = 0
    improved = True
    passes = 0
    while improved and evaluations < budget and passes < 40:
        improved = False
        passes += 1
        for i in range(count):
            old_col = assignment[i]
            for col in range(ncols):
                if col == old_col:
                    continue
                assignment[i] = col
                width, height, _cols, _cw = _mosaic_layout(crops, assignment, ncols)
                evaluations += 1
                score = _mosaic_layout_score(width, height)
                if score + 1e-6 < best_score:
                    best_score = score
                    old_col = col
                    improved = True
                else:
                    assignment[i] = old_col
                if evaluations >= budget:
                    break
            if evaluations >= budget:
                break
        if evaluations >= budget:
            break
        for i in range(count):
            for j in range(i + 1, count):
                if assignment[i] == assignment[j]:
                    continue
                assignment[i], assignment[j] = assignment[j], assignment[i]
                width, height, _cols, _cw = _mosaic_layout(
                    crops, assignment, ncols
                )
                evaluations += 1
                score = _mosaic_layout_score(width, height)
                if score + 1e-6 < best_score:
                    best_score = score
                    improved = True
                else:
                    assignment[i], assignment[j] = assignment[j], assignment[i]
                if evaluations >= budget:
                    break
            if evaluations >= budget:
                break
    return assignment


def _build_mosaic(crop_list, max_height=None, id_map_out=None):
    """Compose ID-labelled crops into a compact balanced mosaic.

    Crops are placed into height-balanced columns (tallest first) and the
    column count is chosen to minimise the canvas area (capped at 4 columns).
    Every crop gets a red rounded ``ID: n`` badge above it, a 2 px light-gray
    border around the crop box, and the finished mosaic is downscaled to
    ``MAX_MOSAIK_DIM`` / ``max_height`` on the long side when needed.

    When *id_map_out* (a dict) is provided, IDs are renumbered ``"1".."N"`` in
    left-to-right, top-to-bottom visual order and ``id_map_out[vis_id] = orig_id``
    is populated so callers can map responses back to the original IDs.
    """
    if not crop_list:
        return None

    crops = [(str(num), crop) for num, crop in crop_list]
    count = len(crops)

    best = None
    max_cols = min(count, _MOSAIC_MAX_COLS)
    for ncols in range(1, max_cols + 1):
        base = _mosaic_greedy_assignment(crops, ncols)
        candidate = _mosaic_improve_assignment(crops, base, ncols)
        width, height, _cols, _cw = _mosaic_layout(crops, candidate, ncols)
        score = _mosaic_layout_score(width, height)
        if best is None or score < best[0]:
            best = (score, ncols, candidate)
    _score, ncols, assignment = best
    total_w, total_h, cols, col_widths = _mosaic_layout(crops, assignment, ncols)

    pos_to_id = None
    if id_map_out is not None:
        visual_positions = sorted(
            (r_idx, c_idx)
            for c_idx, col in enumerate(cols)
            for r_idx in range(len(col))
        )
        pos_to_id = {pos: str(i) for i, pos in enumerate(visual_positions, start=1)}

    canvas = Image.new("RGB", (max(1, total_w), max(1, total_h)), color=(255, 255, 255))
    drawer = ImageDraw.Draw(canvas)

    try:
        badge_font = ImageFont.truetype(config.FONT_MANGA, 22)
    except Exception:
        badge_font = ImageFont.load_default()

    x = _MOSAIC_PAD
    for c_idx, (col, col_w) in enumerate(zip(cols, col_widths)):
        y = _MOSAIC_PAD
        for r_idx, (orig_num, crop) in enumerate(col):
            num = pos_to_id[(r_idx, c_idx)] if pos_to_id is not None else orig_num
            if id_map_out is not None:
                id_map_out[num] = orig_num
            label = f"ID: {num}"
            try:
                bbox = drawer.textbbox((0, 0), label, font=badge_font)
                label_w = bbox[2] - bbox[0]
                label_h = bbox[3] - bbox[1]
                label_top = (
                    y + max(0, (_MOSAIC_BADGE_H - label_h) / 2) - bbox[1]
                )
            except Exception:
                label_w, label_h, label_top = len(label) * 8, 14, y + 8

            badge_w = max(col_w, label_w + 20)
            drawer.rounded_rectangle(
                [x, y, x + badge_w, y + _MOSAIC_BADGE_H],
                radius=8,
                fill=(220, 20, 30),
            )
            drawer.text(
                (x + 10, label_top),
                label,
                fill=(255, 255, 255),
                font=badge_font,
            )
            crop_y = y + _MOSAIC_BADGE_H
            canvas.paste(crop, (x, crop_y))
            drawer.rectangle(
                [x, crop_y, x + crop.width - 1, crop_y + crop.height - 1],
                outline=_MOSAIC_BORDER_COLOR,
                width=_MOSAIC_BORDER_W,
            )
            y += _MOSAIC_BADGE_H + crop.height + _MOSAIC_ITEM_GAP + _MOSAIC_GAP_Y
        x += col_w + _MOSAIC_GAP_X

    # Uniform downscale of the finished mosaic when it exceeds the limit.
    max_dim = int(getattr(config, "MAX_MOSAIK_DIM", 3072) or 3072)
    if max_height:
        max_dim = min(max_dim, int(max_height))
    longest = max(canvas.width, canvas.height)
    if longest > max_dim > 0:
        scale = max_dim / float(longest)
        new_size = (
            max(1, int(canvas.width * scale)),
            max(1, int(canvas.height * scale)),
        )
        canvas = canvas.resize(new_size, Image.Resampling.LANCZOS)

    return canvas


def _remap_mosaic_crops(local_crops, visual_to_orig, outer_map):
    """Reorder *local_crops* and *outer_map* keys to match visual mosaic IDs."""
    by_id = dict(local_crops)
    ordered = sorted(visual_to_orig.items(), key=lambda kv: int(kv[0]))
    remapped_crops = [(vis_id, by_id[orig_id]) for vis_id, orig_id in ordered]
    remapped_map = {vis_id: outer_map[orig_id] for vis_id, orig_id in ordered}
    return remapped_crops, remapped_map


def shrink_crop_list_if_mosaic_too_tall(
    crop_list,
    max_mosaic_height=6000,
    crop_spacing=10,
    padding_top_bottom=20
):
    """
    Shrinks panels before constructing the mosaic if it exceeds the max height limit.
    Red IDs are drawn post-resize so they remain perfectly clear.
    """
    if not crop_list:
        return crop_list

    crop_count = len(crop_list)
    total_image_height = sum(p.height for _, p in crop_list)
    total_space_height = crop_count * crop_spacing + padding_top_bottom
    initial_mosaic_height = total_image_height + total_space_height

    if initial_mosaic_height <= max_mosaic_height:
        return crop_list

    target_image_height = max(1, max_mosaic_height - total_space_height)
    ratio = target_image_height / float(total_image_height)

    new_list = []

    for num, crop in crop_list:
        new_width = max(1, int(crop.width * ratio))
        new_height = max(1, int(crop.height * ratio))

        new_crop = crop.resize(
            (new_width, new_height),
            Image.Resampling.LANCZOS
        )

        new_list.append((num, new_crop))

    return new_list


def split_crops_by_height(crop_list, max_items=None, max_height=None):
    """Split crops into request-sized groups without downscaling readable text.

    The old pipeline always made 20-bubble mosaics and then shrank them to fit
    MAX_TINGGI_MOSAIK. For English dialogue that made small letters unreadable, so
    the vision model silently skipped IDs. Splitting keeps native resolution.
    """
    if not crop_list:
        return []

    max_items = max_items or getattr(config, "max_bubbles_per_request", 20)
    max_height = max_height or getattr(config, "MAX_TINGGI_MOSAIK", 6000)
    spacing = getattr(config, "JARAK_ANTAR_POTONGAN", 10)

    groups = [crop_list[i:i + max_items] for i in range(0, len(crop_list), max_items)]

    def too_tall(group):
        return (sum(entry[1].height for entry in group) + len(group) * spacing + 20) > max_height

    def divide(group):
        if len(group) <= 1 or not too_tall(group):
            return [group]
        mid = len(group) // 2
        return divide(group[:mid]) + divide(group[mid:])

    result = []
    for group in groups:
        result.extend(divide(group))
    return result


def _usable_translation(value):
    return isinstance(value, str) and value.strip() != ""


def _is_skip_value(value):
    return isinstance(value, str) and value.strip().upper() == "SKIP"


def _crop_looks_like_text(crop_pil):
    try:
        arr = np.array(crop_pil.convert("RGB"))[:, :, ::-1]
        return crop_has_readable_text(arr)
    except Exception:
        return False


def _retry_single_bubble(crop_pil, provider, target_language, source_language="English",
                        max_attempts=2, quota_stop_event=None):
    """Retry one skipped bubble at full crop resolution, without neighbours distracting the model."""
    mosaic = _build_mosaic([("1", crop_pil)])
    if mosaic is None:
        return None

    for attempt in range(max(1, max_attempts)):
        if config.CANCEL_TRANSLATION:
            return None
        if quota_stop_event is not None and quota_stop_event.is_set():
            return None
        result = translate_mosaic(
            mosaic,
            provider=provider,
            target_language=target_language,
            max_retry=2,
            single_bubble=True,
            source_language=source_language,
            expected_ids=["1"],
        )
        value = result.get("1") if isinstance(result, dict) else None
        if _usable_translation(value) and not _is_skip_value(value):
            return value.strip()
        if _usable_translation(value) and attempt >= max_attempts - 1:
            return value.strip()
    return None


def ensure_chunk_coverage(crop_list, result, provider, target_language,
                          skip_budget=0, chunk_label="", source_language="English",
                          quota_stop_event=None):
    """Fill gaps left by the vision model and report how many bubbles really got translated.

    Only missing / empty IDs are retried by default. A 'SKIP' value is retried when
    the crop looks like real lettering and the page still has skip-retry budget.
    Japanese/Chinese sources ignore the budget: their SKIP answers are always
    re-asked because kana/hanzi lettering is not "already readable" like English.
    """
    result = dict(result or {}) if isinstance(result, dict) else {}
    expected = [str(num) for num, _ in crop_list]
    retried = 0
    recovered = 0
    skip_retries = 0
    unlimited_skip = _no_skip_for(source_language)

    if quota_stop_event is not None and quota_stop_event.is_set():
        missing = [num for num in expected if not _usable_translation(result.get(num))]
        return result, retried, missing, skip_budget

    if not getattr(config, "RETRY_UNTRANSLATED", True) or not provider.validate_api_key():
        missing = [num for num in expected if not _usable_translation(result.get(num))]
        return result, retried, missing, skip_budget

    budget_lock = threading.Lock()
    budget_left = max(0, int(skip_budget or 0))
    tasks = []
    skip_flagged = set()

    for num, crop in crop_list:
        key = str(num)
        value = result.get(key)

        missing_value = not _usable_translation(value)
        retry_skip = False
        retry_en_leftover = False

        if not missing_value and _is_skip_value(value):
            retry_skip = (
                getattr(config, "RETRY_SKIPPED_BUBBLES", True)
                and _crop_looks_like_text(crop)
            )

        if not missing_value and not retry_skip and _usable_translation(value):
            # Detect if the model returned English instead of translating.
            # English sources only: a JP/CN page never trips this check.
            retry_en_leftover = _looks_like_untranslated_english(
                value, target_language, source_language
            )

        if not missing_value and not retry_skip and not retry_en_leftover:
            continue

        # Skip-check retries consume a shared, thread-safe budget for English.
        # Japanese/Chinese have no budget: every lettering SKIP gets re-asked.
        if not missing_value:
            if not unlimited_skip:
                if budget_left <= 0:
                    continue
                with budget_lock:
                    if budget_left <= 0:
                        continue
                    budget_left -= 1
            skip_flagged.add(key)
            if retry_skip:
                print(f"  [!] Bubble {key} answered SKIP on dialogue-like text — retrying.")
            if retry_en_leftover:
                print(f"  [!] Bubble {key} looks untranslated (still English): \"{value[:50]}\" — retrying.")

        attempts = getattr(config, "MAX_BUBBLE_RETRIES", 2) if missing_value else 1
        if retry_skip and unlimited_skip:
            attempts = max(attempts, 2)
        tasks.append((key, crop, max(1, int(attempts))))

    if not tasks:
        missing = [num for num in expected if not _usable_translation(result.get(num))]
        return result, retried, missing, skip_budget

    # Chisa translates missing bubbles with MaxDegreeOfParallelism = 4 as well.
    workers = max(1, min(int(getattr(config, "PARALLEL_WORKERS", 4) or 4), 4, len(tasks)))

    def _work(task):
        key, crop, attempts = task
        if config.CANCEL_TRANSLATION or (
            quota_stop_event is not None and quota_stop_event.is_set()
        ):
            return key, None
        try:
            return key, _retry_single_bubble(
                crop, provider, target_language, source_language, attempts,
                quota_stop_event,
            )
        except QuotaExhaustedError:
            if quota_stop_event is not None:
                quota_stop_event.set()
            return key, None

    if workers <= 1 or len(tasks) == 1:
        outcomes = [_work(task) for task in tasks]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(_work, tasks))

    for key, new_value in outcomes:
        retried += 1
        if key in skip_flagged:
            skip_retries += 1
        if _usable_translation(new_value):
            result[key] = new_value.strip()
            recovered += 1

    missing = [num for num in expected if not _usable_translation(result.get(num))]
    if retried or missing:
        label = f" [{chunk_label}]" if chunk_label else ""
        skip_note = "unlimited" if unlimited_skip else "capped"
        print(
            f"  [Coverage]{label} {len(expected) - len(missing)}/{len(expected)} translated, "
            f"{retried} retried ({workers}x parallel), {skip_retries} skip-checked ({skip_note}), "
            f"{len(missing)} left as original."
        )
    return result, retried, missing, budget_left


def process_single_image(image_path, yolo_model, provider, target_language="Indonesian",
                         source_language="English", render_only=False):
    try:
        return _process_single_image_impl(
            image_path, yolo_model, provider, target_language, source_language,
            render_only=render_only,
        )
    finally:
        try:
            detect_cache.prune()
        except Exception:
            pass
        _cleanup_processing_models(yolo_model)


def _process_single_image_impl(image_path, yolo_model, provider,
                               target_language="Indonesian", source_language="English",
                               render_only=False):
    """Processes a single manga page. Splits landscape images into two pages automatically."""
    if config.CANCEL_TRANSLATION:
        return None
    img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        print("[!] Image file is corrupt or unreadable.")
        return None

    img_height, img_width = img.shape[:2]
    ratio = img_width / img_height

    # Auto-Split Landscape (two or more pages)
    if ratio > 1.2:
        num_splits = max(2, round(ratio / 0.71))
        print(f"  [Auto-Split] Wide image detected (ratio {ratio:.2f}). Splitting into {num_splits} parts...")

        split_width = img_width // num_splits
        splits = []
        try:
            for i in range(num_splits):
                x_end = img_width - (i * split_width)
                x_start = x_end - split_width
                if i == num_splits - 1:
                    x_start = 0

                img_part = img[:, x_start:x_end]
                part_path = image_path.rsplit(".", 1)[0] + f"_split{i+1}.png"
                imwrite_safe(part_path, img_part)

                print(f"  Translating Part {i+1} (Right-to-Left)...")
                res_path = _process_single_image_core(
                    part_path, yolo_model, provider, target_language, source_language,
                    render_only=render_only,
                )
                splits.append((res_path, part_path))

            valid_res = [res for res, _ in splits if res]
            if len(valid_res) == num_splits:
                img_results = [cv2.imdecode(np.fromfile(res, dtype=np.uint8), cv2.IMREAD_COLOR) for res in valid_res]
                img_results.reverse()

                target_h = max(img.shape[0] for img in img_results)
                for i in range(len(img_results)):
                    h, w = img_results[i].shape[:2]
                    if h != target_h:
                        img_results[i] = cv2.resize(img_results[i], (int(w * target_h / h), target_h))

                combined = cv2.hconcat(img_results)
                output_path = _make_output_path(image_path, target_language)
                imwrite_safe(output_path, combined)
                return output_path
        finally:
            for res_path, part_path in splits:
                if res_path:
                    try: os.remove(res_path)
                    except Exception: pass
                if part_path:
                    try: os.remove(part_path)
                    except Exception: pass

    # Auto-Split tall webtoon / manhwa strips.  RT-DETR shrinks a 720x16000
    # page until the lettering is unreadable, so each segment is translated as
    # its own page and the rendered pieces are stitched back to the original
    # dimensions.
    if _is_webtoon_size(img_width, img_height):
        ranges = _webtoon_cut_rows(img)
        if len(ranges) > 1:
            print(
                f"  [Webtoon] Tall strip detected (height/width "
                f"{img_height / max(1, img_width):.1f}). "
                f"Splitting into {len(ranges)} segments..."
            )
            temp_dir = os.path.join(
                config.DATA_DIR, "keryx_cache",
                f"webtoon_single_{uuid.uuid4().hex[:8]}",
            )
            os.makedirs(temp_dir, exist_ok=True)
            stem = os.path.splitext(os.path.basename(image_path))[0]
            parts = []
            outputs = []
            try:
                for index, (y0, y1) in enumerate(ranges, start=1):
                    part_path = os.path.join(temp_dir, f"{stem}_w{index:02d}.png")
                    imwrite_safe(part_path, img[y0:y1])
                    parts.append(part_path)
                # The full strip is no longer needed; release it before LaMa.
                del img
                for index, part_path in enumerate(parts, start=1):
                    if config.CANCEL_TRANSLATION:
                        return None
                    print(
                        f"  Translating segment {index}/{len(parts)} "
                        f"({os.path.basename(part_path)})..."
                    )
                    res_path = _process_single_image_core(
                        part_path, yolo_model, provider,
                        target_language, source_language,
                        sfx_name=_webtoon_part_sfx_name(image_path, index),
                        render_only=render_only,
                    )
                    if not res_path:
                        return None
                    outputs.append(res_path)

                merged = _merge_webtoon_segment_images(
                    outputs, img_width, img_height
                )
                if merged is None:
                    print("  [!] Webtoon: segmen tidak bisa digabung.")
                    return None
                try:
                    output_path = _make_output_path(image_path, target_language)
                    _save_output_page(
                        merged, output_path, source_path=image_path
                    )
                    print(
                        f"  [Webtoon] Digabung kembali menjadi "
                        f"{merged.width}x{merged.height}."
                    )
                    return output_path
                finally:
                    try:
                        merged.close()
                    except Exception:
                        pass
            finally:
                shutil.rmtree(temp_dir, ignore_errors=True)

    return _process_single_image_core(
        image_path, yolo_model, provider, target_language, source_language,
        render_only=render_only,
    )


def _process_single_image_core(image_path, yolo_model, provider,
                               target_language="Indonesian", source_language="English",
                               sfx_name=None, render_only=False):
    """Core processing function for a single manga page."""
    if config.CANCEL_TRANSLATION:
        return None

    print(
        f"\n{'Rendering' if render_only else 'Translating'}: "
        f"{os.path.basename(image_path)}"
    )

    img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        print("[!] Image file is corrupt or unreadable.")
        return None

    image_signature = translation_cache.image_signature(img)

    main_image_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    main_draw = ImageDraw.Draw(main_image_pil)
    img_height, img_width = img.shape[:2]

    filtered_boxes, shape_masks, modes, hints, kinds = _detect_page_units(
        img, yolo_model, sfx_name or image_path
    )
    mode_map = {tuple(int(v) for v in b): m for b, m in zip(filtered_boxes, modes)}
    hint_map = _hints_by_box(filtered_boxes, hints)
    kind_map = {tuple(int(v) for v in b): k for b, k in zip(filtered_boxes, kinds)}

    crop_list = []
    coordinate_map = {}

    crop_pads = pad_crop_dari_teks(
        [
            {
                "box": [int(v) for v in b],
                "hints": [list(h) for h in hint_map.get(tuple(int(v) for v in b), [])],
            }
            for b in filtered_boxes
        ],
        config.PAD_X_RATIO,
        config.PAD_Y_RATIO,
        min_pad=config.MIN_PAD,
    )

    for order, (x1, y1, x2, y2) in enumerate(filtered_boxes, start=1):
        box_w = max(1, x2 - x1)
        box_h = max(1, y2 - y1)

        if order - 1 < len(crop_pads):
            pad_x, pad_y = crop_pads[order - 1]
        else:
            pad_x = max(config.MIN_PAD, int(box_w * config.PAD_X_RATIO))
            pad_y = max(config.MIN_PAD, int(box_h * config.PAD_Y_RATIO))

        unit_hints = hint_map.get(tuple(int(v) for v in (x1, y1, x2, y2)), [])
        crop_dari_teks = bool(unit_hints)
        if crop_dari_teks:
            crop_x1, crop_y1, crop_x2, crop_y2 = kotak_crop_dari_hints(
                unit_hints, img_width, img_height
            )
        else:
            crop_x1, crop_y1, crop_x2, crop_y2 = buat_crop_lega_tapi_tidak_nyamber(
                [x1, y1, x2, y2],
                filtered_boxes,
                img_width,
                img_height,
                pad_x,
                pad_y
            )

        crop = img[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        if crop.size == 0:
            continue

        if not crop_dari_teks:
            crop = mask_luar_box_utama(
                crop,
                crop_x1,
                crop_y1,
                x1,
                y1,
                x2,
                y2
            )

        crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        if config.SKALA_POTONGAN_MOSAIK != 1:
            new_size = (
                max(1, int(crop_pil.width * config.SKALA_POTONGAN_MOSAIK)),
                max(1, int(crop_pil.height * config.SKALA_POTONGAN_MOSAIK))
            )
            crop_pil = crop_pil.resize(
                new_size,
                Image.Resampling.LANCZOS
            )

        crop_list.append((str(order), crop_pil))
        coordinate_map[str(order)] = (x1, y1, x2, y2)

    total_bubbles = len(crop_list)

    if total_bubbles == 0:
        print("  No text bubbles found.")
        output_path = _make_output_path(image_path, target_language)
        _save_output_page(main_image_pil, output_path, source_path=image_path)
        return output_path

    print(f"  Found {total_bubbles} speech bubbles...")

    # --- BUBBLE CHUNKING (max 20 per request, never shrink text below readable size) ---
    max_per_batch = getattr(config, "max_bubbles_per_request", 20)
    crop_chunks = split_crops_by_height(
        crop_list,
        max_items=max_per_batch,
        max_height=config.MAX_TINGGI_MOSAIK,
    )

    page_boxes = [coordinate_map[num] for num, _crop in crop_list]
    cached_translations = translation_cache.lookup(
        image_signature, target_language, page_boxes, source_language
    )
    editor_overrides = editor_store.get_page_overrides(
        image_signature, target_language, page_boxes, source_language
    )
    combined_translations = dict(cached_translations)

    if cached_translations:
        if render_only:
            print(
                f"  [Cache] Reused {len(cached_translations)}/{total_bubbles} "
                "cached result(s) (0 API)."
            )
        else:
            print(
                f"  [Cache] Reused {len(cached_translations)}/{total_bubbles} "
                f"translation(s) from cache; {total_bubbles - len(cached_translations)} "
                "bubble(s) still need the API."
            )

    if render_only:
        missing = [
            num for num, _crop in crop_list
            if num not in combined_translations
            and not (editor_overrides.get(num) or {}).get("text")
        ]
        if missing:
            print(
                f"  [Render-only] {len(missing)} bubble(s) belum ada di cache; "
                "dilewati (0 API)."
            )
        pending_chunks = []
    else:
        # Cached bubbles never leave this process: only send what is missing.
        # A cached SKIP is a final cached answer (retries happen while that
        # API answer is first received, not on every rerender).
        pending_chunks = [
            [
                (num, crop) for num, crop in chunk
                if num not in combined_translations
                and not (editor_overrides.get(num) or {}).get("text")
            ]
            for chunk in crop_chunks
        ]
        pending_chunks = [chunk for chunk in pending_chunks if chunk]

    if not pending_chunks:
        if render_only:
            print("  [Render-only] Render dari cache (0 API calls).")
        else:
            print("  [Cache] Every bubble is already translated; rendering only (0 API calls).")

    skip_budget = getattr(config, "MAX_SKIP_RETRIES_PER_PAGE", 4)
    quota_stop_event = threading.Event()

    for chunk_idx, chunk_crops in enumerate(pending_chunks, start=1):
        if config.CANCEL_TRANSLATION:
            return None
        if quota_stop_event.is_set():
            break

        if len(pending_chunks) > 1:
            print(
                f"  [Chunk {chunk_idx}/{len(pending_chunks)}] Processing bubbles "
                f"{chunk_crops[0][0]}..{chunk_crops[-1][0]} ({len(chunk_crops)} bubbles)..."
            )

        # The model always sees IDs 1..N for one request. A later chunk would
        # otherwise start at "ID: 11" and the vision model tends to mis-key or
        # skip high IDs. ``global_map`` restores the page-global IDs after the
        # call, so coordinate_map and the translation cache stay unchanged.
        local_crops = [
            (str(local_idx), crop)
            for local_idx, (_global_num, crop) in enumerate(chunk_crops, start=1)
        ]
        global_map = {
            str(local_idx): global_num
            for local_idx, (global_num, _crop) in enumerate(chunk_crops, start=1)
        }

        visual_to_orig = {}
        mosaic_canvas = _build_mosaic(
            local_crops,
            max_height=config.MAX_TINGGI_MOSAIK,
            id_map_out=visual_to_orig,
        )
        if mosaic_canvas is None:
            continue
        local_crops, global_map = _remap_mosaic_crops(
            local_crops, visual_to_orig, global_map
        )

        print(f"  Translating with {provider.provider_name} ({provider.model_name})...")
        try:
            chunk_result = translate_mosaic(
                mosaic_canvas,
                provider=provider,
                target_language=target_language,
                source_language=source_language,
                expected_ids=[num for num, _ in local_crops],
            )
        except QuotaExhaustedError:
            quota_stop_event.set()
            break

        chunk_result, _, _, skip_budget = ensure_chunk_coverage(
            local_crops,
            chunk_result,
            provider,
            target_language,
            skip_budget=skip_budget,
            chunk_label=f"chunk {chunk_idx}/{len(pending_chunks)}",
            source_language=source_language,
            quota_stop_event=quota_stop_event,
        )

        # Back from request-local IDs to page-global IDs.
        if chunk_result:
            chunk_result = {
                global_map[key]: value
                for key, value in chunk_result.items()
                if key in global_map
            }

        if chunk_result:
            combined_translations.update(chunk_result)
            if image_signature:
                translation_cache.remember(
                    image_signature, target_language, page_boxes,
                    combined_translations, source_language,
                )

    if quota_stop_event.is_set():
        print(
            f"  [!] Kuota API habis; {len(combined_translations)}/{total_bubbles} "
            "bubble sudah tersimpan. Hentikan request berikutnya dan jalankan ulang nanti."
        )

    if not combined_translations and not any(
        (v or {}).get("text") for v in editor_overrides.values()
    ):
        if render_only:
            print(
                "  [Render-only] Halaman dilewati: belum ada terjemahan di cache; "
                "output lama dipertahankan (0 API)."
            )
        else:
            print("  [!] Translation failed.")
        return None

    # Checkpoint before rendering: a crash/font change/export retry can reuse
    # this page without paying for the translation again.
    if image_signature and not render_only:
        translation_cache.remember(
            image_signature, target_language, page_boxes, combined_translations,
            source_language,
        )

    if config.MANUAL_TRANSLATION_OVERRIDE:
        combined_translations.update(config.MANUAL_TRANSLATION_OVERRIDE)
    editor_layouts = {}
    if editor_overrides:
        combined_translations, editor_layouts = editor_store.apply_overrides(
            combined_translations, editor_overrides
        )

    render_coordinate_map, render_translations, unit_hint_overrides = (
        _prepare_smart_balloon_render(
            coordinate_map, combined_translations, hint_map, mode_map, kind_map,
            protected_ids=editor_layouts.keys() if editor_layouts else None,
        )
    )

    # Detection is finished for this page: hand the GPU over to LaMa.
    _release_detector(yolo_model)
    _reset_inpaint_cache_stats()

    _composite_translations(
        main_image_pil, main_draw, render_coordinate_map, render_translations,
        img_width, img_height, target_language, shape_masks=shape_masks,
        box_modes=mode_map, text_hints=hint_map, box_kinds=kind_map,
        unit_hint_overrides=unit_hint_overrides,
        layout_overrides=editor_layouts,
    )
    _print_inpaint_cache_summary()

    output_path = _make_output_path(image_path, target_language)
    _save_output_page(main_image_pil, output_path, source_path=image_path)
    return output_path


def _box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / float(max(1, union))


def _box_containment(inner, outer):
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    return inter / float(max(1, (inner[2] - inner[0]) * (inner[3] - inner[1])))


def _detect_dark_text_boxes(img, yolo_model):
    """Catch white-on-black narration boxes the bubble model misses.

    The detector is trained mostly on white speech bubbles, so black caption
    strips never reach the translation prompt. Inverting the page turns them
    into bright boxes with dark lettering, which the model does pick up; the
    ``looks_like_dark_text_box`` gate then keeps only crops that really are
    dark lettering boxes (dark artwork and white bubbles are rejected).
    """
    if not getattr(config, "DARK_TEXT_DETECT", True):
        return []
    # The unit assembly already ran the inverted pass on this very page (and
    # unloaded the model straight after).  In a batch the detector must stay
    # gone until every page has been detected, so do not reload it here.
    if getattr(yolo_model, "dark_pass_done", False):
        return []

    height, width = img.shape[:2]
    inverted = cv2.bitwise_not(img)
    with yolo_lock:
        results = yolo_model.predict(source=inverted, conf=0.10, iou=0.65, verbose=False)

    found = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 - x1 < 24 or y2 - y1 < 24:
            continue
        area_ratio = (x2 - x1) * (y2 - y1) / float(max(1, width * height))
        if area_ratio > 0.12:
            continue
        if not looks_like_dark_text_box(img[y1:y2, x1:x2]):
            continue
        found.append([x1, y1, x2, y2])
    return found


def _merge_dark_text_boxes(boxes, dark_boxes):
    """Add dark caption boxes, letting a bigger one replace partial overlaps.

    YOLO sometimes detects only a slice of a narration box (e.g. the last two
    lines). When the inverted pass finds the whole box, the slice is dropped so
    all the lettering is erased and translated together.
    """
    merged = [list(map(int, b)) for b in boxes]
    for dark in dark_boxes:
        if any(_box_iou(dark, kept) > 0.60 for kept in merged):
            continue
        merged = [kept for kept in merged if _box_containment(kept, dark) < 0.70]
        merged.append(list(map(int, dark)))
    return sorted(merged, key=lambda b: (b[1], b[0]))


def _build_page_entry(img_path, p_idx, yolo_model, sfx_name=None):
    """Detect bubbles and cut crops for one page.

    Raises on unreadable/corrupt pages so the batch loop can isolate the
    failure (Chisa logs 'Failed on page N' and keeps going).
    """
    img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("unreadable image")

    img_height, img_width = img.shape[:2]
    main_image_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    filtered_boxes, shape_masks, modes, hints, kinds = _detect_page_units(
        img, yolo_model, sfx_name or img_path
    )
    mode_map = {tuple(int(v) for v in b): m for b, m in zip(filtered_boxes, modes)}
    hint_map = _hints_by_box(filtered_boxes, hints)
    kind_map = {tuple(int(v) for v in b): k for b, k in zip(filtered_boxes, kinds)}

    page_entry = {
        'path': img_path,
        'img': img,
        'pil': main_image_pil,
        'draw': ImageDraw.Draw(main_image_pil),
        'img_width': img_width,
        'img_height': img_height,
        'boxes': filtered_boxes,
        'shape_masks': shape_masks,
        'box_modes': mode_map,
        'text_hints': hint_map,
        'box_kinds': kind_map,
        'signature': translation_cache.image_signature(img),
        'translations': {},
        'already_done': False,
        'failed': False,
    }

    page_crops = []
    global_crops = []
    crop_pads = pad_crop_dari_teks(
        [
            {
                "box": [int(v) for v in b],
                "hints": [list(h) for h in hint_map.get(tuple(int(v) for v in b), [])],
            }
            for b in filtered_boxes
        ],
        config.PAD_X_RATIO,
        config.PAD_Y_RATIO,
        min_pad=config.MIN_PAD,
    )
    for b_idx, (x1, y1, x2, y2) in enumerate(filtered_boxes, start=1):
        box_w = max(1, x2 - x1)
        box_h = max(1, y2 - y1)

        if b_idx - 1 < len(crop_pads):
            pad_x, pad_y = crop_pads[b_idx - 1]
        else:
            pad_x = max(config.MIN_PAD, int(box_w * config.PAD_X_RATIO))
            pad_y = max(config.MIN_PAD, int(box_h * config.PAD_Y_RATIO))

        unit_hints = hint_map.get(tuple(int(v) for v in (x1, y1, x2, y2)), [])
        crop_dari_teks = bool(unit_hints)
        if crop_dari_teks:
            crop_x1, crop_y1, crop_x2, crop_y2 = kotak_crop_dari_hints(
                unit_hints, img_width, img_height
            )
        else:
            crop_x1, crop_y1, crop_x2, crop_y2 = buat_crop_lega_tapi_tidak_nyamber(
                [x1, y1, x2, y2], filtered_boxes, img_width, img_height, pad_x, pad_y
            )

        crop = img[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        if crop.size == 0:
            continue

        if not crop_dari_teks:
            crop = mask_luar_box_utama(crop, crop_x1, crop_y1, x1, y1, x2, y2)
        crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        if config.SKALA_POTONGAN_MOSAIK != 1:
            new_size = (
                max(1, int(crop_pil.width * config.SKALA_POTONGAN_MOSAIK)),
                max(1, int(crop_pil.height * config.SKALA_POTONGAN_MOSAIK)),
            )
            crop_pil = crop_pil.resize(new_size, Image.Resampling.LANCZOS)

        global_id = f"{p_idx}_{b_idx}"
        global_crops.append((global_id, crop_pil, p_idx, b_idx, (x1, y1, x2, y2)))
        page_crops.append((str(b_idx), crop_pil, (x1, y1, x2, y2)))

    page_entry['page_crops'] = page_crops
    return page_entry, global_crops


def _batch_report_path(input_path, target_language):
    if os.path.isdir(input_path):
        base_dir = input_path
    else:
        base_dir = os.path.dirname(os.path.abspath(input_path))
    return os.path.join(
        base_dir, _get_lang_code(target_language).upper(),
        "keryx_failed_pages.txt",
    )


def _write_batch_page_report(input_path, target_language, outcomes):
    """Write failed/skipped page details beside the translated output."""
    try:
        report_path = _batch_report_path(input_path, target_language)
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        failed = [o for o in outcomes if o.get("status") == "failed"]
        skipped = [o for o in outcomes if o.get("status") == "skipped"]
        total = len(outcomes)
        success = sum(1 for o in outcomes if o.get("status") == "success")
        lines = [
            "Keryx - laporan halaman batch",
            f"Sumber: {input_path}",
            f"Total: {total} | Berhasil: {success} | "
            f"Gagal: {len(failed)} | Dilewati: {len(skipped)}",
            "",
        ]
        if failed:
            lines.append(f"== GAGAL ({len(failed)}) ==")
            for item in failed:
                name = os.path.basename(str(item.get("path") or ""))
                lines.append(
                    f"#{item.get('page_no', '?')} {name}: "
                    f"{item.get('reason') or 'gagal'}"
                )
            lines.append("")
        if skipped:
            lines.append(f"== DILEWATI ({len(skipped)}) ==")
            for item in skipped:
                name = os.path.basename(str(item.get("path") or ""))
                lines.append(
                    f"#{item.get('page_no', '?')} {name}: "
                    f"{item.get('reason') or 'dilewati'}"
                )
            lines.append("")
        with open(report_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
        print(f"  [i] Laporan halaman: {report_path}")
    except Exception as exc:
        print(f"  [i] Gagal menulis laporan halaman: {exc}")


def _print_batch_outcome_summary(label, input_path, target_language, outcomes):
    outcomes = list(outcomes or [])
    total = len(outcomes)
    success = sum(1 for o in outcomes if o.get("status") == "success")
    failed = [o for o in outcomes if o.get("status") == "failed"]
    skipped = [o for o in outcomes if o.get("status") == "skipped"]
    print(
        f"\n[{label}] Completed! Success: {success}, Failed: {len(failed)}, "
        f"Skipped: {len(skipped)}, Total: {total}"
    )

    def _reason_counts(items):
        counts = {}
        for item in items:
            reason = item.get("reason") or "tanpa keterangan"
            counts[reason] = counts.get(reason, 0) + 1
        return sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))

    def _print_entries(items, tag, noun):
        for item in items[:20]:
            name = os.path.basename(str(item.get("path") or ""))
            print(
                f"      {tag} Halaman {item.get('page_no', '?')} {name}: "
                f"{item.get('reason') or noun}"
            )
        if len(items) > 20:
            print(
                f"      [i] ... dan {len(items) - 20} halaman {noun} lainnya "
                "(lihat laporan)."
            )

    if failed:
        detail = ", ".join(
            f"{count}x {reason}" for reason, count in _reason_counts(failed)
        )
        print(f"  [!] Gagal ({len(failed)}): {detail}")
        _print_entries(failed, "[!]", "gagal")
    if skipped:
        detail = ", ".join(
            f"{count}x {reason}" for reason, count in _reason_counts(skipped)
        )
        print(f"  [i] Dilewati ({len(skipped)}): {detail}")
        _print_entries(skipped, "[i]", "dilewati")
    if failed or skipped:
        _write_batch_page_report(input_path, target_language, outcomes)
    else:
        try:
            report_path = _batch_report_path(input_path, target_language)
            if os.path.isfile(report_path):
                os.remove(report_path)
        except Exception:
            pass


def _process_image_batch_with_outcomes(image_paths, yolo_model, provider,
                                       target_language="Indonesian",
                                       source_language="English", sfx_names=None,
                                       render_only=False, output_paths=None,
                                       skip_indices=None, on_page_done=None):
    try:
        return _process_image_batch_impl(
            image_paths, yolo_model, provider, target_language, source_language,
            sfx_names=sfx_names, render_only=render_only,
            output_paths=output_paths, skip_indices=skip_indices,
            on_page_done=on_page_done,
        )
    finally:
        _cleanup_processing_models(yolo_model)


def process_image_batch(image_paths, yolo_model, provider, target_language="Indonesian",
                        source_language="English", sfx_names=None, render_only=False):
    results, _outcomes = _process_image_batch_with_outcomes(
        image_paths, yolo_model, provider, target_language, source_language,
        sfx_names=sfx_names, render_only=render_only,
    )
    return results


def _estimate_page_memory_mb(path):
    """Rough peak RAM for one page held between detect and render (numpy+PIL)."""
    width, height = _read_image_size(path)
    if width <= 0 or height <= 0:
        return 8.0
    return max(2.0, (width * height * 6.0) / (1024.0 * 1024.0))


def _plan_batch_waves(image_paths):
    """Split ``image_paths`` into memory-bounded waves.

    ``BATCH_CHUNK_PAGES == 0`` disables auto-chunk (single wave).  A wave also
    never exceeds a soft RAM budget of ~1 GB so tall webtoon pages do not
    blow up memory even when the page count is still under the limit.
    """
    chunk_pages = int(getattr(config, "BATCH_CHUNK_PAGES", 50) or 0)
    if chunk_pages <= 0:
        return [(0, list(image_paths))]

    waves = []
    start = 0
    current = []
    current_mb = 0.0
    for idx, path in enumerate(image_paths):
        page_mb = _estimate_page_memory_mb(path)
        if current and (
            len(current) >= chunk_pages
            or current_mb + page_mb > _BATCH_WAVE_MEMORY_MB
        ):
            waves.append((start, current))
            start = idx
            current = []
            current_mb = 0.0
        current.append(path)
        current_mb += page_mb
    if current:
        waves.append((start, current))
    return waves


def _process_image_batch_impl(image_paths, yolo_model, provider,
                              target_language="Indonesian", source_language="English",
                              sfx_names=None, render_only=False, output_paths=None,
                              skip_indices=None, on_page_done=None):
    """
    Translates a list of image paths using Multi-Page Mosaic Batching.
    Stitches speech bubbles from multiple pages into combined mosaic requests (max 20 bubbles/request).
    Dramatically reduces API calls by 70-80% and eliminates rate limit errors!

    Large batches are processed in auto-chunk waves (detect -> translate ->
    render -> write, then release the wave's pages) so 500 pages fit in RAM.
    """
    if not image_paths:
        return [], []

    total_images = len(image_paths)
    t_start = time.time()
    print(f"\n[Multi-Page Batch] Processing {total_images} pages with Multi-Page Mosaic Batching...")

    waves = _plan_batch_waves(image_paths)
    if len(waves) > 1:
        sizes = ", ".join(str(len(wave)) for _start, wave in waves)
        print(
            f"[Multi-Page Batch] Auto-chunk aktif: {total_images} halaman -> "
            f"{len(waves)} gelombang ({sizes}). Batas: "
            f"{int(getattr(config, 'BATCH_CHUNK_PAGES', 50) or 0)} halaman / "
            f"~{int(_BATCH_WAVE_MEMORY_MB)} MB RAM per gelombang."
        )

    final_output_paths = [None] * total_images
    outcomes = [None] * total_images
    global_stop_reason = ""
    for wave_no, (start_idx, wave_paths) in enumerate(waves, start=1):
        if config.CANCEL_TRANSLATION:
            global_stop_reason = "cancelled"
            break
        if len(waves) > 1:
            print(
                f"\n[Wave {wave_no}/{len(waves)}] Halaman "
                f"{start_idx + 1}-{start_idx + len(wave_paths)} "
                f"({len(wave_paths)} halaman)..."
            )
        wave_results, stop_batch, wave_outcomes, stop_reason = (
            _process_image_batch_chunk(
                wave_paths, yolo_model, provider,
                target_language=target_language,
                source_language=source_language,
                sfx_names=sfx_names,
                page_offset=start_idx,
                total_images=total_images,
                render_only=render_only,
                output_paths=output_paths,
                skip_indices=skip_indices,
                on_page_done=on_page_done,
            )
        )
        final_output_paths[start_idx:start_idx + len(wave_paths)] = wave_results
        outcomes[start_idx:start_idx + len(wave_paths)] = wave_outcomes
        try:
            detect_cache.prune()
        except Exception:
            pass
        if stop_batch:
            global_stop_reason = stop_reason or "cancelled"
            break
        if len(waves) > 1:
            try:
                import gc
                gc.collect()
            except Exception:
                pass

    for idx, outcome in enumerate(outcomes):
        if outcome is not None:
            continue
        if global_stop_reason == "quota":
            reason = "kuota API habis"
        elif global_stop_reason == "cancelled":
            reason = "dibatalkan"
        else:
            reason = "tidak diproses"
        outcomes[idx] = {
            "status": "skipped",
            "reason": reason,
            "path": image_paths[idx],
            "page_no": idx + 1,
        }

    done = sum(1 for path in final_output_paths if path)
    elapsed = time.time() - t_start
    print(
        f"[Multi-Page Batch] Finished: {done}/{total_images} pages rendered in "
        f"{api_pool_state.format_duration(elapsed)} "
        f"({api_pool_state.format_duration(elapsed / max(1, total_images))}/page)."
    )
    return final_output_paths, outcomes


def _process_image_batch_chunk(image_paths, yolo_model, provider,
                               target_language="Indonesian", source_language="English",
                               sfx_names=None, page_offset=0, total_images=None,
                               render_only=False, output_paths=None,
                               skip_indices=None, on_page_done=None):
    """Run detect -> translate -> render for one wave of pages.

    Returns ``(results, stop_batch, outcomes, stop_reason)`` where ``results``
    is aligned with ``image_paths`` and each outcome records whether that page
    succeeded, failed, or was skipped (with a reason).
    """
    if not image_paths:
        return [], False, [], ""
    if total_images is None:
        total_images = page_offset + len(image_paths)
    chunk_size = len(image_paths)
    final_output_paths = [None] * chunk_size
    outcomes = [None] * chunk_size

    page_data = []
    untranslated_crops = []
    reused_total = 0
    quota_stop_event = threading.Event()
    cancelled = False

    webtoon_groups = {}
    temp_root = None
    notified_final = set()

    def _notify_page(local_idx, status, out_path=None, reason=""):
        if on_page_done is None or local_idx is None:
            return
        idx = int(local_idx)
        if not (0 <= idx < chunk_size):
            return
        if status in ("rendered", "failed", "skipped") and idx in notified_final:
            return
        try:
            on_page_done(page_offset + idx, status, out_path, reason)
        except Exception:
            pass
        if status in ("rendered", "failed", "skipped"):
            notified_final.add(idx)

    def _mark_outcome(local_idx, status, reason=""):
        if local_idx is None:
            return
        idx = int(local_idx)
        if 0 <= idx < chunk_size:
            outcomes[idx] = {
                "status": status,
                "reason": str(reason or ""),
                "path": image_paths[idx],
                "page_no": page_offset + idx + 1,
            }
        if status in ("failed", "skipped"):
            _notify_page(idx, status, None, reason)

    def _mark_group_failure(group_local_idx, status, reason=""):
        group = webtoon_groups.get(group_local_idx)
        if group is not None:
            group["failed"] = True
            group["skip_ok"] = False
        _mark_outcome(group_local_idx, status, reason)

    def _ensure_temp_root():
        nonlocal temp_root
        if temp_root is None:
            base = os.path.join(
                str(getattr(config, "DATA_DIR", ".") or "."), "keryx_cache"
            )
            try:
                os.makedirs(base, exist_ok=True)
            except Exception:
                pass
            temp_root = os.path.join(
                base, f"webtoon_batch_{uuid.uuid4().hex[:8]}"
            )
            os.makedirs(temp_root, exist_ok=True)
        return temp_root

    def _prepare_translations(page_entry, p_idx, display_no):
        """Reuse cached translations and queue missing bubbles for the API."""
        nonlocal reused_total
        cached_translations = {}
        page_signature = page_entry.get('signature')
        if page_signature:
            cached_translations = translation_cache.lookup(
                page_signature, target_language, page_entry['boxes'],
                source_language,
            )
        editor_overrides = {}
        if page_signature:
            editor_overrides = editor_store.get_page_overrides(
                page_signature, target_language, page_entry['boxes'],
                source_language,
            )
        page_entry['editor_overrides'] = editor_overrides
        expected_ids = [
            bubble_id for bubble_id, _crop, _box in page_entry['page_crops']
        ]
        available_ids = set(cached_translations)
        available_ids.update(
            key for key, ov in editor_overrides.items()
            if (ov or {}).get("text")
        )
        all_cached = (
            all(bubble_id in available_ids for bubble_id in expected_ids)
            and not editor_overrides
        )

        if render_only:
            if cached_translations:
                page_entry['translations'].update(cached_translations)
                reused_total += len(cached_translations)
                print(
                    f"  [Cache] Reused {len(cached_translations)}/"
                    f"{len(page_entry['boxes'])} cached result(s) (0 API)."
                )
            missing = [
                bubble_id for bubble_id in expected_ids
                if bubble_id not in available_ids
            ]
            if missing:
                print(
                    f"  [Render-only] {len(missing)} bubble(s) belum ada di cache "
                    f"untuk halaman {display_no}; dilewati (0 API)."
                )
            return cached_translations, expected_ids, all_cached

        if cached_translations:
            page_entry['translations'].update(cached_translations)
            reused_total += len(cached_translations)
            print(
                f"  [Cache] Reused {len(cached_translations)}/"
                f"{len(page_entry['boxes'])} translation(s); "
                f"{len(page_entry['boxes']) - len(cached_translations)} "
                "bubble(s) still need the API."
            )
        for b_idx, crop_pil, box in page_entry['page_crops']:
            if b_idx in available_ids:
                continue
            untranslated_crops.append((f"{p_idx}_{b_idx}", crop_pil, p_idx, b_idx, box))
        return cached_translations, expected_ids, all_cached

    try:
        for local_idx, img_path in enumerate(image_paths):
            if config.CANCEL_TRANSLATION:
                cancelled = True
                break

            display_no = page_offset + local_idx + 1
            global_idx = page_offset + local_idx
            expected_output = _resolve_batch_output_path(
                img_path, target_language, output_paths
            )
            if skip_indices and global_idx in skip_indices:
                # Workspace validation already proved this page is complete
                # and unchanged; skip detection/translation/render entirely.
                # Manual editor edits newer than the output still force a
                # rerender (render-only, 0 API).
                if os.path.exists(expected_output) and not _editor_render_pending(
                    img_path, target_language, source_language, expected_output
                ):
                    final_output_paths[local_idx] = expected_output
                    continue
            output_exists = os.path.exists(expected_output)
            sfx_name = (sfx_names or {}).get(img_path) or img_path

            # A Debug-Filter "restore" after the last render must force this page
            # through detection/render again; otherwise the old output (still
            # containing the SFX/text) is treated as "already translated" and the
            # restored box is never cleaned.  Comparing timestamps keeps normal
            # skips working once the page has been rendered after the restore.
            force_restore_rerender = False
            if output_exists:
                try:
                    # Crop yang dihapus manual (bukan lewat panel) harus punya
                    # kekuatan yang sama dengan tombol PULIHKAN: pulihkan box dan
                    # tulis timestamp, supaya skip "sudah diterjemahkan" di bawah
                    # tidak bisa menutupi teks yang baru dipulihkan.
                    if _sfx_filter_active():
                        sfx_exclude.promote_missing_crops(sfx_name)
                    restored_at = sfx_exclude.latest_restore_time(sfx_name)
                    force_restore_rerender = restored_at > os.path.getmtime(expected_output)
                except Exception:
                    force_restore_rerender = False

            if (
                output_exists
                and not force_restore_rerender
                and not render_only
                and str(source_language).lower() == "english"
                and not translation_cache.is_enabled()
            ):
                print(f"  [Detect {display_no}/{total_images}] Skipping {os.path.basename(img_path)} (already translated).")
                final_output_paths[local_idx] = expected_output
                _notify_page(local_idx, "rendered", expected_output)
                continue

            # --- Webtoon / tall strip: cut into segments and process each ---
            width, height = _read_image_size(img_path)
            if _is_webtoon_size(width, height):
                img = cv2.imdecode(
                    np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if img is not None:
                    work_dir = os.path.join(_ensure_temp_root(), f"p{local_idx:05d}")
                    parts = _write_webtoon_parts(img_path, img, work_dir, sfx_name)
                    del img
                    if len(parts) > 1:
                        if output_exists:
                            try:
                                # Crop segmen yang dihapus manual harus
                                # dipulihkan SEBELUM keputusan skip di bawah.
                                # Tanpa ini restore baru berlaku pada run
                                # berikutnya (timestamp ditulis setelah cek).
                                if _sfx_filter_active():
                                    for part in parts:
                                        sfx_exclude.promote_missing_crops(
                                            part['sfx_name']
                                        )
                                restored_at = _latest_restore_time_for_sfx(sfx_name)
                                force_restore_rerender = (
                                    force_restore_rerender
                                    or restored_at > os.path.getmtime(expected_output)
                                )
                            except Exception:
                                pass
                        group = {
                            'source_path': img_path,
                            'output_path': expected_output,
                            'output_exists': output_exists,
                            'force_restore': force_restore_rerender,
                            'segments': [],
                            'size': (width, height),
                            'skip_ok': bool(
                                output_exists
                                and not force_restore_rerender
                                and not render_only
                            ),
                            'failed': False,
                        }
                        webtoon_groups[local_idx] = group
                        print(
                            f"  [Webtoon {display_no}/{total_images}] "
                            f"{os.path.basename(img_path)}: rasio "
                            f"{height / max(1, width):.1f} -> {len(parts)} segmen."
                        )
                        for seg_idx, part in enumerate(parts, start=1):
                            if config.CANCEL_TRANSLATION:
                                cancelled = True
                                break
                            entry_idx = len(page_data)
                            seg_label = (
                                f"{os.path.basename(img_path)} "
                                f"[{seg_idx}/{len(parts)}]"
                            )
                            print(
                                f"  [Detect {display_no}/{total_images}] {seg_label}"
                            )
                            try:
                                page_entry, _page_crops = _build_page_entry(
                                    part['path'], entry_idx, yolo_model,
                                    sfx_name=part['sfx_name'],
                                )
                            except Exception as exc:
                                print(
                                    f"  [!] Halaman {display_no} segmen "
                                    f"{seg_idx} dilewati: {exc}"
                                )
                                _mark_group_failure(
                                    local_idx, "failed",
                                    f"deteksi segmen {seg_idx} gagal: {exc}",
                                )
                                continue

                            print(
                                f"  [Detect {display_no}/{total_images}] "
                                f"{len(page_entry['boxes'])} speech bubbles found "
                                f"(segmen {seg_idx}/{len(parts)})."
                            )
                            _cached, _expected, all_cached = _prepare_translations(
                                page_entry, entry_idx, display_no
                            )
                            if not all_cached:
                                group['skip_ok'] = False

                            page_entry['webtoon_group'] = local_idx
                            page_entry['segment_index'] = seg_idx
                            page_entry['segment_count'] = len(parts)
                            page_entry['render_png_path'] = os.path.join(
                                _ensure_temp_root(),
                                f"render_{local_idx:05d}_{seg_idx:02d}.png",
                            )
                            page_entry['source_local_idx'] = local_idx
                            page_entry['display_label'] = seg_label
                            group['segments'].append(entry_idx)
                            page_data.append(page_entry)

                        if not group['segments']:
                            if outcomes[local_idx] is None:
                                _mark_group_failure(
                                    local_idx, "failed",
                                    "semua segmen webtoon gagal dideteksi",
                                )
                            else:
                                group['failed'] = True
                                group['skip_ok'] = False
                        if group['skip_ok'] and not group['failed']:
                            print(
                                f"  [Detect {display_no}/{total_images}] "
                                "Skipping output; all bubble translations are cached."
                            )
                            final_output_paths[local_idx] = expected_output
                            _notify_page(local_idx, "rendered", expected_output)
                        continue

            print(f"  [Detect {display_no}/{total_images}] {os.path.basename(img_path)}")
            try:
                page_entry, _page_crops = _build_page_entry(
                    img_path, len(page_data), yolo_model,
                    sfx_name=sfx_name,
                )
            except Exception as exc:
                print(f"  [!] Page {display_no} skipped due to error: {exc}")
                _mark_outcome(
                    local_idx, "failed",
                    str(exc) or "gagal membaca/mendeteksi halaman",
                )
                page_data.append({
                    'path': img_path,
                    'already_done': False,
                    'failed': True,
                    'source_local_idx': local_idx,
                })
                continue

            print(
                f"  [Detect {display_no}/{total_images}] {len(page_entry['boxes'])} speech bubbles found."
            )

            p_idx = len(page_data)
            _cached, _expected, all_cached = _prepare_translations(
                page_entry, p_idx, display_no
            )
            if output_exists and not force_restore_rerender and all_cached and not render_only:
                print(
                    f"  [Detect {display_no}/{total_images}] Skipping output; "
                    "all bubble translations are cached."
                )
                final_output_paths[local_idx] = expected_output
                _notify_page(local_idx, "rendered", expected_output)
                continue

            page_entry['source_local_idx'] = local_idx
            page_entry['display_label'] = os.path.basename(img_path)
            page_data.append(page_entry)

        total_untranslated = len(untranslated_crops)
        print(
            f"[Multi-Page Batch] {total_untranslated} bubble(s) need translation, "
            f"{reused_total} reused from cache across {total_images} pages."
        )
        if render_only:
            print("[Render-only] Render dari cache (0 API calls).")
        elif total_untranslated == 0:
            print("[Multi-Page Batch] Rendering from cached translations (0 API calls).")

        if total_untranslated > 0 and not cancelled:
            max_per_batch = getattr(config, "max_bubbles_per_request", 20)
            crop_chunks = split_crops_by_height(
                untranslated_crops,
                max_items=max_per_batch,
                max_height=config.MAX_TINGGI_MOSAIK,
            )

            total_chunks = len(crop_chunks)
            print(
                f"[Multi-Page Batch] Stitching into {total_chunks} mosaic requests "
                f"(max {max_per_batch} bubbles/request, native crop resolution)..."
            )

            skip_budget = getattr(config, "MAX_SKIP_RETRIES_PER_PAGE", 4)

            # === Chisa-parity: translate up to N mosaic requests concurrently ===
            workers = getattr(config, "parallel_workers", 4)
            try:
                workers = int(workers)
            except (TypeError, ValueError):
                workers = 4
            workers = max(1, min(workers, total_chunks))

            print_lock = threading.Lock()
            progress = {"done": 0}

            def _process_chunk(chunk_idx, chunk_items):
                if quota_stop_event.is_set() or config.CANCEL_TRANSLATION:
                    return
                local_crops_for_mosaic = []
                id_mapping = {}

                for local_idx, (global_id, crop_pil, p_idx, b_idx, box) in enumerate(chunk_items, start=1):
                    local_id_str = str(local_idx)
                    local_crops_for_mosaic.append((local_id_str, crop_pil))
                    id_mapping[local_id_str] = (p_idx, b_idx)

                visual_to_orig = {}
                mosaic_canvas = _build_mosaic(
                    local_crops_for_mosaic,
                    max_height=config.MAX_TINGGI_MOSAIK,
                    id_map_out=visual_to_orig,
                )
                if mosaic_canvas is None:
                    return
                local_crops_for_mosaic, id_mapping = _remap_mosaic_crops(
                    local_crops_for_mosaic, visual_to_orig, id_mapping
                )

                with print_lock:
                    print(
                        f"  [Request {chunk_idx}/{total_chunks}] Translating "
                        f"{len(local_crops_for_mosaic)} bubbles with {provider.provider_name}..."
                    )

                try:
                    chunk_result = translate_mosaic(
                        mosaic_canvas,
                        provider=provider,
                        target_language=target_language,
                        source_language=source_language,
                        expected_ids=[local_id for local_id, _ in local_crops_for_mosaic],
                    )
                except QuotaExhaustedError:
                    quota_stop_event.set()
                    return

                chunk_result, _, _, _ = ensure_chunk_coverage(
                    local_crops_for_mosaic,
                    chunk_result,
                    provider,
                    target_language,
                    skip_budget=skip_budget,
                    chunk_label=f"request {chunk_idx}/{total_chunks}",
                    source_language=source_language,
                    quota_stop_event=quota_stop_event,
                )

                with print_lock:
                    if chunk_result:
                        changed_pages = set()
                        for local_id, text in chunk_result.items():
                            if local_id in id_mapping:
                                p_idx, b_idx = id_mapping[local_id]
                                page_data[p_idx]['translations'][str(b_idx)] = text
                                changed_pages.add(p_idx)
                        for p_idx in changed_pages:
                            page = page_data[p_idx]
                            if page.get('signature'):
                                translation_cache.remember(
                                    page['signature'], target_language,
                                    page['boxes'], page['translations'], source_language,
                                )
                    progress["done"] += 1
                    filled = sum(
                        1 for pid in (chunk_result or {}) if pid in id_mapping
                    )
                    print(
                        f"  [Progress {progress['done']}/{total_chunks}] request {chunk_idx} "
                        f"done ({filled}/{len(chunk_items)} bubbles)."
                    )

            if workers == 1 or total_chunks == 1:
                for chunk_idx, chunk_items in enumerate(crop_chunks, start=1):
                    if config.CANCEL_TRANSLATION or quota_stop_event.is_set():
                        break
                    _process_chunk(chunk_idx, chunk_items)
            else:
                print(
                    f"[Multi-Page Batch] Parallel mode: {workers} workers "
                    f"for {total_chunks} requests (config: parallel_workers)."
                )
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {
                        pool.submit(_process_chunk, chunk_idx, chunk_items): chunk_idx
                        for chunk_idx, chunk_items in enumerate(crop_chunks, start=1)
                    }
                    for fut in concurrent.futures.as_completed(futures):
                        try:
                            fut.result()
                        except Exception as exc:
                            print(f"  [!] Request {futures[fut]} failed: {exc}")

            if quota_stop_event.is_set():
                translated_count = sum(
                    len(page.get("translations", {})) for page in page_data
                )
                total_bubble_count = sum(len(page.get("boxes", [])) for page in page_data)
                print(
                    f"[!] Kuota API habis; {translated_count}/{total_bubble_count} bubble "
                    "tersimpan atau tersedia di cache. Request berikutnya dihentikan; "
                    "jalankan ulang setelah kuota tersedia."
                )

        # Every page has been detected (or served from the detection cache); the
        # render loop below only runs LaMa.  Release the detector first.
        _release_detector(yolo_model)
        _reset_inpaint_cache_stats()

        for p_idx, page in enumerate(page_data):
            if page.get('failed'):
                continue
            source_local_idx = page.get('source_local_idx', p_idx)
            display_no = page_offset + source_local_idx + 1
            group_idx = page.get('webtoon_group')
            group = webtoon_groups.get(group_idx) if group_idx is not None else None
            if group is not None and group.get('skip_ok'):
                continue

            main_image_pil = page['pil']
            main_draw = page['draw']
            img_width = page['img_width']
            img_height = page['img_height']
            translations = page['translations']
            coordinate_map = {key: box for key, _crop, box in page['page_crops']}

            page_signature = page.get('signature')
            if page_signature and translations and not render_only:
                translation_cache.remember(
                    page_signature, target_language, page['boxes'], translations,
                    source_language,
                )

            if config.MANUAL_TRANSLATION_OVERRIDE:
                translations.update(config.MANUAL_TRANSLATION_OVERRIDE)
            editor_overrides = page.get('editor_overrides') or {}
            editor_layouts = {}
            if editor_overrides:
                translations, editor_layouts = editor_store.apply_overrides(
                    translations, editor_overrides
                )

            # Kuota habis / dibatalkan di tengah jalan: halaman yang sudah
            # dideteksi tetapi belum mendapat satu pun terjemahan tidak boleh
            # disimpan sebagai hasil jadi.  Gambar asli tanpa teks akan
            # dianggap "selesai" pada run berikutnya -- dan untuk sumber
            # English tanpa cache terjemahan malah di-skip permanen.
            # Halaman tanpa kotak (kosong / semua SFX) tetap disimpan.
            if page.get('boxes') and not any(
                _usable_translation(v) for v in translations.values()
            ):
                if render_only:
                    print(
                        f"  [Render-only] Render page {display_no} dilewati: "
                        "belum ada terjemahan di cache; output lama dipertahankan (0 API)."
                    )
                else:
                    print(
                        f"  [!] Render page {display_no} ditunda: belum ada "
                        "terjemahan (kuota habis / dibatalkan); output tidak ditulis."
                    )
                if render_only:
                    skip_reason = "belum ada terjemahan di cache (render-only)"
                elif quota_stop_event.is_set():
                    skip_reason = "kuota API habis"
                elif cancelled or config.CANCEL_TRANSLATION:
                    skip_reason = "dibatalkan"
                else:
                    skip_reason = "terjemahan tidak tersedia"
                if group is not None:
                    _mark_group_failure(group_idx, "skipped", skip_reason)
                else:
                    _mark_outcome(source_local_idx, "skipped", skip_reason)
                continue

            label = page.get('display_label') or os.path.basename(page['path'])
            print(
                f"  [Render {display_no}/{total_images}] {label} "
                f"({len(translations)} bubbles)..."
            )
            _notify_page(source_local_idx, "rendering")
            try:
                render_coordinate_map, render_translations, unit_hint_overrides = (
                    _prepare_smart_balloon_render(
                        coordinate_map, translations,
                        page.get('text_hints') or {},
                        page.get('box_modes') or {},
                        page.get('box_kinds') or {},
                        protected_ids=editor_layouts.keys() if editor_layouts else None,
                    )
                )
                _composite_translations(
                    main_image_pil, main_draw, render_coordinate_map,
                    render_translations, img_width, img_height, target_language,
                    shape_masks=page.get('shape_masks'),
                    box_modes=page.get('box_modes'),
                    text_hints=page.get('text_hints'),
                    box_kinds=page.get('box_kinds'),
                    unit_hint_overrides=unit_hint_overrides,
                    layout_overrides=editor_layouts,
                )

                if group is not None:
                    render_path = page.get('render_png_path')
                    if not render_path:
                        raise ValueError("missing segment render path")
                    os.makedirs(os.path.dirname(render_path), exist_ok=True)
                    main_image_pil.save(render_path, format="PNG")
                else:
                    output_path = _resolve_batch_output_path(
                        page['path'], target_language, output_paths
                    )
                    _save_output_page(main_image_pil, output_path, source_path=page['path'])
                    final_output_paths[source_local_idx] = output_path
                    _notify_page(source_local_idx, "rendered", output_path)
            except Exception as exc:
                print(f"  [!] Render page {display_no} failed: {exc}")
                if group is not None:
                    _mark_group_failure(
                        group_idx, "failed", f"render gagal: {exc}"
                    )
                else:
                    _mark_outcome(
                        source_local_idx, "failed", f"render gagal: {exc}"
                    )

        _print_inpaint_cache_summary()

        # Stitch webtoon segments back into one full-height page.
        for local_idx, group in webtoon_groups.items():
            if group.get('skip_ok'):
                final_output_paths[local_idx] = group['output_path']
                _notify_page(local_idx, "rendered", group['output_path'])
                continue
            if group.get('failed'):
                if outcomes[local_idx] is None:
                    _mark_outcome(
                        local_idx, "failed", "render segmen webtoon gagal"
                    )
                continue
            seg_paths = []
            ok = True
            for entry_idx in group.get('segments', []):
                page = page_data[entry_idx]
                render_path = page.get('render_png_path')
                if not render_path or not os.path.exists(render_path):
                    ok = False
                    break
                seg_paths.append(render_path)
            display_no = page_offset + local_idx + 1
            if not ok:
                print(f"  [!] Render page {display_no} failed: webtoon segments incomplete.")
                _mark_outcome(
                    local_idx, "failed", "segmen webtoon tidak lengkap"
                )
                continue
            merged = _merge_webtoon_segment_images(
                seg_paths, group['size'][0], group['size'][1]
            )
            if merged is None:
                print(f"  [!] Render page {display_no} failed: segments could not be merged.")
                _mark_outcome(
                    local_idx, "failed", "segmen webtoon tidak bisa digabung"
                )
                continue
            try:
                output_path = group['output_path']
                _save_output_page(merged, output_path, source_path=group['source_path'])
                final_output_paths[local_idx] = output_path
                _notify_page(local_idx, "rendered", output_path)
                print(
                    f"  [Webtoon] {os.path.basename(group['source_path'])} "
                    f"digabung kembali ({merged.width}x{merged.height})."
                )
            except Exception as exc:
                print(
                    f"  [!] Gagal menyimpan halaman webtoon "
                    f"{os.path.basename(group['source_path'])}: {exc}"
                )
                _mark_outcome(
                    local_idx, "failed", f"gagal menyimpan webtoon: {exc}"
                )
            finally:
                try:
                    merged.close()
                except Exception:
                    pass
    finally:
        if temp_root:
            shutil.rmtree(temp_root, ignore_errors=True)

    if quota_stop_event.is_set():
        stop_reason = "quota"
    elif cancelled or config.CANCEL_TRANSLATION:
        stop_reason = "cancelled"
    else:
        stop_reason = ""
    stop_batch = bool(stop_reason)

    for idx, out_path in enumerate(final_output_paths):
        if out_path and os.path.exists(out_path):
            outcomes[idx] = {
                "status": "success",
                "reason": "",
                "path": image_paths[idx],
                "page_no": page_offset + idx + 1,
            }
            global_idx = page_offset + idx
            if not (skip_indices and global_idx in skip_indices) and idx not in notified_final:
                _notify_page(idx, "rendered", out_path)
        elif outcomes[idx] is None:
            if stop_reason == "quota":
                reason = "kuota API habis"
            elif stop_reason == "cancelled":
                reason = "dibatalkan"
            elif out_path:
                reason = "file output tidak ditemukan"
            else:
                reason = "tidak diproses"
            outcomes[idx] = {
                "status": "failed" if out_path else "skipped",
                "reason": reason,
                "path": image_paths[idx],
                "page_no": page_offset + idx + 1,
            }
    return final_output_paths, stop_batch, outcomes, stop_reason


def _resolve_export_fmt(archive_path):
    """Map config export_format to actual format, resolving 'auto' from input extension."""
    fmt = config.EXPORT_FORMAT
    if fmt == "auto":
        ext = os.path.splitext(archive_path)[1].lower()
        if ext in (".cbz", ".zip"):
            return "cbz"
        if ext in (".cbr", ".rar"):
            return "cbz"
        return "pdf"
    return fmt


def _export_archive(valid_paths, out_path, fmt, arcnames=None):
    """Export translated pages atomically into one CBZ/PDF file.

    Returns True only after the temp file is verified and atomically moved to
    ``out_path``.  On any failure the previous final output is left untouched.
    """
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    tmp_path = os.path.join(
        out_dir,
        f".{os.path.basename(out_path)}.{uuid.uuid4().hex[:8]}.tmp",
    )
    try:
        if fmt == "cbz":
            with zipfile.ZipFile(tmp_path, "w") as zf:
                for idx, img in enumerate(valid_paths):
                    arcname = ""
                    if arcnames and idx < len(arcnames):
                        arcname = str(arcnames[idx] or "")
                    if not arcname:
                        arcname = os.path.basename(img)
                    zf.write(img, arcname)
            with zipfile.ZipFile(tmp_path, "r") as zf:
                if len(zf.infolist()) != len(valid_paths):
                    raise RuntimeError("jumlah halaman CBZ tidak cocok")
                bad_entry = zf.testzip()
                if bad_entry is not None:
                    raise RuntimeError(f"halaman CBZ rusak: {bad_entry}")
            print(f"Exported CBZ: {out_path}")
        elif fmt == "pdf":
            opened = []
            try:
                for img in valid_paths:
                    opened.append(Image.open(img).convert("RGB"))
                if not opened:
                    raise RuntimeError("tidak ada halaman untuk PDF")
                opened[0].save(
                    tmp_path, format="PDF", save_all=True,
                    append_images=opened[1:],
                )
            finally:
                for im in opened:
                    try:
                        im.close()
                    except Exception:
                        pass
            try:
                check = fitz.open(tmp_path)
                try:
                    page_count = len(check)
                finally:
                    check.close()
            except Exception as exc:
                raise RuntimeError(
                    f"PDF hasil ekspor tidak bisa diverifikasi: {exc}"
                ) from exc
            if page_count != len(valid_paths):
                raise RuntimeError("jumlah halaman PDF tidak cocok")
            print(f"Exported PDF: {out_path}")
        else:
            print(f"[!] Unknown export format: {fmt}")
            return False

        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) <= 0:
            raise RuntimeError("file ekspor kosong")
        os.replace(tmp_path, out_path)
        return True
    except Exception as exc:
        print(f"[!] Export {str(fmt).upper()} gagal: {exc}")
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        return False


def _copy_workspace_outputs(ws, input_path, target_language):
    """Copy the workspace language folder into the input's language folder."""
    src_dir = ws.lang_dir()
    if not os.path.isdir(src_dir):
        print("[!] Gagal menyalin output: folder bahasa workspace tidak ada.")
        return False
    file_count = sum(len(files) for _root, _dirs, files in os.walk(src_dir))
    if file_count <= 0:
        print("[!] Gagal menyalin output: tidak ada halaman terjemahan.")
        return False
    dst_dir = os.path.join(
        os.path.dirname(os.path.abspath(input_path)),
        workspace.lang_folder(target_language),
    )
    staging = dst_dir + f".tmp-{uuid.uuid4().hex[:8]}"
    backup = dst_dir + f".old-{uuid.uuid4().hex[:8]}"
    moved_old = False
    try:
        os.makedirs(os.path.dirname(dst_dir), exist_ok=True)
        if os.path.exists(staging):
            shutil.rmtree(staging, ignore_errors=True)
        shutil.copytree(src_dir, staging)
        if os.path.exists(dst_dir):
            if os.path.isdir(dst_dir) and not os.path.islink(dst_dir):
                os.replace(dst_dir, backup)
                moved_old = True
            else:
                os.remove(dst_dir)
        try:
            os.replace(staging, dst_dir)
        except Exception:
            if moved_old and not os.path.exists(dst_dir) and os.path.exists(backup):
                try:
                    os.replace(backup, dst_dir)
                    moved_old = False
                except Exception:
                    pass
            raise
        if moved_old:
            shutil.rmtree(backup, ignore_errors=True)
            moved_old = False
        print(f"Kept PNGs: {dst_dir}")
        return True
    except Exception as exc:
        print(f"[!] Failed to copy output: {exc}")
        return False
    finally:
        if os.path.exists(staging):
            shutil.rmtree(staging, ignore_errors=True)
        if moved_old and os.path.exists(backup) and not os.path.exists(dst_dir):
            try:
                os.replace(backup, dst_dir)
            except Exception:
                pass


def _repair_workspace_sources(ws, input_path, kind):
    """Re-extract only source pages that were missing/changed in the workspace."""
    indices = sorted(getattr(ws, "source_invalid_indices", set()) or ())
    if not indices:
        return True
    print(
        f"[Workspace] Memulihkan {len(indices)} halaman sumber dari input..."
    )
    temp_dir = os.path.join(ws.dir, f".repair-{uuid.uuid4().hex[:8]}.tmp")
    try:
        os.makedirs(temp_dir, exist_ok=True)
        if kind == "pdf":
            extracted = _extract_pdf_pages(input_path, temp_dir)
        else:
            extracted, error = _extract_archive_images(input_path, temp_dir)
            if error:
                print(f"[!] Gagal mengekstrak ulang sumber: {error}")
                return False
        if config.CANCEL_TRANSLATION:
            return False
        temp_abs = os.path.abspath(temp_dir)
        by_rel = {}
        for path in extracted or []:
            try:
                rel = os.path.relpath(os.path.abspath(path), temp_abs)
            except Exception:
                continue
            rel_norm = rel.replace("\\", "/")
            if rel_norm == ".." or rel_norm.startswith("../") or os.path.isabs(rel):
                continue
            by_rel[rel_norm] = path
        manifest_pages = (ws.manifest or {}).get("pages") or []
        for idx in indices:
            if not (0 <= idx < len(manifest_pages)):
                return False
            page = manifest_pages[idx]
            if not isinstance(page, dict):
                return False
            inner_rel = str(page.get("inner_rel") or "").replace("\\", "/")
            extracted_path = by_rel.get(inner_rel)
            if not extracted_path or not os.path.isfile(extracted_path):
                print(
                    f"[!] Halaman sumber {inner_rel} tidak ditemukan saat "
                    "ekstrak ulang."
                )
                return False
            source_target = None
            if 0 <= idx < len(ws.pages):
                source_target = ws.pages[idx].get("source_path")
            if not source_target:
                print(f"[!] Path sumber halaman {idx + 1} tidak valid.")
                return False
            os.makedirs(os.path.dirname(source_target), exist_ok=True)
            if os.path.islink(source_target):
                os.remove(source_target)
            shutil.copy2(extracted_path, source_target)
            if not ws.refresh_source_identity(idx):
                print(
                    f"[!] Gagal memperbarui metadata sumber halaman {idx + 1}."
                )
                return False
        return True
    except Exception as exc:
        print(f"[!] Gagal memulihkan sumber workspace: {exc}")
        return False
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def process_folder(folder_path, yolo_model, provider, target_language="Indonesian",
                  source_language="English", render_only=False):
    """Processes all supported images in a folder using Multi-Page Mosaic Batching."""
    supported = config.SUPPORTED_IMAGE_EXTENSIONS
    files = sorted(
        [f for f in os.listdir(folder_path) if f.lower().endswith(supported)],
        key=natural_sort_key
    )

    if not files:
        print(f"  [!] No supported image files found in: {folder_path}")
        return

    total = len(files)
    print(f"\n[Batch] Found {total} images in folder (Sorted numerically).")
    image_paths = [os.path.join(folder_path, f) for f in files]

    results, outcomes = _process_image_batch_with_outcomes(
        image_paths, yolo_model, provider=provider, target_language=target_language,
        source_language=source_language, render_only=render_only,
    )
    _print_batch_outcome_summary(
        "Batch", folder_path, target_language, outcomes
    )


_ARCHIVE_EXTS = ('.zip', '.cbz', '.rar', '.cbr')


def scan_filter_only(input_path, yolo_model, progress=None):
    """Deteksi saja (tanpa terjemah) untuk mengisi galeri Debug Filter.

    Mendukung file gambar, folder gambar, PDF, dan arsip CBZ/ZIP/CBR/RAR.
    Penamaan halaman disamakan persis dengan jalur Terjemahkan
    (``_scoped_image_name`` untuk PDF/arsip, ``_splitN`` untuk gambar lebar
    tunggal), sehingga cache deteksi dan daftar exclude langsung cocok.

    Returns:
        dict ringkasan ``{"pages", "candidates", "failed", "stems"}``.
    """
    summary = {"pages": 0, "candidates": 0, "failed": 0, "stems": []}
    if not input_path or not os.path.exists(input_path):
        print("  [!] Path tidak ditemukan.")
        return summary

    temp_dir = ""
    split_single = False
    lower = input_path.lower()
    try:
        if os.path.isdir(input_path):
            supported = config.SUPPORTED_IMAGE_EXTENSIONS
            files = sorted(
                [f for f in os.listdir(input_path) if f.lower().endswith(supported)],
                key=natural_sort_key,
            )
            paths = [os.path.join(input_path, f) for f in files]
            sfx_names = {path: path for path in paths}
            split_single = False
        elif lower.endswith(".pdf"):
            temp_dir = os.path.join(
                config.DATA_DIR, "keryx_cache", f"scan_pdf_{uuid.uuid4().hex[:8]}"
            )
            os.makedirs(temp_dir, exist_ok=True)
            print("  [Scan] Mengekstrak halaman PDF...")
            paths = _extract_pdf_pages(input_path, temp_dir)
            sfx_names = {
                path: _scoped_image_name(input_path, temp_dir, path)
                for path in paths
            }
        elif lower.endswith(_ARCHIVE_EXTS):
            temp_dir = os.path.join(
                config.DATA_DIR, "keryx_cache", f"scan_archive_{uuid.uuid4().hex[:8]}"
            )
            os.makedirs(temp_dir, exist_ok=True)
            print("  [Scan] Mengekstrak arsip...")
            paths, error = _extract_archive_images(input_path, temp_dir)
            if error:
                print(f"  [!] Ekstraksi gagal: {error}")
                summary["failed"] += 1
                return summary
            sfx_names = {
                path: _scoped_image_name(input_path, temp_dir, path)
                for path in paths
            }
        elif lower.endswith(config.SUPPORTED_IMAGE_EXTENSIONS):
            paths = [input_path]
            sfx_names = {input_path: input_path}
            split_single = True
        else:
            print("  [!] Format tidak didukung untuk Scan Filter.")
            return summary

        if not paths:
            print("  [!] Tidak ada gambar untuk discan.")
            return summary

        # Simpan daftar nama halaman dokumen ini supaya tombol Terjemahkan bisa
        # menghitung kandidat yang belum dipilah tanpa mengekstrak ulang.
        used_stems = set()
        summary["stems"] = sorted(
            {sfx_exclude.cache_key(name) for name in sfx_names.values()}
        )
        used_stems.update(summary["stems"])
        sfx_exclude.set_scope(input_path, summary["stems"])

        total = len(paths)
        for idx, path in enumerate(paths, start=1):
            if config.CANCEL_TRANSLATION:
                print("  [Scan] Dibatalkan.")
                break
            if progress:
                try:
                    progress(idx, total, path)
                except Exception:
                    pass
            created_parts = []
            try:
                img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError("gambar tidak terbaca")

                targets = []
                if split_single:
                    h, w = img.shape[:2]
                    ratio = (w / float(h)) if h else 1.0
                    if ratio > 1.2:
                        num_splits = max(2, round(ratio / 0.71))
                        split_width = w // num_splits
                        for i in range(num_splits):
                            x_end = w - (i * split_width)
                            x_start = x_end - split_width
                            if i == num_splits - 1:
                                x_start = 0
                            part_path = path.rsplit(".", 1)[0] + f"_split{i+1}.png"
                            imwrite_safe(part_path, img[:, x_start:x_end])
                            created_parts.append(part_path)
                            part = cv2.imdecode(
                                np.fromfile(part_path, dtype=np.uint8),
                                cv2.IMREAD_COLOR,
                            )
                            if part is not None:
                                targets.append((part_path, part))
                if not targets and _is_webtoon_size(img.shape[1], img.shape[0]):
                    # Same segment names as the translate path so the SFX
                    # exclude records and debug gallery crops line up.  A page
                    # that the translate path keeps whole (only one range) must
                    # keep its own name here as well, otherwise its gallery
                    # crops would be registered under "<page>_w01" and never
                    # match the page during translation.
                    ranges = _webtoon_cut_rows(img)
                    if len(ranges) > 1:
                        for seg_idx, (y0, y1) in enumerate(ranges, start=1):
                            name = _webtoon_part_sfx_name(
                                sfx_names.get(path, path), seg_idx
                            )
                            targets.append((name, img[y0:y1]))
                if not targets:
                    targets.append((path, img))

                page_candidates = 0
                for target_path, target_img in targets:
                    name = (
                        sfx_names.get(path, path)
                        if target_path == path
                        else target_path
                    )
                    used_stems.add(sfx_exclude.cache_key(name))
                    before = len(sfx_exclude.excluded_keys(name))
                    _detect_page_units(target_img, yolo_model, name)
                    after = len(sfx_exclude.excluded_keys(name))
                    page_candidates += max(0, after - before)

                summary["pages"] += 1
                summary["candidates"] += page_candidates
                print(
                    f"  [Scan {idx}/{total}] {os.path.basename(path)}: "
                    f"{page_candidates} kandidat SFX"
                )
            except Exception as exc:
                summary["failed"] += 1
                print(f"  [!] Scan gagal {os.path.basename(path)}: {exc}")
            finally:
                # Halaman lebar memakai file sementara _splitN.png.  Hapus lagi
                # supaya folder input tetap bersih; run Terjemahkan akan membuat
                # ulang file yang sama (piksel sama -> cache deteksi tetap hit).
                for part_path in created_parts:
                    try:
                        os.remove(part_path)
                    except Exception:
                        pass
        if used_stems:
            summary["stems"] = sorted(used_stems)
            sfx_exclude.set_scope(input_path, summary["stems"])
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)

    print(
        f"\n[Scan] Selesai: {summary['pages']} halaman, "
        f"{summary['candidates']} kandidat SFX, {summary['failed']} gagal."
    )
    return summary


def _scoped_image_name(doc_path, base_dir, image_path):
    """Identitas unik per dokumen untuk exclude/crop debug arsip & PDF.

    Arsip/PDF diekstrak ke folder sementara acak dan halaman di dalamnya
    sering bernama sama (``001.jpg``), bahkan nama arsipnya juga bisa sama
    (``Chapter.cbz``).  Identitas ini menggabungkan label halaman plus path
    absolut dokumen (setelah ``::``) supaya exclude arsip A tidak pernah
    menimpa/menghapus halaman arsip B.  ``sfx_exclude.cache_key`` mengubah
    identitas ini menjadi nama file aman+hash; nama yang sama dipakai oleh
    Scan Filter dan Terjemahkan sehingga keputusan pilah tetap cocok.
    """
    doc_abs = os.path.abspath(str(doc_path))
    stem = os.path.splitext(os.path.basename(doc_abs))[0]
    try:
        rel = os.path.relpath(image_path, base_dir)
    except Exception:
        rel = os.path.basename(str(image_path))
    rel_flat = rel.replace(os.sep, "_").replace("/", "_").replace("\\", "_")
    return f"{stem}__{rel_flat}::{doc_abs}"


def _extract_pdf_pages(pdf_path, temp_dir):
    """Render semua halaman PDF ke ``temp_dir`` seperti jalur terjemahan."""
    doc = fitz.open(pdf_path)
    try:
        page_paths = []
        for page_num in range(len(doc)):
            if config.CANCEL_TRANSLATION:
                break
            page = doc.load_page(page_num)
            page_rect = page.rect
            max_pt = max(page_rect.width, page_rect.height)
            if max_pt > 0:
                target_pixel = 2000
                dpi = (target_pixel / max_pt) * 72
                dpi = int(max(72, min(300, dpi)))
            else:
                dpi = 300
            pix = page.get_pixmap(dpi=dpi)
            img_path = os.path.join(temp_dir, f"page_{page_num:04d}.png")
            pix.save(img_path)
            page_paths.append(img_path)
        return page_paths
    finally:
        try:
            doc.close()
        except Exception:
            pass


def _extract_archive_images(archive_path, temp_dir):
    """Ekstrak arsip dan kembalikan daftar gambar (urut alami).

    Returns:
        ``(paths, error)`` — ``error`` berisi pesan bila gagal.
    """
    is_rar = archive_path.lower().endswith(('.rar', '.cbr'))
    if is_rar and not setup_rarfile():
        return [], (
            "'rarfile' module is not installed or 'unrar' is missing. "
            "Please ensure you have WinRAR or 7-Zip installed "
            "(or add unrar to PATH)."
        )
    try:
        if is_rar:
            with rarfile.RarFile(archive_path) as rf:
                for member in rf.infolist():
                    if config.CANCEL_TRANSLATION:
                        break
                    rf.extract(member, temp_dir)
        else:
            with zipfile.ZipFile(archive_path, 'r') as zf:
                for info in zf.infolist():
                    if config.CANCEL_TRANSLATION:
                        break
                    zf.extract(info, temp_dir)
    except Exception as exc:
        return [], str(exc)

    image_paths = []
    for root, _, files in os.walk(temp_dir):
        for name in files:
            if name.lower().endswith(config.SUPPORTED_IMAGE_EXTENSIONS):
                image_paths.append(os.path.join(root, name))
    image_paths.sort(key=natural_sort_key)
    return image_paths, ""


def _open_workspace_job(
    input_path, kind, target_language, source_language, workspace_action
):
    """Acquire lock and decide fresh/continue/delete for a work workspace."""
    ws = workspace.Workspace.for_input(input_path, kind=kind)
    had_existing = os.path.isdir(ws.dir) or os.path.isfile(ws.manifest_path)
    if not ws.acquire():
        print(
            "[!] Workspace input ini sedang dipakai proses lain. "
            "Tunggu proses tersebut selesai lalu coba lagi."
        )
        return None, None
    try:
        ws.load_manifest()
        action = workspace_action
        if action == "delete":
            if ws.manifest is not None or had_existing:
                print("[Workspace] Menghapus workspace tersimpan...")
                removed = ws.delete_workspace()
                if removed:
                    print("[Workspace] Workspace dihapus.")
                else:
                    print(
                        "[!] Workspace gagal dihapus sepenuhnya; periksa folder: "
                        f"{ws.dir}"
                    )
                return ws, "deleted"
            print("[Workspace] Tidak ada workspace tersimpan untuk input ini.")
            # Acquiring the lock created an empty workspace directory if none
            # existed yet; remove it so a no-op delete leaves no litter.
            ws.delete_workspace()
            return ws, "noop"
        if ws.manifest is not None:
            if action in (None, "continue"):
                result = ws.prepare_existing(target_language, source_language)
                if result is not None:
                    total = len(result["runtime"])
                    done = int(result["completed"])
                    print(
                        f"[Workspace] Melanjutkan: {done}/{total} halaman "
                        f"selesai dan valid; {total - done} halaman dirender."
                    )
                    return ws, "continue"
                print(
                    "[Workspace] Data workspace rusak/tidak lengkap; "
                    "memulai ulang dari sumber."
                )
                ws.reset_contents()
                return ws, "fresh"
            print("[Workspace] Memulai ulang; progres workspace lama dihapus.")
            ws.reset_contents()
            return ws, "fresh"
        # No manifest yet.  A partial folder from a crash during extraction is
        # safely cleared and re-extracted; unidentified legacy temp folders are
        # never consulted at all.
        ws.reset_contents()
        return ws, "fresh"
    except Exception:
        try:
            ws.release()
        except Exception:
            pass
        raise


def _finalize_workspace_job(
    ws, input_path, target_language, results, outcomes, total_pages,
    render_only, label,
):
    """Export once only when every page succeeded; else keep workspace."""
    valid_paths = [p for p in results if p and os.path.exists(p)]
    missing = max(0, int(total_pages) - len(valid_paths))
    outcome_list = list(outcomes or [])
    failed = sum(
        1 for o in outcome_list
        if isinstance(o, dict) and o.get("status") == "failed"
    )
    skipped = sum(
        1 for o in outcome_list
        if isinstance(o, dict) and o.get("status") == "skipped"
    )
    unfinished = max(missing, failed + skipped)
    all_success = (
        missing == 0
        and len(outcome_list) == int(total_pages)
        and not config.CANCEL_TRANSLATION
        and all(
            isinstance(outcome, dict) and outcome.get("status") == "success"
            for outcome in outcome_list
        )
    )
    fmt = _resolve_export_fmt(input_path)
    exported = False
    if all_success:
        if fmt == "none":
            exported = _copy_workspace_outputs(ws, input_path, target_language)
        elif valid_paths:
            out_path = _make_output_path(
                input_path, target_language, output_ext=f".{fmt}"
            )
            arcnames = [ws.arcname_for_output(path) for path in valid_paths]
            exported = _export_archive(
                valid_paths, out_path, fmt, arcnames=arcnames
            )
        else:
            print("[!] Tidak ada halaman untuk diekspor.")
    else:
        if config.CANCEL_TRANSLATION:
            print(
                f"[Workspace] Dibatalkan; {len(valid_paths)}/{total_pages} "
                "halaman tersimpan."
            )
        elif render_only:
            print(
                f"  [Render-only] {unfinished} halaman belum ada di cache; "
                "output PDF/arsip lama dipertahankan (0 API)."
            )
        else:
            print(
                f"[!] {unfinished} halaman belum selesai (gagal: {failed}, "
                f"dilewati: {skipped}); output final tidak diekspor."
            )

    _print_batch_outcome_summary(
        label, input_path, target_language, outcomes
    )
    if exported:
        if ws.delete_workspace():
            print("[Workspace] Selesai! Workspace progres dihapus.")
        else:
            print(
                "[!] Ekspor selesai, tetapi folder workspace gagal dihapus: "
                f"{ws.dir}"
            )
    else:
        print(
            "[Workspace] Progres disimpan; jalankan ulang untuk melanjutkan: "
            f"{ws.dir}"
        )
    return exported


def process_pdf(pdf_path, yolo_model, provider, target_language="Indonesian",
                source_language="English", render_only=False,
                workspace_action=None):
    """Processes a PDF page-by-page using Multi-Page Mosaic Batching."""
    print(f"\nProcessing PDF: {os.path.basename(pdf_path)}")
    ws, mode = _open_workspace_job(
        pdf_path, "pdf", target_language, source_language, workspace_action
    )
    if ws is None:
        return
    if mode in ("deleted", "noop"):
        ws.release()
        return
    try:
        if mode == "continue":
            page_paths = ws.source_paths()
            if ws.source_invalid_indices:
                if not _repair_workspace_sources(ws, pdf_path, "pdf"):
                    if config.CANCEL_TRANSLATION:
                        print("\n[PDF] Pemulihan sumber dibatalkan.")
                    else:
                        print(
                            "[!] Gagal memulihkan sumber halaman; "
                            "workspace disimpan."
                        )
                    return
        else:
            print("Extracting PDF pages...")
            try:
                page_paths = _extract_pdf_pages(pdf_path, ws.source_dir)
            except Exception as exc:
                print(f"[!] Could not open PDF file: {exc}")
                ws.delete_workspace()
                return
            if config.CANCEL_TRANSLATION:
                print("\n[PDF] Extraction cancelled.")
                ws.delete_workspace()
                return
            if not page_paths:
                print("[!] No pages found in PDF.")
                ws.delete_workspace()
                return
            try:
                ws.initialize_pages(
                    page_paths, target_language, source_language
                )
            except Exception as exc:
                print(f"[!] Gagal menyiapkan workspace: {exc}")
                ws.delete_workspace()
                return

        image_paths = page_paths
        total_pages = len(image_paths)
        sfx_names = {
            path: _scoped_image_name(pdf_path, ws.source_dir, path)
            for path in image_paths
        }
        output_paths = ws.output_paths()
        skip_indices = set(ws.valid_indices) if mode == "continue" else set()

        def _on_page_done(global_index, status, out_path, reason):
            sfx_name = None
            if 0 <= global_index < len(image_paths):
                sfx_name = sfx_names.get(image_paths[global_index])
            ws.handle_page_status(
                global_index, status, out_path, reason, sfx_name=sfx_name
            )

        try:
            workspace.cleanup_work_root(current_dir=ws.dir)
        except Exception:
            pass

        results, outcomes = _process_image_batch_with_outcomes(
            image_paths, yolo_model, provider=provider,
            target_language=target_language, source_language=source_language,
            sfx_names=sfx_names, render_only=render_only,
            output_paths=output_paths, skip_indices=skip_indices,
            on_page_done=_on_page_done,
        )
        _finalize_workspace_job(
            ws, pdf_path, target_language, results, outcomes,
            total_pages, render_only, "PDF",
        )
    finally:
        ws.release()


def setup_rarfile():
    if rarfile is None:
        return False
    import platform
    if shutil.which('unrar') or shutil.which('unrar.exe'):
        return True

    os_name = platform.system()
    if os_name == "Windows":
        common_paths = [
            r"C:\Program Files\WinRAR\UnRAR.exe",
            r"C:\Program Files\WinRAR\WinRAR.exe",
            r"C:\Program Files (x86)\WinRAR\UnRAR.exe",
            r"C:\Program Files (x86)\WinRAR\WinRAR.exe",
            r"C:\Program Files\7-Zip\7z.exe",
            r"C:\Program Files (x86)\7-Zip\7z.exe",
        ]
    elif os_name == "Darwin":
        common_paths = [
            "/usr/local/bin/unrar",
            "/opt/homebrew/bin/unrar"
        ]
    else:
        common_paths = [
            "/usr/bin/unrar",
            "/usr/local/bin/unrar"
        ]

    for p in common_paths:
        if os.path.exists(p):
            rarfile.UNRAR_TOOL = p
            return True
    return False


def process_archive(archive_path, yolo_model, provider, target_language="Indonesian",
                    source_language="English", render_only=False,
                    workspace_action=None):
    """Processes CBZ/ZIP/CBR/RAR archives using Multi-Page Mosaic Batching."""
    print(f"\nProcessing Archive: {os.path.basename(archive_path)}")
    ws, mode = _open_workspace_job(
        archive_path, "archive", target_language, source_language,
        workspace_action,
    )
    if ws is None:
        return
    if mode in ("deleted", "noop"):
        ws.release()
        return
    try:
        if mode == "continue":
            image_paths = ws.source_paths()
            if ws.source_invalid_indices:
                if not _repair_workspace_sources(ws, archive_path, "archive"):
                    if config.CANCEL_TRANSLATION:
                        print("\n[Archive] Pemulihan sumber dibatalkan.")
                    else:
                        print(
                            "[!] Gagal memulihkan sumber halaman; "
                            "workspace disimpan."
                        )
                    return
        else:
            print("Extracting archive...")
            image_paths, error = _extract_archive_images(
                archive_path, ws.source_dir
            )
            if error:
                print(f"[!] Extraction failed: {error}")
                ws.delete_workspace()
                return
            if config.CANCEL_TRANSLATION:
                print("\n[Archive] Extraction cancelled.")
                ws.delete_workspace()
                return
            if not image_paths:
                print("[!] No images found in archive.")
                ws.delete_workspace()
                return
            try:
                ws.initialize_pages(
                    image_paths, target_language, source_language
                )
            except Exception as exc:
                print(f"[!] Gagal menyiapkan workspace: {exc}")
                ws.delete_workspace()
                return
            print(
                f"Found {len(image_paths)} images (Sorted numerically). "
                "Starting Multi-Page Batch translation..."
            )

        total = len(image_paths)
        sfx_names = {
            path: _scoped_image_name(archive_path, ws.source_dir, path)
            for path in image_paths
        }
        output_paths = ws.output_paths()
        skip_indices = set(ws.valid_indices) if mode == "continue" else set()

        def _on_page_done(global_index, status, out_path, reason):
            sfx_name = None
            if 0 <= global_index < len(image_paths):
                sfx_name = sfx_names.get(image_paths[global_index])
            ws.handle_page_status(
                global_index, status, out_path, reason, sfx_name=sfx_name
            )

        try:
            workspace.cleanup_work_root(current_dir=ws.dir)
        except Exception:
            pass

        results, outcomes = _process_image_batch_with_outcomes(
            image_paths, yolo_model, provider=provider,
            target_language=target_language, source_language=source_language,
            sfx_names=sfx_names, render_only=render_only,
            output_paths=output_paths, skip_indices=skip_indices,
            on_page_done=_on_page_done,
        )
        _finalize_workspace_job(
            ws, archive_path, target_language, results, outcomes,
            total, render_only, "Archive",
        )
    finally:
        ws.release()
