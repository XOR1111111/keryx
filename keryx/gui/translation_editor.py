"""
keryx/gui/translation_editor.py
✦ Editor Terjemahan per-balon — Gruvbox dark studio ✦

Modal editor with three panels:
  • left  : page list + thumbnails + edit status
  • center: zoom/pan page canvas with draggable/resizable bubble overlays
  • right : inspector for text, position/size, font size and alignment

Edits are persisted per page in ``<DATA_DIR>/keryx_cache/editor`` keyed by the
page pixel signature + language, never overwriting the API translation cache.
Rendering happens fully offline from cached translations + manual overrides.
"""
from __future__ import annotations

import copy
import os
import queue
import re
import shutil
import threading
import time
import uuid

import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageDraw, ImageTk

import keryx.core.config as config
from keryx.core.config import config_manager
from keryx.core.services import editor_store, translation_cache
from keryx.core import translator
from keryx.gui.dialogs import confirm, notify, place_toplevel, lock_toplevel_size
from keryx.gui.theme import (
    COLOR_BG, COLOR_BG_SOFT, COLOR_CARD, COLOR_CARD_HOVER, COLOR_WIDGET,
    COLOR_INPUT, COLOR_BORDER, COLOR_BORDER_STRONG, COLOR_ACCENT,
    COLOR_ACCENT_FG, COLOR_ACCENT_HOVER, COLOR_WHITE, COLOR_TEXT, COLOR_GRAY,
    COLOR_MUTED, COLOR_DARK_BTN, COLOR_DARK_BTN_HOVER, COLOR_MUTED_BTN,
    COLOR_GREEN, COLOR_YELLOW, COLOR_ORANGE, COLOR_RED, COLOR_RED_BTN,
    COLOR_RED_BTN_HOVER, COLOR_CYAN, COLOR_BLUE, COLOR_SELECTED,
    RADIUS_CARD, RADIUS_CONTROL, RADIUS_SMALL,
    FONT_DIALOG_TITLE, FONT_SECTION, FONT_LABEL, FONT_SMALL, FONT_CAPTION,
    FONT_BUTTON_SM, FONT_BUTTON_XS, FONT_MONO_XS, FONT_UI, FONT_BODY_BOLD,
)

_CANVAS_BG = "#17191a"
_BOX_NORMAL = "#7c6f64"
_HANDLE_NAMES = ("nw", "n", "ne", "e", "se", "s", "sw", "w")


def _clamp(value, low, high):
    return max(low, min(high, value))


def _render_text_active(text):
    """Mirror ``_composite_translations``' active-text filter."""
    value = str(text or "")
    if value.strip() == "":
        return False
    if value.upper() == "SKIP" and value.strip() != "":
        return False
    return True


def _bid_sort_key(value):
    try:
        return (0, int(value))
    except (TypeError, ValueError):
        return (1, str(value))


def _discover_pages(input_path, yolo_temp_root=None):
    """Return (pages, temp_dir_used, error_message).

    ``pages`` is a list of dicts with path/sfx_name/label/thumb_pil.
    """
    supported = config.SUPPORTED_IMAGE_EXTENSIONS
    lower = str(input_path).lower()
    temp_dir = ""
    try:
        if os.path.isdir(input_path):
            files = sorted(
                [f for f in os.listdir(input_path) if f.lower().endswith(supported)],
                key=translator.natural_sort_key,
            )
            paths = [os.path.join(input_path, f) for f in files]
            sfx_names = {path: path for path in paths}
        elif lower.endswith(".pdf"):
            temp_dir = os.path.join(
                config.DATA_DIR, "keryx_cache",
                f"editor_pdf_{uuid.uuid4().hex[:8]}",
            )
            os.makedirs(temp_dir, exist_ok=True)
            paths = translator._extract_pdf_pages(input_path, temp_dir)
            sfx_names = {
                path: translator._scoped_image_name(input_path, temp_dir, path)
                for path in paths
            }
        elif lower.endswith(translator._ARCHIVE_EXTS):
            temp_dir = os.path.join(
                config.DATA_DIR, "keryx_cache",
                f"editor_ar_{uuid.uuid4().hex[:8]}",
            )
            os.makedirs(temp_dir, exist_ok=True)
            paths, error = translator._extract_archive_images(input_path, temp_dir)
            if error:
                return [], temp_dir, error
            sfx_names = {
                path: translator._scoped_image_name(input_path, temp_dir, path)
                for path in paths
            }
        elif lower.endswith(supported) and os.path.isfile(input_path):
            paths = [input_path]
            sfx_names = {input_path: input_path}
        else:
            return [], "", "Format tidak didukung untuk Editor Terjemahan."

        if not paths:
            return [], temp_dir, "Tidak ada halaman gambar yang ditemukan."

        pages = []
        for idx, path in enumerate(paths):
            try:
                with Image.open(path) as image:
                    image = image.convert("RGB")
                    image.thumbnail((110, 156), Image.BILINEAR)
                    thumb = image.copy()
            except Exception:
                thumb = None
            pages.append({
                "path": path,
                "sfx_name": sfx_names.get(path, path),
                "label": os.path.basename(path),
                "thumb_pil": thumb,
                "index": idx,
            })
        return pages, temp_dir, ""
    except Exception as exc:
        return [], temp_dir, str(exc)


class _EditorPage:
    def __init__(self, info):
        self.index = int(info.get("index", 0))
        self.path = info.get("path")
        self.sfx_name = info.get("sfx_name") or self.path
        self.label = info.get("label") or os.path.basename(str(self.path))
        self.thumb_pil = info.get("thumb_pil")
        self.thumb_ctk = None

        self.loaded = False
        self.loading = False
        self.error = ""

        self.pil_original = None
        self.width = 0
        self.height = 0
        self.signature = ""
        self.boxes = []
        self.shape_masks = None
        self.box_modes = {}
        self.text_hints = {}
        self.box_kinds = {}
        self.cached_translations = {}
        self.overrides = {}

        self.rev = 0
        self.dirty = False
        self.preview_pil = None
        self.preview_rev = -1
        self.preview_token = 0
        self.preview_error = ""
        # Last erased page for this exact active-bubble set.  Text, font,
        # alignment and draw_box edits do not change the erase masks, so the
        # expensive Stage-0 cleanup (LaMa/OpenCV) can be skipped on previews.
        self.clean_base_pil = None
        self.clean_base_key = None
        self.clean_base_cache = {}

    @property
    def base_translations(self):
        base = dict(self.cached_translations or {})
        override = getattr(config, "MANUAL_TRANSLATION_OVERRIDE", None) or {}
        if override:
            base.update(override)
        return base

    def base_text(self, bid):
        return (self.base_translations.get(str(bid)) or "").strip()

    def base_box(self, bid):
        try:
            x1, y1, x2, y2 = self.boxes[int(bid) - 1]
            return [int(x1), int(y1), int(x2), int(y2)]
        except Exception:
            return [0, 0, 0, 0]


def _effective_patch(base_text, base_box, ov):
    """Normalised patch that actually differs from the automatic translation."""
    if not isinstance(ov, dict):
        return {}
    patch = {}
    text = ov.get("text")
    if isinstance(text, str) and text.strip():
        clean = text.strip()
        base_clean = (base_text or "").strip()
        if clean.upper() == "SKIP":
            if base_clean.upper() != "SKIP":
                patch["text"] = "SKIP"
        elif clean != base_clean:
            patch["text"] = clean
    draw_box = ov.get("draw_box")
    if draw_box:
        try:
            bx1, by1, bx2, by2 = [int(v) for v in draw_box[:4]]
            base_box_clean = [int(v) for v in base_box[:4]] if base_box else []
            if (
                bx2 > bx1 + 4 and by2 > by1 + 4
                and [bx1, by1, bx2, by2] != base_box_clean
            ):
                patch["draw_box"] = [bx1, by1, bx2, by2]
        except Exception:
            pass
    try:
        fs = int(ov.get("font_size") or 0)
    except Exception:
        fs = 0
    if fs >= 6:
        patch["font_size"] = fs
    align = str(ov.get("align") or "center").strip().lower()
    if align in ("left", "right"):
        patch["align"] = align
    return patch


class TranslationEditorDialog(ctk.CTkToplevel):
    """Per-bubble translation editor dialog."""

    def __init__(self, parent, input_path, yolo_model):
        super().__init__(parent)
        self.parent = parent
        self.input_path = os.path.abspath(str(input_path))
        self.yolo_model = yolo_model
        self.target_language = config_manager.config.target_language or "Indonesian"
        self.source_language = config_manager.config.source_language or "English"

        self.withdraw()
        self.title("Keryx - Editor Terjemahan")
        self.configure(fg_color=COLOR_BG)
        self.minsize(920, 600)

        self.transient(parent)
        try:
            self.grab_set()
        except Exception:
            pass

        try:
            scale = float(self._get_window_scaling() or 1.0)
        except Exception:
            scale = 1.0
        if scale <= 0:
            scale = 1.0
        screen_w = self.winfo_screenwidth() / scale
        screen_h = self.winfo_screenheight() / scale
        dialog_w = int(min(1380, max(940, screen_w - 50)))
        dialog_h = int(min(900, max(620, screen_h - 80)))
        place_toplevel(self, parent, dialog_w, dialog_h)
        self._lock_size = (dialog_w, dialog_h)

        assets_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "assets"
        )
        self.icon_path = os.path.join(assets_dir, "favicon.ico")

        def _force_icon():
            try:
                if os.path.exists(self.icon_path):
                    self.iconbitmap(self.icon_path)
            except Exception:
                pass

        _force_icon()
        self.after(200, _force_icon)

        self.pages = []
        self._page_items = {}
        self._current_index = -1
        self._selected_bid = None
        self._temp_dir = ""
        self._detect_lock = threading.Lock()
        self._preview_lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._rendering = False
        self._closing = False

        self._sync_inspector = False
        self._view_mode = "hasil"
        self._show_boxes = True
        self._zoom = 1.0
        self._pan_x = 0.0
        self._pan_y = 0.0
        self._fit_pending = True
        self._scaled_photo = None
        self._scaled_key = None
        self._image_item = None
        self._handle_positions = {}
        self._drag = None
        self._pan_drag = None
        self._canvas_w = 1
        self._canvas_h = 1

        self._save_after_id = None
        self._preview_after_id = None
        self._typing_after_id = None
        self._preview_busy = False
        self._preview_pending_idx = None
        self._prefetch_queue = queue.Queue()
        self._ui_queue = queue.Queue()

        # Start discovering/loading/rendering the first page in the background
        # BEFORE constructing the large CustomTkinter UI.  Detection + preview
        # then overlap the ~0.6s widget build instead of running after it.
        threading.Thread(
            target=self._prefetch_worker, daemon=True
        ).start()

        self._build_ui()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._show_canvas_message("Menyiapkan halaman...")
        self._prefetch_poll_id = self.after(0, self._poll_prefetch)
        self._ui_poll_id = self.after(0, self._poll_ui_queue)
        self.after(100, self._deiconify_locked)

    # ==========================================
    # ✦ WINDOW LIFECYCLE ✦
    # ==========================================
    def _deiconify_locked(self):
        width, height = getattr(self, "_lock_size", (1200, 820))
        self.update_idletasks()
        gx = self.winfo_geometry()
        try:
            x = int(gx.split("+", 1)[1].split("+")[0])
            y = int(gx.split("+", 1)[1].split("+")[1])
        except Exception:
            x = max(0, (self.winfo_screenwidth() - width) // 2)
            y = max(0, (self.winfo_screenheight() - height) // 2)
        self.deiconify()
        self.lift()
        lock_toplevel_size(self, width, height, x, y)
        self._fit_pending = True
        try:
            self.focus_force()
            self.canvas.focus_set()
        except Exception:
            pass
        self.after(60, self._ensure_canvas_fit)

    def _on_close(self):
        if self._closing:
            return
        if self._rendering:
            self._set_status("Tunggu proses render selesai sebelum menutup editor...", COLOR_ORANGE)
            return
        self._closing = True
        try:
            self._flush_save(force=True)
        except Exception:
            pass
        for attr in (
            "_save_after_id", "_preview_after_id", "_typing_after_id",
            "_prefetch_poll_id", "_ui_poll_id",
        ):
            after_id = getattr(self, attr, None)
            if after_id:
                try:
                    self.after_cancel(after_id)
                except Exception:
                    pass
        try:
            if self._temp_dir and os.path.isdir(self._temp_dir):
                shutil.rmtree(self._temp_dir, ignore_errors=True)
        except Exception:
            pass
        try:
            self.grab_release()
        except Exception:
            pass
        self.destroy()

    # ==========================================
    # ✦ UI CONSTRUCTION ✦
    # ==========================================
    def _build_ui(self):
        # Header
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=14, pady=(10, 4))
        header.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            header, text="Editor Terjemahan", font=FONT_DIALOG_TITLE,
            text_color=COLOR_WHITE,
        ).grid(row=0, column=0, sticky="w")
        self.header_sub = ctk.CTkLabel(
            header,
            text="Atur teks, posisi, ukuran font, dan perataan tiap balon. "
                 "Perubahan tersimpan per halaman tanpa merusak cache AI.",
            font=FONT_CAPTION, text_color=COLOR_GRAY, anchor="w",
        )
        self.header_sub.grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 0))

        self.header_badge = ctk.CTkLabel(
            header, text="", font=FONT_MONO_XS, text_color=COLOR_MUTED,
            anchor="e",
        )
        self.header_badge.grid(row=0, column=1, sticky="e")

        # Body: 3 panels
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=12, pady=(4, 6))
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=0, minsize=232)
        body.grid_columnconfigure(1, weight=1)
        body.grid_columnconfigure(2, weight=0, minsize=336)

        self._build_left_panel(body)
        self._build_center_panel(body)
        self._build_right_panel(body)

        # Footer
        footer = ctk.CTkFrame(self, fg_color=COLOR_CARD, border_width=1,
                              border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        footer.pack(fill="x", padx=12, pady=(0, 10))
        footer.grid_columnconfigure(2, weight=1)

        self.btn_prev_page = self._mk_btn(
            footer, "‹ Sebelumnya", self._prev_page, width=112, height=32,
        )
        self.btn_prev_page.grid(row=0, column=0, padx=(10, 4), pady=8, sticky="w")

        self.btn_next_page = self._mk_btn(
            footer, "Berikutnya ›", self._next_page, width=112, height=32,
        )
        self.btn_next_page.grid(row=0, column=1, padx=4, pady=8, sticky="w")

        self.footer_status = ctk.CTkLabel(
            footer, text="Siap", font=FONT_SMALL, text_color=COLOR_GRAY,
            anchor="w",
        )
        self.footer_status.grid(row=0, column=2, padx=10, pady=8, sticky="ew")

        self.btn_render_page = ctk.CTkButton(
            footer, text="Render Halaman", width=126, height=32,
            font=FONT_BUTTON_SM, text_color=COLOR_ACCENT_FG,
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            corner_radius=RADIUS_CONTROL, command=self._render_current_page,
        )
        self.btn_render_page.grid(row=0, column=3, padx=4, pady=8, sticky="e")

        self.btn_render_all = ctk.CTkButton(
            footer, text="Render Semua Edit", width=146, height=32,
            font=FONT_BUTTON_SM, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, command=self._render_all_edited,
        )
        self.btn_render_all.grid(row=0, column=4, padx=4, pady=8, sticky="e")

        self.btn_close = ctk.CTkButton(
            footer, text="Simpan & Tutup", width=118, height=32,
            font=FONT_BUTTON_SM, text_color=COLOR_WHITE,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, command=self._on_close,
        )
        self.btn_close.grid(row=0, column=5, padx=(4, 10), pady=8, sticky="e")

    def _mk_btn(self, parent, text, command, width=88, height=28,
                accent=False, danger=False):
        if accent:
            fg, hover, tcol = COLOR_ACCENT, COLOR_ACCENT_HOVER, COLOR_ACCENT_FG
            border = ""
        elif danger:
            fg, hover, tcol = COLOR_RED_BTN, COLOR_RED_BTN_HOVER, COLOR_WHITE
            border = ""
        else:
            fg, hover, tcol = COLOR_DARK_BTN, COLOR_DARK_BTN_HOVER, COLOR_TEXT
            border = COLOR_BORDER_STRONG
        kwargs = dict(
            text=text, width=width, height=height, font=FONT_BUTTON_SM,
            text_color=tcol, fg_color=fg, hover_color=hover,
            corner_radius=RADIUS_CONTROL, command=command,
        )
        if border:
            kwargs["border_width"] = 1
            kwargs["border_color"] = border
        return ctk.CTkButton(parent, **kwargs)

    def _build_left_panel(self, parent):
        panel = ctk.CTkFrame(parent, fg_color=COLOR_CARD, border_width=1,
                             border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        panel.grid_rowconfigure(1, weight=1)
        panel.grid_columnconfigure(0, weight=1)

        head = ctk.CTkFrame(panel, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 4))
        head.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            head, text="HALAMAN", font=FONT_SECTION, text_color=COLOR_ACCENT,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")
        self.page_count_lbl = ctk.CTkLabel(
            head, text="0", font=FONT_MONO_XS, text_color=COLOR_MUTED,
            anchor="e",
        )
        self.page_count_lbl.grid(row=0, column=1, sticky="e")

        self.pages_scroll = ctk.CTkScrollableFrame(
            panel, fg_color=COLOR_WIDGET, corner_radius=RADIUS_SMALL,
            width=210,
            scrollbar_button_color=COLOR_BORDER_STRONG,
            scrollbar_button_hover_color=COLOR_MUTED_BTN,
        )
        self.pages_scroll.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

        self.page_summary = ctk.CTkLabel(
            panel, text="", font=FONT_CAPTION, text_color=COLOR_MUTED,
            anchor="w", justify="left", wraplength=205,
        )
        self.page_summary.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 8))

    def _build_center_panel(self, parent):
        panel = ctk.CTkFrame(parent, fg_color=COLOR_CARD, border_width=1,
                             border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        panel.grid(row=0, column=1, sticky="nsew", padx=(0, 8))
        panel.grid_rowconfigure(1, weight=1)
        panel.grid_columnconfigure(0, weight=1)

        bar = ctk.CTkFrame(panel, fg_color="transparent")
        bar.grid(row=0, column=0, sticky="ew", padx=10, pady=(8, 6))
        bar.grid_columnconfigure(1, weight=1)

        self.page_title_lbl = ctk.CTkLabel(
            bar, text="—", font=FONT_BODY_BOLD, text_color=COLOR_TEXT,
            anchor="w",
        )
        self.page_title_lbl.grid(row=0, column=0, sticky="w")

        self.page_meta_lbl = ctk.CTkLabel(
            bar, text="", font=FONT_CAPTION, text_color=COLOR_MUTED,
            anchor="w",
        )
        self.page_meta_lbl.grid(row=1, column=0, columnspan=2, sticky="w")

        controls = ctk.CTkFrame(bar, fg_color="transparent")
        controls.grid(row=0, column=2, rowspan=2, sticky="e")

        self.btn_view_after = self._mk_btn(
            controls, "Hasil", lambda: self._set_view_mode("hasil"),
            width=58, height=26,
        )
        self.btn_view_after.grid(row=0, column=0, padx=(0, 2))
        self.btn_view_before = self._mk_btn(
            controls, "Asli", lambda: self._set_view_mode("asli"),
            width=50, height=26,
        )
        self.btn_view_before.grid(row=0, column=1, padx=(0, 8))
        self.btn_boxes = self._mk_btn(
            controls, "Kotak ✓", self._toggle_boxes,
            width=70, height=26,
        )
        self.btn_boxes.grid(row=0, column=2, padx=(0, 8))
        self._mk_btn(controls, "−", lambda: self._zoom_step(1 / 1.18),
                     width=28, height=26).grid(row=0, column=3)
        self.zoom_lbl = ctk.CTkLabel(
            controls, text="100%", font=FONT_MONO_XS, text_color=COLOR_GRAY,
            width=44,
        )
        self.zoom_lbl.grid(row=0, column=4)
        self._mk_btn(controls, "+", lambda: self._zoom_step(1.18),
                     width=28, height=26).grid(row=0, column=5)
        self._mk_btn(controls, "Pas", self._fit_view,
                     width=42, height=26).grid(row=0, column=6, padx=(4, 0))

        canvas_wrap = ctk.CTkFrame(
            panel, fg_color=_CANVAS_BG, corner_radius=RADIUS_CONTROL,
            border_width=1, border_color=COLOR_BORDER,
        )
        canvas_wrap.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 4))
        canvas_wrap.grid_rowconfigure(0, weight=1)
        canvas_wrap.grid_columnconfigure(0, weight=1)

        import tkinter as tk
        self.canvas = tk.Canvas(
            canvas_wrap, bg=_CANVAS_BG, highlightthickness=0, bd=0,
            takefocus=1, cursor="crosshair",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=1, pady=1)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<ButtonPress-2>", lambda e: self._start_pan(e))
        self.canvas.bind("<B2-Motion>", self._on_pan_drag)
        self.canvas.bind("<ButtonRelease-2>", self._end_pan)
        self.canvas.bind("<ButtonPress-3>", lambda e: self._start_pan(e))
        self.canvas.bind("<B3-Motion>", self._on_pan_drag)
        self.canvas.bind("<ButtonRelease-3>", self._end_pan)
        self.canvas.bind("<MouseWheel>", self._on_mouse_wheel)
        self.canvas.bind("<Button-4>", lambda e: self._on_mouse_wheel(e, 1))
        self.canvas.bind("<Button-5>", lambda e: self._on_mouse_wheel(e, -1))
        self.canvas.bind("<ButtonPress-1>", self._canvas_focus, add="+")

        hint = ctk.CTkLabel(
            panel,
            text="Scroll = zoom · Drag latar / klik tengah = geser · "
                 "Tarik balon = pindah · Tarik titik = ubah ukuran · "
                 "Panah = geser 1px (Shift 10px)",
            font=FONT_CAPTION, text_color=COLOR_MUTED, anchor="w",
        )
        hint.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 6))

    def _build_right_panel(self, parent):
        panel = ctk.CTkFrame(parent, fg_color=COLOR_CARD, border_width=1,
                             border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        panel.grid(row=0, column=2, sticky="nsew")
        panel.grid_rowconfigure(1, weight=1)
        panel.grid_columnconfigure(0, weight=1)

        head = ctk.CTkFrame(panel, fg_color="transparent")
        head.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 4))
        head.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            head, text="INSPEKTUR BALON", font=FONT_SECTION,
            text_color=COLOR_ACCENT, anchor="w",
        ).grid(row=0, column=0, sticky="w")
        self.sel_status_lbl = ctk.CTkLabel(
            head, text="", font=FONT_MONO_XS, text_color=COLOR_MUTED,
            anchor="e",
        )
        self.sel_status_lbl.grid(row=0, column=1, sticky="e")

        scroll = ctk.CTkScrollableFrame(
            panel, fg_color="transparent",
            scrollbar_button_color=COLOR_BORDER_STRONG,
            scrollbar_button_hover_color=COLOR_MUTED_BTN,
        )
        scroll.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 8))
        scroll.grid_columnconfigure(0, weight=1)
        self.inspector = scroll

        self.sel_title_lbl = ctk.CTkLabel(
            scroll, text="Pilih balon di halaman", font=FONT_BODY_BOLD,
            text_color=COLOR_TEXT, anchor="w", justify="left",
        )
        self.sel_title_lbl.grid(row=0, column=0, sticky="ew", padx=6, pady=(4, 2))
        self.sel_sub_lbl = ctk.CTkLabel(
            scroll, text="Klik kotak balon untuk mulai mengedit.",
            font=FONT_CAPTION, text_color=COLOR_MUTED, anchor="w",
            justify="left", wraplength=290,
        )
        self.sel_sub_lbl.grid(row=1, column=0, sticky="ew", padx=6, pady=(0, 8))

        # Base text
        ctk.CTkLabel(
            scroll, text="TEKS DASAR (AI / CACHE)", font=FONT_LABEL,
            text_color=COLOR_GRAY, anchor="w",
        ).grid(row=2, column=0, sticky="ew", padx=6, pady=(0, 3))
        self.base_textbox = ctk.CTkTextbox(
            scroll, height=62, font=FONT_SMALL, fg_color=COLOR_WIDGET,
            text_color=COLOR_GRAY, border_width=1, border_color=COLOR_BORDER,
            corner_radius=RADIUS_SMALL, wrap="word",
        )
        self.base_textbox.grid(row=3, column=0, sticky="ew", padx=6, pady=(0, 8))
        self.base_textbox.configure(state="disabled")

        # Editable text
        ctk.CTkLabel(
            scroll, text="TERJEMAHAN MANUAL", font=FONT_LABEL,
            text_color=COLOR_GRAY, anchor="w",
        ).grid(row=4, column=0, sticky="ew", padx=6, pady=(0, 3))
        self.text_edit = ctk.CTkTextbox(
            scroll, height=104, font=FONT_SMALL, fg_color=COLOR_INPUT,
            text_color=COLOR_TEXT, border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_SMALL, wrap="word",
        )
        self.text_edit.grid(row=5, column=0, sticky="ew", padx=6, pady=(0, 3))
        self.text_edit.bind("<KeyRelease>", self._on_text_changed)
        self.text_edit.bind("<FocusOut>", self._on_text_commit)
        ctk.CTkLabel(
            scroll, text="Kosongkan = kembali ke teks cache/AI. "
                         "Gunakan SKIP untuk melewati balon.",
            font=FONT_CAPTION, text_color=COLOR_MUTED, anchor="w",
            justify="left", wraplength=290,
        ).grid(row=6, column=0, sticky="ew", padx=6, pady=(0, 5))

        text_btns = ctk.CTkFrame(scroll, fg_color="transparent")
        text_btns.grid(row=7, column=0, sticky="ew", padx=6, pady=(0, 10))
        text_btns.grid_columnconfigure(0, weight=1)
        text_btns.grid_columnconfigure(1, weight=1)
        self.btn_reset_text = self._mk_btn(
            text_btns, "Reset Teks", self._reset_selected_text,
            width=120, height=28,
        )
        self.btn_reset_text.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.btn_skip = self._mk_btn(
            text_btns, "SKIP", self._toggle_skip_selected,
            width=120, height=28,
        )
        self.btn_skip.grid(row=0, column=1, sticky="ew", padx=(3, 0))

        self._section_divider(scroll, 8)

        # Position
        ctk.CTkLabel(
            scroll, text="POSISI & UKURAN (PX)", font=FONT_LABEL,
            text_color=COLOR_GRAY, anchor="w",
        ).grid(row=9, column=0, sticky="ew", padx=6, pady=(4, 4))
        pos = ctk.CTkFrame(scroll, fg_color="transparent")
        pos.grid(row=10, column=0, sticky="ew", padx=6, pady=(0, 2))
        for i in range(2):
            pos.grid_columnconfigure(i, weight=1)
        self.pos_entries = {}
        for idx, (key, label) in enumerate((
            ("x1", "X1"), ("y1", "Y1"), ("x2", "X2"), ("y2", "Y2"),
        )):
            r, c = divmod(idx, 2)
            cell = ctk.CTkFrame(pos, fg_color="transparent")
            cell.grid(row=r, column=c, sticky="ew", padx=(0, 4), pady=2)
            cell.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(
                cell, text=label, font=FONT_MONO_XS, text_color=COLOR_MUTED,
                width=22, anchor="w",
            ).grid(row=0, column=0, sticky="w")
            var = ctk.StringVar()
            ent = ctk.CTkEntry(
                cell, textvariable=var, height=28, font=FONT_MONO_XS,
                fg_color=COLOR_INPUT, border_color=COLOR_BORDER,
                border_width=1, corner_radius=RADIUS_SMALL,
            )
            ent.grid(row=0, column=1, sticky="ew")
            ent.bind("<Return>", self._on_pos_commit)
            ent.bind("<FocusOut>", self._on_pos_commit)
            self.pos_entries[key] = (ent, var)

        pos_btns = ctk.CTkFrame(scroll, fg_color="transparent")
        pos_btns.grid(row=11, column=0, sticky="ew", padx=6, pady=(4, 8))
        pos_btns.grid_columnconfigure(0, weight=1)
        pos_btns.grid_columnconfigure(1, weight=1)
        self.btn_auto_pos = self._mk_btn(
            pos_btns, "Posisi Otomatis", self._auto_position_selected,
            width=140, height=28,
        )
        self.btn_auto_pos.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.btn_reset_bubble = self._mk_btn(
            pos_btns, "Reset Balon", self._reset_selected_bubble,
            width=120, height=28,
        )
        self.btn_reset_bubble.grid(row=0, column=1, sticky="ew", padx=(3, 0))

        self._section_divider(scroll, 12)

        # Font size
        ctk.CTkLabel(
            scroll, text="UKURAN FONT", font=FONT_LABEL,
            text_color=COLOR_GRAY, anchor="w",
        ).grid(row=13, column=0, sticky="ew", padx=6, pady=(4, 4))
        font_row = ctk.CTkFrame(scroll, fg_color="transparent")
        font_row.grid(row=14, column=0, sticky="ew", padx=6, pady=(0, 2))
        font_row.grid_columnconfigure(1, weight=1)
        self.btn_font_minus = self._mk_btn(
            font_row, "−", lambda: self._nudge_font(-2), width=30, height=28,
        )
        self.btn_font_minus.grid(row=0, column=0, padx=(0, 4))
        self.font_slider = ctk.CTkSlider(
            font_row, from_=0, to=120, number_of_steps=120,
            progress_color=COLOR_ACCENT, button_color=COLOR_ACCENT,
            button_hover_color=COLOR_ACCENT_HOVER,
            fg_color=COLOR_DARK_BTN, command=self._on_font_slider,
        )
        self.font_slider.set(0)
        self.font_slider.grid(row=0, column=1, sticky="ew")
        self.btn_font_plus = self._mk_btn(
            font_row, "+", lambda: self._nudge_font(2), width=30, height=28,
        )
        self.btn_font_plus.grid(row=0, column=2, padx=(4, 0))

        font_info = ctk.CTkFrame(scroll, fg_color="transparent")
        font_info.grid(row=15, column=0, sticky="ew", padx=6, pady=(0, 8))
        font_info.grid_columnconfigure(0, weight=1)
        self.font_lbl = ctk.CTkLabel(
            font_info, text="Otomatis", font=FONT_MONO_XS, text_color=COLOR_GRAY,
            anchor="w",
        )
        self.font_lbl.grid(row=0, column=0, sticky="w")
        self.btn_font_auto = self._mk_btn(
            font_info, "Auto", self._auto_font_selected, width=56, height=26,
        )
        self.btn_font_auto.grid(row=0, column=1, sticky="e")

        self._section_divider(scroll, 16)

        # Alignment
        ctk.CTkLabel(
            scroll, text="PERATAAN", font=FONT_LABEL,
            text_color=COLOR_GRAY, anchor="w",
        ).grid(row=17, column=0, sticky="ew", padx=6, pady=(4, 4))
        align_row = ctk.CTkFrame(scroll, fg_color="transparent")
        align_row.grid(row=18, column=0, sticky="ew", padx=6, pady=(0, 10))
        self.align_buttons = {}
        for i, (key, label) in enumerate((
            ("left", "Kiri"), ("center", "Tengah"), ("right", "Kanan"),
        )):
            align_row.grid_columnconfigure(i, weight=1)
            btn = self._mk_btn(
                align_row, label, lambda k=key: self._set_align_selected(k),
                width=88, height=28,
            )
            btn.grid(row=0, column=i, sticky="ew",
                     padx=(0, 3) if i < 2 else (0, 0))
            self.align_buttons[key] = btn

        self._section_divider(scroll, 19)
        self.page_reset_btn = self._mk_btn(
            scroll, "Reset Semua Edit di Halaman", self._reset_current_page,
            width=260, height=28, danger=False,
        )
        self.page_reset_btn.grid(row=20, column=0, sticky="ew", padx=6, pady=(4, 6))

        self._inspector_widgets = [
            self.text_edit, self.btn_reset_text, self.btn_skip,
            self.pos_entries["x1"][0], self.pos_entries["y1"][0],
            self.pos_entries["x2"][0], self.pos_entries["y2"][0],
            self.btn_auto_pos, self.btn_reset_bubble,
            self.btn_font_minus, self.font_slider, self.btn_font_plus,
            self.btn_font_auto, self.align_buttons["left"],
            self.align_buttons["center"], self.align_buttons["right"],
            self.page_reset_btn,
        ]
        self._set_inspector_enabled(False)

    def _section_divider(self, scroll, row):
        ctk.CTkFrame(
            scroll, height=1, fg_color=COLOR_BORDER, corner_radius=0,
        ).grid(row=row, column=0, sticky="ew", padx=6, pady=(2, 2))

    def _bind_keys(self):
        self.bind("<Control-s>", lambda _e: self._save_now())
        self.bind("<Control-S>", lambda _e: self._save_now())
        self.bind("<Prior>", lambda _e: self._prev_page())
        self.bind("<Next>", lambda _e: self._next_page())
        try:
            self.canvas.bind("<Left>", lambda e: self._nudge_selected(-1, 0, e))
            self.canvas.bind("<Right>", lambda e: self._nudge_selected(1, 0, e))
            self.canvas.bind("<Up>", lambda e: self._nudge_selected(0, -1, e))
            self.canvas.bind("<Down>", lambda e: self._nudge_selected(0, 1, e))
            self.canvas.bind("<plus>", lambda _e: self._zoom_step(1.18))
            self.canvas.bind("<equal>", lambda _e: self._zoom_step(1.18))
            self.canvas.bind("<minus>", lambda _e: self._zoom_step(1 / 1.18))
            self.canvas.bind("<Key-f>", lambda _e: self._fit_view())
            self.canvas.bind("<Key-b>", lambda _e: self._toggle_view_mode())
        except Exception:
            pass

    # ==========================================
    # ✦ PAGE DISCOVERY & LOADING ✦
    # ==========================================
    def _post_ui(self, fn, *args, **kwargs):
        """Queue a callback for the Tk main thread (workers never touch Tk)."""
        self._ui_queue.put((fn, args, kwargs))

    def _poll_ui_queue(self):
        self._ui_poll_id = None
        if self._closing:
            return
        while True:
            try:
                fn, args, kwargs = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                fn(*args, **kwargs)
            except Exception:
                pass
            if self._closing:
                return
        try:
            self._ui_poll_id = self.after(8, self._poll_ui_queue)
        except Exception:
            pass

    def _prefetch_worker(self):
        """Discover pages, load page 0 and pre-render its preview off the UI thread."""
        pages, temp_dir, error = [], "", ""
        first_data = first_error = None
        first_preview = first_clean_key = first_cleaned = None
        try:
            pages, temp_dir, error = _discover_pages(self.input_path)
            if not error and pages:
                info = pages[0]
                probe = _EditorPage(info)
                try:
                    data = self._load_page_data(probe.path, probe.sfx_name)
                    self._apply_page_data(probe, data)
                    first_data = data
                    try:
                        snap = self._page_snapshot(probe)
                        first_preview = self._render_snapshot_sync(snap)
                        first_clean_key = snap.get("clean_key")
                        first_cleaned = snap.get("_cleaned_result")
                    except Exception:
                        # Preview will be rendered normally after the UI opens.
                        first_preview = None
                except Exception as exc:
                    first_error = str(exc)
        except Exception as exc:
            error = str(exc)
        self._prefetch_queue.put((
            pages, temp_dir, error, first_data, first_error,
            first_preview, first_clean_key, first_cleaned,
        ))

    def _poll_prefetch(self):
        self._prefetch_poll_id = None
        if self._closing:
            return
        try:
            payload = self._prefetch_queue.get_nowait()
        except queue.Empty:
            try:
                self._prefetch_poll_id = self.after(10, self._poll_prefetch)
            except Exception:
                pass
            return
        self._on_prefetched(*payload)

    def _on_prefetched(self, pages, temp_dir, error, first_data, first_error,
                       first_preview, first_clean_key, first_cleaned):
        if self._closing:
            return
        self._temp_dir = temp_dir or ""
        if error:
            self._show_canvas_message(f"Gagal memuat halaman:\n{error}", COLOR_RED)
            self._set_status(error, COLOR_RED)
            return
        if not pages:
            message = "Tidak ada halaman gambar yang ditemukan."
            self._show_canvas_message(message, COLOR_RED)
            self._set_status(message, COLOR_RED)
            return
        self.pages = [_EditorPage(info) for info in pages]
        self.page_count_lbl.configure(text=str(len(self.pages)))
        self._build_page_items()
        self._set_status(
            f"{len(self.pages)} halaman siap. Pilih balon untuk mengedit.",
            COLOR_GREEN,
        )
        page0 = self.pages[0]
        if first_data is not None:
            self._apply_page_data(page0, first_data)
            if first_preview is not None:
                page0.preview_pil = first_preview
                page0.preview_rev = page0.rev
                self._store_clean_base(page0, first_clean_key, first_cleaned)
        elif first_error:
            page0.error = first_error
        self._select_page(0)
        page0 = self.pages[0]
        if page0.loaded:
            if not self._selected_bid and page0.boxes:
                self._selected_bid = "1"
                self._refresh_inspector()
            if page0.preview_pil is not None and page0.preview_rev == page0.rev:
                self._refresh_canvas_image(force=True)
                self._redraw_overlays()
                self._set_status("Pratinjau siap.", COLOR_GREEN)
            self._update_page_summary()
        elif page0.error:
            self._show_canvas_message(f"Gagal memuat halaman:\n{page0.error}", COLOR_RED)
            self._set_status(page0.error, COLOR_RED)
        else:
            self._start_page_load(0)
            self._show_canvas_message("Mendeteksi balon...")
        self._update_nav_buttons()

    def _discover_worker(self):
        pages, temp_dir, error = _discover_pages(self.input_path)
        self._post_ui(self._on_pages_discovered, pages, temp_dir, error)

    def _on_pages_discovered(self, pages, temp_dir, error):
        if self._closing:
            return
        self._temp_dir = temp_dir or ""
        if error:
            self._show_canvas_message(f"Gagal memuat halaman:\n{error}", COLOR_RED)
            self._set_status(error, COLOR_RED)
            return
        self.pages = [_EditorPage(info) for info in pages]
        self.page_count_lbl.configure(text=str(len(self.pages)))
        self._build_page_items()
        self._set_status(
            f"{len(self.pages)} halaman siap. Pilih balon untuk mengedit.",
            COLOR_GREEN,
        )
        if self.pages:
            self._select_page(0)
        self._update_nav_buttons()

    def _build_page_items(self):
        for child in self.pages_scroll.winfo_children():
            child.destroy()
        self._page_items = {}
        for page in self.pages:
            card = ctk.CTkFrame(
                self.pages_scroll, fg_color=COLOR_CARD, corner_radius=RADIUS_SMALL,
                border_width=1, border_color=COLOR_BORDER, cursor="hand2",
            )
            card.pack(fill="x", padx=3, pady=3)
            card.grid_columnconfigure(1, weight=1)

            if page.thumb_pil is not None:
                page.thumb_ctk = ctk.CTkImage(
                    light_image=page.thumb_pil, dark_image=page.thumb_pil,
                    size=(52, 72),
                )
                thumb = ctk.CTkLabel(
                    card, text="", image=page.thumb_ctk, width=52, height=72,
                    fg_color=COLOR_WIDGET, corner_radius=RADIUS_SMALL,
                )
            else:
                thumb = ctk.CTkLabel(
                    card, text="?", width=52, height=72,
                    font=FONT_DIALOG_TITLE, text_color=COLOR_MUTED,
                    fg_color=COLOR_WIDGET, corner_radius=RADIUS_SMALL,
                )
            thumb.grid(row=0, column=0, rowspan=3, padx=(6, 6), pady=6)

            name_lbl = ctk.CTkLabel(
                card, text=page.label, font=FONT_SMALL, text_color=COLOR_TEXT,
                anchor="w",
            )
            name_lbl.grid(row=0, column=1, sticky="ew", padx=(0, 6), pady=(7, 0))

            sub_lbl = ctk.CTkLabel(
                card, text="belum dimuat", font=FONT_CAPTION,
                text_color=COLOR_MUTED, anchor="w",
            )
            sub_lbl.grid(row=1, column=1, sticky="ew", padx=(0, 6), pady=(1, 0))

            badge_lbl = ctk.CTkLabel(
                card, text="", font=FONT_MONO_XS, text_color=COLOR_MUTED,
                anchor="w",
            )
            badge_lbl.grid(row=2, column=1, sticky="ew", padx=(0, 6), pady=(0, 6))

            for widget in (card, thumb, name_lbl, sub_lbl, badge_lbl):
                widget.bind(
                    "<Button-1>",
                    lambda _e, idx=page.index: self._select_page(idx),
                )
            self._page_items[page.index] = {
                "card": card, "thumb": thumb, "name": name_lbl,
                "sub": sub_lbl, "badge": badge_lbl,
            }
        self._refresh_all_page_items()

    def _refresh_all_page_items(self):
        for idx in list(self._page_items):
            self._refresh_page_item(idx)

    def _refresh_page_item(self, idx):
        item = self._page_items.get(idx)
        if not item or not (0 <= idx < len(self.pages)):
            return
        page = self.pages[idx]
        selected = idx == self._current_index
        if selected:
            item["card"].configure(
                fg_color=COLOR_SELECTED, border_color=COLOR_ACCENT,
                border_width=2,
            )
        else:
            item["card"].configure(
                fg_color=COLOR_CARD, border_color=COLOR_BORDER, border_width=1,
            )
        if not page.loaded:
            if page.loading:
                item["sub"].configure(text="mendeteksi balon...")
                item["badge"].configure(text="memuat", text_color=COLOR_ORANGE)
            elif page.error:
                item["sub"].configure(text="gagal dimuat")
                item["badge"].configure(text="error", text_color=COLOR_RED)
            else:
                item["sub"].configure(text="belum dimuat")
                item["badge"].configure(text="", text_color=COLOR_MUTED)
            return
        edits = self._page_edit_count(page)
        item["sub"].configure(text=f"{len(page.boxes)} balon")
        if edits:
            item["badge"].configure(
                text=f"✎ {edits} edit", text_color=COLOR_YELLOW,
            )
        else:
            item["badge"].configure(
                text="bersih · siap render", text_color=COLOR_GREEN,
            )

    def _page_edit_count(self, page):
        count = 0
        for bid, ov in page.overrides.items():
            try:
                b = int(bid)
            except Exception:
                continue
            if _effective_patch(
                page.base_text(b), page.base_box(b), ov
            ):
                count += 1
        return count

    def _select_page(self, idx):
        if not (0 <= idx < len(self.pages)):
            return
        if idx == self._current_index:
            return
        self._flush_save(force=True)
        self._current_index = idx
        self._selected_bid = None
        page = self.pages[idx]
        self._refresh_all_page_items()
        self._refresh_page_header()
        self._refresh_inspector()
        self._update_nav_buttons()
        if page.error:
            self._show_canvas_message(f"Gagal memuat halaman:\n{page.error}", COLOR_RED)
            return
        if not page.loaded:
            if not page.loading:
                self._start_page_load(idx)
            self._show_canvas_message("Mendeteksi balon...")
            self._redraw_overlays()
            return
        self._fit_pending = True
        self._ensure_canvas_fit()
        self._preview_token_bump(page)
        self._start_preview(page.index)

    def _start_page_load(self, idx):
        if not (0 <= idx < len(self.pages)):
            return
        page = self.pages[idx]
        if page.loading or page.loaded:
            return
        page.loading = True
        page.error = ""
        self._refresh_page_item(idx)
        threading.Thread(
            target=self._load_page_worker, args=(idx,), daemon=True
        ).start()

    def _load_page_data(self, path, sfx_name):
        """Decode, detect and fetch cached translations/overrides for one page."""
        img = cv2.imdecode(
            np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if img is None:
            raise ValueError("gambar tidak dapat dibaca")
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        signature = translation_cache.image_signature(img)
        with self._detect_lock:
            boxes, shape_masks, modes, hints, kinds = (
                translator._detect_page_units(
                    img, self.yolo_model, sfx_name or path
                )
            )
        boxes = [[int(v) for v in b] for b in boxes]
        mode_map = {
            tuple(int(v) for v in b): m for b, m in zip(boxes, modes)
        }
        hint_map = translator._hints_by_box(boxes, hints)
        kind_map = {
            tuple(int(v) for v in b): k for b, k in zip(boxes, kinds)
        }
        cached = {}
        overrides = {}
        if signature:
            cached = translation_cache.lookup(
                signature, self.target_language, boxes,
                self.source_language,
            )
            overrides = editor_store.get_page_overrides(
                signature, self.target_language, boxes,
                self.source_language,
            )
        return {
            "pil": pil,
            "width": pil.width,
            "height": pil.height,
            "signature": signature,
            "boxes": boxes,
            "shape_masks": shape_masks,
            "box_modes": mode_map,
            "text_hints": hint_map,
            "box_kinds": kind_map,
            "cached": cached,
            "overrides": overrides,
        }

    def _apply_page_data(self, page, data):
        """Populate a page object from ``_load_page_data`` output."""
        page.loading = False
        page.loaded = True
        page.error = ""
        page.pil_original = data["pil"]
        page.width = data["width"]
        page.height = data["height"]
        page.signature = data["signature"]
        page.boxes = data["boxes"]
        page.shape_masks = data["shape_masks"]
        page.box_modes = data["box_modes"]
        page.text_hints = data["text_hints"]
        page.box_kinds = data["box_kinds"]
        page.cached_translations = data["cached"]
        page.overrides = {}
        for key, ov in (data["overrides"] or {}).items():
            if not isinstance(ov, dict):
                continue
            base_box = page.base_box(key)
            page.overrides[str(key)] = {
                "box": list(ov.get("box") or base_box),
                "text": ov.get("text"),
                "draw_box": list(ov["draw_box"]) if ov.get("draw_box") else None,
                "font_size": int(ov.get("font_size") or 0),
                "align": ov.get("align") or "center",
            }
        page.rev = 0
        page.dirty = False
        page.preview_pil = None
        page.preview_rev = -1
        page.preview_error = ""
        page.clean_base_pil = None
        page.clean_base_key = None
        page.clean_base_cache = {}

    def _load_page_worker(self, idx):
        page = self.pages[idx]
        try:
            data = self._load_page_data(page.path, page.sfx_name)
            self._post_ui(self._on_page_loaded, idx, data, None)
        except Exception as exc:
            self._post_ui(self._on_page_loaded, idx, None, str(exc))

    def _on_page_loaded(self, idx, data, error):
        if self._closing or not (0 <= idx < len(self.pages)):
            return
        page = self.pages[idx]
        page.loading = False
        if error or data is None:
            page.error = error or "gagal memuat halaman"
            self._refresh_page_item(idx)
            if idx == self._current_index:
                self._show_canvas_message(
                    f"Gagal memuat halaman:\n{page.error}", COLOR_RED,
                )
            return
        self._apply_page_data(page, data)
        self._refresh_page_item(idx)
        if idx == self._current_index:
            self._refresh_page_header()
            if not self._selected_bid and page.boxes:
                self._selected_bid = "1"
            self._refresh_inspector()
            self._fit_pending = True
            self._ensure_canvas_fit()
            self._start_preview(idx)
            self._update_page_summary()

    # ==========================================
    # ✦ PAGE HEADER / NAVIGATION / STATUS ✦
    # ==========================================
    def _refresh_page_header(self):
        if not (0 <= self._current_index < len(self.pages)):
            self.page_title_lbl.configure(text="—")
            self.page_meta_lbl.configure(text="")
            return
        page = self.pages[self._current_index]
        self.page_title_lbl.configure(
            text=f"Halaman {self._current_index + 1}/{len(self.pages)} · {page.label}"
        )
        if page.loaded:
            edits = self._page_edit_count(page)
            cached_count = len(page.cached_translations)
            self.page_meta_lbl.configure(
                text=f"{len(page.boxes)} balon · {cached_count} terjemahan cache"
                     + (f" · {edits} edit manual" if edits else "")
            )
        else:
            self.page_meta_lbl.configure(text="memuat data balon...")
        self.header_badge.configure(
            text=f"[{self._current_index + 1}/{len(self.pages)}]"
        )

    def _update_page_summary(self):
        if not (0 <= self._current_index < len(self.pages)):
            self.page_summary.configure(text="")
            return
        page = self.pages[self._current_index]
        if not page.loaded:
            self.page_summary.configure(text="")
            return
        edits = self._page_edit_count(page)
        cache_n = len(page.cached_translations)
        self.page_summary.configure(
            text=f"{len(page.boxes)} balon terdeteksi · {cache_n} cache AI · "
                 f"{edits} edit manual"
        )

    def _update_nav_buttons(self):
        has_prev = self._current_index > 0
        has_next = self._current_index < len(self.pages) - 1
        self.btn_prev_page.configure(state="normal" if has_prev else "disabled")
        self.btn_next_page.configure(state="normal" if has_next else "disabled")
        can_act = bool(self.pages) and not self._rendering
        self.btn_render_page.configure(state="normal" if can_act else "disabled")
        self.btn_render_all.configure(state="normal" if can_act else "disabled")

    def _prev_page(self):
        if self._current_index > 0:
            self._select_page(self._current_index - 1)

    def _next_page(self):
        if self._current_index < len(self.pages) - 1:
            self._select_page(self._current_index + 1)

    def _set_status(self, text, color=COLOR_GRAY):
        try:
            self.footer_status.configure(text=text, text_color=color)
        except Exception:
            pass

    def _show_canvas_message(self, text, color=COLOR_GRAY):
        try:
            self.canvas.delete("overlay")
            self.canvas.delete("placeholder")
            self.canvas.delete("image")
            self._image_item = None
            self._scaled_key = None
            self.canvas.create_text(
                max(1, self._canvas_w // 2), max(1, self._canvas_h // 2),
                text=text, fill=color, font=(FONT_UI, 12, "bold"),
                justify="center", tags="placeholder",
            )
        except Exception:
            pass

    # ==========================================
    # ✦ CANVAS RENDERING & INTERACTION ✦
    # ==========================================
    def _ensure_canvas_fit(self):
        try:
            cw = max(1, self.canvas.winfo_width())
            ch = max(1, self.canvas.winfo_height())
            self._canvas_w, self._canvas_h = cw, ch
        except Exception:
            return
        if self._fit_pending:
            self._fit_view()

    def _on_canvas_configure(self, event):
        self._canvas_w = max(1, int(event.width))
        self._canvas_h = max(1, int(event.height))
        if self._current_index < 0 or not self.pages[self._current_index].loaded:
            self._show_canvas_message("Menyiapkan halaman...")
            return
        if self._fit_pending:
            self._fit_view()
        else:
            self._redraw_overlays()

    def _fit_view(self):
        page = self._current_page()
        if not page or not page.loaded or not page.pil_original:
            return
        # A prefetch-triggered fit can run before the withdrawn toplevel and
        # canvas are mapped.  winfo_width()/height() then still report
        # placeholder values (often 1x1), which would clamp the zoom to the 4%
        # minimum and clear _fit_pending, leaving the page tiny even after the
        # real <Configure> arrives.  Keep the fit pending until the canvas is
        # visible with a usable size.
        try:
            if not self.winfo_ismapped() or not self.canvas.winfo_ismapped():
                return
            cw = int(self.canvas.winfo_width())
            ch = int(self.canvas.winfo_height())
        except Exception:
            return
        if cw <= 1 or ch <= 1:
            return
        self._canvas_w, self._canvas_h = cw, ch
        w = max(1, page.pil_original.width)
        h = max(1, page.pil_original.height)
        zoom = min(cw / w, ch / h) * 0.95
        self._zoom = _clamp(zoom, 0.04, self._max_zoom(page))
        self._pan_x = (cw - w * self._zoom) / 2.0
        self._pan_y = (ch - h * self._zoom) / 2.0
        self._fit_pending = False
        self._refresh_canvas_image(force=True)
        self._redraw_overlays()

    def _max_zoom(self, page):
        if not page or not page.pil_original:
            return 4.0
        longest = max(1, max(page.pil_original.width, page.pil_original.height))
        return max(0.5, min(4.0, 4096.0 / longest))

    def _zoom_step(self, factor):
        page = self._current_page()
        if not page or not page.loaded:
            return
        cx = self._canvas_w / 2.0
        cy = self._canvas_h / 2.0
        self._zoom_at(factor, cx, cy)

    def _zoom_at(self, factor, cx, cy):
        page = self._current_page()
        if not page or not page.loaded:
            return
        ix = (cx - self._pan_x) / max(1e-6, self._zoom)
        iy = (cy - self._pan_y) / max(1e-6, self._zoom)
        new_zoom = _clamp(
            self._zoom * factor, 0.04, self._max_zoom(page)
        )
        if abs(new_zoom - self._zoom) < 1e-5:
            return
        self._zoom = new_zoom
        self._pan_x = cx - ix * new_zoom
        self._pan_y = cy - iy * new_zoom
        self._fit_pending = False
        self._refresh_canvas_image(force=True)
        self._redraw_overlays()

    def _on_mouse_wheel(self, event, direction=None):
        if direction is None:
            delta = getattr(event, "delta", 0)
            if delta == 0:
                return
            direction = 1 if delta > 0 else -1
        cx = getattr(event, "x", self._canvas_w // 2)
        cy = getattr(event, "y", self._canvas_h // 2)
        factor = 1.14 if direction > 0 else 1 / 1.14
        self._zoom_at(factor, cx, cy)

    def _refresh_canvas_image(self, force=False):
        page = self._current_page()
        if not page or not page.loaded or not page.pil_original:
            return
        if self._view_mode == "asli" or page.preview_pil is None:
            source = page.pil_original
        else:
            source = page.preview_pil
        target_w = max(1, int(round(source.width * self._zoom)))
        target_h = max(1, int(round(source.height * self._zoom)))
        key = (
            page.index, self._view_mode, id(source),
            source.width, source.height, target_w, target_h,
        )
        if force or key != self._scaled_key:
            if target_w == source.width and target_h == source.height:
                scaled = source
            else:
                resample = (
                    Image.LANCZOS if target_w <= source.width * 1.25
                    else Image.BILINEAR
                )
                scaled = source.resize((target_w, target_h), resample)
            self._scaled_photo = ImageTk.PhotoImage(scaled)
            self._scaled_key = key
            try:
                self.canvas.delete("placeholder")
            except Exception:
                pass
            if self._image_item is None:
                self._image_item = self.canvas.create_image(
                    self._pan_x, self._pan_y, anchor="nw",
                    image=self._scaled_photo, tags="image",
                )
            else:
                try:
                    self.canvas.itemconfigure(
                        self._image_item, image=self._scaled_photo,
                    )
                except Exception:
                    self._image_item = self.canvas.create_image(
                        self._pan_x, self._pan_y, anchor="nw",
                        image=self._scaled_photo, tags="image",
                    )
            try:
                self.canvas.tag_lower(self._image_item)
            except Exception:
                pass
        else:
            try:
                self.canvas.coords(self._image_item, self._pan_x, self._pan_y)
            except Exception:
                pass
        try:
            self.zoom_lbl.configure(text=f"{int(round(self._zoom * 100))}%")
        except Exception:
            pass

    def _img_to_canvas(self, ix, iy):
        return (
            self._pan_x + ix * self._zoom,
            self._pan_y + iy * self._zoom,
        )

    def _canvas_to_img(self, cx, cy):
        return (
            (cx - self._pan_x) / max(1e-6, self._zoom),
            (cy - self._pan_y) / max(1e-6, self._zoom),
        )

    def _redraw_overlays(self):
        try:
            self.canvas.delete("overlay")
        except Exception:
            return
        self._handle_positions = {}
        page = self._current_page()
        if not page or not page.loaded or not self._show_boxes:
            return
        selected_box = None
        for bid_int, base_box in enumerate(page.boxes, start=1):
            bid = str(bid_int)
            ov = page.overrides.get(bid) or {}
            box = ov.get("draw_box") or base_box
            try:
                x1, y1, x2, y2 = [int(v) for v in box[:4]]
            except Exception:
                continue
            cx1, cy1 = self._img_to_canvas(x1, y1)
            cx2, cy2 = self._img_to_canvas(x2, y2)
            selected = bid == self._selected_bid
            patch = _effective_patch(
                page.base_text(bid), base_box, ov
            )
            edited = bool(patch)
            if selected:
                color = COLOR_ACCENT
                width = 2.5
            elif edited:
                color = COLOR_YELLOW
                width = 1.6
            else:
                color = _BOX_NORMAL
                width = 1.2
            dash = () if (selected or ov.get("draw_box")) else (4, 3)
            self.canvas.create_rectangle(
                cx1, cy1, cx2, cy2, outline=color, width=width,
                dash=dash, tags="overlay",
            )
            # Label chip
            label = str(bid_int) + ("✎" if edited else "")
            if selected:
                bg, fg = COLOR_ACCENT, COLOR_ACCENT_FG
            elif edited:
                bg, fg = COLOR_YELLOW, COLOR_ACCENT_FG
            else:
                bg, fg = COLOR_DARK_BTN, COLOR_TEXT
            lx = _clamp(cx1 + 2, 2, max(2, self._canvas_w - 28))
            ly = _clamp(cy1 + 2, 2, max(2, self._canvas_h - 20))
            chip_w = max(20, len(label) * 8 + 10)
            self.canvas.create_rectangle(
                lx, ly, lx + chip_w, ly + 17, fill=bg, outline="",
                tags="overlay",
            )
            self.canvas.create_text(
                lx + chip_w / 2.0, ly + 8.5, text=label,
                fill=fg, font=("Inter", 8, "bold"), tags="overlay",
            )
            if selected:
                selected_box = box

        if selected_box is not None:
            self._draw_handles(selected_box)
        # Make sure overlay stays above the image.
        try:
            self.canvas.tag_raise("overlay")
        except Exception:
            pass

    def _draw_handles(self, box):
        try:
            x1, y1, x2, y2 = [float(v) for v in box[:4]]
        except Exception:
            return
        cx1, cy1 = self._img_to_canvas(x1, y1)
        cx2, cy2 = self._img_to_canvas(x2, y2)
        # Tiny on-screen boxes would have overlapping handles covering the
        # whole bubble; hide them until the user zooms in so dragging moves
        # the bubble instead of accidentally resizing it.
        if abs(cx2 - cx1) < 24 or abs(cy2 - cy1) < 24:
            return
        mx = (cx1 + cx2) / 2.0
        my = (cy1 + cy2) / 2.0
        points = {
            "nw": (cx1, cy1), "n": (mx, cy1), "ne": (cx2, cy1),
            "e": (cx2, my), "se": (cx2, cy2), "s": (mx, cy2),
            "sw": (cx1, cy2), "w": (cx1, my),
        }
        size = 4.5
        for name, (px, py) in points.items():
            self._handle_positions[name] = (px, py)
            self.canvas.create_rectangle(
                px - size, py - size, px + size, py + size,
                fill=COLOR_ACCENT, outline=COLOR_ACCENT_FG, width=1,
                tags="overlay",
            )

    def _canvas_focus(self, _event=None):
        try:
            self.canvas.focus_set()
        except Exception:
            pass

    def _hit_handle(self, cx, cy):
        best = None
        best_dist = 9.0
        for name, (px, py) in self._handle_positions.items():
            dist = max(abs(cx - px), abs(cy - py))
            if dist <= best_dist:
                best_dist = dist
                best = name
        return best

    def _hit_bubble(self, cx, cy):
        page = self._current_page()
        if not page or not page.loaded:
            return None
        ix, iy = self._canvas_to_img(cx, cy)
        candidates = []
        for bid_int, base_box in enumerate(page.boxes, start=1):
            bid = str(bid_int)
            ov = page.overrides.get(bid) or {}
            box = ov.get("draw_box") or base_box
            try:
                x1, y1, x2, y2 = [float(v) for v in box[:4]]
            except Exception:
                continue
            if x1 <= ix <= x2 and y1 <= iy <= y2:
                area = max(1.0, (x2 - x1) * (y2 - y1))
                candidates.append((area, bid))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1]

    def _on_canvas_press(self, event):
        page = self._current_page()
        if not page or not page.loaded:
            return
        handle = self._hit_handle(event.x, event.y)
        if handle and self._selected_bid:
            ov = page.overrides.get(self._selected_bid) or {}
            box = ov.get("draw_box") or page.base_box(self._selected_bid)
            self._drag = {
                "mode": "resize",
                "bid": self._selected_bid,
                "handle": handle,
                "orig": [float(v) for v in box[:4]],
                "start_img": self._canvas_to_img(event.x, event.y),
            }
            return
        bid = self._hit_bubble(event.x, event.y)
        if bid:
            if bid != self._selected_bid:
                self._selected_bid = bid
                self._refresh_inspector()
                self._redraw_overlays()
            page = self._current_page()
            ov = page.overrides.get(bid) or {}
            box = ov.get("draw_box") or page.base_box(bid)
            self._drag = {
                "mode": "move",
                "bid": bid,
                "orig": [float(v) for v in box[:4]],
                "start_img": self._canvas_to_img(event.x, event.y),
            }
        else:
            # Pan on empty area.
            self._pan_drag = {
                "start_x": event.x, "start_y": event.y,
                "pan_x": self._pan_x, "pan_y": self._pan_y,
                "moved": False,
            }
            try:
                self.canvas.configure(cursor="fleur")
            except Exception:
                pass

    def _on_canvas_drag(self, event):
        if self._pan_drag is not None:
            dx = event.x - self._pan_drag["start_x"]
            dy = event.y - self._pan_drag["start_y"]
            if abs(dx) + abs(dy) > 1:
                self._pan_drag["moved"] = True
            self._pan_x = self._pan_drag["pan_x"] + dx
            self._pan_y = self._pan_drag["pan_y"] + dy
            self._refresh_canvas_image()
            self._redraw_overlays()
            return
        if not self._drag:
            return
        page = self._current_page()
        if not page or not page.loaded:
            return
        ix, iy = self._canvas_to_img(event.x, event.y)
        sx, sy = self._drag["start_img"]
        ox1, oy1, ox2, oy2 = self._drag["orig"]
        w, h = float(page.width), float(page.height)
        min_size = 16.0
        if self._drag["mode"] == "move":
            dx = ix - sx
            dy = iy - sy
            bw = ox2 - ox1
            bh = oy2 - oy1
            nx1 = _clamp(ox1 + dx, 0.0, max(0.0, w - bw))
            ny1 = _clamp(oy1 + dy, 0.0, max(0.0, h - bh))
            new_box = [nx1, ny1, nx1 + bw, ny1 + bh]
        else:
            handle = self._drag["handle"]
            nx1, ny1, nx2, ny2 = ox1, oy1, ox2, oy2
            if "w" in handle:
                nx1 = _clamp(ix, 0.0, nx2 - min_size)
            if "e" in handle:
                nx2 = _clamp(ix, nx1 + min_size, w)
            if "n" in handle:
                ny1 = _clamp(iy, 0.0, ny2 - min_size)
            if "s" in handle:
                ny2 = _clamp(iy, ny1 + min_size, h)
            new_box = [nx1, ny1, nx2, ny2]
        new_box = [int(round(v)) for v in new_box]
        self._apply_draw_box(page, self._drag["bid"], new_box)
        self._redraw_overlays()
        self._sync_position_entries(new_box)

    def _apply_draw_box(self, page, bid, box):
        self._set_override(
            page, bid, draw_box=list(box), silent_preview=True, fast=True,
        )

    def _on_canvas_release(self, _event):
        if self._pan_drag is not None:
            moved = self._pan_drag.get("moved")
            self._pan_drag = None
            try:
                self.canvas.configure(cursor="crosshair")
            except Exception:
                pass
            if not moved:
                # Click on empty area clears selection.
                if self._selected_bid is not None:
                    self._selected_bid = None
                    self._refresh_inspector()
                    self._redraw_overlays()
            return
        if self._drag:
            self._drag = None
            page = self._current_page()
            if page and page.loaded:
                self._refresh_page_item(page.index)
                self._refresh_page_header()
                self._update_page_summary()
                self._refresh_inspector_status()
            self._schedule_preview(delay=120)
            self._schedule_autosave(delay=150)

    def _start_pan(self, event):
        self._pan_drag = {
            "start_x": event.x, "start_y": event.y,
            "pan_x": self._pan_x, "pan_y": self._pan_y,
            "moved": False,
        }
        try:
            self.canvas.configure(cursor="fleur")
        except Exception:
            pass

    def _on_pan_drag(self, event):
        if self._pan_drag is None:
            return
        dx = event.x - self._pan_drag["start_x"]
        dy = event.y - self._pan_drag["start_y"]
        self._pan_x = self._pan_drag["pan_x"] + dx
        self._pan_y = self._pan_drag["pan_y"] + dy
        self._refresh_canvas_image()
        self._redraw_overlays()

    def _end_pan(self, _event=None):
        self._pan_drag = None
        try:
            self.canvas.configure(cursor="crosshair")
        except Exception:
            pass

    def _set_view_mode(self, mode):
        self._view_mode = "asli" if mode == "asli" else "hasil"
        self._refresh_view_buttons()
        page = self._current_page()
        if page and page.loaded and self._view_mode == "hasil":
            if page.preview_pil is None or page.preview_rev != page.rev:
                self._start_preview(page.index)
        self._refresh_canvas_image(force=True)
        self._redraw_overlays()

    def _toggle_view_mode(self):
        self._set_view_mode("asli" if self._view_mode == "hasil" else "hasil")

    def _refresh_view_buttons(self):
        for mode, btn in (
            ("hasil", self.btn_view_after), ("asli", self.btn_view_before),
        ):
            active = self._view_mode == mode
            if active:
                btn.configure(
                    fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
                    text_color=COLOR_ACCENT_FG, border_width=0,
                )
            else:
                btn.configure(
                    fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
                    text_color=COLOR_TEXT, border_width=1,
                    border_color=COLOR_BORDER_STRONG,
                )

    def _toggle_boxes(self):
        self._show_boxes = not self._show_boxes
        self.btn_boxes.configure(
            text="Kotak ✓" if self._show_boxes else "Kotak ✕",
            text_color=COLOR_ACCENT if self._show_boxes else COLOR_MUTED,
        )
        self._redraw_overlays()

    # ==========================================
    # ✦ INSPECTOR ✦
    # ==========================================
    def _current_page(self):
        if 0 <= self._current_index < len(self.pages):
            return self.pages[self._current_index]
        return None

    def _set_inspector_enabled(self, enabled):
        state = "normal" if enabled else "disabled"
        for widget in getattr(self, "_inspector_widgets", []):
            try:
                widget.configure(state=state)
            except Exception:
                pass
        if not enabled:
            for key in ("left", "center", "right"):
                btn = self.align_buttons.get(key)
                if btn:
                    btn.configure(
                        fg_color=COLOR_DARK_BTN,
                        hover_color=COLOR_DARK_BTN_HOVER,
                        text_color=COLOR_MUTED, border_width=1,
                        border_color=COLOR_BORDER,
                    )
        self._refresh_view_buttons()

    def _get_override(self, page, bid):
        ov = page.overrides.get(str(bid))
        if not isinstance(ov, dict):
            return None
        return {
            "box": list(ov.get("box") or page.base_box(bid)),
            "text": ov.get("text"),
            "draw_box": list(ov["draw_box"]) if ov.get("draw_box") else None,
            "font_size": int(ov.get("font_size") or 0),
            "align": str(ov.get("align") or "center"),
        }

    def _set_override(self, page, bid, silent_preview=False, fast=False,
                      **changes):
        bid = str(bid)
        ov = self._get_override(page, bid) or {
            "box": page.base_box(bid),
            "text": None,
            "draw_box": None,
            "font_size": 0,
            "align": "center",
        }
        ov.update(changes)
        # Normalise types.
        ov["box"] = [int(v) for v in (ov.get("box") or page.base_box(bid))]
        if ov.get("draw_box"):
            ov["draw_box"] = [int(v) for v in ov["draw_box"][:4]]
        else:
            ov["draw_box"] = None
        ov["font_size"] = max(0, int(ov.get("font_size") or 0))
        if ov["font_size"] < 6:
            ov["font_size"] = 0
        if ov.get("align") not in ("left", "center", "right"):
            ov["align"] = "center"
        text = ov.get("text")
        if isinstance(text, str):
            text = text.strip()
            if not text:
                text = None
        else:
            text = None
        ov["text"] = text
        patch = _effective_patch(
            page.base_text(bid), page.base_box(bid), ov
        )
        new_entry = ov if patch else None
        old_entry = page.overrides.get(bid)
        if new_entry is None:
            if old_entry is None:
                return False
            page.overrides.pop(bid, None)
        else:
            if old_entry == new_entry:
                return False
            page.overrides[bid] = new_entry
        page.rev += 1
        page.dirty = True
        if fast:
            return True
        self._refresh_page_item(page.index)
        self._refresh_page_header()
        self._update_page_summary()
        self._refresh_inspector_status()
        self._redraw_overlays()
        if not silent_preview:
            self._schedule_preview()
        self._schedule_autosave()
        return True

    def _selected_page_bid(self):
        page = self._current_page()
        bid = self._selected_bid
        if not page or not page.loaded or not bid:
            return None, None
        if bid not in {str(i) for i in range(1, len(page.boxes) + 1)}:
            return page, None
        return page, bid

    def _refresh_inspector(self):
        page, bid = self._selected_page_bid()
        self._sync_inspector = True
        try:
            if not page or not page.loaded:
                self._set_inspector_enabled(False)
                self.sel_title_lbl.configure(text="Pilih balon di halaman")
                self.sel_sub_lbl.configure(
                    text="Klik kotak balon untuk mulai mengedit."
                    if page and not page.loaded else
                    "Tidak ada halaman aktif."
                )
                self.sel_status_lbl.configure(text="")
                self._set_base_text("")
                self._set_edit_text("")
                for key in ("x1", "y1", "x2", "y2"):
                    self.pos_entries[key][1].set("")
                self.font_slider.set(0)
                self.font_lbl.configure(text="Otomatis")
                self._paint_align("center")
                return
            if not page.boxes:
                self._set_inspector_enabled(False)
                self.sel_title_lbl.configure(text="Tidak ada balon")
                self.sel_sub_lbl.configure(
                    text="Halaman ini tidak memiliki balon teks yang terdeteksi."
                )
                self.sel_status_lbl.configure(text="")
                self._set_base_text("")
                self._set_edit_text("")
                return
            if bid is None:
                self._set_inspector_enabled(False)
                self.sel_title_lbl.configure(text="Pilih balon di halaman")
                self.sel_sub_lbl.configure(
                    text=f"{len(page.boxes)} balon tersedia. Klik salah satu kotak "
                         "pada kanvas."
                )
                self.sel_status_lbl.configure(text="")
                self._set_base_text("")
                self._set_edit_text("")
                return

            self._set_inspector_enabled(True)
            idx = int(bid)
            base_box = page.base_box(bid)
            base_text = page.base_text(bid)
            ov = self._get_override(page, bid) or {
                "box": base_box, "text": None, "draw_box": None,
                "font_size": 0, "align": "center",
            }
            patch = _effective_patch(base_text, base_box, ov)
            self.sel_title_lbl.configure(text=f"Balon #{idx}")
            if patch:
                changed = []
                if "text" in patch:
                    changed.append("teks")
                if "draw_box" in patch:
                    changed.append("posisi")
                if "font_size" in patch:
                    changed.append("font")
                if "align" in patch:
                    changed.append("perataan")
                status = "MANUAL · " + ", ".join(changed)
                status_color = COLOR_YELLOW
            elif base_text:
                status = "CACHE AI"
                status_color = COLOR_GREEN
            else:
                status = "BELUM ADA TEKS"
                status_color = COLOR_ORANGE
            self.sel_status_lbl.configure(text=status, text_color=status_color)
            self.sel_sub_lbl.configure(
                text=f"Kotak deteksi: {base_box[0]}, {base_box[1]}, "
                     f"{base_box[2]}, {base_box[3]}  ·  "
                     f"{max(1, base_box[2]-base_box[0])}×{max(1, base_box[3]-base_box[1])} px"
            )
            self._set_base_text(base_text or "(belum ada terjemahan cache)")
            edit_text = ov.get("text")
            if edit_text is None:
                edit_text = base_text
            self._set_edit_text(edit_text or "")
            eff_box = ov.get("draw_box") or base_box
            self._sync_position_entries(eff_box)
            fs = int(ov.get("font_size") or 0)
            self._sync_font(fs)
            self._paint_align(ov.get("align") or "center")
            self._refresh_skip_button(ov, base_text)
            self._refresh_inspector_status()
        finally:
            self._sync_inspector = False

    def _refresh_inspector_status(self):
        page, bid = self._selected_page_bid()
        if not page or bid is None:
            return
        base_text = page.base_text(bid)
        ov = self._get_override(page, bid) or {
            "box": page.base_box(bid), "text": None, "draw_box": None,
            "font_size": 0, "align": "center",
        }
        patch = _effective_patch(base_text, page.base_box(bid), ov)
        if patch:
            self.sel_status_lbl.configure(
                text=f"MANUAL · {len(patch)} perubahan", text_color=COLOR_YELLOW,
            )
        elif base_text:
            self.sel_status_lbl.configure(text="CACHE AI", text_color=COLOR_GREEN)
        else:
            self.sel_status_lbl.configure(
                text="BELUM ADA TEKS", text_color=COLOR_ORANGE,
            )
        self._refresh_skip_button(ov, base_text)

    def _refresh_skip_button(self, ov, base_text):
        is_skip = str(ov.get("text") or "").strip().upper() == "SKIP"
        if is_skip:
            self.btn_skip.configure(
                text="Batal SKIP", fg_color=COLOR_ORANGE,
                hover_color=COLOR_YELLOW, text_color=COLOR_ACCENT_FG,
            )
        else:
            self.btn_skip.configure(
                text="SKIP", fg_color=COLOR_DARK_BTN,
                hover_color=COLOR_DARK_BTN_HOVER, text_color=COLOR_TEXT,
            )

    def _set_base_text(self, text):
        try:
            self.base_textbox.configure(state="normal")
            self.base_textbox.delete("1.0", "end")
            if text:
                self.base_textbox.insert("1.0", text)
            self.base_textbox.configure(state="disabled")
        except Exception:
            pass

    def _set_edit_text(self, text):
        try:
            self.text_edit.delete("1.0", "end")
            if text:
                self.text_edit.insert("1.0", text)
        except Exception:
            pass

    def _sync_position_entries(self, box):
        try:
            for key, value in zip(("x1", "y1", "x2", "y2"), box[:4]):
                self.pos_entries[key][1].set(str(int(round(value))))
        except Exception:
            pass

    def _sync_font(self, size):
        size = int(size or 0)
        try:
            self.font_slider.set(size)
        except Exception:
            pass
        self.font_lbl.configure(
            text="Otomatis (0)" if size <= 0 else f"{size} px"
        )

    def _paint_align(self, align):
        for key, btn in self.align_buttons.items():
            if key == align:
                btn.configure(
                    fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
                    text_color=COLOR_ACCENT_FG, border_width=0,
                )
            else:
                btn.configure(
                    fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
                    text_color=COLOR_TEXT, border_width=1,
                    border_color=COLOR_BORDER_STRONG,
                )

    # ---- Inspector callbacks ----
    def _on_text_changed(self, _event=None):
        if self._sync_inspector:
            return
        page, bid = self._selected_page_bid()
        if not page or bid is None:
            return
        try:
            raw = self.text_edit.get("1.0", "end")
        except Exception:
            return
        text = raw.rstrip("\n")
        clean = text.strip()
        self._sync_inspector = True
        try:
            changed = self._set_override(
                page, bid, text=clean if clean else None,
                silent_preview=True, fast=True,
            )
        finally:
            self._sync_inspector = False
        if changed:
            self._schedule_typing_commit()

    def _on_text_commit(self, _event=None):
        self._on_text_changed(None)
        self._commit_text_edit(immediate=True)

    def _schedule_typing_commit(self, delay=650):
        if self._closing:
            return
        if self._typing_after_id:
            try:
                self.after_cancel(self._typing_after_id)
            except Exception:
                pass
        self._typing_after_id = self.after(delay, self._commit_text_edit)

    def _commit_text_edit(self, immediate=False):
        if self._typing_after_id:
            try:
                self.after_cancel(self._typing_after_id)
            except Exception:
                pass
            self._typing_after_id = None
        if self._closing:
            return
        page = self._current_page()
        if page and page.loaded:
            self._refresh_page_item(page.index)
            self._refresh_page_header()
            self._update_page_summary()
            self._refresh_inspector_status()
            self._redraw_overlays()
            self._schedule_preview(delay=20 if immediate else 60)
        self._schedule_autosave()

    def _reset_selected_text(self):
        page, bid = self._selected_page_bid()
        if not page or bid is None:
            return
        self._sync_inspector = True
        try:
            self._set_override(page, bid, text=None)
            self._set_edit_text(page.base_text(bid))
            self._refresh_skip_button(
                self._get_override(page, bid) or {}, page.base_text(bid)
            )
        finally:
            self._sync_inspector = False

    def _toggle_skip_selected(self):
        page, bid = self._selected_page_bid()
        if not page or bid is None:
            return
        ov = self._get_override(page, bid) or {}
        currently_skip = str(ov.get("text") or "").strip().upper() == "SKIP"
        self._sync_inspector = True
        try:
            if currently_skip:
                self._set_override(page, bid, text=None)
                self._set_edit_text(page.base_text(bid))
            else:
                self._set_override(page, bid, text="SKIP")
                self._set_edit_text("SKIP")
            self._refresh_skip_button(
                self._get_override(page, bid) or {}, page.base_text(bid)
            )
        finally:
            self._sync_inspector = False

    def _on_pos_commit(self, _event=None):
        if self._sync_inspector:
            return
        page, bid = self._selected_page_bid()
        if not page or bid is None:
            return
        try:
            vals = [int(float(self.pos_entries[k][1].get().strip()))
                    for k in ("x1", "y1", "x2", "y2")]
        except Exception:
            self._set_status("Koordinat harus berupa angka.", COLOR_RED)
            ov = self._get_override(page, bid) or {}
            self._sync_position_entries(
                ov.get("draw_box") or page.base_box(bid)
            )
            return
        x1, y1, x2, y2 = vals
        x1 = _clamp(x1, 0, max(0, page.width - 8))
        y1 = _clamp(y1, 0, max(0, page.height - 8))
        x2 = _clamp(x2, x1 + 8, page.width)
        y2 = _clamp(y2, y1 + 8, page.height)
        new_box = [int(x1), int(y1), int(x2), int(y2)]
        self._sync_inspector = True
        try:
            ov = self._get_override(page, bid) or {}
            base = page.base_box(bid)
            if new_box == base and not ov.get("draw_box"):
                # same as auto base: no manual position needed
                self._set_override(page, bid, draw_box=None)
            else:
                self._set_override(page, bid, draw_box=new_box)
            self._sync_position_entries(new_box)
        finally:
            self._sync_inspector = False

    def _auto_position_selected(self):
        page, bid = self._selected_page_bid()
        if not page or bid is None:
            return
        self._sync_inspector = True
        try:
            self._set_override(page, bid, draw_box=None)
            self._sync_position_entries(page.base_box(bid))
        finally:
            self._sync_inspector = False

    def _reset_selected_bubble(self):
        page, bid = self._selected_page_bid()
        if not page or bid is None:
            return
        self._sync_inspector = True
        try:
            page.overrides.pop(str(bid), None)
            page.rev += 1
            page.dirty = True
            self._refresh_page_item(page.index)
            self._refresh_page_header()
            self._update_page_summary()
            self._redraw_overlays()
            self._refresh_inspector()
        finally:
            self._sync_inspector = False
        self._schedule_autosave()
        self._schedule_preview()

    def _reset_current_page(self):
        page = self._current_page()
        if not page or not page.loaded:
            return
        if not page.overrides:
            self._set_status("Tidak ada edit manual di halaman ini.", COLOR_GRAY)
            return
        if not confirm(
            self,
            "Reset edit halaman",
            f"Hapus semua edit manual pada halaman {page.label}?\n\n"
            "Teks cache AI dan file output lama tidak dihapus.",
            confirm_text="RESET", cancel_text="BATAL", kind="warning",
        ):
            return
        page.overrides = {}
        page.rev += 1
        page.dirty = True
        self._selected_bid = None
        self._refresh_page_item(page.index)
        self._refresh_page_header()
        self._update_page_summary()
        self._refresh_inspector()
        self._redraw_overlays()
        self._schedule_autosave()
        self._schedule_preview()

    def _on_font_slider(self, value):
        if self._sync_inspector:
            return
        page, bid = self._selected_page_bid()
        if not page or bid is None:
            return
        size = int(round(float(value)))
        if size < 6:
            size = 0
        self._sync_inspector = True
        try:
            self._set_override(page, bid, font_size=size)
            self._sync_font(size)
        finally:
            self._sync_inspector = False

    def _nudge_font(self, delta):
        page, bid = self._selected_page_bid()
        if not page or bid is None:
            return
        ov = self._get_override(page, bid) or {}
        current = int(ov.get("font_size") or 0)
        if current <= 0:
            # Start from a sensible auto-ish size when nudging from auto.
            current = 24
        new_size = max(6, min(160, current + delta))
        self._sync_inspector = True
        try:
            self._set_override(page, bid, font_size=new_size)
            self._sync_font(new_size)
        finally:
            self._sync_inspector = False

    def _auto_font_selected(self):
        page, bid = self._selected_page_bid()
        if not page or bid is None:
            return
        self._sync_inspector = True
        try:
            self._set_override(page, bid, font_size=0)
            self._sync_font(0)
        finally:
            self._sync_inspector = False

    def _set_align_selected(self, align):
        page, bid = self._selected_page_bid()
        if not page or bid is None or align not in ("left", "center", "right"):
            return
        self._sync_inspector = True
        try:
            self._set_override(
                page, bid, align="center" if align == "center" else align,
            )
            # center is default; pruning removes it if nothing else remains
            self._paint_align(align)
        finally:
            self._sync_inspector = False

    def _nudge_selected(self, dx, dy, event=None):
        page, bid = self._selected_page_bid()
        if not page or bid is None:
            return "break"
        shift = 10 if (event is not None and (event.state & 0x1)) else 1
        ov = self._get_override(page, bid) or {}
        box = ov.get("draw_box") or page.base_box(bid)
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        bw, bh = x2 - x1, y2 - y1
        nx1 = _clamp(x1 + dx * shift, 0, max(0, page.width - bw))
        ny1 = _clamp(y1 + dy * shift, 0, max(0, page.height - bh))
        new_box = [nx1, ny1, nx1 + bw, ny1 + bh]
        self._sync_inspector = True
        try:
            self._set_override(page, bid, draw_box=new_box)
            self._sync_position_entries(new_box)
        finally:
            self._sync_inspector = False
        return "break"

    # ==========================================
    # ✦ PREVIEW RENDERING (OFFLINE) ✦
    # ==========================================
    def _preview_token_bump(self, page):
        page.preview_token += 1

    def _page_snapshot(self, page):
        """Immutable snapshot for a background offline render."""
        base = dict(page.cached_translations or {})
        override_cfg = getattr(config, "MANUAL_TRANSLATION_OVERRIDE", None) or {}
        if override_cfg:
            base.update(override_cfg)
        ovs = {}
        for key, ov in (page.overrides or {}).items():
            if not isinstance(ov, dict):
                continue
            patch = _effective_patch(page.base_text(key), page.base_box(key), ov)
            if patch:
                ovs[str(key)] = patch
        merged, layouts = editor_store.apply_overrides(base, ovs)
        coord = {
            str(i + 1): tuple(int(v) for v in box[:4])
            for i, box in enumerate(page.boxes)
        }
        active_ids = tuple(sorted(
            (
                str(num) for num, text in merged.items()
                if num in coord and _render_text_active(text)
            ),
            key=_bid_sort_key,
        ))
        clean_mode = str(
            getattr(config, "CLEAN_MODE", "lama") or "lama"
        ).strip().lower()
        clean_key = (
            page.signature,
            clean_mode,
            str(getattr(config, "INPAINT_MODEL", "") or "").lower(),
            int(getattr(config, "MASK_DILATE", 2) or 2),
            round(float(getattr(config, "MASK_FEATHER", 2.0) or 2.0), 3),
            int(getattr(config, "LETTER_MASK_DIFF", 28) or 28),
            bool(getattr(config, "PAPER_FLATTEN", True)),
            bool(getattr(config, "FREE_LINE_RECTS", False)),
            active_ids,
        )
        clean_base = None
        if clean_mode != "off":
            clean_base = page.clean_base_cache.get(clean_key)
            if (
                clean_base is None
                and page.clean_base_pil is not None
                and page.clean_base_key == clean_key
            ):
                clean_base = page.clean_base_pil
        return {
            "pil": page.pil_original,
            "width": int(page.width),
            "height": int(page.height),
            "coord": coord,
            "translations": merged,
            "layouts": layouts,
            "overrides": ovs,
            "shape_masks": page.shape_masks,
            "box_modes": dict(page.box_modes or {}),
            "text_hints": dict(page.text_hints or {}),
            "box_kinds": dict(page.box_kinds or {}),
            "rev": int(page.rev),
            "clean_key": clean_key,
            "clean_base": clean_base,
        }

    def _store_clean_base(self, page, clean_key, cleaned):
        if page is None or not clean_key or cleaned is None:
            return
        page.clean_base_key = clean_key
        page.clean_base_pil = cleaned
        cache = getattr(page, "clean_base_cache", None)
        if cache is None:
            cache = {}
            page.clean_base_cache = cache
        cache[clean_key] = cleaned
        # Keep a few recent active-bubble sets (e.g. SKIP toggled on/off) so
        # switching back reuses the cleaned page instead of re-running inpaint.
        max_entries = 4
        if len(cache) > max_entries:
            for old_key in list(cache.keys()):
                if old_key == clean_key:
                    continue
                cache.pop(old_key, None)
                if len(cache) <= max_entries:
                    break

    def _render_snapshot_sync(self, snap):
        render_coord, render_translations, unit_hint_overrides = (
            translator._prepare_smart_balloon_render(
                snap["coord"], snap["translations"],
                snap["text_hints"], snap["box_modes"], snap["box_kinds"],
                protected_ids=(
                    snap["layouts"].keys() if snap["layouts"] else None
                ),
            )
        )
        work = snap["pil"].copy()
        draw = ImageDraw.Draw(work)
        cleaned_sink = {}
        translator._composite_translations(
            work, draw, render_coord, render_translations,
            snap["width"], snap["height"], self.target_language,
            shape_masks=snap["shape_masks"],
            box_modes=snap["box_modes"],
            text_hints=snap["text_hints"],
            box_kinds=snap["box_kinds"],
            unit_hint_overrides=unit_hint_overrides,
            layout_overrides=snap["layouts"],
            precleaned_pil=snap.get("clean_base"),
            cleaned_sink=cleaned_sink,
        )
        cleaned = cleaned_sink.get("pil")
        if cleaned is not None:
            snap["_cleaned_result"] = cleaned
        return work

    def _schedule_preview(self, delay=450):
        if self._closing:
            return
        if self._view_mode != "hasil":
            return
        if self._preview_after_id:
            try:
                self.after_cancel(self._preview_after_id)
            except Exception:
                pass
        self._preview_after_id = self.after(delay, self._trigger_preview_now)

    def _trigger_preview_now(self):
        self._preview_after_id = None
        if self._view_mode != "hasil":
            return
        page = self._current_page()
        if page and page.loaded:
            self._start_preview(page.index)

    def _start_preview(self, idx):
        if not (0 <= idx < len(self.pages)):
            return
        page = self.pages[idx]
        if not page.loaded or not page.pil_original:
            return
        if (
            page.preview_pil is not None
            and page.preview_rev == page.rev
            and not page.preview_error
        ):
            return
        if self._preview_busy:
            # Coalesce edits made while a preview render is running: only the
            # latest page/state is rendered next instead of queueing a thread
            # for every keystroke.
            self._preview_pending_idx = idx
            return
        page.preview_token += 1
        token = page.preview_token
        rev = int(page.rev)
        try:
            snap = self._page_snapshot(page)
        except Exception as exc:
            page.preview_error = str(exc)
            return
        self._preview_busy = True
        self._preview_pending_idx = None
        self._set_status("Memperbarui pratinjau...", COLOR_ORANGE)
        threading.Thread(
            target=self._preview_worker, args=(idx, token, rev, snap), daemon=True
        ).start()

    def _preview_worker(self, idx, token, rev, snap):
        try:
            with self._preview_lock:
                result = self._render_snapshot_sync(snap)
            clean_key = snap.get("clean_key")
            cleaned = snap.get("_cleaned_result")
            self._post_ui(
                self._on_preview_ready, idx, token, rev, result, None,
                clean_key, cleaned,
            )
        except Exception as exc:
            self._post_ui(
                self._on_preview_ready, idx, token, rev, None, str(exc)
            )

    def _on_preview_ready(self, idx, token, rev, result, error,
                          clean_key=None, cleaned=None):
        self._preview_busy = False
        pending = self._preview_pending_idx
        self._preview_pending_idx = None
        if not self._closing and 0 <= idx < len(self.pages):
            page = self.pages[idx]
            self._store_clean_base(page, clean_key, cleaned)
            if token == page.preview_token and rev == page.rev:
                if error or result is None:
                    page.preview_error = error or "gagal merender pratinjau"
                    if idx == self._current_index:
                        self._set_status(
                            f"Pratinjau gagal: {page.preview_error}", COLOR_RED,
                        )
                else:
                    page.preview_error = ""
                    page.preview_pil = result
                    page.preview_rev = rev
                    if idx == self._current_index:
                        if self._view_mode == "hasil":
                            self._refresh_canvas_image(force=True)
                        self._set_status("Pratinjau siap.", COLOR_GREEN)
                        self._redraw_overlays()
            elif token == page.preview_token and rev != page.rev:
                # Result is stale because the page changed while rendering;
                # schedule the latest state next.
                pending = idx
        if pending is not None and not self._closing:
            try:
                self.after(10, lambda i=pending: self._start_preview(i))
            except Exception:
                pass

    # ==========================================
    # ✦ SAVE / PERSISTENCE ✦
    # ==========================================
    def _effective_page_patches(self, page):
        patches = {}
        for bid, ov in (page.overrides or {}).items():
            try:
                int(bid)
            except Exception:
                continue
            patch = _effective_patch(
                page.base_text(bid), page.base_box(bid), ov
            )
            if patch:
                patches[str(bid)] = patch
        return patches

    def _persist_page(self, page):
        if not page or not page.loaded or not page.signature:
            return True
        patches = self._effective_page_patches(page)
        # Keep loaded in-memory overrides consistent with the pruned patch.
        ok = editor_store.save_page_overrides(
            page.signature, self.target_language, page.boxes, patches,
            self.source_language, source_path=page.path,
        )
        if ok:
            page.dirty = False
        return ok

    def _schedule_autosave(self, delay=420):
        if self._closing:
            return
        if self._save_after_id:
            try:
                self.after_cancel(self._save_after_id)
            except Exception:
                pass
        self._save_after_id = self.after(delay, self._autosave_now)

    def _autosave_now(self):
        self._save_after_id = None
        self._flush_save(force=False)

    def _flush_save(self, force=False):
        if self._save_after_id:
            try:
                self.after_cancel(self._save_after_id)
            except Exception:
                pass
            self._save_after_id = None
        pages = list(self.pages)
        all_ok = True
        for page in pages:
            if not page.loaded:
                continue
            if not force and not page.dirty:
                continue
            if not page.dirty and force and not page.overrides:
                # Still persist if a record existed on disk but became empty?
                # Only pages marked dirty have in-memory changes to write.
                continue
            ok = self._persist_page(page)
            all_ok = all_ok and ok
        if force:
            self._update_page_summary()
        if not all_ok:
            self._set_status("Gagal menyimpan edit ke disk.", COLOR_RED)
        elif force and self._current_index >= 0:
            self._set_status("Edit tersimpan di halaman ini.", COLOR_GREEN)
        return all_ok

    def _save_now(self):
        if self._flush_save(force=False):
            self._set_status("Edit tersimpan.", COLOR_GREEN)

    # ==========================================
    # ✦ RENDER ACTIONS ✦
    # ==========================================
    def _set_rendering(self, active, text=""):
        self._rendering = bool(active)
        state = "disabled" if active else "normal"
        for btn in (
            self.btn_render_page, self.btn_render_all,
        ):
            try:
                btn.configure(state=state)
            except Exception:
                pass
        if active and text:
            self._set_status(text, COLOR_ORANGE)
        self._update_nav_buttons()

    def _render_current_page(self):
        if self._rendering:
            return
        page = self._current_page()
        if not page:
            return
        self._flush_save(force=True)
        if not page.loaded:
            if not page.loading:
                self._start_page_load(page.index)
            self._set_status("Halaman masih dimuat; coba lagi sebentar.", COLOR_ORANGE)
            return
        self._set_rendering(True, "Merender halaman (0 API)...")
        if self._is_document_input():
            threading.Thread(
                target=self._render_document_worker,
                args=("Render Halaman",),
                daemon=True,
            ).start()
            return
        idx = page.index
        try:
            snap = self._page_snapshot(page)
            output_path = translator._make_output_path(
                page.path, self.target_language
            )
        except Exception as exc:
            self._set_rendering(False)
            self._set_status(f"Gagal menyiapkan render: {exc}", COLOR_RED)
            return
        self._sync_restore_preview(idx, snap, output_path)

    def _sync_restore_preview(self, idx, snap, output_path):
        threading.Thread(
            target=self._render_page_worker,
            args=(idx, snap, output_path, True),
            daemon=True,
        ).start()

    def _render_page_worker(self, idx, snap, output_path, announce):
        try:
            with self._render_lock:
                result = self._render_snapshot_sync(snap)
            translator._save_output_page(
                result, output_path,
                source_path=self.pages[idx].path if idx < len(self.pages) else None,
            )
            error = ""
        except Exception as exc:
            result = None
            error = str(exc) or "gagal render"
        self._post_ui(
            self._on_render_page_done, idx, snap, result, output_path,
            error, announce,
        )

    def _on_render_page_done(self, idx, snap, result, output_path,
                             error, announce):
        if self._closing:
            return
        self._set_rendering(False)
        if error:
            self._set_status(f"Render gagal: {error}", COLOR_RED)
            if announce:
                try:
                    notify(
                        self, "Render gagal",
                        f"Halaman gagal dirender:\n{error}", kind="danger",
                    )
                except Exception:
                    pass
            return
        if 0 <= idx < len(self.pages):
            page = self.pages[idx]
            self._store_clean_base(
                page, snap.get("clean_key"), snap.get("_cleaned_result")
            )
            if snap.get("rev") == page.rev:
                page.preview_pil = result
                page.preview_rev = page.rev
                if idx == self._current_index and self._view_mode == "hasil":
                    self._refresh_canvas_image(force=True)
        self._set_status(f"Output ditulis: {output_path}", COLOR_GREEN)
        try:
            if hasattr(self.parent, "append_log"):
                self.parent.append_log(
                    f"[Editor] Render halaman (0 API): {output_path}\n"
                )
        except Exception:
            pass
        if announce:
            try:
                notify(
                    self, "Render selesai",
                    f"Halaman berhasil dirender ke:\n{output_path}\n\n"
                    "Tidak ada panggilan API.",
                    kind="success",
                )
            except Exception:
                pass

    def _is_document_input(self):
        lower = self.input_path.lower()
        return lower.endswith(".pdf") or lower.endswith(translator._ARCHIVE_EXTS)

    def _render_all_edited(self):
        if self._rendering:
            return
        self._flush_save(force=True)
        if not self.pages:
            return
        self._set_rendering(True, "Merender semua halaman yang diedit (0 API)...")
        if self._is_document_input():
            threading.Thread(
                target=self._render_document_worker,
                args=("Render Semua Edit",),
                daemon=True,
            ).start()
            return
        threading.Thread(
            target=self._render_all_worker, daemon=True
        ).start()

    def _render_document_worker(self, label):
        try:
            config.CANCEL_TRANSLATION = False
            if self.input_path.lower().endswith(".pdf"):
                translator.process_pdf(
                    self.input_path, self.yolo_model, provider=None,
                    target_language=self.target_language,
                    source_language=self.source_language,
                    render_only=True, workspace_action="continue",
                )
            else:
                translator.process_archive(
                    self.input_path, self.yolo_model, provider=None,
                    target_language=self.target_language,
                    source_language=self.source_language,
                    render_only=True, workspace_action="continue",
                )
            error = ""
        except Exception as exc:
            error = str(exc) or "render dokumen gagal"
        self._post_ui(self._on_document_render_done, label, error)

    def _on_document_render_done(self, label, error):
        if self._closing:
            return
        self._set_rendering(False)
        if error:
            self._set_status(f"{label} gagal: {error}", COLOR_RED)
            try:
                notify(self, f"{label} gagal", error, kind="danger")
            except Exception:
                pass
            return
        out_path = translator._make_output_path(
            self.input_path, self.target_language
        )
        self._set_status(f"{label} selesai (0 API). Output: {out_path}", COLOR_GREEN)
        try:
            if hasattr(self.parent, "append_log"):
                self.parent.append_log(
                    f"[Editor] {label} (0 API): {out_path}\n"
                )
        except Exception:
            pass
        try:
            notify(
                self, "Render selesai",
                f"Render offline selesai (0 API).\n{out_path}",
                kind="success",
            )
        except Exception:
            pass

    def _render_all_worker(self):
        rendered = 0
        skipped = 0
        errors = []
        total = len(self.pages)
        try:
            config.CANCEL_TRANSLATION = False
            for pos, page in enumerate(list(self.pages), start=1):
                self._post_ui(
                    self._set_status,
                    f"Merender {pos}/{total}: {page.label} (0 API)...",
                    COLOR_ORANGE,
                )
                snap = None
                if page.loaded:
                    if not self._effective_page_patches(page):
                        skipped += 1
                        continue
                    try:
                        snap = self._page_snapshot(page)
                    except Exception as exc:
                        errors.append(f"{page.label}: {exc}")
                        continue
                else:
                    try:
                        snap = self._snapshot_from_disk_if_edited(page)
                    except Exception as exc:
                        errors.append(f"{page.label}: {exc}")
                        continue
                    if snap is None:
                        skipped += 1
                        continue
                try:
                    output_path = translator._make_output_path(
                        page.path, self.target_language
                    )
                    with self._render_lock:
                        result = self._render_snapshot_sync(snap)
                    translator._save_output_page(
                        result, output_path, source_path=page.path,
                    )
                    rendered += 1
                    if page.loaded and snap.get("rev") == page.rev:
                        clean_key = snap.get("clean_key")
                        cleaned = snap.get("_cleaned_result")
                        self._post_ui(
                            self._set_page_preview_after_bulk,
                            page.index, result, clean_key, cleaned,
                        )
                except Exception as exc:
                    errors.append(f"{page.label}: {exc}")
            self._post_ui(
                self._on_render_all_done, rendered, skipped, errors,
            )
        except Exception as exc:
            self._post_ui(
                self._on_render_all_done,
                rendered, skipped, errors + [str(exc)],
            )

    def _snapshot_from_disk_if_edited(self, page):
        """For unloaded pages, cheaply check editor record then render."""
        img = cv2.imdecode(
            np.fromfile(page.path, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if img is None:
            return None
        sig = translation_cache.image_signature(img)
        record = editor_store.load_record(
            sig, self.target_language, self.source_language
        )
        if not record or not record.get("bubbles"):
            return None
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        with self._detect_lock:
            boxes, shape_masks, modes, hints, kinds = (
                translator._detect_page_units(
                    img, self.yolo_model, page.sfx_name or page.path
                )
            )
        boxes = [[int(v) for v in b] for b in boxes]
        mode_map = {
            tuple(int(v) for v in b): m for b, m in zip(boxes, modes)
        }
        hint_map = translator._hints_by_box(boxes, hints)
        kind_map = {
            tuple(int(v) for v in b): k for b, k in zip(boxes, kinds)
        }
        cached = translation_cache.lookup(
            sig, self.target_language, boxes, self.source_language
        )
        overrides = editor_store.get_page_overrides(
            sig, self.target_language, boxes, self.source_language
        )
        base = dict(cached)
        override_cfg = getattr(config, "MANUAL_TRANSLATION_OVERRIDE", None) or {}
        if override_cfg:
            base.update(override_cfg)
        ovs = {}
        for key, ov in (overrides or {}).items():
            if not isinstance(ov, dict):
                continue
            bid = str(key)
            try:
                base_box = [int(v) for v in boxes[int(bid) - 1][:4]]
            except Exception:
                continue
            patch = _effective_patch(
                str(base.get(bid) or "").strip(), base_box, ov
            )
            if patch:
                ovs[bid] = patch
        merged, layouts = editor_store.apply_overrides(base, ovs)
        coord = {
            str(i + 1): tuple(int(v) for v in box[:4])
            for i, box in enumerate(boxes)
        }
        return {
            "pil": pil,
            "width": pil.width,
            "height": pil.height,
            "coord": coord,
            "translations": merged,
            "layouts": layouts,
            "overrides": ovs,
            "shape_masks": shape_masks,
            "box_modes": mode_map,
            "text_hints": hint_map,
            "box_kinds": kind_map,
            "rev": int(page.rev),
        }

    def _set_page_preview_after_bulk(self, idx, result, clean_key=None,
                                     cleaned=None):
        if self._closing or not (0 <= idx < len(self.pages)):
            return
        page = self.pages[idx]
        self._store_clean_base(page, clean_key, cleaned)
        page.preview_pil = result
        page.preview_rev = page.rev
        if idx == self._current_index and self._view_mode == "hasil":
            self._refresh_canvas_image(force=True)
            self._redraw_overlays()

    def _on_render_all_done(self, rendered, skipped, errors):
        if self._closing:
            return
        self._set_rendering(False)
        msg = f"Render semua selesai: {rendered} halaman ditulis"
        if skipped:
            msg += f", {skipped} tanpa edit dilewati"
        if errors:
            msg += f", {len(errors)} gagal"
            self._set_status(msg + f" — {errors[0]}", COLOR_RED)
            try:
                notify(
                    self, "Render semua selesai",
                    msg + "\n\n" + "\n".join(errors[:6]),
                    kind="warning",
                )
            except Exception:
                pass
        else:
            self._set_status(msg + " (0 API).", COLOR_GREEN)
            try:
                if hasattr(self.parent, "append_log"):
                    self.parent.append_log(
                        f"[Editor] Render semua edit (0 API): {rendered} halaman.\n"
                    )
            except Exception:
                pass
            try:
                notify(
                    self, "Render selesai",
                    f"{msg}.\n\nTidak ada panggilan API.",
                    kind="success",
                )
            except Exception:
                pass
