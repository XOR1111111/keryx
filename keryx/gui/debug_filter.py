"""
keryx/gui/debug_filter.py
✦ Debug Filter — galeri crop yang disaring oleh filter SFX / onomatope ✦

Setiap kali filter membuang sebuah kotak (onomatope pendek, tekstur/gambar),
crop-nya disimpan di ``<DATA_DIR>/keryx_cache/debug_filter_sfx``. Dialog ini
menampilkan semua crop tersebut beserta sumber halaman, alasan, dan ukurannya
supaya hasil filter bisa diperiksa secara visual tanpa membuka folder manual.
"""
import json
import os
import re
import subprocess
import sys
import time
import tkinter as tk

import customtkinter as ctk
from PIL import Image, ImageTk

import keryx.core.config as config
from keryx.core.services import sfx_exclude
from keryx.gui.dialogs import confirm, notify, place_toplevel, lock_toplevel_size
from keryx.gui.theme import (
    COLOR_BG, COLOR_CARD, COLOR_WIDGET, COLOR_INPUT, COLOR_BORDER,
    COLOR_BORDER_STRONG, COLOR_PURPLE, COLOR_ACCENT, COLOR_ACCENT_FG,
    COLOR_WHITE, COLOR_GRAY, COLOR_TEXT, COLOR_MUTED, COLOR_DARK_BTN,
    COLOR_DARK_BTN_HOVER, COLOR_GREEN, COLOR_GREEN_BTN_HOVER, COLOR_ORANGE,
    RADIUS_CARD, RADIUS_CONTROL, RADIUS_SMALL,
    FONT_UI, FONT_MONO_FAMILY, FONT_DIALOG_TITLE, FONT_SMALL, FONT_CAPTION,
    FONT_BUTTON_SM, FONT_BUTTON_XS, FONT_MONO_XS,
)

try:
    from keryx.gui.widgets import RetroOptionMenu
except Exception:  # pragma: no cover - GUI selalu punya widgets
    RetroOptionMenu = None

_INDEX_FILE = "index.jsonl"
_THUMB_MAX = 148
# Kartu dibagi per halaman supaya galeri dengan ribuan crop tetap ringan:
# hanya satu halaman (maksimal 400 kartu) yang hidup di memori.
_PAGE_SIZE = 400

_FILE_RE = re.compile(
    r"^(?P<image>.+)_(?P<reason>[a-z]+)_(?P<x1>\d+)_(?P<y1>\d+)_(?P<x2>\d+)_(?P<y2>\d+)$"
)

_REASON_LABELS = {
    "onomatope": "ONOMATOPE",
    "sfx": "SFX",
    "gambar": "GAMBAR/TEKSTUR",
}

_REASON_COLORS = {
    "onomatope": COLOR_ACCENT,
    "sfx": COLOR_PURPLE,
    "gambar": COLOR_ORANGE,
}


def _open_path(path):
    """Buka file/folder dengan aplikasi bawaan OS."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
        return True
    except Exception:
        return False


def _crop_twin_paths(path):
    """Path crop yang sama dalam ekstensi lain (.png <-> .webp).

    Crop lama tersimpan sebagai PNG dan crop baru sebagai WebP, jadi satu box
    bisa punya dua file.  Saat kartu dipulihkan/dihapus, keduanya harus ikut
    dibuang agar kartunya tidak muncul lagi setelah refresh.
    """
    if not path:
        return []
    root, ext = os.path.splitext(path)
    other = ".webp" if ext.lower() == ".png" else ".png"
    twin = root + other
    return [twin] if os.path.exists(twin) else []


def _parse_filename(name):
    """Ambil metadata dari nama file debug (fallback bila index tak ada)."""
    stem = os.path.splitext(name)[0]
    match = _FILE_RE.match(stem)
    if not match:
        return {
            "file": name,
            "image": stem,
            "reason": "",
            "box": None,
            "size": None,
            "mode": "",
            "time": None,
        }
    x1, y1, x2, y2 = (int(match.group(k)) for k in ("x1", "y1", "x2", "y2"))
    image_token = match.group("image")
    image_key = image_token if sfx_exclude.is_cache_key(image_token) else ""
    return {
        "file": name,
        "image": image_token,
        "image_key": image_key,
        "reason": match.group("reason"),
        "box": [x1, y1, x2, y2],
        "size": [max(0, x2 - x1), max(0, y2 - y1)],
        "mode": "",
        "time": None,
    }


def _load_entries(debug_dir):
    """Gabungkan index.jsonl (metadata lengkap) dengan isi folder."""
    by_file = {}
    index_path = os.path.join(debug_dir, _INDEX_FILE)
    if os.path.exists(index_path):
        try:
            with open(index_path, "r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except Exception:
                        continue
                    name = item.get("file")
                    if not name:
                        continue
                    by_file[name] = item
        except Exception:
            pass

    entries = []
    try:
        names = [
            n for n in os.listdir(debug_dir)
            if n.lower().endswith((".png", ".webp"))
        ]
    except Exception:
        return entries

    # Satu box bisa punya lebih dari satu file crop: .png (versi lama),
    # .webp (versi baru), atau label alasan berbeda dari run yang berbeda.
    # Galeri harus menampilkan SATU kartu per box, bukan gambar kembar.
    def _rank(name):
        try:
            mtime = os.path.getmtime(os.path.join(debug_dir, name))
        except OSError:
            mtime = 0.0
        return (
            1 if name in by_file else 0,
            mtime,
            1 if name.lower().endswith(".webp") else 0,
        )

    groups = {}
    for name in names:
        # Kunci dari nama file (image + box), bukan dari index: file yang
        # belum/tidak tercatat di index harus tetap bergabung dengan
        # kembarannya, apa pun label alasan atau ekstensinya.
        parsed = _parse_filename(name)
        box = parsed.get("box")
        image = parsed.get("image") or ""
        image_id = parsed.get("image_key") or image
        if box:
            key = ("box", image_id, tuple(int(v) for v in box))
        else:
            key = ("stem", os.path.splitext(name)[0])
        groups.setdefault(key, []).append(name)

    selected = []
    for group in groups.values():
        primary = max(group, key=_rank)
        selected.append((primary, sorted(set(group))))

    for name, group in selected:
        path = os.path.join(debug_dir, name)
        try:
            mtime = os.path.getmtime(path)
            size_bytes = os.path.getsize(path)
        except Exception:
            mtime, size_bytes = 0.0, 0
        entry = dict(by_file.get(name) or _parse_filename(name))
        entry["file"] = name
        entry["path"] = path
        # Semua file yang mewakili box ini; dipakai saat PULIHKAN/hapus agar
        # kembarannya tidak muncul lagi sebagai kartu baru.
        entry["paths"] = [os.path.join(debug_dir, n) for n in group]
        entry["mtime"] = mtime
        entry["bytes"] = size_bytes
        if not entry.get("time"):
            entry["time"] = mtime
        entries.append(entry)

    entries.sort(key=lambda item: item.get("mtime") or 0, reverse=True)
    return entries


def _fmt_time(value):
    if not value:
        return "-"
    try:
        return time.strftime("%d/%m %H:%M", time.localtime(float(value)))
    except Exception:
        return "-"


def _fmt_size(value):
    try:
        value = float(value)
    except Exception:
        return "-"
    if value >= 1048576:
        return f"{value / 1048576:.1f} MB"
    if value >= 1024:
        return f"{value / 1024:.0f} KB"
    return f"{int(value)} B"


def _prepare_image(path, max_side):
    """Buka crop dan skalakan agar terlihat jelas (crop kecil diperbesar)."""
    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        if width <= 0 or height <= 0:
            return None
        scale = max(1, min(4, int(max_side // max(width, height))))
        if scale > 1:
            image = image.resize((width * scale, height * scale), Image.NEAREST)
        # BILINEAR jauh lebih cepat daripada LANCZOS dan cukup tajam untuk
        # thumbnail kecil (148px) — krusial agar membuka Debug Filter tidak berat.
        image.thumbnail((max_side, max_side), Image.BILINEAR)
        return image


def _load_thumb(path, max_side=_THUMB_MAX):
    """Thumbnail untuk kartu galeri (PhotoImage, bukan CTkImage).

    Card memakai widget Tk ringan supaya ratusan kartu tetap cepat dibangun;
    ``CTkImage``/``CTkButton`` jauh lebih mahal dan membuat galeri lambat.
    Crop SFX sering sangat kecil ("AH!" 38x64 px). Tanpa pembesaran, kartu
    terlihat kosong, jadi gambar kecil diperbesar dengan NEAREST (tetap tajam)
    sampai mendekati ukuran thumbnail.
    """
    image = _prepare_image(path, max_side)
    if image is None:
        return None
    return ImageTk.PhotoImage(image)


class DebugFilterDialog(ctk.CTkToplevel):
    """Galeri visual crop yang dibuang oleh filter SFX."""

    def __init__(self, parent):
        super().__init__(parent)

        self.withdraw()
        self.title("Keryx - Panel Filter")
        self.configure(fg_color=COLOR_BG)
        self.minsize(560, 420)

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
        screen_w_log = self.winfo_screenwidth() / scale
        screen_h_log = self.winfo_screenheight() / scale
        dialog_width = int(min(780, max(520, screen_w_log - 60)))
        dialog_height = int(min(760, max(440, screen_h_log - 100)))
        place_toplevel(self, parent, dialog_width, dialog_height)
        self._lock_size = (dialog_width, dialog_height)

        # --- Icon ---
        assets_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "assets"
        )
        self.icon_path = os.path.join(assets_dir, "favicon.ico")

        def force_icon():
            try:
                if os.path.exists(self.icon_path):
                    self.iconbitmap(self.icon_path)
            except Exception:
                pass

        force_icon()
        self.after(200, force_icon)

        self._thumb_refs = []
        self._entries = []
        self._reason_filter = "Semua"
        self._columns = 4
        self._selected = set()  # kunci file crop yang dicentang untuk seleksi
        self._page = 0          # halaman galeri (0-based)

        # Kartu dikelola inkremental: membangun/menghapus satu kartu tidak
        # boleh membangun ulang seluruh galeri (penyebab lambat + scroll
        # melompat + thumbnail "muncul belakangan" seperti crop baru).
        self._cards = {}            # nama file crop -> info widget kartu
        self._card_order = []       # urutan kartu yang sudah dibangun
        self._thumb_cache = {}      # (path, mtime, size) -> CTkImage
        self._build_queue = []      # entri yang kartunya belum dibangun
        self._build_after_id = None

        # ==========================================
        # HEADER
        # ==========================================
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=14, pady=(12, 2))
        header.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            header, text="Panel Filter", font=FONT_DIALOG_TITLE,
            text_color=COLOR_WHITE,
        ).grid(row=0, column=0, sticky="w")

        self.count_lbl = ctk.CTkLabel(
            header, text="", font=FONT_SMALL, text_color=COLOR_GRAY,
            anchor="e",
        )
        self.count_lbl.grid(row=0, column=1, sticky="e")

        ctk.CTkLabel(
            self,
            text=(
                "Crop yang dibuang oleh filter SFX/onomatope. Klik kartu untuk "
                "memilih. Pilihan tetap tersimpan saat pindah halaman. "
                "Kosongkan folder bila ingin mulai dari nol."
            ),
            font=FONT_CAPTION, text_color=COLOR_GRAY, anchor="w",
            justify="left", wraplength=dialog_width - 40,
        ).pack(fill="x", padx=14, pady=(0, 8))

        # ==========================================
        # TOOLBAR
        # ==========================================
        toolbar = ctk.CTkFrame(self, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        toolbar.pack(fill="x", padx=12, pady=(0, 8))
        toolbar.grid_columnconfigure(0, weight=1)
        toolbar.grid_columnconfigure(1, weight=0)
        toolbar.grid_columnconfigure(2, weight=0)

        if RetroOptionMenu is not None:
            self.reason_menu = RetroOptionMenu(
                toolbar, values=["Semua", "Onomatope", "Gambar/Tekstur"],
                font=FONT_SMALL, height=30, command=self._on_reason_changed,
            )
            self.reason_menu.set("Semua")
            self.reason_menu.grid(row=0, column=0, padx=(8, 4), pady=8, sticky="w")
        else:
            self.reason_menu = None

        self.refresh_btn = ctk.CTkButton(
            toolbar, text="MUAT ULANG", width=92, height=28,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, command=self.refresh,
        )
        self.refresh_btn.grid(row=0, column=1, padx=4, pady=8, sticky="e")

        self.folder_btn = ctk.CTkButton(
            toolbar, text="FOLDER", width=76, height=28,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, command=self.open_folder,
        )
        self.folder_btn.grid(row=0, column=2, padx=(4, 8), pady=8, sticky="e")

        # Baris kedua toolbar: hapus semua crop
        toolbar2 = ctk.CTkFrame(self, fg_color="transparent")
        toolbar2.pack(fill="x", padx=12, pady=(0, 6))
        toolbar2.grid_columnconfigure(0, weight=1)

        self.clear_btn = ctk.CTkButton(
            toolbar2, text="HAPUS SEMUA", width=110, height=24,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_SMALL, command=self.clear_all,
        )
        self.clear_btn.grid(row=0, column=0, sticky="e")

        # ==========================================
        # TOOLBAR SELEKSI (pilih satu-satu / semua, lalu hapus sekaligus)
        # ==========================================
        sel_toolbar = ctk.CTkFrame(self, fg_color="transparent")
        sel_toolbar.pack(fill="x", padx=12, pady=(0, 6))
        sel_toolbar.grid_columnconfigure(4, weight=1)

        self.sel_count_lbl = ctk.CTkLabel(
            sel_toolbar, text="0 dipilih", font=FONT_BUTTON_XS,
            text_color=COLOR_ACCENT, anchor="w",
        )
        self.sel_count_lbl.grid(row=0, column=0, padx=(2, 8), sticky="w")

        self.select_all_btn = ctk.CTkButton(
            sel_toolbar, text="PILIH SEMUA", width=92, height=24,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_SMALL, command=self.select_all_visible,
        )
        self.select_all_btn.grid(row=0, column=1, padx=3, sticky="ew")

        self.deselect_btn = ctk.CTkButton(
            sel_toolbar, text="BATAL", width=60, height=24,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_SMALL, command=self.deselect_all,
        )
        self.deselect_btn.grid(row=0, column=2, padx=3, sticky="ew")

        self.delete_sel_btn = ctk.CTkButton(
            sel_toolbar, text="PULIHKAN TERPILIH (0)", width=170, height=24,
            font=FONT_BUTTON_XS, text_color=COLOR_ACCENT_FG,
            fg_color=COLOR_GREEN, hover_color=COLOR_GREEN_BTN_HOVER,
            corner_radius=RADIUS_SMALL, command=self.delete_selected,
        )
        self.delete_sel_btn.grid(row=0, column=3, padx=3, sticky="ew")

        # ==========================================
        # PAGINATION (hanya satu halaman kartu yang hidup di memori)
        # ==========================================
        self.pager = ctk.CTkFrame(self, fg_color="transparent")
        self.pager.pack(fill="x", padx=12, pady=(0, 6))

        self.page_prev_btn = ctk.CTkButton(
            self.pager, text="‹ SEBELUMNYA", width=104, height=24,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_SMALL, command=lambda: self._change_page(-1),
        )
        self.page_prev_btn.pack(side="left")

        self.page_lbl = ctk.CTkLabel(
            self.pager, text="Halaman 1 / 1", font=FONT_BUTTON_XS,
            text_color=COLOR_ACCENT, width=120,
        )
        self.page_lbl.pack(side="left", padx=6)

        self.page_next_btn = ctk.CTkButton(
            self.pager, text="BERIKUTNYA ›", width=104, height=24,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_SMALL, command=lambda: self._change_page(1),
        )
        self.page_next_btn.pack(side="left")

        self.page_info_lbl = ctk.CTkLabel(
            self.pager, text="", font=FONT_MONO_XS,
            text_color=COLOR_MUTED, anchor="e",
        )
        self.page_info_lbl.pack(side="right")

        # ==========================================
        # GALLERY
        # ==========================================
        self.gallery = ctk.CTkScrollableFrame(
            self, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER,
            corner_radius=RADIUS_CARD,
            scrollbar_button_color=COLOR_BORDER_STRONG,
            scrollbar_button_hover_color=COLOR_MUTED,
        )
        self.gallery.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        try:
            self.gallery._scrollbar.configure(width=5)
        except Exception:
            pass
        for column in range(self._columns):
            self.gallery.grid_columnconfigure(column, weight=1)

        # ==========================================
        # FOOTER
        # ==========================================
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.pack(fill="x", padx=12, pady=(0, 10))
        footer.grid_columnconfigure(0, weight=1)

        self.path_lbl = ctk.CTkLabel(
            footer, text="", font=FONT_MONO_XS, text_color=COLOR_MUTED,
            anchor="w",
        )
        self.path_lbl.grid(row=0, column=0, sticky="w")

        ctk.CTkButton(
            footer, text="TUTUP", width=100, height=30,
            font=FONT_BUTTON_SM, text_color=COLOR_WHITE,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            corner_radius=RADIUS_CONTROL, command=self.destroy,
        ).grid(row=0, column=1, padx=(8, 0), sticky="e")

        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<Escape>", lambda _e: self.destroy())
        self._bind_gallery_keyboard()

        self.refresh()
        self.after(100, self._deiconify_locked)

    def _bind_gallery_keyboard(self):
        """Scroll the gallery with arrows/PageUp/PageDown/Home/End.

        CTkScrollableFrame only wires mouse wheel events to its internal
        canvas, so without explicit bindings the canvas ignores keyboard
        navigation even when the dialog is focused.
        """
        for sequence in ("<Up>", "<Down>", "<Prior>", "<Next>",
                         "<Home>", "<End>"):
            try:
                self.bind(sequence, self._on_gallery_key, add="+")
            except Exception:
                pass

    def _on_gallery_key(self, event):
        canvas = getattr(getattr(self, "gallery", None), "_parent_canvas", None)
        if canvas is None:
            return None
        key = str(getattr(event, "keysym", "") or "")
        try:
            if key == "Up":
                canvas.yview_scroll(-1, "units")
            elif key == "Down":
                canvas.yview_scroll(1, "units")
            elif key == "Prior":
                canvas.yview_scroll(-1, "pages")
            elif key == "Next":
                canvas.yview_scroll(1, "pages")
            elif key == "Home":
                canvas.yview_moveto(0.0)
            elif key == "End":
                canvas.yview_moveto(1.0)
            else:
                return None
        except Exception:
            return None
        return "break"

    def _deiconify_locked(self):
        """Show the dialog and pin its size while the window manager settles."""
        width, height = getattr(self, "_lock_size", (780, 760))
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
        # Keyboard scrolling needs focus on the dialog/canvas.  Focusing the
        # canvas also lets PageUp/PageDown reach the toplevel binding.
        try:
            self.focus_force()
            canvas = getattr(self.gallery, "_parent_canvas", None)
            if canvas is not None:
                canvas.configure(takefocus=1)
                canvas.focus_set()
        except Exception:
            pass

    # ==========================================
    # DATA
    # ==========================================
    @property
    def debug_dir(self):
        return os.path.join(config.DATA_DIR, "keryx_cache", "debug_filter_sfx")

    def _on_reason_changed(self, value):
        self._reason_filter = value
        self._page = 0
        self.refresh()

    def _visible_entries(self):
        wanted = {"Semua": None, "Onomatope": "onomatope", "Gambar/Tekstur": "gambar"}
        reason = wanted.get(self._reason_filter)

        result = []
        for entry in self._entries:
            if reason == "onomatope":
                if entry.get("reason") not in ("onomatope", "sfx"):
                    continue
            elif reason == "gambar":
                if entry.get("reason") != "gambar":
                    continue
            result.append(entry)
        return result

    # ==========================================
    # PAGINATION
    # ==========================================
    def _page_count(self, visible=None):
        if visible is None:
            visible = self._visible_entries_cached
        return max(1, (len(visible) + _PAGE_SIZE - 1) // _PAGE_SIZE)

    def _page_slice(self, visible=None):
        if visible is None:
            visible = self._visible_entries_cached
        start = self._page * _PAGE_SIZE
        return visible[start:start + _PAGE_SIZE]

    def _update_pager(self, visible=None):
        if visible is None:
            visible = self._visible_entries_cached
        pages = self._page_count(visible)
        total = len(visible)
        self.page_lbl.configure(text=f"Halaman {self._page + 1} / {pages}")

        first = self._page * _PAGE_SIZE + 1 if total else 0
        last = min(total, (self._page + 1) * _PAGE_SIZE)
        self.page_info_lbl.configure(
            text=f"crop {first}-{last} dari {total}" if total else ""
        )
        self.page_prev_btn.configure(
            state="normal" if self._page > 0 else "disabled"
        )
        self.page_next_btn.configure(
            state="normal" if self._page < pages - 1 else "disabled"
        )

    def _change_page(self, delta):
        """Pindah halaman tanpa kehilangan pilihan crop di halaman lain."""
        visible = self._visible_entries_cached or self._visible_entries()
        pages = self._page_count(visible)
        target = max(0, min(self._page + delta, pages - 1))
        if target == self._page:
            return
        self._page = target
        # Halaman lama dibuang supaya memori galeri tetap ringan; pilihan
        # (self._selected) tidak disentuh sehingga lanjut ke halaman baru.
        self._rebuild_page(visible)

    def _rebuild_page(self, visible=None):
        """Bangun ulang galeri hanya untuk halaman aktif."""
        if visible is None:
            visible = self._visible_entries_cached
        if getattr(self, "_build_after_id", None):
            try:
                self.after_cancel(self._build_after_id)
            except Exception:
                pass
        self._build_after_id = None
        self._build_queue = []
        self._cards = {}
        self._card_order = []
        self._thumb_cache = {}
        self._thumb_refs = []
        for child in self.gallery.winfo_children():
            child.destroy()

        self._visible_entries_cached = visible
        self._update_counts(visible)
        self._update_pager(visible)

        if not visible:
            self._show_empty_state()
            return

        for column in range(self._columns):
            self.gallery.grid_columnconfigure(column, weight=1)
        self._sync_sel_ui()
        self._build_queue = list(self._page_slice(visible))
        self._build_next_chunk()

    def _show_empty_state(self):
        if not self._entries:
            empty_text = (
                "Belum ada crop yang difilter.\n\n"
                "Jalankan terjemahan seperti biasa; setiap kotak yang "
                "dibuang akan muncul di sini."
            )
        else:
            empty_text = "Tidak ada crop dengan alasan itu."
        ctk.CTkLabel(
            self.gallery, text=empty_text, font=FONT_SMALL,
            text_color=COLOR_MUTED, justify="center",
        ).grid(
            row=0, column=0, columnspan=self._columns, padx=20, pady=40
        )

    def refresh(self):
        # Hentikan pembangun kartu yang masih berjalan dari refresh lama.
        if getattr(self, "_build_after_id", None):
            try:
                self.after_cancel(self._build_after_id)
            except Exception:
                pass
        self._build_after_id = None
        self._build_queue = []
        self._cards = {}
        self._card_order = []
        self._thumb_refs = []
        # Buang thumbnail milik file yang sudah tidak ada supaya cache tidak
        # tumbuh terus selama sesi panjang.
        if self._thumb_cache:
            self._thumb_cache = {
                key: value for key, value in self._thumb_cache.items()
                if key[0] and os.path.exists(key[0])
            }
        for child in self.gallery.winfo_children():
            child.destroy()

        self._entries = _load_entries(self.debug_dir)
        self._visible_entries_cached = []
        # Buang kunci seleksi yang file-nya sudah tidak ada lagi.
        if self._selected:
            ada = {e.get("file") for e in self._entries}
            self._selected = {k for k in self._selected if k in ada}
            self._sync_sel_ui()
        visible = self._visible_entries()

        self._update_counts(visible)
        self.path_lbl.configure(text=f"Folder: {self.debug_dir}")

        # Pertahankan halaman aktif bila masih ada; kalau crop berkurang,
        # mundur ke halaman terakhir yang valid.
        pages = self._page_count(visible)
        if self._page >= pages:
            self._page = pages - 1
        self._update_pager(visible)

        if not visible:
            self._show_empty_state()
            return

        for column in range(self._columns):
            self.gallery.grid_columnconfigure(column, weight=1)

        # Hanya halaman aktif yang dibangun; halaman lain dibangun saat
        # tombol BERIKUTNYA/SEBELUMNYA ditekan supaya memori tetap ringan.
        self._visible_entries_cached = visible
        self._build_queue = list(self._page_slice(visible))
        self._build_next_chunk()

    def _update_counts(self, visible=None):
        """Perbarui label jumlah crop tanpa menyentuh kartu."""
        if visible is None:
            visible = self._visible_entries_cached
        counts = {}
        for entry in self._entries:
            key = entry.get("reason") or "lain"
            counts[key] = counts.get(key, 0) + 1

        total = len(self._entries)
        parts = [f"{total} crop tersimpan"]
        if counts.get("onomatope") or counts.get("sfx"):
            parts.append(f"onomatope {counts.get('onomatope', 0) + counts.get('sfx', 0)}")
        if counts.get("gambar"):
            parts.append(f"gambar {counts['gambar']}")
        if len(visible) != total:
            parts.append(f"tampil {len(visible)}")
        self.count_lbl.configure(
            text=" · ".join(parts),
            text_color=COLOR_GREEN if total else COLOR_GRAY,
        )

    def _build_next_chunk(self):
        """Bangun beberapa kartu per tick agar UI tidak membeku.

        Thumbnail dimuat langsung saat kartunya dibuat, jadi tidak ada antrean
        terpisah yang bisa "ketinggalan" ketika pengguna scroll atau memulihkan
        crop.  Sisa antrean dilanjutkan pada ``after`` berikutnya.
        """
        self._build_after_id = None
        if not self._build_queue or not self.winfo_exists():
            return

        start = time.perf_counter()
        built = 0
        while self._build_queue:
            entry = self._build_queue.pop(0)
            key = entry.get("file") or ""
            if not key or key in self._cards:
                continue
            self._build_card(len(self._card_order), entry)
            built += 1
            if built >= 40:
                break
            if time.perf_counter() - start >= 0.016:
                break

        if self._build_queue:
            try:
                # Jeda kecil supaya scroll/klik tetap responsif saat kartu
                # sedang dibangun bertahap.
                self._build_after_id = self.after(4, self._build_next_chunk)
            except Exception:
                self._build_after_id = None

    def _regrid_cards(self):
        """Susun ulang kartu yang tersisa setelah sebagian dihapus."""
        for index, key in enumerate(self._card_order):
            info = self._cards.get(key)
            if not info:
                continue
            row, column = divmod(index, self._columns)
            try:
                info["frame"].grid_configure(row=row, column=column)
            except Exception:
                pass

    def _set_thumb(self, btn, entry):
        """Pasang thumbnail (dari cache bila sudah pernah dimuat)."""
        path = entry.get("path")
        key = (path, entry.get("mtime"), entry.get("bytes"))
        thumb = self._thumb_cache.get(key)
        if thumb is None and path:
            try:
                thumb = _load_thumb(path)
            except Exception:
                thumb = None
            if thumb is not None:
                self._thumb_cache[key] = thumb
        if thumb is not None:
            try:
                btn.configure(image=thumb, text="")
            except Exception:
                pass

    def _paint_selection(self, key):
        """Tandai kartu terpilih dengan border pink yang jelas."""
        info = self._cards.get(key)
        if not info:
            return
        selected = key in self._selected
        if info.get("selected") == selected:
            return
        info["selected"] = selected
        try:
            info["sel_var"].set(selected)
        except Exception:
            pass
        # Kartu terpilih diberi bingkai pink tebal: warna dasar kartu dibuat
        # pink dan isi kartu (label/gambar) menutup bagian tengahnya.  Ini
        # jauh lebih murah daripada border_width pada CTkFrame.
        try:
            info["frame"].configure(
                fg_color=COLOR_ACCENT if selected else COLOR_INPUT,
            )
        except Exception:
            pass
        box = info.get("sel_box")
        if box is not None:
            fill = COLOR_ACCENT if selected else COLOR_CARD
            line = COLOR_ACCENT if selected else COLOR_GRAY
            try:
                box.configure(
                    bg=fill, highlightbackground=line, highlightcolor=line,
                )
                info["sel_mark"].configure(
                    text="✓" if selected else "", bg=fill,
                )
            except Exception:
                pass

    def _remove_cards(self, entries):
        """Hapus hanya kartu milik ``entries`` lalu rapikan grid.

        Ini pengganti ``refresh()`` penuh saat memulihkan crop: kartu lain
        tidak dibangun ulang, thumbnail tidak dimuat ulang, dan posisi scroll
        tidak melompat.  Halaman aktif tetap penuh: crop dari halaman
        berikutnya otomatis mengisi slot yang kosong.
        """
        keys = {e.get("file") or "" for e in entries if e.get("file")}
        if not keys:
            return

        # Buang thumbnail milik crop yang baru dipulihkan/dihapus supaya
        # cache gambar tidak menahan memori sampai MUAT ULANG berikutnya.
        gone_paths = {e.get("path") for e in entries if e.get("path")}
        if gone_paths and self._thumb_cache:
            self._thumb_cache = {
                k: v for k, v in self._thumb_cache.items() if k[0] not in gone_paths
            }

        for key in keys:
            info = self._cards.pop(key, None)
            if info is not None:
                try:
                    info["frame"].destroy()
                except Exception:
                    pass
            self._selected.discard(key)

        self._entries = [
            e for e in self._entries if (e.get("file") or "") not in keys
        ]
        if not self._entries and not self._visible_entries():
            # Galeri kosong: tampilkan pesan keadaan kosong (murah).
            self.refresh()
            return

        visible = self._visible_entries()
        pages = self._page_count(visible)
        if self._page >= pages:
            self._page = pages - 1
        current = self._page_slice(visible)
        current_keys = {e.get("file") for e in current}

        # Kartu yang tidak lagi termasuk halaman aktif (karena daftar bergeser)
        # dilepas; kartu lain dipertahankan.
        for key in list(self._cards):
            if key in current_keys:
                continue
            info = self._cards.pop(key)
            try:
                info["frame"].destroy()
            except Exception:
                pass

        self._visible_entries_cached = visible
        self._card_order = [k for k in self._card_order if k in self._cards]
        # Isi slot kosong dari crop berikutnya di daftar tampil.
        self._build_queue = [
            e for e in current
            if (e.get("file") or "") not in self._cards
        ]

        self._regrid_cards()
        self._update_counts(visible)
        self._update_pager(visible)
        self._sync_sel_ui()

        # Lanjutkan pengisian kartu bila ada crop baru yang masuk halaman ini.
        if self._build_queue and not self._build_after_id:
            try:
                self._build_after_id = self.after(1, self._build_next_chunk)
            except Exception:
                self._build_after_id = None

    def _build_card(self, index, entry):
        row, column = divmod(index, self._columns)

        card = ctk.CTkFrame(
            self.gallery, fg_color=COLOR_WIDGET, corner_radius=RADIUS_CONTROL,
        )
        card.grid(row=row, column=column, padx=4, pady=4, sticky="nsew")
        card.grid_columnconfigure(0, weight=1)

        # Isi kartu ditaruh di frame dalam: saat kartu dipilih, warna dasar
        # kartu (pink) hanya tampil sebagai bingkai tipis di tepinya.
        inner = tk.Frame(card, bg=COLOR_INPUT, bd=0, highlightthickness=0)
        inner.grid(row=0, column=0, padx=2, pady=2, sticky="nsew")
        inner.grid_columnconfigure(0, weight=1)

        # Kotak pilihan besar (26x26) yang mudah dilihat: terisi pink dengan
        # tanda centang putih saat kartu dipilih.
        file_key = entry.get("file") or f"@card{index}"
        sel_var = tk.BooleanVar(value=file_key in self._selected)

        def _on_toggle(_event=None):
            if file_key in self._selected:
                self._selected.discard(file_key)
            else:
                self._selected.add(file_key)
            # Border kartu langsung berubah supaya jelas terpilih/tidak.
            self._paint_selection(file_key)
            self._sync_sel_ui()

        sel_box = tk.Frame(
            inner, width=26, height=26, bg=COLOR_CARD,
            highlightthickness=2, highlightbackground=COLOR_GRAY,
            highlightcolor=COLOR_GRAY, bd=0, cursor="hand2",
        )
        sel_box.grid(row=0, column=0, padx=6, pady=(5, 0), sticky="nw")
        sel_box.grid_propagate(False)
        sel_box.grid_columnconfigure(0, weight=1)
        sel_box.grid_rowconfigure(0, weight=1)

        sel_mark = tk.Label(
            sel_box, text="", bg=COLOR_CARD, fg=COLOR_ACCENT_FG,
            font=(FONT_UI, 13, "bold"), cursor="hand2",
        )
        sel_mark.grid(row=0, column=0)
        sel_box.bind("<Button-1>", _on_toggle)
        sel_mark.bind("<Button-1>", _on_toggle)

        # Area gambar berukuran tetap supaya semua kartu sejajar rapi.
        thumb_box = tk.Frame(
            inner, bg=COLOR_CARD, width=_THUMB_MAX + 8, height=_THUMB_MAX + 8,
        )
        thumb_box.grid(row=1, column=0, padx=6, pady=(3, 3), sticky="n")
        thumb_box.grid_propagate(False)
        thumb_box.grid_columnconfigure(0, weight=1)
        thumb_box.grid_rowconfigure(0, weight=1)

        # Thumbnail dimuat langsung saat kartu dibuat (dari cache bila ada).
        # Tidak ada antrean gambar terpisah, jadi tidak ada kartu yang tertinggal
        # kosong saat pengguna scroll atau memulihkan crop.
        img_btn = tk.Label(
            thumb_box, text="…", bg=COLOR_CARD, fg=COLOR_GRAY,
            cursor="hand2", bd=0, highlightthickness=0,
        )
        img_btn.grid(row=0, column=0)
        self._set_thumb(img_btn, entry)

        reason = entry.get("reason") or "lain"
        reason_label = _REASON_LABELS.get(reason, reason.upper())
        reason_color = _REASON_COLORS.get(reason, COLOR_GRAY)

        info = tk.Label(
            inner, text=f"{entry.get('image', '?')}",
            font=(FONT_MONO_FAMILY, 8, "bold"), fg=COLOR_TEXT, bg=COLOR_INPUT,
            anchor="w", justify="left", wraplength=_THUMB_MAX,
        )
        info.grid(row=2, column=0, padx=6, sticky="ew")

        box = entry.get("box") or []
        box_text = ",".join(str(v) for v in box) if box else "-"
        size = entry.get("size") or []
        size_text = f"{size[0]}x{size[1]}" if len(size) == 2 else "-"

        reason_lbl = tk.Label(
            inner, text=reason_label, font=(FONT_MONO_FAMILY, 8, "bold"),
            fg=reason_color, bg=COLOR_INPUT, anchor="w",
        )
        reason_lbl.grid(row=3, column=0, padx=6, sticky="w")

        detail_lbl = tk.Label(
            inner,
            text=(
                f"{size_text}px · kotak {box_text}\n"
                f"{_fmt_time(entry.get('time') or entry.get('mtime'))}"
                f" · {_fmt_size(entry.get('bytes', 0))}"
            ),
            font=(FONT_MONO_FAMILY, 8), fg=COLOR_MUTED, bg=COLOR_INPUT,
            anchor="w", justify="left", wraplength=_THUMB_MAX,
        )
        detail_lbl.grid(row=4, column=0, padx=6, pady=(0, 3), sticky="ew")

        # Seluruh badan kartu (termasuk gambar dan teks) bisa diklik untuk
        # memilih; tombol PULIHKAN tetap punya aksinya sendiri.
        for widget in (card, inner, thumb_box, img_btn, info,
                       reason_lbl, detail_lbl):
            widget.bind("<Button-1>", _on_toggle)

        tk.Button(
            inner, text="PULIHKAN", font=(FONT_UI, 9, "bold"),
            fg=COLOR_ACCENT_FG, bg=COLOR_GREEN, activebackground=COLOR_GREEN_BTN_HOVER,
            activeforeground=COLOR_ACCENT_FG, bd=0, highlightthickness=0,
            relief="flat", cursor="hand2",
            command=lambda e=entry: self.restore_entry(e),
        ).grid(row=5, column=0, padx=6, pady=(0, 6), sticky="ew")

        # Daftarkan kartu supaya bisa dihapus/di-regrid satu per satu tanpa
        # membangun ulang seluruh galeri.
        self._cards[file_key] = {
            "frame": card,
            "sel_var": sel_var,
            "sel_box": sel_box,
            "sel_mark": sel_mark,
            "thumb_btn": img_btn,
            "selected": False,
        }
        self._card_order.append(file_key)
        # Hanya kartu yang memang sudah terpilih (mis. PILIH SEMUA lalu
        # menggulir) yang perlu diwarnai saat dibuat.  Menghindari configure
        # border untuk setiap kartu membuat pembangunan galeri jauh lebih cepat.
        if file_key in self._selected:
            self._paint_selection(file_key)

    # ==========================================
    # ACTIONS
    # ==========================================
    def open_folder(self):
        os.makedirs(self.debug_dir, exist_ok=True)
        if not _open_path(self.debug_dir):
            notify(self, "Panel Filter", f"Folder crop:\n{self.debug_dir}", kind="info")

    def _drop_index_entry(self, filename):
        """Hapus satu baris dari index.jsonl (crop sudah dipulihkan/dihapus)."""
        if not filename:
            return
        index_path = os.path.join(self.debug_dir, _INDEX_FILE)
        try:
            with open(index_path, "r", encoding="utf-8", errors="replace") as handle:
                lines = handle.readlines()
        except Exception:
            return
        kept = []
        for line in lines:
            text = line.strip()
            if not text:
                continue
            try:
                item = json.loads(text)
            except Exception:
                kept.append(line if line.endswith("\n") else line + "\n")
                continue
            if item.get("file") != filename:
                kept.append(line if line.endswith("\n") else line + "\n")
        try:
            with open(index_path, "w", encoding="utf-8") as handle:
                handle.writelines(kept)
        except Exception:
            pass

    def _remove_crop_files(self, entry):
        """Hapus semua file crop milik satu box (termasuk kembaran format).

        Satu box bisa punya ``.png`` lama dan ``.webp`` baru, atau beberapa
        label alasan.  Semuanya dibuang supaya kartunya tidak muncul lagi
        setelah refresh.
        """
        paths = list(entry.get("paths") or [])
        if not paths:
            path = entry.get("path")
            paths = ([path] + _crop_twin_paths(path)) if path else []
        removed = 0
        for path in paths:
            try:
                os.remove(path)
                removed += 1
            except Exception:
                pass
            try:
                self._drop_index_entry(os.path.basename(path))
            except Exception:
                pass
        return removed

    def restore_entry(self, entry, window=None):
        """Pulihkan kandidat SFX: box ini diterjemahkan lagi pada run berikutnya.

        Sama dengan menghapus file PNG-nya di folder debug.  Crop dihapus dari
        galeri supaya daftar yang tampil = yang masih dibuang.
        """
        image = entry.get("image") or ""
        image_key = entry.get("image_key") or ""
        legacy = not bool(image_key)
        lookup_name = image_key or image
        box = entry.get("box")
        crop = entry.get("file") or ""

        done = False
        if box:
            done = sfx_exclude.restore(lookup_name, box, legacy=legacy)
        if not done and crop:
            done = sfx_exclude.restore_by_crop(lookup_name, crop, legacy=legacy)

        path = entry.get("path")
        if path or entry.get("paths"):
            self._remove_crop_files(entry)

        if window is not None:
            try:
                window.destroy()
            except Exception:
                pass

        if hasattr(self.master, "append_log"):
            try:
                self.master.append_log(
                    f"[i] Dipulihkan: {image} kotak "
                    f"{','.join(str(v) for v in box) if box else '-'} "
                    "-> diterjemahkan lagi.\n"
                )
            except Exception:
                pass
        # Cukup buang kartu ini; kartu lain tidak perlu dibangun ulang.
        self._remove_cards([entry])

    def clear_all(self):
        if not self._entries:
            self.refresh()
            return
        if not confirm(
            self,
            "Hapus crop debug",
            f"Hapus {len(self._entries)} crop debug beserta index-nya?\n\n"
            "Hanya file di folder debug yang dihapus; halaman sumber dan hasil "
            "terjemahan tidak disentuh.",
            confirm_text="HAPUS SEMUA", cancel_text="BATAL",
            kind="danger", danger=True,
        ):
            return

        removed = 0
        for entry in self._entries:
            # "Bersihkan galeri" tidak boleh memulihkan semuanya: kunci dulu
            # supaya box tetap dibuang walau crop-nya tidak ada lagi.
            box = entry.get("box")
            if box:
                try:
                    image_key = entry.get("image_key") or ""
                    legacy = not bool(image_key)
                    sfx_exclude.pin(
                        image_key or (entry.get("image") or ""),
                        box,
                        legacy=legacy,
                    )
                except Exception:
                    pass
            removed += self._remove_crop_files(entry)
        try:
            os.remove(os.path.join(self.debug_dir, _INDEX_FILE))
        except Exception:
            pass

        if hasattr(self.master, "append_log"):
            try:
                self.master.append_log(f"[i] Debug filter dibersihkan: {removed} crop.\n")
            except Exception:
                pass
        self.refresh()

    # ==========================================
    # SELEKSI (pilih satu-satu / semua, hapus sekaligus)
    # ==========================================
    def _sync_sel_ui(self):
        """Sinkronkan label jumlah & teks tombol sesuai isi self._selected."""
        n = len(self._selected)
        self.sel_count_lbl.configure(text=f"{n} dipilih")
        self.delete_sel_btn.configure(text=f"PULIHKAN TERPILIH ({n})")

    def select_all_visible(self):
        """Pilih semua crop di halaman aktif.

        Pilihan bersifat global: crop yang sudah dipilih di halaman lain tetap
        terpilih, sehingga PULIHKAN TERPILIH bisa mencakup beberapa halaman.
        """
        for entry in self._page_slice():
            key = entry.get("file")
            if key:
                self._selected.add(key)
        # Update checkbox + border kartu yang sudah ada saja; tanpa rebuild.
        for key in list(self._cards):
            self._paint_selection(key)
        self._sync_sel_ui()

    def deselect_all(self):
        self._selected = set()
        for key in list(self._cards):
            self._paint_selection(key)
        self._sync_sel_ui()

    def delete_selected(self):
        """Pulihkan crop yang dicentang -> box ikut diterjemahkan lagi.

        Setara dengan menekan tombol PULIHKAN pada tiap kartu terpilih:
        box dilepas dari daftar exclude dan file crop dihapus dari galeri.
        Halaman sumber & hasil terjemahan tidak disentuh.
        """
        if not self._selected:
            return
        chosen = [e for e in self._entries if e.get("file") in self._selected]
        if not chosen:
            self._selected = set()
            self._sync_sel_ui()
            self.refresh()
            return

        if not confirm(
            self,
            "Pulihkan crop terpilih",
            f"Pulihkan {len(chosen)} crop yang dipilih?\n\n"
            "Box ini akan diterjemahkan lagi pada run berikutnya. "
            "Halaman sumber & hasil terjemahan tidak disentuh.",
            confirm_text="PULIHKAN", cancel_text="BATAL",
            kind="question",
        ):
            return

        restored = 0
        for entry in chosen:
            image = entry.get("image") or ""
            image_key = entry.get("image_key") or ""
            legacy = not bool(image_key)
            lookup_name = image_key or image
            box = entry.get("box")
            crop = entry.get("file") or ""

            done = False
            if box:
                done = sfx_exclude.restore(lookup_name, box, legacy=legacy)
            if not done and crop:
                done = sfx_exclude.restore_by_crop(
                    lookup_name, crop, legacy=legacy
                )

            path = entry.get("path")
            if path or entry.get("paths"):
                self._remove_crop_files(entry)
            if done:
                restored += 1

        if hasattr(self.master, "append_log"):
            try:
                self.master.append_log(
                    f"[i] Dipulihkan: {restored} crop terpilih "
                    "-> diterjemahkan lagi.\n"
                )
            except Exception:
                pass

        self._selected = set()
        self._sync_sel_ui()
        # Hapus hanya kartu yang dipulihkan, satu kali, tanpa rebuild galeri.
        self._remove_cards(chosen)
