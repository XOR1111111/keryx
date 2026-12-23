import os
import re
import sys
from collections import deque
import queue
import threading
import time
import traceback
import webbrowser
from tkinter import filedialog
import customtkinter as ctk
from tkinterdnd2 import TkinterDnD, DND_FILES
from PIL import Image

import keryx.core.config as config
from keryx.core.config import config_manager, PROVIDER_REGISTRY, PROMPT_STYLE_CHOICES
from keryx.core.detectors import create_detector
from keryx.core.detector_models import detector_spec, is_detector_ready
from keryx.core.inpaint_models import inpaint_spec, is_inpaint_ready
from keryx.core.providers import create_provider_pool
from keryx.core.translator import (
    process_single_image, process_pdf, process_folder, process_archive,
    scan_filter_only,
)
from keryx.core.version import APP_VER
from keryx.gui.advanced_settings import AdvancedSettingsDialog
from keryx.gui.debug_filter import DebugFilterDialog
from keryx.gui.translation_editor import TranslationEditorDialog
from keryx.gui.dialogs import confirm, choose, place_toplevel, lock_toplevel_size
from keryx.gui.widgets import QueueWriteDescriptor, RetroOptionMenu
from keryx.core.services.usage_tracker import usage_tracker
from keryx.core.services import api_pool_state, sfx_exclude, workspace
from keryx.gui.theme import (
    COLOR_BG, COLOR_BG_SOFT, COLOR_CARD, COLOR_WIDGET, COLOR_INPUT,
    COLOR_BORDER, COLOR_BORDER_STRONG, COLOR_ACCENT, COLOR_ACCENT_HOVER,
    COLOR_ACCENT_FG, COLOR_WHITE, COLOR_GRAY, COLOR_TEXT, COLOR_MUTED,
    COLOR_DARK_BTN, COLOR_DARK_BTN_HOVER, COLOR_MUTED_BTN,
    COLOR_GREEN, COLOR_CYAN, COLOR_BLUE, COLOR_ORANGE, COLOR_RED, COLOR_YELLOW,
    COLOR_RED_BTN, COLOR_RED_BTN_HOVER,
    RADIUS_CARD, RADIUS_CONTROL, RADIUS_SMALL,
    FONT_UI, FONT_TITLE, FONT_DIALOG_TITLE, FONT_SECTION, FONT_LABEL,
    FONT_BODY, FONT_SMALL, FONT_CAPTION, FONT_BUTTON_LG, FONT_BUTTON_SM,
    FONT_BUTTON_XS, FONT_MONO_SM, FONT_MONO_XS, FONT_LOG,
    FONT_BODY_BOLD, FONT_LOG_TIME, COLOR_LOG_CHIP,
)

_LOG_TAG_RE = re.compile(r"^(\s*)\[([^\]]{1,24})\]\s?(.*)$")

# Known pipeline stage tags -> short Indonesian labels shown as a chip.
_STAGE_LABELS = {
    "detect": "DETEKSI",
    "scan": "SCAN",
    "render": "RENDER",
    "render-only": "RENDER",
    "cache": "CACHE",
    "timer": "SELESAI",
    "usage": "API",
    "pdf": "PDF",
    "batch": "BATCH",
    "multi-page": "BATCH",
    "webtoon": "WEBTOON",
    "placement": "TATA LETAK",
    "inpaint": "INPAINT",
    "source": "SUMBER",
    "detector": "DETEKTOR",
    "workspace": "WORKSPACE",
}

# Icons per event kind (glyphs covered by Inter/Fira Code fallbacks).
_EVENT_ICONS = {
    "ok": "✓",
    "err": "✕",
    "info": "•",
    "stage": "▸",
    "warn": "!",
    "text": "·",
}


def _parse_log_event(line):
    """Turn one raw log line into a structured activity-feed event.

    Returns ``(kind, label, text)`` or ``None`` for blank lines.
    ``kind`` is one of ok/err/info/warn/stage/rule/text.
    """
    m = _LOG_TAG_RE.match(line)
    if m:
        tag = m.group(2).strip()
        rest = m.group(3).strip()
        key = tag.lower()
        if key in ("+", "ok", "sukses"):
            return ("ok", None, rest)
        if key in ("!", "error", "gagal"):
            return ("err", None, rest)
        if key in ("i", "info"):
            return ("info", None, rest)
        if key in ("warn", "peringatan"):
            return ("warn", None, rest)
        base = key.split()[0] if key else ""
        if base in _STAGE_LABELS:
            label = _STAGE_LABELS[base]
            suffix = tag[len(base):].strip()
            if suffix:
                label = f"{label} {suffix}"
            return ("stage", label, rest)
        return ("text", None, line.rstrip())
    stripped = line.strip()
    if not stripped:
        return None
    if len(stripped) >= 3 and set(stripped) <= set("-=~_|#▬░─"):
        return ("rule", None, "")
    return ("text", None, line.rstrip())


def _normalize_sfx_mode(value):
    """Map a stored SFX filter mode to one of the UI selector values."""
    mode = str(value or "ringan").strip().lower()
    if mode in ("mati", "off", "none", "nonaktif", "false", "0"):
        return "mati"
    if mode not in ("ringan", "sedang", "berat"):
        return "ringan"
    return mode


class KERYXWindow(ctk.CTk, TkinterDnD.DnDWrapper):
    def __init__(self):
        ctk.CTk.__init__(self, className="keryx")
        TkinterDnD.DnDWrapper.__init__(self)

        try:
            self.TkdndVersion = TkinterDnD._require(self)
        except Exception as e:
            self.append_log(f"[!] Gagal menginisialisasi drag and drop: {e}")

        self.ic_folder = None
        self.ic_settings = None
        self.ic_eye = None
        self.ic_eye_off = None
        try:
            assets_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'assets')
            icon_file = os.path.join(assets_dir, 'icons', 'folder.png')
            if os.path.exists(icon_file):
                pil_img = Image.open(icon_file)
                self.ic_folder = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(20, 20))

            icon_settings_file = os.path.join(assets_dir, 'icons', 'settings.png')
            if os.path.exists(icon_settings_file):
                pil_img_settings = Image.open(icon_settings_file)
                self.ic_settings = ctk.CTkImage(light_image=pil_img_settings, dark_image=pil_img_settings, size=(14, 14))

            icon_eye_file = os.path.join(assets_dir, 'icons', 'eye.png')
            if os.path.exists(icon_eye_file):
                pil_img_eye = Image.open(icon_eye_file)
                self.ic_eye = ctk.CTkImage(light_image=pil_img_eye, dark_image=pil_img_eye, size=(14, 14))

            icon_eye_off_file = os.path.join(assets_dir, 'icons', 'eye_off.png')
            if os.path.exists(icon_eye_off_file):
                pil_img_eye_off = Image.open(icon_eye_off_file)
                self.ic_eye_off = ctk.CTkImage(light_image=pil_img_eye_off, dark_image=pil_img_eye_off, size=(14, 14))
        except Exception as e:
            self.append_log(f"[!] Gagal memuat ikon: {e}")
            traceback.print_exc()

        try:
            self.withdraw()
            self.attributes("-alpha", 0.0)
        except Exception as e:
            self.append_log(f"[!] Gagal mengatur transparansi jendela: {e}")

        self.title(f"Keryx Penerjemah Manga {APP_VER}")
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        try:
            win_scale = float(self._get_window_scaling() or 1.0)
        except Exception:
            win_scale = 1.0
        if win_scale <= 0:
            win_scale = 1.0
        w_awal, h_awal = 960, 650
        max_w = max(840, int((screen_width - 30) / win_scale))
        max_h = max(540, int((screen_height - 60) / win_scale))
        w_awal = min(w_awal, max_w)
        h_awal = min(h_awal, max_h)
        phys_w = round(w_awal * win_scale)
        phys_h = round(h_awal * win_scale)
        x = max(0, (screen_width - phys_w) // 2)
        y = max(0, (screen_height - phys_h) // 2)
        self.geometry(f"{w_awal}x{h_awal}+{x}+{y}")
        self.minsize(840, 540)
        self.resizable(True, True)
        self.configure(fg_color=COLOR_BG)

        self.yolo_model = None
        self.yolo_loading_done = False
        self.translating = False
        self.render_only_running = False
        self.scanning = False

        self.grid_columnconfigure(0, weight=1, minsize=430)
        self.grid_columnconfigure(1, weight=1, minsize=350)
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)

        self.create_main_panel()

        self.log_queue = queue.Queue()
        sys.stdout = QueueWriteDescriptor(self.log_queue.put, sys.__stdout__)
        sys.stderr = QueueWriteDescriptor(self.log_queue.put, sys.__stderr__)

        self.after(100, self.process_log_queue)
        self.load_settings_into_ui()

        threading.Thread(target=self.load_yolo_model, daemon=True).start()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.show_loading_screen()

    def show_loading_screen(self):
        splash = ctk.CTkToplevel(self)
        w_splash, h_splash = 250, 280

        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        try:
            sp_scale = float(splash._get_window_scaling() or 1.0)
        except Exception:
            sp_scale = 1.0
        if sp_scale <= 0:
            sp_scale = 1.0
        x_pos = max(0, (screen_width - round(w_splash * sp_scale)) // 2)
        y_pos = max(0, (screen_height - round(h_splash * sp_scale)) // 2)

        splash.geometry(f"{w_splash}x{h_splash}+{x_pos}+{y_pos}")
        splash.overrideredirect(True)
        try:
            splash.attributes("-topmost", True)
        except Exception:
            pass

        transparent_color = "#000001"
        splash.configure(fg_color=transparent_color)
        if sys.platform == 'win32':
            try:
                splash.attributes("-transparentcolor", transparent_color)
            except Exception:
                pass

        card_frame = ctk.CTkFrame(
            splash, fg_color=COLOR_BG_SOFT, corner_radius=0,
            border_width=1, border_color=COLOR_BORDER_STRONG,
        )
        card_frame.pack(fill="both", expand=True, padx=2, pady=2)

        frame_pusat = ctk.CTkFrame(card_frame, fg_color="transparent")
        frame_pusat.pack(expand=True, fill="both", padx=18, pady=22)

        icon_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'assets', 'favicon.ico')
        try:
            if os.path.exists(icon_path):
                img_asli = Image.open(icon_path)
                img_logo = ctk.CTkImage(light_image=img_asli, dark_image=img_asli, size=(90, 90))
                lbl_logo = ctk.CTkLabel(frame_pusat, text="", image=img_logo)
                lbl_logo.pack(pady=(5, 10))
            else:
                ctk.CTkLabel(frame_pusat, text="◇", font=(FONT_UI, 54, "bold"), text_color=COLOR_ACCENT).pack(pady=(5, 10))
        except Exception as e:
            self.append_log(f"[!] Gagal memuat logo splash: {e}")
            ctk.CTkLabel(frame_pusat, text="◇", font=(FONT_UI, 54, "bold"), text_color=COLOR_ACCENT).pack(pady=(5, 10))

        ctk.CTkLabel(frame_pusat, text="Keryx", font=FONT_TITLE, text_color=COLOR_ACCENT).pack(pady=(0, 2))
        lbl_status = ctk.CTkLabel(frame_pusat, text="Menyiapkan...", font=(FONT_UI, 10), text_color=COLOR_GRAY)
        lbl_status.pack(pady=(0, 15))

        progress_loading = ctk.CTkProgressBar(
            frame_pusat, width=180, height=5, corner_radius=3,
            progress_color=COLOR_ACCENT, fg_color=COLOR_DARK_BTN,
        )
        progress_loading.pack()
        progress_loading.set(0)

        def run_loading(value=0):
            if value < 0.9:
                progress_loading.set(value)
                lbl_status.configure(text="Memuat mesin neural...")
                splash.after(15, lambda: run_loading(value + 0.02))
            else:
                model_missing = not is_detector_ready(config.BUBBLE_DETECTOR)

                if getattr(self, 'yolo_loading_done', False) or model_missing:
                    if value <= 1.0:
                        progress_loading.set(value)
                        lbl_status.configure(
                            text="Mesin siap!" if self.yolo_model else "Mesin gagal!"
                        )
                        splash.after(15, lambda: run_loading(value + 0.05))
                    else:
                        try:
                            self.deiconify()
                            self.lift()
                            self.focus_force()
                            self.attributes("-topmost", True)
                            self.after(50, lambda: self.attributes("-topmost", False))
                            self.update()
                        except Exception:
                            pass
                        splash.destroy()
                        try:
                            self.attributes("-alpha", 1.0)
                        except Exception:
                            pass

                        try:
                            if os.path.exists(icon_path):
                                self.iconbitmap(icon_path)
                        except Exception:
                            pass
                else:
                    progress_loading.set(0.9)
                    lbl_status.configure(text="Menyiapkan model YOLO...")
                    splash.after(50, lambda: run_loading(0.9))

        splash.after(200, lambda: run_loading(0))

    def create_main_panel(self):
        card_style = dict(
            fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER,
            corner_radius=RADIUS_CARD,
        )

        # ==========================================
        # LEFT COLUMN — SOURCE, SETTINGS, ACTIONS
        # ==========================================
        left_container = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        left_container.grid(row=0, column=0, sticky="nsew", padx=(12, 6), pady=(12, 7))
        left_container.grid_columnconfigure(0, weight=1)
        left_container.grid_rowconfigure(0, weight=1)
        left_container.grid_rowconfigure(1, weight=0)

        left_scroll = ctk.CTkScrollableFrame(
            left_container, fg_color="transparent", corner_radius=0,
            scrollbar_button_color=COLOR_BORDER_STRONG,
            scrollbar_button_hover_color=COLOR_MUTED,
        )
        left_scroll.grid(row=0, column=0, sticky="nsew")
        left_scroll.grid_columnconfigure(0, weight=1)
        try:
            left_scroll._scrollbar.configure(width=4)
        except Exception:
            pass

        # --- Card 1: Sumber ---
        card1 = ctk.CTkFrame(left_scroll, **card_style)
        card1.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=(0, 8))
        card1.grid_columnconfigure(0, weight=1)
        card1.grid_columnconfigure(1, weight=0)
        card1.grid_columnconfigure(2, weight=0)

        ctk.CTkLabel(
            card1, text="SUMBER", font=FONT_SECTION,
            text_color=COLOR_ACCENT, anchor="w",
        ).grid(row=0, column=0, columnspan=3, padx=14, pady=(8, 4), sticky="w")

        ctk.CTkFrame(card1, height=1, fg_color=COLOR_BORDER, corner_radius=0).grid(
            row=1, column=0, columnspan=3, sticky="ew", padx=14, pady=(0, 6)
        )

        self.path_entry = ctk.CTkEntry(
            card1, placeholder_text="Pilih file/folder yang akan diterjemahkan...",
            placeholder_text_color=COLOR_MUTED,
            font=FONT_BODY, fg_color=COLOR_INPUT, text_color=COLOR_TEXT,
            border_width=1, border_color=COLOR_BORDER, corner_radius=RADIUS_CONTROL,
            height=30,
        )
        self.path_entry.configure(state="disabled")
        self.path_entry.grid(row=2, column=0, padx=(14, 8), pady=(0, 8), sticky="ew")

        btn_file = ctk.CTkButton(
            card1, text="FILE", width=62, height=30,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, command=lambda: self.open_file_selector("file")
        )
        btn_file.grid(row=2, column=1, padx=(0, 4), pady=(0, 8), sticky="e")

        btn_folder = ctk.CTkButton(
            card1, text="FOLDER", width=68, height=30,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, command=lambda: self.open_file_selector("folder")
        )
        btn_folder.grid(row=2, column=2, padx=(0, 14), pady=(0, 8), sticky="e")

        try:
            self.drop_target_register(DND_FILES)
            self.dnd_bind('<<Drop>>', self.handle_file_drop)
            self.path_entry._entry.drop_target_register(DND_FILES)
            self.path_entry._entry.dnd_bind('<<Drop>>', self.handle_file_drop)
        except Exception:
            pass

        # --- Card 2: Pengaturan ---
        card2 = ctk.CTkFrame(left_scroll, **card_style)
        card2.grid(row=1, column=0, sticky="ew", padx=(0, 4))
        card2.grid_columnconfigure(0, weight=1, uniform="settings")
        card2.grid_columnconfigure(1, weight=1, uniform="settings")

        ctk.CTkLabel(
            card2, text="PENGATURAN", font=FONT_SECTION,
            text_color=COLOR_ACCENT, anchor="w",
        ).grid(row=0, column=0, columnspan=2, padx=14, pady=(8, 4), sticky="w")

        ctk.CTkFrame(card2, height=1, fg_color=COLOR_BORDER, corner_radius=0).grid(
            row=1, column=0, columnspan=2, sticky="ew", padx=14, pady=(0, 3)
        )

        def create_field(parent, label_text, row, col, widget_class, **kwargs):
            columnspan = kwargs.pop("columnspan", 1)
            frame = ctk.CTkFrame(parent, fg_color="transparent")
            frame.grid(row=row, column=col, columnspan=columnspan,
                       padx=(14, 7) if col == 0 and columnspan == 1 else ((7, 14) if col == 1 else 14),
                       pady=2, sticky="ew")
            frame.grid_columnconfigure(0, weight=1)

            lbl = ctk.CTkLabel(
                frame, text=label_text, font=FONT_LABEL,
                text_color=COLOR_GRAY, anchor="w",
            )
            lbl.grid(row=0, column=0, sticky="w", pady=(0, 1))

            widget = widget_class(frame, **kwargs)
            widget.grid(row=1, column=0, sticky="ew")
            return widget

        provider_display_names = [p.display_name for p in PROVIDER_REGISTRY.values()]

        self.source_lang_spinner = create_field(
            card2, "BAHASA SUMBER → INDONESIA", 2, 0, RetroOptionMenu,
            values=["English", "Japanese", "Chinese"],
            font=FONT_BODY, height=28, command=self.on_source_lang_changed
        )

        self.provider_spinner = create_field(
            card2, "PROVIDER AI", 2, 1, RetroOptionMenu,
            values=provider_display_names,
            font=FONT_BODY, height=28, command=self.on_provider_changed
        )

        api_key_frame = ctk.CTkFrame(card2, fg_color="transparent")
        api_key_frame.grid(row=3, column=0, padx=(14, 7), pady=3, sticky="ew")
        api_key_frame.grid_columnconfigure(0, weight=1)
        api_key_frame.grid_columnconfigure(1, weight=0)
        api_key_frame.grid_columnconfigure(2, weight=0)

        ctk.CTkLabel(
            api_key_frame, text="KUNCI API", font=FONT_LABEL,
            text_color=COLOR_GRAY, anchor="w"
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 2))

        self.api_key_entry = ctk.CTkEntry(
            api_key_frame, show="•", placeholder_text="Masukkan API key provider...",
            placeholder_text_color=COLOR_MUTED,
            font=FONT_MONO_SM, fg_color=COLOR_INPUT, text_color=COLOR_TEXT,
            border_width=1, border_color=COLOR_BORDER,
            corner_radius=RADIUS_CONTROL, height=28
        )
        self.api_key_entry.grid(row=1, column=0, sticky="ew", padx=(0, 4))
        self.api_key_entry.bind("<KeyRelease>", lambda e: self.on_api_key_changed(self.api_key_entry.get()))

        self.api_pool_btn = ctk.CTkButton(
            api_key_frame, text="POOL 1", width=64, height=28,
            font=FONT_BUTTON_XS, text_color=COLOR_CYAN,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, command=self.manage_api_key_pool,
        )
        self.api_pool_btn.grid(row=1, column=1, sticky="e", padx=(0, 4))

        self.toggle_key_btn = ctk.CTkButton(
            api_key_frame, text="" if self.ic_eye else "👁",
            image=self.ic_eye, width=28, height=28,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, command=self.toggle_api_key_visibility
        )
        self.toggle_key_btn.grid(row=1, column=2, sticky="e")

        self.model_entry = create_field(
            card2, "NAMA MODEL", 3, 1, ctk.CTkEntry,
            placeholder_text="misal. gemini-3.1-flash-lite",
            placeholder_text_color=COLOR_MUTED,
            font=FONT_MONO_SM, fg_color=COLOR_INPUT, text_color=COLOR_TEXT,
            border_width=1, border_color=COLOR_BORDER,
            corner_radius=RADIUS_CONTROL, height=28
        )
        self.model_entry.bind("<KeyRelease>", lambda e: self.on_model_changed(self.model_entry.get()))

        self.sfx_spinner = create_field(
            card2, "MODE FILTER SFX", 4, 0, RetroOptionMenu,
            values=['mati', 'ringan', 'sedang', 'berat'],
            font=FONT_BODY, height=28, command=self.on_sfx_changed
        )

        self.base_url_entry = create_field(
            card2, "BASE URL (PROVIDER CUSTOM)", 4, 1, ctk.CTkEntry,
            placeholder_text="https://api.yourprovider.com/v1",
            placeholder_text_color=COLOR_MUTED,
            font=FONT_MONO_SM, fg_color=COLOR_INPUT, text_color=COLOR_TEXT,
            border_width=1, border_color=COLOR_BORDER,
            corner_radius=RADIUS_CONTROL, height=28
        )
        self.base_url_entry.bind("<KeyRelease>", lambda e: self.on_base_url_changed(self.base_url_entry.get()))

        self.prompt_style_spinner = create_field(
            card2, "GAYA PROMPT (GENRE)", 5, 0, RetroOptionMenu,
            values=list(PROMPT_STYLE_CHOICES.values()),
            font=FONT_BODY, height=28, command=self.on_prompt_style_changed,
            columnspan=2,
        )

        ctk.CTkButton(
            card2, text="Lanjutan", height=28,
            font=FONT_BUTTON_SM, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, command=self.open_advanced_settings,
        ).grid(row=6, column=0, padx=(14, 4), pady=(5, 6), sticky="ew")

        self.test_api_btn = ctk.CTkButton(
            card2, text="Tes API", height=28,
            font=FONT_BUTTON_SM, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, command=self.test_api_connection,
        )
        self.test_api_btn.grid(row=6, column=1, padx=(4, 14), pady=(5, 6), sticky="ew")

        ctk.CTkButton(
            card2, text="Panel Filter", height=24,
            font=FONT_BUTTON_SM, text_color=COLOR_CYAN,
            fg_color="transparent", hover_color=COLOR_DARK_BTN_HOVER,
            border_width=0, corner_radius=RADIUS_CONTROL,
            command=self.open_debug_filter,
        ).grid(row=7, column=0, columnspan=2, padx=14, pady=(0, 1), sticky="ew")

        self.ai_status_label = ctk.CTkLabel(
            card2, text="AI: -", height=18, font=FONT_MONO_XS,
            text_color=COLOR_GRAY, anchor="w", cursor="hand2",
        )
        self.ai_status_label.grid(row=8, column=0, columnspan=2, padx=14, pady=(0, 1), sticky="ew")
        self.ai_status_label.bind("<Button-1>", lambda _e: self.open_advanced_settings())

        self.help_label = ctk.CTkLabel(
            card2,
            text=(
                "Filter SFX: ringan / sedang / berat. Klik 'Lanjutan' untuk "
                "model, font, dan pembersihan teks."
            ),
            font=FONT_CAPTION, text_color=COLOR_MUTED, anchor="w", justify="left",
            wraplength=400,
        )
        self.help_label.grid(row=9, column=0, columnspan=2, padx=14, pady=(0, 6), sticky="ew")

        action_frame = ctk.CTkFrame(left_container, fg_color="transparent")
        action_frame.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        action_frame.grid_columnconfigure(0, weight=1)
        action_frame.grid_columnconfigure(1, weight=0)
        action_frame.grid_columnconfigure(2, weight=0)

        self.translate_btn = ctk.CTkButton(
            action_frame, text="Terjemahkan", font=FONT_BUTTON_LG,
            text_color=COLOR_ACCENT_FG,
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            corner_radius=RADIUS_CONTROL, height=36,
            command=self.start_translation
        )
        self.translate_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.scan_btn = ctk.CTkButton(
            action_frame, text="Scan", font=FONT_BUTTON_SM,
            text_color=COLOR_TEXT, fg_color=COLOR_DARK_BTN,
            hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL,
            height=36, width=80, command=self.start_scan_filter,
        )
        self.scan_btn.grid(row=0, column=1, sticky="ew", padx=(0, 4))

        self.open_folder_btn = ctk.CTkButton(
            action_frame, text="" if self.ic_folder else "Folder", image=self.ic_folder,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, height=36, width=38,
            command=self.open_output_folder
        )
        self.open_folder_btn.grid(row=0, column=2, sticky="ew")

        self.rerender_btn = ctk.CTkButton(
            action_frame, text="Render Ulang", font=FONT_BUTTON_SM,
            text_color=COLOR_CYAN, fg_color=COLOR_DARK_BTN,
            hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, height=30,
            command=self.start_rerender,
        )
        self.rerender_btn.grid(
            row=1, column=0, columnspan=3, sticky="ew", pady=(5, 0)
        )

        self.editor_btn = ctk.CTkButton(
            action_frame, text="Editor Terjemahan", font=FONT_BUTTON_SM,
            text_color=COLOR_YELLOW, fg_color=COLOR_DARK_BTN,
            hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, height=30,
            command=self.open_translation_editor,
        )
        self.editor_btn.grid(
            row=2, column=0, columnspan=3, sticky="ew", pady=(5, 0)
        )

        # ==========================================
        # RIGHT COLUMN — ACTIVITY FEED
        # ==========================================
        right_container = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)
        right_container.grid(row=0, column=1, sticky="nsew", padx=(6, 12), pady=(12, 7))
        right_container.grid_columnconfigure(0, weight=1)
        right_container.grid_rowconfigure(0, weight=1)

        card3 = ctk.CTkFrame(right_container, **card_style)
        card3.grid(row=0, column=0, sticky="nsew")
        card3.grid_columnconfigure(0, weight=1)
        for _r in range(4):
            card3.grid_rowconfigure(_r, weight=0)
        card3.grid_rowconfigure(4, weight=1)

        # --- Header: title, event counter, toolbar ---
        log_header = ctk.CTkFrame(card3, fg_color="transparent")
        log_header.grid(row=0, column=0, sticky="ew", padx=14, pady=(8, 4))
        log_header.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            log_header, text="AKTIVITAS", font=FONT_SECTION,
            text_color=COLOR_ACCENT, anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self.log_count_label = ctk.CTkLabel(
            log_header, text="0 event", font=FONT_CAPTION,
            text_color=COLOR_MUTED, anchor="w",
        )
        self.log_count_label.grid(row=0, column=1, sticky="w", padx=(8, 0))

        self.btn_autoscroll = ctk.CTkButton(
            log_header, text="⏸", width=26, height=24,
            font=FONT_SMALL, text_color=COLOR_GREEN,
            fg_color="transparent", hover_color=COLOR_DARK_BTN_HOVER,
            corner_radius=RADIUS_SMALL, command=self.toggle_autoscroll
        )
        self.btn_autoscroll.grid(row=0, column=2, padx=(0, 2), pady=0, sticky="e")

        btn_copy = ctk.CTkButton(
            log_header, text="⧉", width=26, height=24,
            font=FONT_SMALL, text_color=COLOR_GRAY,
            fg_color="transparent", hover_color=COLOR_DARK_BTN_HOVER,
            corner_radius=RADIUS_SMALL, command=self.copy_log
        )
        btn_copy.grid(row=0, column=3, padx=2, sticky="e")

        btn_clear = ctk.CTkButton(
            log_header, text="✕", width=26, height=24,
            font=FONT_SMALL, text_color=COLOR_GRAY,
            fg_color="transparent", hover_color=COLOR_DARK_BTN_HOVER,
            corner_radius=RADIUS_SMALL, command=self.clear_log
        )
        btn_clear.grid(row=0, column=4, padx=2, sticky="e")

        # --- Filter tabs + model chip ---
        log_tabs = ctk.CTkFrame(card3, fg_color="transparent")
        log_tabs.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 4))
        log_tabs.grid_columnconfigure(3, weight=1)

        self.log_filter_buttons = {}
        for _i, (_key, _label) in enumerate((
            ("all", "Semua"), ("important", "Penting"), ("error", "Error"),
        )):
            _btn = ctk.CTkButton(
                log_tabs, text=_label, width=56, height=22,
                font=FONT_BUTTON_XS, corner_radius=RADIUS_SMALL,
                border_width=0, fg_color="transparent",
                hover_color=COLOR_DARK_BTN_HOVER,
                command=lambda k=_key: self.set_log_filter(k),
            )
            _btn.grid(row=0, column=_i, padx=(0, 4), sticky="w")
            self.log_filter_buttons[_key] = _btn

        self.log_model_label = ctk.CTkLabel(
            log_tabs, text="", font=FONT_MONO_XS,
            text_color=COLOR_MUTED, anchor="e",
        )
        self.log_model_label.grid(row=0, column=3, sticky="e")

        # --- Summary strip: status · cache · API calls · duration ---
        summary = ctk.CTkFrame(
            card3, fg_color=COLOR_WIDGET,
            border_width=1, border_color=COLOR_BORDER,
            corner_radius=RADIUS_SMALL,
        )
        summary.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 6))
        summary.grid_columnconfigure(2, weight=1)

        self.summary_dot = ctk.CTkLabel(
            summary, text="●", font=FONT_CAPTION,
            text_color=COLOR_GREEN, width=10,
        )
        self.summary_dot.grid(row=0, column=0, padx=(8, 0), pady=4)

        self.summary_status = ctk.CTkLabel(
            summary, text="Siap", font=FONT_LABEL,
            text_color=COLOR_TEXT, anchor="w",
        )
        self.summary_status.grid(row=0, column=1, padx=(4, 6), pady=4, sticky="w")

        self.summary_cache = ctk.CTkLabel(
            summary, text="cache —", font=FONT_MONO_XS,
            text_color=COLOR_MUTED,
        )
        self.summary_cache.grid(row=0, column=3, padx=(0, 10), pady=4)

        self.summary_api = ctk.CTkLabel(
            summary, text="0 API", font=FONT_MONO_XS,
            text_color=COLOR_MUTED,
        )
        self.summary_api.grid(row=0, column=4, padx=(0, 8), pady=4)

        self.summary_time = ctk.CTkLabel(
            summary, text="0s", font=FONT_MONO_XS,
            text_color=COLOR_GRAY,
        )
        self.summary_time.grid(row=0, column=5, padx=(0, 8), pady=4)

        ctk.CTkFrame(card3, height=1, fg_color=COLOR_BORDER, corner_radius=0).grid(
            row=3, column=0, sticky="ew", padx=14
        )

        # --- Feed body: blends with the card surface (no black terminal box) ---
        self.log_textbox = ctk.CTkTextbox(
            card3, font=FONT_LOG, fg_color=COLOR_CARD, text_color=COLOR_TEXT,
            border_width=0, corner_radius=RADIUS_CONTROL,
            wrap="word", spacing1=4, spacing3=4,
            scrollbar_button_color=COLOR_BORDER_STRONG,
            scrollbar_button_hover_color=COLOR_MUTED_BTN,
        )
        for tag, opts in (
            ("time", dict(foreground=COLOR_MUTED, font=FONT_LOG_TIME)),
            ("stage_head", dict(spacing1=10)),
            ("chip", dict(foreground=COLOR_ACCENT, background=COLOR_LOG_CHIP,
                          font=FONT_BUTTON_XS)),
            ("icon_ok", dict(foreground=COLOR_GREEN, font=FONT_BODY_BOLD)),
            ("icon_err", dict(foreground=COLOR_RED, font=FONT_BODY_BOLD)),
            ("icon_info", dict(foreground=COLOR_CYAN, font=FONT_BODY_BOLD)),
            ("icon_stage", dict(foreground=COLOR_ACCENT, font=FONT_BODY_BOLD)),
            ("icon_warn", dict(foreground=COLOR_ORANGE, font=FONT_BODY_BOLD)),
            ("icon_text", dict(foreground=COLOR_MUTED)),
            ("msg_ok", dict(foreground=COLOR_TEXT, lmargin2=64)),
            ("msg_err", dict(foreground=COLOR_RED, lmargin2=64)),
            ("msg_info", dict(foreground=COLOR_TEXT, lmargin2=64)),
            ("msg_stage", dict(foreground=COLOR_TEXT, lmargin2=64)),
            ("msg_warn", dict(foreground=COLOR_ORANGE, lmargin2=64)),
            ("msg_text", dict(foreground=COLOR_GRAY, lmargin2=64)),
            ("empty", dict(foreground=COLOR_MUTED, font=FONT_SMALL,
                           justify="center")),
        ):
            try:
                self.log_textbox.tag_config(tag, **opts)
            except Exception:
                pass
        try:
            self.log_textbox._y_scrollbar.configure(width=5)
        except Exception:
            pass
        self.log_textbox.grid(
            row=4, column=0, sticky="nsew", padx=(8, 8), pady=(4, 8)
        )

        self.log_autoscroll = True
        self.log_filter = "all"
        self._log_events = deque(maxlen=1200)
        self._log_buffer = ""
        self._last_kind = None
        self._log_event_count = 0
        self._empty_shown = False
        self._cache_reused = None
        self._run_started = None
        self._final_duration = None
        self._timer_text = None
        self.log_textbox.configure(state="disabled")
        self._sync_log_filter_buttons()
        self._sync_autoscroll_button()
        self._rerender_log()

        # ==========================================
        # STATUS BAR
        # ==========================================
        status_bar = ctk.CTkFrame(
            self, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER,
            corner_radius=RADIUS_CARD,
        )
        status_bar.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 10))
        status_bar.grid_columnconfigure(1, weight=1)

        self.lbl_status = ctk.CTkLabel(
            status_bar, text="Siap", font=FONT_LABEL,
            text_color=COLOR_GREEN, anchor="w"
        )
        self.lbl_status.grid(row=0, column=0, padx=(12, 10), pady=6, sticky="w")

        self.progress_bar = ctk.CTkProgressBar(
            status_bar, height=6, corner_radius=3,
            progress_color=COLOR_ACCENT, fg_color=COLOR_WIDGET
        )
        self.progress_bar.grid(row=0, column=1, sticky="ew", padx=8, pady=6)
        self.progress_bar.set(0)

        self.lbl_page = ctk.CTkLabel(
            status_bar, text="", font=FONT_MONO_SM,
            text_color=COLOR_GRAY, anchor="e", width=120
        )
        self.lbl_page.grid(row=0, column=2, padx=(8, 12), pady=6, sticky="e")

    def _is_scrolled_to_bottom(self):
        """Return True if the activity feed is scrolled near the bottom."""
        try:
            yview = self.log_textbox._textbox.yview()
            return yview[1] >= 0.95
        except Exception:
            return True

    def _sync_log_filter_buttons(self):
        for key, btn in getattr(self, "log_filter_buttons", {}).items():
            active = key == self.log_filter
            try:
                btn.configure(
                    fg_color=COLOR_DARK_BTN if active else "transparent",
                    text_color=COLOR_ACCENT if active else COLOR_MUTED,
                )
            except Exception:
                pass

    def set_log_filter(self, kind):
        if kind == self.log_filter:
            return
        self.log_filter = kind
        self._sync_log_filter_buttons()
        self._rerender_log()

    def _event_visible(self, event):
        kind = event[0]
        flt = getattr(self, "log_filter", "all")
        if flt == "all":
            return True
        if flt == "error":
            return kind == "err"
        return kind in ("ok", "err", "warn", "stage")

    def _render_empty_state(self):
        """Show a calm placeholder when the active filter has no events."""
        try:
            box = self.log_textbox
            box.configure(state="normal")
            box.delete("1.0", "end")
            if self.log_filter == "error":
                msg = "Tidak ada error yang tercatat."
            elif self.log_filter == "important":
                msg = "Belum ada event penting."
            else:
                msg = ("Belum ada aktivitas.\n"
                       "Mulai terjemahkan atau scan untuk melihat event di sini.")
            box.insert("end", "\n\n" + msg + "\n", ("empty",))
            box.configure(state="disabled")
            self._last_kind = None
            self._empty_shown = True
        except Exception:
            pass

    def _render_event(self, event, ts):
        """Append one structured feed row: time · icon · [chip] · message."""
        kind, label, text = event
        box = self.log_textbox
        if kind == "rule":
            return
        box.insert("end", f"{ts}  " if ts else "        ", ("time",))
        icon = _EVENT_ICONS.get(kind, "")
        if icon:
            box.insert("end", f"{icon}  ", (f"icon_{kind}",))
        else:
            box.insert("end", "   ", ("icon_text",))
        if label:
            box.insert("end", f" {label} ", ("chip", "stage_head"))
            box.insert("end", " ")
        if text:
            box.insert("end", text, (f"msg_{kind}",))
        box.insert("end", "\n")
        self._last_kind = kind

    def _rerender_log(self):
        try:
            box = self.log_textbox
            box.configure(state="normal")
            box.delete("1.0", "end")
            self._last_kind = None
            self._empty_shown = False
            shown = 0
            for ts, event in list(self._log_events):
                if self._event_visible(event):
                    self._render_event(event, ts)
                    shown += 1
            if shown == 0:
                box.configure(state="disabled")
                self._render_empty_state()
                return
            self._trim_log()
            box.configure(state="disabled")
            if self.log_autoscroll:
                box.see("end")
        except Exception:
            try:
                self.log_textbox.configure(state="disabled")
            except Exception:
                pass

    def process_log_queue(self):
        """Process log messages in batches to prevent UI thread freezing."""
        count = 0
        try:
            at_bottom = self._is_scrolled_to_bottom()
            self.log_textbox.configure(state="normal")
            while count < 80:  # Max 80 messages per tick to prevent UI lag
                msg = self.log_queue.get_nowait()
                self._write_log_chunk(msg)
                count += 1
            self._trim_log()
            if self.log_autoscroll and at_bottom:
                self.log_textbox.see("end")
            self.log_textbox.configure(state="disabled")
        except queue.Empty:
            try:
                self.log_textbox.configure(state="disabled")
            except Exception:
                pass
        self._refresh_summary()
        self.after(100, self.process_log_queue)

    def _write_log_chunk(self, msg):
        """Write a chunk, buffering partial lines and stamping complete ones."""
        if not msg:
            return
        buf = self._log_buffer + msg
        self._log_buffer = ""
        lines = buf.split("\n")
        if not buf.endswith("\n"):
            self._log_buffer = lines.pop()
        ts = time.strftime("%H:%M:%S")
        for line in lines:
            self._insert_log_line(line, ts)
            self._track_progress(line)

    def _track_progress(self, line):
        """Best-effort progress bar + cache stats from the pipeline's log lines."""
        m = re.search(r"\[Detect (\d+)/(\d+)\]", line)
        if m:
            i, total = int(m.group(1)), int(m.group(2))
            if total > 0:
                self.progress_bar.set(min(1.0, i / total))
                self.lbl_page.configure(text=f"Halaman {i}/{total}")
        elif "[Timer]" in line or "[Usage]" in line:
            self.progress_bar.set(1.0)
        if "[Timer]" in line:
            tm = re.search(r"(?:dalam|setelah)\s+([0-9][^!.\n]*)", line)
            if tm:
                self._timer_text = tm.group(1).strip()
        cm = re.search(r"\[Cache\]\s+Reused\s+(\d+)/(\d+)", line)
        if cm:
            self._cache_reused = (int(cm.group(1)), int(cm.group(2)))

    def _insert_log_line(self, line, ts):
        event = _parse_log_event(line)
        if event is None:
            return
        self._log_events.append((ts, event))
        self._log_event_count += 1
        try:
            self.log_count_label.configure(text=f"{self._log_event_count} event")
        except Exception:
            pass
        if not self._event_visible(event):
            return
        if self._empty_shown:
            try:
                self.log_textbox.delete("1.0", "end")
            except Exception:
                pass
            self._last_kind = None
            self._empty_shown = False
        self._render_event(event, ts)

    def _trim_log(self, max_lines=1500):
        """Keep the feed bounded so long runs cannot eat memory.

        CTkTextbox silently ignores delete() while its state is disabled,
        so the state is managed locally here.
        """
        try:
            self.log_textbox.configure(state="normal")
            line_count = int(self.log_textbox.index("end-1c").split(".")[0])
            if line_count > max_lines:
                self.log_textbox.delete("1.0", f"{line_count - max_lines + 1}.0")
        except Exception:
            pass
        finally:
            try:
                self.log_textbox.configure(state="disabled")
            except Exception:
                pass

    def clear_log(self):
        try:
            self._log_events.clear()
            self._log_event_count = 0
            self._cache_reused = None
            self._timer_text = None
            self._log_buffer = ""
            self._last_kind = None
            try:
                self.log_count_label.configure(text="0 event")
            except Exception:
                pass
            self._render_empty_state()
            self._refresh_summary()
        except Exception:
            pass

    def copy_log(self):
        try:
            content = self.log_textbox.get("1.0", "end-1c")
            if content.strip():
                self.clipboard_clear()
                self.clipboard_append(content)
        except Exception:
            pass

    def _sync_autoscroll_button(self):
        try:
            self.btn_autoscroll.configure(
                text="⏸" if self.log_autoscroll else "▶",
                text_color=COLOR_GREEN if self.log_autoscroll else COLOR_MUTED,
            )
        except Exception:
            pass

    def toggle_autoscroll(self):
        self.log_autoscroll = not self.log_autoscroll
        self._sync_autoscroll_button()
        # When re-enabling, jump immediately to the latest event
        if self.log_autoscroll:
            try:
                self.log_textbox.see("end")
            except Exception:
                pass

    def _refresh_summary(self):
        """Live summary strip: API calls, cache reuse, elapsed time."""
        if not hasattr(self, "summary_api"):
            return
        try:
            _, _, requests = usage_tracker.totals()
        except Exception:
            requests = 0
        try:
            self.summary_api.configure(
                text=f"{requests} API",
                text_color=COLOR_CYAN if requests else COLOR_MUTED,
            )
            if self._cache_reused:
                reused, total = self._cache_reused
                self.summary_cache.configure(
                    text=f"cache {reused}/{total}",
                    text_color=COLOR_GREEN if total and reused >= total else COLOR_TEXT,
                )
            else:
                self.summary_cache.configure(text="cache —", text_color=COLOR_MUTED)
            if self.translating and self._run_started is not None:
                elapsed_text = api_pool_state.format_duration(
                    time.monotonic() - self._run_started
                )
            elif self._timer_text:
                elapsed_text = self._timer_text
            elif self._final_duration is not None:
                elapsed_text = api_pool_state.format_duration(self._final_duration)
            else:
                elapsed_text = "0s"
            self.summary_time.configure(text=elapsed_text)
        except Exception:
            pass

    def update_ai_status(self):
        if not hasattr(self, "ai_status_label"):
            return
        cfg = config_manager.config
        det = detector_spec(getattr(cfg, "bubble_detector", "mangalens"))
        inp = inpaint_spec(getattr(cfg, "inpaint_model", "lama_manga_torch"))
        det_ready = is_detector_ready(det.model_id)
        inp_ready = is_inpaint_ready(inp.model_id)
        det_text = det.label.split(" (")[0] + ("" if det_ready else " (tidak ada)")
        inp_text = inp.label.split(" (")[0] + ("" if inp_ready else " (tidak ada)")
        try:
            self.ai_status_label.configure(
                text=f"AI: {det_text} · {inp_text}",
                text_color=COLOR_GRAY if det_ready and inp_ready else COLOR_ORANGE,
            )
        except Exception:
            pass

    def load_settings_into_ui(self):
        cfg = config_manager.config
        source_language = str(getattr(cfg, "source_language", "English") or "English")
        if source_language not in ("English", "Japanese", "Chinese"):
            source_language = "English"
        cfg.source_language = source_language
        self.source_lang_spinner.set(source_language)

        provider_name = cfg.llm_provider.lower()
        meta = PROVIDER_REGISTRY.get(provider_name, PROVIDER_REGISTRY["gemini"])
        self.provider_spinner.set(meta.display_name)

        # Tampilkan "mati" bila filter SFX sedang nonaktif, selain itu mode aslinya.
        if not getattr(cfg, "filter_sfx_aktif", True):
            self.sfx_spinner.set("mati")
        else:
            self.sfx_spinner.set(_normalize_sfx_mode(cfg.filter_sfx_mode))

        prompt_style = str(getattr(cfg, "prompt_style", "adult") or "adult").lower()
        if prompt_style not in PROMPT_STYLE_CHOICES:
            prompt_style = "adult"
        cfg.prompt_style = prompt_style
        self.prompt_style_spinner.set(PROMPT_STYLE_CHOICES[prompt_style])

        self.update_provider_fields(provider_name)
        self.update_ai_status()

    def update_provider_fields(self, provider_code):
        api_key, model_name = config_manager.config.get_provider_config(provider_code)
        api_keys = self._provider_api_keys(provider_code, api_key)
        if api_keys:
            api_key = api_keys[0]

        self.api_key_entry.configure(state="normal")
        self.api_key_entry.delete(0, "end")
        self.api_key_entry.insert(0, api_key)
        self.api_pool_btn.configure(text=f"POOL {len(api_keys)}")

        self.model_entry.configure(state="normal")
        self.model_entry.delete(0, "end")
        self.model_entry.insert(0, model_name)
        try:
            short_model = model_name if len(model_name) <= 20 else model_name[:19] + "…"
            self.log_model_label.configure(text=short_model)
        except Exception:
            pass

        if provider_code == 'custom':
            self.base_url_entry.configure(state="normal")
            self.base_url_entry.delete(0, "end")
            self.base_url_entry.insert(0, config_manager.config.custom_base_url)
        else:
            self.base_url_entry.delete(0, "end")
            self.base_url_entry.configure(state="disabled")

    def on_source_lang_changed(self, value):
        config_manager.config.source_language = value
        config_manager.save_settings()
        self.append_log(f"Bahasa sumber: {value} → Indonesian\n")
        if str(value).strip().lower() in ("japanese", "chinese"):
            self.append_log(
                "[i] Sumber JP/CN: filter SFX otomatis diabaikan — semua bubble "
                "diterjemahkan (bunyi bermakna seperti Ah/Hmm tetap ditulis).\n"
            )

    def on_prompt_style_changed(self, value):
        style_code = "adult"
        for code, label in PROMPT_STYLE_CHOICES.items():
            if label == value:
                style_code = code
                break
        config_manager.config.prompt_style = style_code
        config_manager.save_settings()
        self.append_log(f"Gaya prompt (genre): {value}\n")

    def on_provider_changed(self, value):
        provider_code = "gemini"
        for k, meta in PROVIDER_REGISTRY.items():
            if meta.display_name == value:
                provider_code = k
                break

        config_manager.config.llm_provider = provider_code
        config_manager.save_settings()

        self.update_provider_fields(provider_code)
        self.append_log(f"Provider: {value}\n")

    def on_api_key_changed(self, value):
        cfg = config_manager.config
        provider_code = cfg.llm_provider
        key = value.strip()
        cfg.set_provider_api_key(provider_code, key)
        current_pool = cfg.api_key_pools.get(provider_code) or []
        if current_pool:
            next_pool = ([key] if key else []) + [
                existing for existing in current_pool[1:]
                if existing and existing != key
            ]
            if next_pool:
                cfg.api_key_pools[provider_code] = next_pool
            else:
                cfg.api_key_pools.pop(provider_code, None)
        self.api_pool_btn.configure(
            text=f"POOL {len(self._provider_api_keys(provider_code, key))}"
        )
        config_manager.save_settings()

    def _provider_api_keys(self, provider_code, fallback_key=""):
        pool = config_manager.config.api_key_pools.get(provider_code, [])
        if isinstance(pool, (list, tuple)):
            keys = list(dict.fromkeys(
                key.strip() for key in pool
                if isinstance(key, str) and key.strip()
            ))
        else:
            keys = []
        if not keys and fallback_key and fallback_key.strip():
            keys = [fallback_key.strip()]
        return keys

    def _keys_in_editor(self, editor):
        return list(dict.fromkeys(
            line.strip() for line in editor.get("1.0", "end").splitlines()
            if line.strip()
        ))

    def manage_api_key_pool(self):
        cfg = config_manager.config
        provider_code = cfg.llm_provider
        primary_key, _model = cfg.get_provider_config(provider_code)
        initial_keys = self._provider_api_keys(provider_code, primary_key)
        # Key yang masih kena limit ditaruh di bawah supaya tidak dicoba duluan
        # pada proses berikutnya.
        _status = api_pool_state.status(provider_code, initial_keys)
        # Urutkan: key sehat dulu, key limit belakang, urutan asli dipertahankan.
        _urut_asli = {k: n for n, k in enumerate(initial_keys)}
        _sehat = {k for k, s in zip(initial_keys, _status) if s["status"] == "siap"}
        _antri = sorted(
            initial_keys,
            key=lambda k: (0 if k in _sehat else 1, _urut_asli[k]),
        )
        if _antri:
            initial_keys = _antri

        dialog = ctk.CTkToplevel(self)
        dialog.title("Pool API Key")
        dialog.configure(fg_color=COLOR_BG)
        dialog.resizable(False, False)
        dialog.transient(self)
        dialog.grab_set()
        dialog.bind("<Escape>", lambda _e: dialog.destroy())
        try:
            self.update_idletasks()
            place_toplevel(dialog, self, 560, 470)
            gx = dialog.winfo_geometry()
            px = int(gx.split("+", 1)[1].split("+")[0])
            py = int(gx.split("+", 1)[1].split("+")[1])
            lock_toplevel_size(dialog, 560, 470, px, py)
        except Exception:
            dialog.geometry("560x470")

        ctk.CTkLabel(
            dialog, text="POOL API KEY", font=FONT_DIALOG_TITLE,
            text_color=COLOR_WHITE, anchor="w",
        ).pack(fill="x", padx=18, pady=(16, 2))

        ctk.CTkLabel(
            dialog,
            text=(
                "Masukkan satu API key per baris. Key dicoba dari atas; "
                "key yang kena limit dipindah ke urutan bawah sampai limitnya "
                "pulih, dan statusnya tersimpan untuk proses berikutnya."
            ),
            font=FONT_SMALL, text_color=COLOR_GRAY,
            wraplength=520, justify="left", anchor="w",
        ).pack(fill="x", padx=18, pady=(0, 10))

        editor = ctk.CTkTextbox(
            dialog, font=FONT_MONO_SM, fg_color=COLOR_INPUT,
            text_color=COLOR_TEXT, border_width=1, border_color=COLOR_BORDER,
            border_spacing=10, corner_radius=RADIUS_CONTROL,
        )
        editor.pack(fill="both", expand=True, padx=18, pady=(0, 8))
        if initial_keys:
            editor.insert("1.0", "\n".join(initial_keys))

        status_label = ctk.CTkLabel(
            dialog, text="", font=FONT_CAPTION, text_color=COLOR_GRAY,
            justify="left", anchor="w", wraplength=520,
        )
        status_label.pack(fill="x", padx=18, pady=(0, 6))

        def render_status():
            baris = []
            for nomor, info in enumerate(
                api_pool_state.status(provider_code, self._keys_in_editor(editor)),
                start=1,
            ):
                if info["status"] == "siap":
                    baris.append(f"Key {nomor}: siap dipakai")
                    continue
                lama = api_pool_state.format_duration(info["sisa"])
                jam = api_pool_state.format_clock(info["until"])
                if info["status"] == "quota":
                    baris_teks = f"kuota habis, reset dalam {lama} (jam {jam})"
                elif info["status"] == "ratelimit":
                    baris_teks = f"kena limit, reset dalam {lama} (jam {jam})"
                else:
                    baris_teks = f"{info['status']}, reset dalam {lama} (jam {jam})"
                baris.append(f"Key {nomor}: {baris_teks}")
            if not baris:
                baris.append("Belum ada key tersimpan.")
            status_label.configure(text="\n".join(baris))

        render_status()

        button_row = ctk.CTkFrame(dialog, fg_color="transparent")
        button_row.pack(fill="x", padx=18, pady=(4, 16))

        def save_pool():
            keys = self._keys_in_editor(editor)
            if keys:
                cfg.api_key_pools[provider_code] = keys
                cfg.set_provider_api_key(provider_code, keys[0])
            else:
                cfg.api_key_pools.pop(provider_code, None)
                cfg.set_provider_api_key(provider_code, "")
            config_manager.save_settings()
            self.api_key_entry.delete(0, "end")
            self.api_key_entry.insert(0, keys[0] if keys else "")
            self.api_pool_btn.configure(text=f"POOL {len(keys)}")
            self.append_log(f"Pool API {provider_code}: {len(keys)} key tersimpan.\n")
            dialog.destroy()

        ctk.CTkButton(
            button_row, text="BATAL", width=96, height=34,
            font=FONT_BUTTON_SM, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, command=dialog.destroy,
        ).pack(side="right", padx=(8, 0))
        ctk.CTkButton(
            button_row, text="SIMPAN", width=104, height=34,
            font=FONT_BUTTON_SM, text_color=COLOR_ACCENT_FG,
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            corner_radius=RADIUS_CONTROL, command=save_pool,
        ).pack(side="right")

    def toggle_api_key_visibility(self):
        if self.api_key_entry.cget("show") == "•":
            self.api_key_entry.configure(show="")
            self.toggle_key_btn.configure(
                image=self.ic_eye_off if self.ic_eye_off else None,
                text="" if self.ic_eye_off else "🙈"
            )
        else:
            self.api_key_entry.configure(show="•")
            self.toggle_key_btn.configure(
                image=self.ic_eye if self.ic_eye else None,
                text="" if self.ic_eye else "👁"
            )

    def on_model_changed(self, value):
        provider_code = config_manager.config.llm_provider
        config_manager.config.set_provider_model(provider_code, value)
        config_manager.save_settings()

    def on_base_url_changed(self, value):
        if config_manager.config.llm_provider == "custom":
            config_manager.config.custom_base_url = value
            config_manager.save_settings()

    def on_sfx_changed(self, value):
        cfg = config_manager.config
        cfg.filter_sfx_mode = value
        cfg.filter_sfx_aktif = value != "mati"
        config_manager.save_settings()
        self.append_log(
            f"Mode SFX: {value} (filter {'AKTIF' if value != 'mati' else 'NONAKTIF'})\n"
        )

    def test_api_connection(self):
        cfg = config_manager.config
        provider_name = cfg.llm_provider
        api_key, model_name = cfg.get_provider_config(provider_name)
        api_keys = self._provider_api_keys(provider_name, api_key)
        base_url = cfg.custom_base_url if provider_name.lower() == "custom" else ""

        self.append_log(f"[i] Menguji koneksi API untuk {provider_name.title()} ({model_name})...\n")
        self.test_api_btn.configure(state="disabled", text="Menguji...")

        def _worker():
            try:
                extra = {}
                if provider_name.lower() == "custom" and base_url:
                    extra["base_url"] = base_url

                provider = create_provider_pool(
                    provider_name,
                    api_keys=api_keys,
                    model_name=model_name,
                    **extra
                )
                success, msg = provider.test_connection()
                if success:
                    self.append_log(f"[+] {msg} (✿◠‿◠)\n")
                else:
                    self.append_log(f"[!] {msg}\n")
            except Exception as e:
                self.append_log(f"[!] Gagal menguji koneksi API: {e}\n")
            finally:
                self.after(0, lambda: self.test_api_btn.configure(state="normal", text="Tes API"))

        threading.Thread(target=_worker, daemon=True).start()

    def open_advanced_settings(self):
        AdvancedSettingsDialog(self)

    def open_debug_filter(self):
        DebugFilterDialog(self)

    def open_translation_editor(self):
        """Buka editor terjemahan per-balon untuk input aktif (tanpa API)."""
        if getattr(self, "translating", False) or getattr(self, "scanning", False):
            self.append_log(
                "[!] Tunggu proses terjemahan/scan selesai sebelum membuka "
                "Editor Terjemahan.\n"
            )
            return
        input_path = self.path_entry.get().strip()
        if not input_path:
            self.append_log("[!] Pilih file atau folder dulu.\n")
            return
        if self.yolo_model is None:
            self.append_log("[!] Tunggu model YOLO selesai dimuat.\n")
            return
        lower = input_path.lower()
        if not os.path.isdir(input_path):
            if not (
                lower.endswith((".pdf", ".zip", ".cbz", ".rar", ".cbr"))
                or lower.endswith(config.SUPPORTED_IMAGE_EXTENSIONS)
            ):
                self.append_log(
                    "[!] Format file tidak didukung untuk Editor Terjemahan.\n"
                )
                return
        try:
            TranslationEditorDialog(self, input_path, self.yolo_model)
            self.append_log(
                "[Editor] Membuka Editor Terjemahan (0 API). Perubahan balon "
                "disimpan per halaman.\n"
            )
        except Exception as exc:
            self.append_log(f"[!] Gagal membuka Editor Terjemahan: {exc}\n")

    def load_yolo_model(self):
        try:
            requested = getattr(config, "BUBBLE_DETECTOR", "mangalens")
            self.append_log(f"[Detector] Memuat {requested}...\n")
            self.yolo_model = create_detector(
                requested,
                auto_download=False,
                allow_fallback=True,
            )
            self.detector_id = getattr(self.yolo_model, "model_id", requested)
            self.set_status('Siap', COLOR_GREEN)
            model_label = getattr(self.yolo_model, "model_label", requested)
            short_label = str(model_label).split(" (")[0]
            if getattr(self.yolo_model, "is_segmentation", False):
                self.append_log(f"[Detector] {short_label} siap (segmentasi).\n")
            else:
                self.append_log(f"[Detector] {short_label} siap.\n")
            if self.detector_id != requested:
                self.append_log(
                    f"[!] {requested} tidak tersedia; memakai fallback eyecyre.\n"
                )
            self.after(0, self.update_ai_status)
        except Exception as e:
            self.set_status('Gagal memuat detektor', COLOR_RED)
            self.append_log(f"[!] Gagal memuat detektor: {e}\n")
        finally:
            self.yolo_loading_done = True

    def reload_detector(self):
        """Reload the detector after Advanced Settings changed the model."""
        if getattr(self, "translating", False):
            self.append_log("[Detector] Pemilihan model disimpan; akan dipakai setelah pekerjaan berjalan selesai.\n")
            return
        self.yolo_loading_done = False
        self.set_status('Memuat detektor...', COLOR_ORANGE)
        threading.Thread(target=self.load_yolo_model, daemon=True).start()

    def _get_initial_dir(self):
        last_dir = config_manager.config.last_opened_dir
        if last_dir and os.path.exists(last_dir):
            return last_dir
        downloads_dir = os.path.expanduser('~/Downloads')
        if os.path.exists(downloads_dir):
            return downloads_dir
        return os.path.expanduser('~')

    def open_file_selector(self, select_mode):
        initial_dir = self._get_initial_dir()
        if select_mode == 'folder':
            selected_path = filedialog.askdirectory(
                title="Pilih Folder Sumber",
                initialdir=initial_dir
            )
        else:
            exts = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.pdf", "*.zip", "*.cbz", "*.rar", "*.cbr")
            filetypes = [
                ("Gambar/Arsip/PDF Manga", " ".join(exts)),
                ("Semua File", "*.*")
            ]
            selected_path = filedialog.askopenfilename(
                title="Pilih File Sumber",
                initialdir=initial_dir,
                filetypes=filetypes
            )

        if selected_path:
            selected_path = selected_path.replace('\\', '/')
            parent_dir = os.path.dirname(selected_path) if os.path.isfile(selected_path) else selected_path
            config_manager.config.last_opened_dir = parent_dir
            config_manager.save_settings()

            self.path_entry.configure(state="normal")
            self.path_entry.delete(0, "end")
            self.path_entry.insert(0, selected_path)
            self.path_entry.configure(state="readonly")

            self.append_log(f"Sumber dipilih: {selected_path}\n")

    def handle_file_drop(self, event):
        if not event.data:
            return

        try:
            paths = self.tk.splitlist(event.data)
            if not paths:
                return
            path = paths[0]
        except Exception:
            path = event.data
            if path.startswith('{') and path.endswith('}'):
                path = path[1:-1]
            if ' {' in path or '} {' in path:
                import re
                matches = re.findall(r'\{([^}]+)\}|(\S+)', path)
                paths = [m[0] if m[0] else m[1] for m in matches]
                if paths:
                    path = paths[0]

        path = path.replace('\\', '/').strip()

        if os.path.exists(path):
            self.path_entry.configure(state="normal")
            self.path_entry.delete(0, "end")
            self.path_entry.insert(0, path)
            self.path_entry.configure(state="readonly")

            self.append_log(f"Sumber di-drop: {path}\n")

    def open_output_folder(self):
        path = self.path_entry.get().strip()
        if not path:
            self.append_log("[!] Pilih path sumber dulu.\n")
            return

        if os.path.isfile(path):
            parent = os.path.dirname(path)
        else:
            parent = path

        lang = config_manager.config.target_language or "Indonesian"
        lang_code = config.LANG_CODES.get(lang.lower(), lang[:2].lower()).upper()

        target_dir = os.path.join(parent, lang_code)
        if os.path.exists(target_dir):
            dir_to_open = target_dir
        else:
            dir_to_open = parent

        if os.path.exists(dir_to_open):
            self.append_log(f"Membuka folder: {dir_to_open}\n")
            try:
                os.startfile(os.path.abspath(dir_to_open))
            except Exception as e:
                webbrowser.open(dir_to_open)
        else:
            self.append_log(f"[!] Folder tidak ada: {dir_to_open}\n")

    def append_log(self, text):
        log_queue = getattr(self, "log_queue", None)
        if log_queue is not None:
            log_queue.put(text)

    def set_status(self, text, color):
        self.after(0, lambda: self._set_status_raw(text, color))

    def _set_status_raw(self, text, color):
        if hasattr(self, 'lbl_status'):
            self.lbl_status.configure(text=text, text_color=color)
        if hasattr(self, 'summary_status'):
            dot = COLOR_GREEN
            if color == COLOR_RED:
                dot = COLOR_RED
            elif color in (COLOR_ORANGE, COLOR_YELLOW):
                dot = COLOR_ORANGE
            elif color in (COLOR_CYAN, COLOR_BLUE):
                dot = COLOR_CYAN
            try:
                self.summary_dot.configure(text_color=dot)
                self.summary_status.configure(text=text, text_color=COLOR_TEXT)
            except Exception:
                pass

    def _pending_filter_candidates(self, input_path):
        """Jumlah kandidat SFX yang masih dibuang untuk input ini.

        Untuk PDF/arsip, daftar halaman diambil dari catatan Scan Filter
        (``sfx_exclude.set_scope``) supaya tidak perlu ekstrak ulang.
        """
        try:
            return sfx_exclude.pending_for_input(input_path)
        except Exception:
            return 0

    def start_scan_filter(self):
        """Deteksi saja (tanpa biaya API) lalu buka Panel Filter untuk dipilah."""
        if self.scanning:
            config_manager.config.cancel_translation = True
            self.scan_btn.configure(text="Membatalkan...", state="disabled")
            return

        if self.translating:
            self.append_log("[!] Tunggu terjemahan selesai dulu.\n")
            return

        input_path = self.path_entry.get().strip()
        if not input_path:
            self.append_log("[!] Pilih file atau folder dulu.\n")
            return

        if self.yolo_model is None:
            self.append_log("[!] Tunggu model YOLO selesai dimuat.\n")
            return

        lower = input_path.lower()
        if not os.path.isdir(input_path):
            if not (
                lower.endswith(('.pdf', '.zip', '.cbz', '.rar', '.cbr'))
                or lower.endswith(config.SUPPORTED_IMAGE_EXTENSIONS)
            ):
                self.append_log("[!] Format file tidak didukung untuk Scan.\n")
                return

        if not getattr(config, "FILTER_SFX_AKTIF", True):
            self.append_log(
                "[!] Filter SFX sedang MATI. Aktifkan dulu (ringan/sedang/berat) "
                "supaya ada kandidat yang bisa dipilah.\n"
            )
            return

        self.scanning = True
        config_manager.config.cancel_translation = False
        self.scan_btn.configure(
            text="Batal Scan", fg_color=COLOR_RED_BTN,
            hover_color=COLOR_RED_BTN_HOVER, text_color=COLOR_WHITE,
        )
        self.translate_btn.configure(state="disabled")
        self.rerender_btn.configure(state="disabled")
        self.progress_bar.set(0)

        threading.Thread(
            target=self.run_scan_task, args=(input_path,), daemon=True
        ).start()

    def run_scan_task(self, input_path):
        try:
            self.set_status('Scan filter...', COLOR_ORANGE)
            self.append_log("\n[Scan] Deteksi saja (tanpa API)...\n")

            def _progress(index, total, path):
                self.after(
                    0, lambda i=index, n=total: self.progress_bar.set(i / max(1, n))
                )

            summary = scan_filter_only(
                input_path, self.yolo_model, progress=_progress
            )

            if config_manager.config.cancel_translation:
                self.append_log("\n[Scan] Dibatalkan.\n")
            else:
                self.append_log(
                    f"\n[Scan] {summary['pages']} halaman, "
                    f"{summary['candidates']} kandidat SFX baru.\n"
                )
                sisa = self._pending_filter_candidates(input_path)
                if sisa:
                    self.append_log(
                        f"[i] {sisa} kandidat masih dibuang. "
                        "Buka Panel Filter untuk memilah, lalu Terjemahkan.\n"
                    )
                    self.after(0, self.open_debug_filter)
                else:
                    self.append_log(
                        "[i] Tidak ada kandidat SFX. Aman langsung Terjemahkan.\n"
                    )
        except Exception as exc:
            self.append_log(f"[!] Scan gagal: {exc}\n")
        finally:
            self.scanning = False
            self.after(0, self.reset_scan_button)

    def reset_scan_button(self):
        try:
            self.scan_btn.configure(
                text="Scan", fg_color=COLOR_DARK_BTN,
                hover_color=COLOR_DARK_BTN_HOVER, state="normal",
                text_color=COLOR_TEXT,
            )
            self.translate_btn.configure(state="normal")
            self.rerender_btn.configure(state="normal")
        except Exception:
            pass
        self.set_status('Siap', COLOR_GREEN)

    def _ask_workspace_action(self, input_path, render_only=False):
        """Ask continue/restart/delete for a saved archive/PDF workspace.

        Returns ``None`` when there is no saved workspace (or the input is not
        an archive/PDF), ``"cancel"`` when the user closes the dialog, and the
        chosen workspace action otherwise.
        """
        lower = str(input_path or "").lower()
        if not (
            lower.endswith(".pdf")
            or lower.endswith((".zip", ".cbz", ".rar", ".cbr"))
        ):
            return None
        source_lang = config_manager.config.source_language or "English"
        try:
            info = workspace.inspect_existing(
                input_path,
                target_language="Indonesian",
                source_language=source_lang,
            )
        except Exception as exc:
            self.append_log(f"[!] Gagal membaca workspace: {exc}\n")
            return None
        if not info or not info.get("total"):
            return None

        total = int(info.get("total") or 0)
        done = max(0, min(total, int(info.get("completed") or 0)))
        if render_only:
            secondary_label = (
                f"EKSPOR ({done}/{total})"
                if done >= total
                else f"LANJUTKAN ({done}/{total})"
            )
            choices = [
                ("RENDER ULANG SEMUA", "restart", "accent"),
                (secondary_label, "continue", "dark"),
                ("HAPUS WORKSPACE", "delete", "danger"),
            ]
            message = (
                f"Workspace input ini ditemukan.\n\n"
                f"Halaman valid: {done}/{total}.\n\n"
                "Render ulang semua = abaikan progres lama dan render dari "
                "awal (tetap memakai cache terjemahan, 0 API).\n"
                "Lanjutkan sisa = hanya render halaman yang belum valid.\n"
                "Hapus workspace = buang progres tanpa render/ekspor."
            )
        else:
            primary_label = (
                f"EKSPOR ({done}/{total})"
                if done >= total
                else f"LANJUTKAN ({done}/{total})"
            )
            choices = [
                (primary_label, "continue", "accent"),
                ("MULAI ULANG", "restart", "dark"),
                ("HAPUS WORKSPACE", "delete", "danger"),
            ]
            message = (
                f"Workspace input ini ditemukan.\n\n"
                f"Halaman valid: {done}/{total}.\n"
                f"Sisa {max(0, total - done)} halaman akan diproses.\n\n"
                "Lanjutkan = pakai halaman yang sudah valid (hemat waktu/API).\n"
                "Mulai ulang = hapus progres dan proses dari awal.\n"
                "Hapus workspace = buang progres tanpa menerjemahkan."
            )
        action = choose(
            self,
            "Lanjutkan pekerjaan?",
            message,
            choices,
            kind="question",
        )
        if action is None:
            return "cancel"
        return action

    def start_translation(self):
        if self.translating:
            self.cancel_translation()
            return

        input_path = self.path_entry.get().strip()
        if not input_path:
            self.append_log("[!] Pilih file atau folder dulu.\n")
            return

        if self.yolo_model is None:
            self.append_log("[!] Tunggu model YOLO selesai dimuat.\n")
            return

        # Pengaman: kalau masih ada kandidat SFX yang belum dipilah, beri
        # kesempatan membuka galeri dulu supaya tidak "kecolongan" dibuang.
        pending = self._pending_filter_candidates(input_path)
        if pending and getattr(config, "FILTER_SFX_AKTIF", True):
            lanjut = confirm(
                self,
                "Filter SFX belum dipilah",
                f"Ada {pending} kandidat SFX yang belum dipilah untuk input ini.\n\n"
                "Lanjutkan = langsung terjemahkan (kandidat tetap dibuang).\n"
                "Buka Panel Filter = pilih dulu mana yang ingin dipulihkan.",
                confirm_text="LANJUTKAN",
                cancel_text="BUKA PANEL FILTER",
                kind="warning",
            )
            if not lanjut:
                self.open_debug_filter()
                return

        workspace_action = self._ask_workspace_action(input_path)
        if workspace_action == "cancel":
            self.append_log("[i] Dibatalkan.\n")
            return
        if workspace_action == "delete":
            self.append_log("[i] Menghapus workspace tersimpan...\n")

        self.translating = True
        self.render_only_running = False
        self._run_started = time.monotonic()
        self._final_duration = None
        self._cache_reused = None
        self._timer_text = None
        self._refresh_summary()
        config_manager.config.cancel_translation = False
        self.translate_btn.configure(
            text="Batal", fg_color=COLOR_RED_BTN, hover_color=COLOR_RED_BTN_HOVER,
            text_color=COLOR_WHITE,
        )
        self.rerender_btn.configure(state="disabled")
        self.progress_bar.set(0)
        try:
            self.lbl_page.grid_remove()
        except Exception:
            pass

        threading.Thread(
            target=self.run_translation_task,
            args=(input_path, False, workspace_action),
            daemon=True,
        ).start()

    def start_rerender(self):
        if self.translating:
            if self.render_only_running:
                self.append_log("\n[!] Membatalkan render ulang, tunggu...\n")
                config_manager.config.cancel_translation = True
                self.rerender_btn.configure(
                    text="Membatalkan...", fg_color=COLOR_MUTED_BTN, state="disabled"
                )
            else:
                self.append_log("[!] Tunggu proses terjemahan selesai dulu.\n")
            return

        if self.scanning:
            self.append_log("[!] Tunggu scan selesai dulu.\n")
            return

        input_path = self.path_entry.get().strip()
        if not input_path:
            self.append_log("[!] Pilih file atau folder dulu.\n")
            return

        if self.yolo_model is None:
            self.append_log("[!] Tunggu model YOLO selesai dimuat.\n")
            return

        workspace_action = self._ask_workspace_action(
            input_path, render_only=True
        )
        if workspace_action == "cancel":
            self.append_log("[i] Dibatalkan.\n")
            return
        if workspace_action == "delete":
            self.append_log("[i] Menghapus workspace tersimpan...\n")

        self.translating = True
        self.render_only_running = True
        self._run_started = time.monotonic()
        self._final_duration = None
        self._cache_reused = None
        self._timer_text = None
        self._refresh_summary()
        config_manager.config.cancel_translation = False
        self.translate_btn.configure(state="disabled")
        self.rerender_btn.configure(
            text="Batal", fg_color=COLOR_RED_BTN, hover_color=COLOR_RED_BTN_HOVER,
            text_color=COLOR_WHITE,
        )
        self.progress_bar.set(0)
        try:
            self.lbl_page.grid_remove()
        except Exception:
            pass

        threading.Thread(
            target=self.run_translation_task,
            args=(input_path, True, workspace_action),
            daemon=True,
        ).start()

    def cancel_translation(self):
        if not self.translating:
            return
        self.append_log("\n[!] Membatalkan terjemahan, tunggu...\n")
        config_manager.config.cancel_translation = True
        self.translate_btn.configure(text="Membatalkan...", fg_color=COLOR_MUTED_BTN, state="disabled", text_color=COLOR_TEXT)

    def run_translation_task(
        self, input_path, render_only=False, workspace_action=None
    ):
        try:
            if workspace_action == "delete":
                ok, message = workspace.delete_for_input(input_path)
                if ok:
                    self.append_log(
                        "[Workspace] Progres tersimpan dihapus. "
                        "Klik Terjemahkan lagi untuk memulai dari awal.\n"
                    )
                elif message == "no workspace":
                    self.append_log(
                        "[Workspace] Tidak ada progres tersimpan untuk input ini.\n"
                    )
                elif message == "busy":
                    self.append_log(
                        "[!] Workspace sedang dipakai proses lain; "
                        "tidak dihapus.\n"
                    )
                else:
                    self.append_log(
                        f"[!] Gagal menghapus workspace: {message}\n"
                    )
                return

            usage_tracker.reset()
            provider = None
            if render_only:
                self.set_status('Render ulang...', COLOR_ORANGE)
                self.append_log("\n[Render-only] Memakai cache deteksi + terjemahan (0 API).\n")
            else:
                self.set_status('Menerjemahkan...', COLOR_ORANGE)
                provider_code = config_manager.config.llm_provider
                api_key, model_name = config_manager.config.get_provider_config(provider_code)
                api_keys = self._provider_api_keys(provider_code, api_key)

                extra = {}
                if provider_code == 'custom':
                    extra['base_url'] = config_manager.config.custom_base_url

                provider = create_provider_pool(
                    provider_code, api_keys=api_keys, model_name=model_name, **extra
                )
            target_lang = "Indonesian"
            source_lang = config_manager.config.source_language or "English"

            start_time = time.time()

            if os.path.isdir(input_path):
                process_folder(input_path, self.yolo_model, provider=provider, target_language=target_lang, source_language=source_lang, render_only=render_only)
            elif os.path.exists(input_path):
                if input_path.lower().endswith(".pdf"):
                    process_pdf(input_path, self.yolo_model, provider=provider, target_language=target_lang, source_language=source_lang, render_only=render_only, workspace_action=workspace_action)
                elif input_path.lower().endswith(('.zip', '.cbz', '.rar', '.cbr')):
                    process_archive(input_path, self.yolo_model, provider=provider, target_language=target_lang, source_language=source_lang, render_only=render_only, workspace_action=workspace_action)
                elif input_path.lower().endswith(config.SUPPORTED_IMAGE_EXTENSIONS):
                    process_single_image(input_path, self.yolo_model, provider=provider, target_language=target_lang, source_language=source_lang, render_only=render_only)
                else:
                    self.append_log("[!] Format file tidak didukung.\n")
            else:
                self.append_log("[!] Path yang dipilih tidak ada.\n")

            elapsed = time.time() - start_time
            label = "Render ulang" if render_only else "Terjemahan"
            if config_manager.config.cancel_translation:
                self.append_log(f"\n[Timer] {label} dibatalkan setelah {api_pool_state.format_duration(elapsed)}.\n")
            else:
                self.append_log(f"\n[Timer] {label} selesai dalam {api_pool_state.format_duration(elapsed)}!\n")
            self.append_log(usage_tracker.summary() + "\n")

        except Exception as e:
            if render_only:
                self.append_log(f"[!] Terjadi error saat render ulang: {e}\n")
            else:
                self.append_log(f"[!] Terjadi error saat menerjemahkan: {e}\n")

        finally:
            if self._run_started is not None:
                self._final_duration = time.monotonic() - self._run_started
            self.translating = False
            self.render_only_running = False
            self.after(0, self.reset_translate_button)

    def reset_translate_button(self):
        self.translate_btn.configure(
            text="Terjemahkan", fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            text_color=COLOR_ACCENT_FG, state="normal",
        )
        self.rerender_btn.configure(
            text="Render Ulang", fg_color=COLOR_DARK_BTN,
            hover_color=COLOR_DARK_BTN_HOVER, state="normal",
            text_color=COLOR_CYAN,
        )
        self.set_status('Siap', COLOR_GREEN)

    def on_closing(self):
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        self.destroy()


def main():
    ctk.set_appearance_mode("dark")
    # Scale the UI for high-DPI / fractional scaling displays (Wayland/HiDPI).
    try:
        import tkinter as _tk
        probe = _tk.Tk()
        probe.withdraw()
        dpi = probe.winfo_fpixels("1i")
        probe.destroy()
        scale = max(1.0, min(2.0, dpi / 96.0))
        if scale > 1.05:
            ctk.set_widget_scaling(scale)
            if hasattr(ctk, "set_window_scaling"):
                ctk.set_window_scaling(scale)
    except Exception:
        pass
    app = KERYXWindow()
    app.mainloop()


if __name__ == "__main__":
    main()
