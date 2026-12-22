import os
import math
import threading
import tkinter as tk
from tkinter import colorchooser
import customtkinter as ctk

import keryx.core.config as config
from keryx.core.config import config_manager
from keryx.core.detector_models import (
    DETECTOR_SPECS,
    detector_status,
    download_detector,
)
from keryx.core.inpaint_models import (
    INPAINT_SPECS,
    inpaint_status,
    download_inpaint_model,
)
from keryx.core.services.font_service import get_bundled_font_map, get_system_font_map
from keryx.core.services import cache_tools
from keryx.gui.widgets import RetroOptionMenu
from keryx.gui.dialogs import confirm, place_toplevel
from keryx.gui.theme import (
    COLOR_BG, COLOR_CARD, COLOR_INPUT, COLOR_BORDER, COLOR_BORDER_STRONG,
    COLOR_ACCENT, COLOR_ACCENT_HOVER, COLOR_ACCENT_FG, COLOR_WHITE,
    COLOR_TEXT, COLOR_GRAY, COLOR_MUTED, COLOR_DARK_BTN, COLOR_DARK_BTN_HOVER,
    COLOR_RED, COLOR_GREEN, COLOR_ORANGE,
    RADIUS_CARD, RADIUS_CONTROL, RADIUS_SMALL,
    FONT_DIALOG_TITLE, FONT_SECTION, FONT_LABEL, FONT_SMALL, FONT_CAPTION,
    FONT_BUTTON, FONT_BUTTON_XS, FONT_MONO_SM,
)


class AdvancedSettingsDialog(ctk.CTkToplevel):
    def __init__(self, parent):
        super().__init__(parent)

        self.withdraw()

        self.title("Pengaturan Lanjutan")
        self.configure(fg_color=COLOR_BG)
        self.resizable(False, False)

        # Modal Window setup
        self.transient(parent)
        self.grab_set()

        # Geometry & centering (ukuran logis, aman untuk layar HiDPI)
        try:
            scale = float(self._get_window_scaling() or 1.0)
        except Exception:
            scale = 1.0
        if scale <= 0:
            scale = 1.0
        screen_w_log = self.winfo_screenwidth() / scale
        screen_h_log = self.winfo_screenheight() / scale
        dialog_width = int(min(540, max(420, screen_w_log - 40)))
        dialog_height = int(min(720, max(480, screen_h_log - 100)))
        place_toplevel(self, parent, dialog_width, dialog_height)

        # --- Icon Setup ---
        assets_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'assets')
        self.icon_path = os.path.join(assets_dir, 'favicon.ico')

        def force_icon():
            try:
                if self.icon_path and os.path.exists(self.icon_path):
                    self.iconbitmap(self.icon_path)
            except Exception:
                pass

        force_icon()
        self.after(200, force_icon)

        cfg = config_manager.config
        entries = {}

        # Main Frame Container — scrollable so every card stays reachable on
        # small screens / high-DPI scaling (the old fixed 640px window cut off
        # the TEXT REMOVAL control and even the SAVE button).
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=(14, 8), pady=(12, 0))

        header = ctk.CTkFrame(body, fg_color="transparent")
        header.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(
            header, text="Pengaturan Lanjutan", font=FONT_DIALOG_TITLE,
            text_color=COLOR_WHITE, anchor="w",
        ).pack(fill="x")
        ctk.CTkLabel(
            header,
            text="Model, render, dan perilaku AI. Tekan Simpan Pengaturan untuk menerapkan.",
            font=FONT_CAPTION, text_color=COLOR_GRAY, anchor="w",
        ).pack(fill="x", pady=(2, 0))

        main_frame = ctk.CTkScrollableFrame(
            body, fg_color="transparent", corner_radius=0,
            scrollbar_button_color=COLOR_BORDER_STRONG,
            scrollbar_button_hover_color=COLOR_MUTED,
        )
        main_frame.pack(fill="both", expand=True)

        def create_field(parent_card, label, value, row, column, allow_decimal=True,
                         allow_negative=False):
            frame = ctk.CTkFrame(parent_card, fg_color="transparent")
            frame.grid(row=row, column=column, padx=10, pady=5, sticky="ew")
            frame.grid_columnconfigure(0, weight=1)
            if label:
                ctk.CTkLabel(
                    frame, text=label, font=FONT_LABEL,
                    text_color=COLOR_GRAY, anchor="w",
                ).grid(row=0, column=0, sticky="w", pady=(0, 3))
            entry = ctk.CTkEntry(
                frame, font=FONT_MONO_SM, fg_color=COLOR_INPUT,
                text_color=COLOR_TEXT, border_width=1, border_color=COLOR_BORDER,
                corner_radius=RADIUS_CONTROL, height=30,
            )
            entry.insert(0, str(value))

            def _valid(proposed):
                if proposed == "":
                    return True
                text = proposed
                if text.startswith("-"):
                    if not allow_negative:
                        return False
                    text = text[1:]
                    if text == "":
                        return True
                if allow_decimal:
                    return text.count(".") <= 1 and text.replace(".", "", 1).isdigit()
                return text.isdigit()

            validate = self.register(_valid)
            entry._entry.configure(validate="key", validatecommand=(validate, "%P"))
            entry.grid(row=1, column=0, sticky="ew")
            # Keep the label+entry frame reachable so contextual controls can
            # hide the whole field instead of leaving a greyed-out box behind.
            entry._field_frame = frame
            return entry

        # --- MODEL PICKER HELPERS ---
        detector_by_label = {spec.label: spec.model_id for spec in DETECTOR_SPECS.values()}
        inpaint_by_label = {spec.label: spec.model_id for spec in INPAINT_SPECS.values()}
        detector_labels = list(detector_by_label.keys())
        inpaint_labels = list(inpaint_by_label.keys())

        model_widgets = {}
        detector_note_lbl = None
        inpaint_note_lbl = None

        inpaint_notes = {
            "lama_manga_torch": (
                "DEFAULT · CEPAT. Big-LaMa manga fine-tune (SafeTensors) lewat "
                "PyTorch/CUDA. Kualitas paling mirip LaMa; butuh VRAM sekitar "
                "0,3–0,9 GB. Kalau torch/model tidak tersedia, otomatis fallback "
                "ke ONNX."
            ),
            "lama_manga": (
                "FALLBACK · LAMBAT. LaMa FP16 ONNX di CPU. Dipakai otomatis kalau "
                "backend torch atau file SafeTensors tidak tersedia. Tidak butuh "
                "torch, tapi jauh lebih lambat dari CUDA."
            ),
            "lama_fp32": (
                "EKSPERIMENTAL · SANGAT LAMBAT. LaMa FP32 ONNX di CPU. File harus "
                "ditaruh sendiri di data/models/lama_fp32b.onnx; tidak diunduh "
                "otomatis."
            ),
            "migan_512": (
                "RINGAN · CEPAT. MI-GAN 512 px, dibuat untuk foto umum. Cepat dan "
                "hemat memori, tapi cek dulu hasilnya di line art manga."
            ),
            "aotgan_512": (
                "RINGAN · CEPAT. AOT-GAN 512 px, alternatif hemat VRAM. Bukan "
                "model khusus manga, jadi hasil bisa kurang pas di balon teks."
            ),
        }

        def _safe_ui(fn):
            try:
                if self.winfo_exists():
                    fn()
            except Exception:
                pass

        def update_detector_status(*_args):
            label = detector_spinner.get()
            model_id = detector_by_label.get(label, "rtdetr_v2")
            status = detector_status(model_id)
            widget = model_widgets.get("detector")
            if not widget:
                return
            lbl, btn = widget
            if status["ready"]:
                text = "● Siap" + (" · bawaan" if status["bundled"] else " · lokal")
                color = COLOR_GREEN
                btn.configure(text="SIAP", state="disabled")
            else:
                text = f"○ Belum diunduh · {status['size_hint']}"
                color = COLOR_ORANGE
                btn.configure(text="UNDUH MODEL", state="normal")
            lbl.configure(text=text, text_color=color)
            detector_note_lbl.configure(
                text=(
                    "Comic Text & Bubble (RT-DETR) jadi default: mendeteksi balon, teks "
                    "di dalam balon, dan teks di luar balon. MangaLens opsional; "
                    "eyecyre fallback offline."
                )
            )

        def update_inpaint_status(*_args):
            label = inpaint_spinner.get()
            model_id = inpaint_by_label.get(label, "lama_manga_torch")
            status = inpaint_status(model_id)
            widget = model_widgets.get("inpaint")
            if not widget:
                return
            lbl, btn = widget
            if status["ready"]:
                text = "● Siap" + (" · file lokal" if status["local_only"] else "")
                color = COLOR_GREEN
                btn.configure(text="SIAP", state="disabled")
            elif status["local_only"]:
                text = "○ File lokal tidak ada"
                color = COLOR_RED
                btn.configure(text="LOKAL SAJA", state="disabled")
            else:
                text = f"○ Belum diunduh · {status['size_hint']}"
                color = COLOR_ORANGE
                btn.configure(text="UNDUH MODEL", state="normal")
            lbl.configure(text=text, text_color=color)
            if inpaint_note_lbl is not None:
                inpaint_note_lbl.configure(
                    text=inpaint_notes.get(
                        model_id,
                        f"{status['label']}: {status['description']}",
                    )
                )

        def download_selected_detector():
            label = detector_spinner.get()
            model_id = detector_by_label.get(label, "rtdetr_v2")
            status = detector_status(model_id)
            if status["ready"]:
                return
            ok = confirm(
                self,
                "Unduh detektor",
                f"Unduh {status['label']}?\n\n"
                f"Ukuran: {status['size_hint']}\nLisensi: {status['license']}\n\n"
                "File disimpan di folder data Keryx, bukan di dalam aplikasi.",
                confirm_text="UNDUH", cancel_text="BATAL", kind="question",
            )
            if not ok:
                return
            lbl, btn = model_widgets["detector"]
            btn.configure(state="disabled", text="0%")

            def progress(done, total):
                pct = int(done * 100 / total) if total else 0
                _safe_ui(lambda: btn.configure(text=f"{pct}%"))

            def worker():
                try:
                    download_detector(model_id, progress=progress)
                    _safe_ui(update_detector_status)
                    _safe_ui(lambda: parent.reload_detector() if hasattr(parent, "reload_detector") else None)
                except Exception as exc:
                    message = str(exc)[:80]
                    _safe_ui(lambda message=message: lbl.configure(
                        text=f"✕ Unduhan gagal: {message}", text_color=COLOR_RED
                    ))
                    _safe_ui(lambda: btn.configure(state="normal", text="COBA LAGI"))
                finally:
                    _safe_ui(update_detector_status)

            threading.Thread(target=worker, daemon=True).start()

        def download_selected_inpaint():
            label = inpaint_spinner.get()
            model_id = inpaint_by_label.get(label, "lama_manga_torch")
            status = inpaint_status(model_id)
            if status["ready"] or status["local_only"]:
                return
            ok = confirm(
                self,
                "Unduh model inpaint",
                f"Unduh {status['label']}?\n\n"
                f"Ukuran: {status['size_hint']}\nLisensi: {status['license']}\n\n"
                "File disimpan di folder data Keryx, bukan di dalam aplikasi.",
                confirm_text="UNDUH", cancel_text="BATAL", kind="question",
            )
            if not ok:
                return
            lbl, btn = model_widgets["inpaint"]
            btn.configure(state="disabled", text="0%")

            def progress(done, total):
                pct = int(done * 100 / total) if total else 0
                _safe_ui(lambda: btn.configure(text=f"{pct}%"))

            def worker():
                try:
                    download_inpaint_model(model_id, progress=progress)
                except Exception as exc:
                    message = str(exc)[:80]
                    _safe_ui(lambda message=message: lbl.configure(
                        text=f"✕ Unduhan gagal: {message}", text_color=COLOR_RED
                    ))
                    _safe_ui(lambda: btn.configure(state="normal", text="COBA LAGI"))
                finally:
                    _safe_ui(update_inpaint_status)

            threading.Thread(target=worker, daemon=True).start()

        # --- SECTION 0: TOP ROW (MANGA FONT & OUTPUT FORMAT SIDE-BY-SIDE) ---
        top_row = ctk.CTkFrame(main_frame, fg_color="transparent")
        top_row.pack(fill="x", pady=(0, 8))
        top_row.grid_columnconfigure(0, weight=1)
        top_row.grid_columnconfigure(1, weight=1)

        # LEFT PANEL: MANGA FONT
        card_font = ctk.CTkFrame(top_row, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        card_font.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        card_font.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card_font, text="FONT MANGA", font=FONT_SECTION, text_color=COLOR_ACCENT
        ).grid(row=0, column=0, padx=10, pady=(8, 2), sticky="w")

        # System Font Auto-Detection + bundled assets/font/ fonts
        system_font_map = get_system_font_map()
        bundled_font_map = get_bundled_font_map()
        font_display_names = (
            ["[Default] Komika Axis.ttf"]
            + sorted(bundled_font_map.keys())
            + sorted(system_font_map.keys())
        )

        current_display = "[Default] Komika Axis.ttf"
        if cfg.custom_font_path:
            for name, path in list(system_font_map.items()) + list(bundled_font_map.items()):
                if os.path.abspath(path).lower() == os.path.abspath(cfg.custom_font_path).lower():
                    current_display = name
                    break

        font_row = ctk.CTkFrame(card_font, fg_color="transparent")
        font_row.grid(row=1, column=0, padx=10, pady=(0, 4), sticky="ew")
        font_row.grid_columnconfigure(0, weight=1)
        font_row.grid_columnconfigure(1, weight=0)

        font_spinner = RetroOptionMenu(
            font_row, values=font_display_names,
            font=FONT_SMALL, height=26,
        )
        font_spinner.set(current_display)
        font_spinner.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        def reset_font():
            font_spinner.set("[Default] Komika Axis.ttf")

        ctk.CTkButton(
            font_row, text="RESET", width=48, height=26,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT, fg_color=COLOR_DARK_BTN,
            hover_color=COLOR_DARK_BTN_HOVER, border_width=1, border_color=COLOR_BORDER_STRONG, corner_radius=RADIUS_CONTROL,
            command=reset_font
        ).grid(row=0, column=1, sticky="e")

        ctk.CTkLabel(
            card_font,
            text=(
                "Font untuk teks Latin. Default = Komika Axis.ttf. "
                "Klik RESET untuk kembali ke font bawaan."
            ),
            font=FONT_CAPTION, text_color=COLOR_GRAY, justify="left", wraplength=210, anchor="w",
        ).grid(row=2, column=0, padx=10, pady=(0, 8), sticky="w")

        # RIGHT PANEL: OUTPUT FORMAT
        card_output = ctk.CTkFrame(top_row, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        card_output.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        card_output.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card_output, text="FORMAT OUTPUT", font=FONT_SECTION, text_color=COLOR_ACCENT
        ).grid(row=0, column=0, padx=10, pady=(8, 2), sticky="w")

        export_format = RetroOptionMenu(
            card_output, values=config.TWEAKABLE_PARAMS["export_format"]["options"],
            font=FONT_SMALL, height=26,
        )
        export_format.set(cfg.export_format)
        export_format.grid(row=1, column=0, padx=10, pady=(0, 4), sticky="ew")

        ctk.CTkLabel(
            card_output,
            text=(
                "pdf: output PDF. auto: ikut format sumber. "
                "cbz: arsip CBZ. none: PNG."
            ),
            font=FONT_CAPTION, text_color=COLOR_GRAY, justify="left", wraplength=210, anchor="w",
        ).grid(row=2, column=0, padx=10, pady=(0, 8), sticky="w")

        ctk.CTkLabel(
            card_output, text="FORMAT GAMBAR HALAMAN", font=FONT_LABEL,
            text_color=COLOR_GRAY,
        ).grid(row=3, column=0, padx=10, pady=(2, 2), sticky="w")

        page_img_format = RetroOptionMenu(
            card_output, values=config.TWEAKABLE_PARAMS["output_image_format"]["options"],
            font=FONT_SMALL, height=26,
        )
        page_img_format.set(cfg.output_image_format)
        page_img_format.grid(row=4, column=0, padx=10, pady=(0, 4), sticky="ew")

        entries["output_webp_quality"] = create_field(
            card_output, "KUALITAS WEBP", cfg.output_webp_quality, 5, 0,
            allow_decimal=False,
        )

        def update_webp_quality_state(*_args):
            fmt = str(page_img_format.get()).strip().lower()
            frame = getattr(entries["output_webp_quality"], "_field_frame", None)
            if frame is not None:
                if fmt in ("webp", "auto"):
                    frame.grid()
                else:
                    frame.grid_remove()

        page_img_format.command = update_webp_quality_state
        update_webp_quality_state()

        # --- SECTION 1B: BUBBLE DETECTOR CARD ---
        card_detector = ctk.CTkFrame(main_frame, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        card_detector.pack(fill="x", pady=(0, 8))
        card_detector.grid_columnconfigure(0, weight=1)
        card_detector.grid_columnconfigure(1, weight=0)

        ctk.CTkLabel(
            card_detector, text="DETEKTOR BALON", font=FONT_SECTION,
            text_color=COLOR_ACCENT,
        ).grid(row=0, column=0, columnspan=2, padx=10, pady=(8, 2), sticky="w")

        current_detector = DETECTOR_SPECS.get(
            str(getattr(cfg, "bubble_detector", "rtdetr_v2")).lower(),
            DETECTOR_SPECS["rtdetr_v2"],
        )
        detector_spinner = RetroOptionMenu(
            card_detector, values=detector_labels,
            font=FONT_SMALL, height=26, command=update_detector_status,
        )
        detector_spinner.set(current_detector.label)
        detector_spinner.grid(row=1, column=0, columnspan=2, padx=10, pady=(0, 4), sticky="ew")

        detector_status_lbl = ctk.CTkLabel(
            card_detector, text="", font=FONT_SMALL, text_color=COLOR_GRAY, anchor="w"
        )
        detector_status_lbl.grid(row=2, column=0, padx=10, pady=(0, 4), sticky="w")

        detector_download_btn = ctk.CTkButton(
            card_detector, text="UNDUH MODEL", width=88, height=24,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT, fg_color=COLOR_DARK_BTN,
            hover_color=COLOR_DARK_BTN_HOVER, border_width=1, border_color=COLOR_BORDER_STRONG, corner_radius=RADIUS_SMALL,
            command=download_selected_detector,
        )
        detector_download_btn.grid(row=2, column=1, padx=(4, 10), pady=(0, 4), sticky="e")
        model_widgets["detector"] = (detector_status_lbl, detector_download_btn)

        detector_note_lbl = ctk.CTkLabel(
            card_detector,
            text=(
                "Comic Text & Bubble (RT-DETR) jadi default: mendeteksi balon, teks "
                "di dalam balon, dan teks di luar balon. MangaLens opsional; "
                "eyecyre fallback offline."
            ),
            font=FONT_CAPTION, text_color=COLOR_GRAY, justify="left",
            wraplength=440, anchor="w",
        )
        detector_note_lbl.grid(
            row=3, column=0, columnspan=2, padx=10, pady=(0, 4), sticky="w"
        )

        # --- Mask balon: Hybrid (MangaLens), Flood lokal, atau Tanpa mask ---
        mask_source_display = [
            ("Hybrid (MangaLens)", "hybrid"),
            ("Flood lokal", "flood"),
            ("Tanpa mask", "none"),
        ]
        mask_source_label_to_value = dict(mask_source_display)
        mask_source_value_to_label = {v: l for l, v in mask_source_display}
        current_mask_source = str(
            getattr(cfg, "bubble_mask_source", "hybrid") or "hybrid"
        ).lower()
        mask_source_value_to_label.setdefault("none", "Tanpa mask")

        ctk.CTkLabel(
            card_detector, text="MASK BALON", font=FONT_LABEL,
            text_color=COLOR_GRAY, anchor="w",
        ).grid(row=4, column=0, columnspan=2, padx=10, sticky="w", pady=(0, 2))

        mask_source_spinner = RetroOptionMenu(
            card_detector, values=[label for label, _ in mask_source_display],
            font=FONT_SMALL, height=26,
        )
        mask_source_spinner.set(
            mask_source_value_to_label.get(current_mask_source, "Hybrid (MangaLens)")
        )
        mask_source_spinner.grid(row=5, column=0, columnspan=2, padx=10, pady=(0, 4), sticky="ew")

        mask_source_note_lbl = ctk.CTkLabel(
            card_detector, text="", font=FONT_CAPTION, text_color=COLOR_GRAY,
            justify="left", wraplength=440, anchor="w",
        )
        mask_source_note_lbl.grid(row=6, column=0, columnspan=2, padx=10, pady=(0, 8), sticky="w")

        def update_mask_source_note(*_args):
            value = mask_source_label_to_value.get(mask_source_spinner.get(), "hybrid")
            if value == "hybrid":
                text = (
                    "Hybrid (MangaLens): RT-DETR menentukan balon/teks, MangaLens "
                    "memberi kontur balon asli. Hanya huruf yang dihapus, garis balon "
                    "tetap utuh. Butuh model MangaLens."
                )
            elif value == "flood":
                text = (
                    "Flood lokal: kontur balon disusun dari flood kertas di sekitar "
                    "teks lalu dirapikan GrabCut. Jauh lebih ringan dan tanpa model "
                    "segmen; hasil sangat dekat dengan Hybrid, kecuali balon yang "
                    "terpotong tepi halaman."
                )
            else:
                text = (
                    "Tanpa mask: pembersihan memakai kotak inset tanpa kontur balon. "
                    "Lebih cepat dan tidak butuh MangaLens, tapi sisa garis/gambar "
                    "di sekitar huruf bisa ikut terhapus."
                )
            mask_source_note_lbl.configure(text=text)

        mask_source_spinner.command = update_mask_source_note
        update_mask_source_note()
        update_detector_status()

        # --- SECTION 1C: CACHE CARD ---
        card_cache = ctk.CTkFrame(main_frame, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        card_cache.pack(fill="x", pady=(0, 8))
        card_cache.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card_cache, text="CACHE", font=FONT_SECTION,
            text_color=COLOR_ACCENT,
        ).grid(row=0, column=0, padx=10, pady=(8, 2), sticky="w")

        cache_status_lbl = ctk.CTkLabel(
            card_cache, text="", font=FONT_SMALL, text_color=COLOR_GRAY,
            anchor="w", wraplength=300, justify="left",
        )
        cache_status_lbl.grid(row=1, column=0, padx=10, pady=(0, 4), sticky="w")

        def refresh_cache_status():
            files, size = cache_tools.summary()
            if files:
                text = f"{files} file · {size / 1048576:.1f} MB siap dihapus"
            else:
                text = "Cache kosong."
            cache_status_lbl.configure(text=text, text_color=COLOR_GRAY)

        def clear_cache():
            files, size = cache_tools.summary()
            if not files:
                refresh_cache_status()
                return
            if not confirm(
                self,
                "Bersihkan cache",
                f"Hapus {files} file cache ({size / 1048576:.1f} MB)?\n\n"
                "Deteksi balon, terjemahan, hasil inpaint, dan gambar debug akan "
                "dihapus. Halaman sumber dan hasil terjemahan tidak disentuh; "
                "run berikutnya akan menghitung ulang (lebih lambat, mungkin "
                "memakai kuota API lagi).",
                confirm_text="BERSIHKAN", cancel_text="BATAL",
                kind="danger", danger=True,
            ):
                return
            cache_clear_btn.configure(state="disabled", text="MENGHAPUS...")

            def worker():
                try:
                    removed, freed = cache_tools.clear_all()
                    text = (
                        f"Cache dibersihkan: {removed} file "
                        f"({freed / 1048576:.1f} MB)."
                    )
                    color = COLOR_GREEN
                except Exception as exc:
                    text = f"✕ Gagal membersihkan cache: {str(exc)[:60]}"
                    color = COLOR_RED

                def done():
                    cache_status_lbl.configure(text=text, text_color=color)
                    cache_clear_btn.configure(state="normal", text="BERSIHKAN CACHE")

                _safe_ui(done)

            threading.Thread(target=worker, daemon=True).start()

        cache_clear_btn = ctk.CTkButton(
            card_cache, text="BERSIHKAN CACHE", width=150, height=24,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT, fg_color=COLOR_DARK_BTN,
            hover_color=COLOR_DARK_BTN_HOVER, border_width=1, border_color=COLOR_BORDER_STRONG, corner_radius=RADIUS_SMALL,
            command=clear_cache,
        )
        cache_clear_btn.grid(row=1, column=1, padx=(4, 10), pady=(0, 4), sticky="e")

        ctk.CTkLabel(
            card_cache,
            text=(
                "Menghapus cache deteksi, terjemahan, inpaint, dan gambar debug. "
                "Halaman sumber serta hasil terjemahan tidak dihapus."
            ),
            font=FONT_CAPTION, text_color=COLOR_GRAY, justify="left",
            wraplength=440, anchor="w",
        ).grid(row=2, column=0, columnspan=2, padx=10, pady=(0, 8), sticky="w")

        refresh_cache_status()

        # --- SECTION 2: REQUESTS CARD ---
        card_requests = ctk.CTkFrame(main_frame, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        card_requests.pack(fill="x", pady=(0, 8))
        card_requests.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card_requests, text="REQUEST API", font=FONT_SECTION, text_color=COLOR_ACCENT
        ).grid(row=0, column=0, padx=10, pady=(8, 2), sticky="w")

        entries["min_request_delay"] = create_field(
            card_requests, "JEDA MINIMUM REQUEST (DETIK)", cfg.min_request_delay, 1, 0
        )
        entries["parallel_workers"] = create_field(
            card_requests, "WORKER PARALEL (1-8)", cfg.parallel_workers, 2, 0,
            allow_decimal=False
        )

        translate_cache = tk.BooleanVar(value=cfg.translate_cache)
        ctk.CTkCheckBox(
            card_requests, text="Pakai ulang terjemahan cache", variable=translate_cache,
            font=FONT_SMALL, text_color=COLOR_TEXT,
            border_color=COLOR_BORDER_STRONG, fg_color=COLOR_ACCENT,
            hover_color=COLOR_ACCENT_HOVER, checkmark_color=COLOR_ACCENT_FG,
            checkbox_width=18, checkbox_height=18, corner_radius=4, height=28,
        ).grid(row=3, column=0, padx=10, pady=(6, 0), sticky="w")

        ctk.CTkLabel(
            card_requests,
            text=(
                "Melewati panggilan API untuk balon yang sudah diterjemahkan di "
                "halaman ini. Matikan untuk memaksa OCR + terjemahan ulang."
            ),
            font=FONT_CAPTION, text_color=COLOR_GRAY, justify="left",
            wraplength=440, anchor="w",
        ).grid(row=4, column=0, padx=10, pady=(0, 8), sticky="w")

        # --- SECTION 3: MOSAIC CROP CARD ---
        card_crop = ctk.CTkFrame(main_frame, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        card_crop.pack(fill="x", pady=(0, 8))
        card_crop.grid_columnconfigure(0, weight=1)
        card_crop.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            card_crop, text="CROP MOZAIK", font=FONT_SECTION, text_color=COLOR_ACCENT
        ).grid(row=0, column=0, columnspan=2, padx=10, pady=(8, 2), sticky="w")

        entries["pad_x_ratio"] = create_field(card_crop, "PADDING HORIZONTAL", cfg.pad_x_ratio, 1, 0)
        entries["pad_y_ratio"] = create_field(card_crop, "PADDING VERTIKAL", cfg.pad_y_ratio, 1, 1)
        entries["min_pad"] = create_field(
            card_crop, "PADDING MINIMUM (PX)", cfg.min_pad, 2, 0, allow_decimal=False
        )
        entries["skala_potongan_mosaik"] = create_field(card_crop, "SKALA CROP", cfg.skala_potongan_mosaik, 2, 1)

        # Crop selalu memakai kotak teks; padding hanya fallback untuk unit
        # tanpa hint, jadi field padding tidak perlu memenuhi panel.
        for key in ("pad_x_ratio", "pad_y_ratio", "min_pad"):
            frame = getattr(entries[key], "_field_frame", None)
            if frame is not None:
                frame.grid_remove()
        skala_frame = getattr(entries["skala_potongan_mosaik"], "_field_frame", None)
        if skala_frame is not None:
            skala_frame.grid_configure(row=1, column=0)

        # --- SECTION 4: RENDERING CARD ---
        card_rendering = ctk.CTkFrame(main_frame, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        card_rendering.pack(fill="x", pady=(0, 8))
        card_rendering.grid_columnconfigure(0, weight=1)
        card_rendering.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            card_rendering, text="RENDERING", font=FONT_SECTION, text_color=COLOR_ACCENT
        ).grid(row=0, column=0, columnspan=2, padx=10, pady=(8, 2), sticky="w")

        entries["lama_min_font"] = create_field(
            card_rendering, "FONT MINIMAL (PX)", cfg.lama_min_font, 1, 0,
            allow_decimal=False,
        )
        entries["detect_conf"] = create_field(
            card_rendering, "CONF DETEKSI", cfg.detect_conf, 1, 1,
        )
        entries["detect_iou"] = create_field(
            card_rendering, "IOU GABUNG", cfg.detect_iou, 2, 0,
        )

        _tip = ctk.CTkLabel(
            card_rendering,
            text=(
                "FONT MINIMAL (PX): ukuran font terkecil yang dipertahankan.\n"
                "CONF DETEKSI: ambang keyakinan RT-DETR. Turunkan (mis. 0.15) untuk "
                "menangkap balon kecil; naikkan untuk kurangi noise.\n"
                "IOU GABUNG: gabung kotak yang saling tumpang tindih (0.5)."
            ),
            font=FONT_CAPTION, text_color=COLOR_GRAY, justify="left",
            wraplength=440, anchor="w",
        )
        _tip.grid(row=3, column=0, columnspan=2, padx=10, pady=(0, 8), sticky="w")

        # --- SECTION 4B: TEXT PLACEMENT & COLORS ---
        card_text = ctk.CTkFrame(main_frame, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        card_text.pack(fill="x", pady=(0, 8))
        card_text.grid_columnconfigure(0, weight=1)
        card_text.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            card_text, text="PENEMPATAN & WARNA TEKS", font=FONT_SECTION,
            text_color=COLOR_ACCENT,
        ).grid(row=0, column=0, columnspan=2, padx=10, pady=(8, 2), sticky="w")

        # Placement mode
        ctk.CTkLabel(
            card_text, text="PENEMPATAN TEKS", font=FONT_LABEL,
            text_color=COLOR_GRAY,
        ).grid(row=1, column=0, sticky="w", padx=(10, 0))
        placement_display = [
            ("Ikuti balon", "balloon"),
            ("Original", "original"),
        ]
        placement_label_to_value = dict(placement_display)
        placement_value_to_label = {v: l for l, v in placement_display}
        placement_spinner = RetroOptionMenu(
            card_text, values=[label for label, _ in placement_display],
            font=FONT_SMALL, height=26,
        )
        placement_spinner.set(
            placement_value_to_label.get(cfg.text_placement, "Ikuti balon")
        )
        placement_spinner.grid(row=1, column=1, padx=10, pady=(2, 4), sticky="ew")

        # --- Colour mode + colour pickers for FREE text only ---
        free_text = tk.StringVar(value=cfg.free_text_color or "000000")
        free_stroke = tk.StringVar(value=cfg.free_stroke_color or "FFFFFF")

        def _pick(var):
            def _cb():
                chosen = colorchooser.askcolor(
                    color="#" + (var.get() or "000000"), parent=self,
                )
                if chosen and chosen[0]:
                    rgb = chosen[0]
                    var.set("%02X%02X%02X" % (int(rgb[0]), int(rgb[1]), int(rgb[2])))
            return _cb

        free_mode = RetroOptionMenu(
            card_text, values=["Otomatis", "Manual"], font=FONT_SMALL, height=26,
        )
        free_mode.set("Otomatis" if cfg.free_text_color_mode != "manual" else "Manual")

        # --- Row 2: free colour mode + text/outline pickers ---
        free_row = ctk.CTkFrame(card_text, fg_color="transparent")
        free_row.grid(row=2, column=0, columnspan=2, padx=10, pady=(4, 2), sticky="ew")
        free_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            free_row, text="WARNA FREE TEXT", font=FONT_LABEL,
            text_color=COLOR_GRAY,
        ).grid(row=0, column=0, sticky="w", padx=(0, 8))
        free_mode.grid(row=0, column=1, padx=(0, 8), sticky="ew")
        ctk.CTkButton(
            free_row, text="TEKS", width=54, height=26,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT, fg_color=COLOR_DARK_BTN,
            hover_color=COLOR_DARK_BTN_HOVER, border_width=1, border_color=COLOR_BORDER_STRONG, corner_radius=RADIUS_SMALL,
            command=_pick(free_text),
        ).grid(row=0, column=2, padx=(0, 4))
        ctk.CTkEntry(
            free_row, textvariable=free_text, width=68, height=28,
            font=FONT_MONO_SM, fg_color=COLOR_INPUT,
            border_width=1, border_color=COLOR_BORDER,
            text_color=COLOR_TEXT, corner_radius=RADIUS_SMALL,
        ).grid(row=0, column=3, padx=(0, 6))
        ctk.CTkButton(
            free_row, text="OUTLINE", width=68, height=26,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT, fg_color=COLOR_DARK_BTN,
            hover_color=COLOR_DARK_BTN_HOVER, border_width=1, border_color=COLOR_BORDER_STRONG, corner_radius=RADIUS_SMALL,
            command=_pick(free_stroke),
        ).grid(row=0, column=4, padx=(0, 4))
        ctk.CTkEntry(
            free_row, textvariable=free_stroke, width=68, height=28,
            font=FONT_MONO_SM, fg_color=COLOR_INPUT,
            border_width=1, border_color=COLOR_BORDER,
            text_color=COLOR_TEXT, corner_radius=RADIUS_SMALL,
        ).grid(row=0, column=5)

        ctk.CTkLabel(
            card_text,
            text=(
                "'Ikuti balon' memakai seluruh lebar/tinggi balon agar teks "
                "terjemahan tidak terpotong. 'Original' memakai kotak huruf asli. "
                "Warna teks & outline bisa dibedakan antara teks di dalam "
                "balon dan free text; pilih 'Otomatis' agar warna dipilih dari latar."
            ),
            font=FONT_CAPTION, text_color=COLOR_GRAY, justify="left",
            wraplength=440, anchor="w",
        ).grid(row=4, column=0, columnspan=2, padx=10, pady=(0, 8), sticky="w")

        # --- Anti "H-1-2-3" vertical-stack toggle + overflow slider ---
        # Checkbox mewakili "Hyphenation AKTIF".  Di render, hyphenation aktif
        # saat ``larang_potong_per_huruf`` = False (kata dipecah); jadi checkbox
        # dibalik dari nilai internal supaya centang = hyphenation aktif.
        larang_potong = tk.BooleanVar(
            value=not bool(getattr(cfg, "larang_potong_per_huruf", False))
        )
        lchk = ctk.CTkCheckBox(
            card_text, text="Hyphenation (pemenggalan kata)",
            variable=larang_potong, font=FONT_SMALL, text_color=COLOR_TEXT,
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            border_color=COLOR_BORDER_STRONG, checkmark_color=COLOR_ACCENT_FG,
            checkbox_width=18, checkbox_height=18, corner_radius=4, height=26,
        )
        lchk.grid(row=5, column=0, columnspan=2, padx=10, sticky="w")

        widen_frame = ctk.CTkFrame(card_text, fg_color="transparent")
        widen_frame.grid(row=6, column=0, columnspan=2, padx=10, sticky="w")
        widen_frame.grid_columnconfigure(1, weight=1)

        widen_narrow = tk.BooleanVar(
            value=bool(getattr(cfg, "widen_narrow_box", True))
        )
        wchk = ctk.CTkCheckBox(
            widen_frame, text="Tangani kotak sempit (vertikal pendek / lebarkan)",
            variable=widen_narrow, font=FONT_SMALL, text_color=COLOR_TEXT,
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            border_color=COLOR_BORDER_STRONG, checkmark_color=COLOR_ACCENT_FG,
            checkbox_width=18, checkbox_height=18, corner_radius=4, height=26,
        )
        wchk.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            widen_frame, text="  Maks. lebar (px):", font=FONT_BUTTON_XS,
            text_color=COLOR_GRAY,
        ).grid(row=0, column=2, padx=(8, 2), sticky="e")
        entries["widen_narrow_max_width"] = create_field(
            widen_frame, "", cfg.widen_narrow_max_width, 0, 3,
            allow_decimal=False,
        )

        overflow_frame = ctk.CTkFrame(card_text, fg_color="transparent")
        overflow_frame.grid(row=7, column=0, columnspan=2, padx=10, pady=(8, 4), sticky="ew")
        overflow_frame.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            overflow_frame, text="BATAS MELUBER (x)", font=FONT_BUTTON_XS,
            text_color=COLOR_GRAY,
        ).grid(row=0, column=0, padx=(0, 8), sticky="w")
        overflow_val = tk.StringVar(value=str(getattr(cfg, "faktor_meluber_teks", 1.5)))
        overflow_dvar = tk.DoubleVar(value=float(getattr(cfg, "faktor_meluber_teks", 1.5)))
        overflow_lbl = ctk.CTkLabel(
            overflow_frame, textvariable=overflow_val, font=FONT_MONO_SM,
            text_color=COLOR_ACCENT, width=36,
        )
        overflow_lbl.grid(row=0, column=2, padx=(6, 0), sticky="e")
        overflow_slider = ctk.CTkSlider(
            overflow_frame, from_=1.0, to=3.0, number_of_steps=20,
            variable=overflow_dvar,
            command=lambda v: overflow_val.set(f"{float(v):.1f}"),
            width=220,
        )
        overflow_slider.grid(row=0, column=1, sticky="ew")
        ctk.CTkLabel(
            card_text,
            text=(
                "Saat kotak sempit & teks panjang: cegah kata dipotong menjadi "
                "kolom satu huruf ('H-1-2-3-5'). Kata panjang dibiarkan meluber "
                "horizontal (sampai batas ini) agar tetap terbaca. Berlaku juga "
                "untuk free text yang kotaknya kecil."
            ),
            font=FONT_CAPTION, text_color=COLOR_MUTED, justify="left",
            wraplength=440, anchor="w",
        ).grid(row=8, column=0, columnspan=2, padx=10, pady=(0, 8), sticky="w")

        # --- SECTION 5: TEXT CLEANUP CARD ---
        card_erase = ctk.CTkFrame(main_frame, fg_color=COLOR_CARD, border_width=1, border_color=COLOR_BORDER, corner_radius=RADIUS_CARD)
        card_erase.pack(fill="x", pady=(0, 8))
        card_erase.grid_columnconfigure(0, weight=1)
        card_erase.grid_columnconfigure(1, weight=0)

        ctk.CTkLabel(
            card_erase, text="PEMBERSIHAN TEKS", font=FONT_SECTION,
            text_color=COLOR_ACCENT,
        ).grid(row=0, column=0, columnspan=2, padx=10, pady=(8, 2), sticky="w")

        clean_display = [
            ("AI Inpaint", "lama"),
            ("Mati", "off"),
        ]
        clean_label_to_value = dict(clean_display)
        clean_value_to_label = {value: label for label, value in clean_display}
        current_clean = str(getattr(cfg, "clean_mode", "lama")).lower()
        if current_clean not in clean_value_to_label:
            current_clean = "lama"

        method_frame = ctk.CTkFrame(card_erase, fg_color="transparent")
        method_frame.grid(row=1, column=0, columnspan=2, padx=10, pady=(2, 4), sticky="ew")
        method_frame.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            method_frame, text="METODE", font=FONT_LABEL,
            text_color=COLOR_GRAY, anchor="w",
        ).grid(row=0, column=0, sticky="w", pady=(0, 2))
        clean_mode = RetroOptionMenu(
            method_frame, values=[label for label, _ in clean_display],
            font=FONT_SMALL, height=26,
        )
        clean_mode.set(clean_value_to_label.get(current_clean, "AI Inpaint"))
        clean_mode.grid(row=1, column=0, sticky="ew")

        model_frame = ctk.CTkFrame(card_erase, fg_color="transparent")
        model_frame.grid(row=2, column=0, columnspan=2, padx=10, pady=(0, 2), sticky="ew")
        model_frame.grid_columnconfigure(0, weight=1)
        model_frame.grid_columnconfigure(1, weight=0)
        ctk.CTkLabel(
            model_frame, text="MODEL INPAINT", font=FONT_LABEL,
            text_color=COLOR_GRAY, anchor="w",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 2))

        current_inpaint = INPAINT_SPECS.get(
            str(getattr(cfg, "inpaint_model", "lama_manga_torch")).lower(),
            INPAINT_SPECS["lama_manga_torch"],
        )
        inpaint_spinner = RetroOptionMenu(
            model_frame, values=inpaint_labels,
            font=FONT_SMALL, height=26, command=update_inpaint_status,
        )
        inpaint_spinner.set(current_inpaint.label)
        inpaint_spinner.grid(row=1, column=0, sticky="ew", padx=(0, 4))

        inpaint_status_lbl = ctk.CTkLabel(
            model_frame, text="", font=FONT_SMALL, text_color=COLOR_GRAY, anchor="w"
        )
        inpaint_status_lbl.grid(row=2, column=0, sticky="w", pady=(3, 0))

        inpaint_download_btn = ctk.CTkButton(
            model_frame, text="UNDUH MODEL", width=88, height=24,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT, fg_color=COLOR_DARK_BTN,
            hover_color=COLOR_DARK_BTN_HOVER, border_width=1, border_color=COLOR_BORDER_STRONG, corner_radius=RADIUS_SMALL,
            command=download_selected_inpaint,
        )
        inpaint_download_btn.grid(row=2, column=1, padx=(4, 0), pady=(3, 0), sticky="e")
        model_widgets["inpaint"] = (inpaint_status_lbl, inpaint_download_btn)

        inpaint_note_lbl = ctk.CTkLabel(
            model_frame,
            text="",
            font=FONT_CAPTION, text_color=COLOR_GRAY, justify="left",
            wraplength=440, anchor="w",
        )
        inpaint_note_lbl.grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(2, 4)
        )
        update_inpaint_status()

        ctk.CTkLabel(
            card_erase,
            text=(
                "AI Inpaint = model yang dipilih di atas (fallback OpenCV bila "
                "model belum tersedia). Mati = teks asli dibiarkan, hanya teks "
                "terjemahan ditimpa."
            ),
            font=FONT_CAPTION, text_color=COLOR_GRAY, justify="left",
            wraplength=440, anchor="w",
        ).grid(row=3, column=0, columnspan=2, padx=10, pady=(2, 6), sticky="w")

        erase_opts = ctk.CTkFrame(card_erase, fg_color="transparent")
        erase_opts.grid(row=4, column=0, columnspan=2, padx=10, pady=(0, 4), sticky="ew")
        erase_opts.grid_columnconfigure(0, weight=1)
        erase_opts.grid_columnconfigure(1, weight=1)

        # Every translated text is always drawn with an outline; the cleanup
        # method controls only how the original lettering is erased.
        debug_masks = tk.BooleanVar(value=bool(getattr(cfg, "inpaint_debug_masks", False)))
        ctk.CTkCheckBox(
            erase_opts, text="Simpan debug mask", variable=debug_masks,
            font=FONT_SMALL, text_color=COLOR_TEXT,
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER,
            border_color=COLOR_BORDER_STRONG, checkmark_color=COLOR_ACCENT_FG,
            checkbox_width=18, checkbox_height=18, corner_radius=4, height=28,
        ).grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            card_erase,
            text=(
                "AI Inpaint mempertahankan gambar balon hasil inpaint dan hanya "
                "menggambar teks ber-outline."
            ),
            font=FONT_CAPTION, text_color=COLOR_GRAY, justify="left",
            wraplength=440, anchor="w",
        ).grid(row=6, column=0, columnspan=2, padx=10, pady=(0, 8), sticky="w")

        # Model controls are irrelevant when cleanup is off; hide them instead
        # of leaving greyed-out boxes.
        def update_clean_mode_state(*_args):
            if clean_label_to_value.get(clean_mode.get(), "lama") == "off":
                model_frame.grid_remove()
                erase_opts.grid_remove()
            else:
                model_frame.grid()
                erase_opts.grid()

        clean_mode.command = update_clean_mode_state
        update_clean_mode_state()

        # Validation error message label (pinned above the SAVE button)
        bottom_bar = ctk.CTkFrame(self, fg_color="transparent")
        bottom_bar.pack(fill="x", padx=14, pady=(8, 12))

        validation_error = ctk.CTkLabel(
            bottom_bar, text="", font=FONT_SMALL, text_color=COLOR_RED,
            wraplength=440, justify="left", anchor="w",
        )
        validation_error.pack(fill="x", pady=(0, 4))
        validation_error.pack_forget()

        def show_validation_error(message):
            validation_error.configure(text=message)
            validation_error.pack(fill="x", pady=(2, 4))

        def apply_ui_values():
            """Validate all dialog fields, apply them to the live config and
            persist to disk. Returns True on success; shows an error and
            returns False otherwise."""
            numeric_fields = {
                "min_request_delay": float,
                "pad_x_ratio": float,
                "pad_y_ratio": float,
                "min_pad": int,
                "skala_potongan_mosaik": float,
                "detect_conf": float,
                "detect_iou": float,
                "widen_narrow_max_width": int,
                "parallel_workers": int,
                "lama_min_font": int,
                "output_webp_quality": int,
            }
            values = {}
            for attr, convert in numeric_fields.items():
                meta = next(item for item in config.TWEAKABLE_PARAMS.values() if item["attr"] == attr)
                try:
                    value = convert(entries[attr].get().strip())
                except ValueError:
                    show_validation_error(
                        f"{attr.replace('_', ' ').title()} harus berupa angka."
                    )
                    return False
                if convert is float and not math.isfinite(value):
                    show_validation_error(
                        f"{attr.replace('_', ' ').title()} harus berupa angka valid."
                    )
                    return False
                if "min" in meta and value < meta["min"]:
                    show_validation_error(
                        f"{attr.replace('_', ' ').title()} minimal {meta['min']}."
                    )
                    return False
                if "max" in meta and value > meta["max"]:
                    show_validation_error(
                        f"{attr.replace('_', ' ').title()} maksimal {meta['max']}."
                    )
                    return False
                values[attr] = value

            original_values = {attr: getattr(cfg, attr) for attr in values}
            original_export_format = cfg.export_format
            original_output_image_format = cfg.output_image_format
            original_custom_font_path = cfg.custom_font_path
            original_clean_mode = cfg.clean_mode
            original_bubble_detector = cfg.bubble_detector
            original_bubble_mask_source = cfg.bubble_mask_source
            original_inpaint_model = cfg.inpaint_model
            original_debug_masks = bool(getattr(cfg, "inpaint_debug_masks", False))
            original_translate_cache = cfg.translate_cache
            original_widen_narrow = bool(getattr(cfg, "widen_narrow_box", True))
            original_text_placement = cfg.text_placement
            original_larang_potong = bool(getattr(cfg, "larang_potong_per_huruf", False))
            original_faktor_luber = float(getattr(cfg, "faktor_meluber_teks", 1.5))
            original_free_text_color_mode = cfg.free_text_color_mode
            original_free_text_color = cfg.free_text_color
            original_free_stroke_color = cfg.free_stroke_color
            for attr, value in values.items():
                setattr(cfg, attr, value)
            cfg.export_format = export_format.get()
            cfg.output_image_format = page_img_format.get()
            selected_clean_value = clean_label_to_value.get(clean_mode.get(), "lama")
            cfg.clean_mode = selected_clean_value
            cfg.bubble_detector = detector_by_label.get(detector_spinner.get(), "rtdetr_v2")
            cfg.bubble_mask_source = mask_source_label_to_value.get(
                mask_source_spinner.get(), "hybrid"
            )
            cfg.inpaint_model = inpaint_by_label.get(
                inpaint_spinner.get(), "lama_manga_torch"
            )
            cfg.inpaint_debug_masks = bool(debug_masks.get())
            cfg.translate_cache = bool(translate_cache.get())
            cfg.crop_dari_teks = True
            cfg.text_placement = placement_label_to_value.get(
                placement_spinner.get(), "balloon"
            )
            cfg.widen_narrow_box = bool(widen_narrow.get())
            cfg.larang_potong_per_huruf = not bool(larang_potong.get())
            try:
                cfg.faktor_meluber_teks = float(overflow_dvar.get())
            except Exception:
                cfg.faktor_meluber_teks = 1.5
            cfg.free_text_color_mode = "manual" if free_mode.get() == "Manual" else "auto"
            cfg.free_text_color = free_text.get().strip().lstrip("#").upper() or "000000"
            cfg.free_stroke_color = free_stroke.get().strip().lstrip("#").upper() or "FFFFFF"
            sel_font = font_spinner.get()
            if sel_font == "[Default] Komika Axis.ttf":
                cfg.custom_font_path = ""
            elif sel_font in bundled_font_map:
                cfg.custom_font_path = bundled_font_map[sel_font]
            elif sel_font in system_font_map:
                cfg.custom_font_path = system_font_map[sel_font]
            else:
                cfg.custom_font_path = ""
            if not config_manager.save_settings():
                for attr, value in original_values.items():
                    setattr(cfg, attr, value)
                cfg.export_format = original_export_format
                cfg.output_image_format = original_output_image_format
                cfg.custom_font_path = original_custom_font_path
                cfg.clean_mode = original_clean_mode
                cfg.bubble_detector = original_bubble_detector
                cfg.bubble_mask_source = original_bubble_mask_source
                cfg.inpaint_model = original_inpaint_model
                cfg.inpaint_debug_masks = original_debug_masks
                cfg.translate_cache = original_translate_cache
                cfg.text_placement = original_text_placement
                cfg.widen_narrow_box = original_widen_narrow
                cfg.larang_potong_per_huruf = original_larang_potong
                cfg.faktor_meluber_teks = original_faktor_luber
                cfg.free_text_color_mode = original_free_text_color_mode
                cfg.free_text_color = original_free_text_color
                cfg.free_stroke_color = original_free_stroke_color
                show_validation_error(
                    "Gagal menyimpan pengaturan. Periksa folder data aplikasi."
                )
                return False
            return True

        def save_and_close():
            detector_before_apply = cfg.bubble_detector
            if not apply_ui_values():
                return

            if hasattr(parent, "append_log"):
                parent.append_log("Pengaturan lanjutan disimpan.\n")
            if hasattr(parent, "update_ai_status"):
                try:
                    parent.update_ai_status()
                except Exception:
                    pass
            if cfg.bubble_detector != detector_before_apply and hasattr(parent, "reload_detector"):
                parent.reload_detector()
            self.destroy()

        ctk.CTkButton(
            bottom_bar, text="SIMPAN PENGATURAN", width=240, height=38,
            font=FONT_BUTTON, text_color=COLOR_ACCENT_FG,
            fg_color=COLOR_ACCENT, hover_color=COLOR_ACCENT_HOVER, corner_radius=RADIUS_CONTROL,
            command=save_and_close,
        ).pack(fill="x")

        # --- Reset baseline: "Simpan sebagai Default" + "Reset ke Default" ---
        default_row = ctk.CTkFrame(bottom_bar, fg_color="transparent")
        default_row.pack(fill="x", pady=(6, 0))
        default_row.grid_columnconfigure(0, weight=1)
        default_row.grid_columnconfigure(1, weight=1)

        def save_current_as_default():
            # Apply the dialog fields first so the snapshot matches what the
            # user sees on screen (same validation as SIMPAN PENGATURAN).
            if not apply_ui_values():
                return
            if config_manager.save_current_as_default():
                validation_error.configure(
                    text="✓ Pengaturan saat ini disimpan sebagai DEFAULT.",
                    text_color=COLOR_GREEN,
                )
            else:
                validation_error.configure(
                    text="Gagal menyimpan default. Periksa folder data aplikasi.",
                    text_color=COLOR_RED,
                )
            validation_error.pack(fill="x", pady=(2, 4))
            self.after(4500, lambda: validation_error.pack_forget())

        def reset_to_default():
            confirmed = confirm(
                self,
                "Reset Pengaturan",
                "Kembalikan SEMUA pengaturan ke default yang tersimpan?\n\n"
                "Default = settings yang aktif saat 'Simpan sebagai Default' "
                "terakhir ditekan. Perubahan yang belum disimpan akan hilang.",
                confirm_text="RESET", cancel_text="BATAL",
                kind="warning", danger=True,
            )
            if not confirmed:
                return
            old_detector = cfg.bubble_detector
            if not config_manager.reset_to_default():
                show_validation_error(
                    "Tidak ada default tersimpan; simpan dulu sebagai default."
                )
                return
            if hasattr(parent, "load_settings_into_ui"):
                try:
                    parent.load_settings_into_ui()
                except Exception:
                    pass
            if hasattr(parent, "update_ai_status"):
                try:
                    parent.update_ai_status()
                except Exception:
                    pass
            if cfg.bubble_detector != old_detector and hasattr(parent, "reload_detector"):
                try:
                    parent.reload_detector()
                except Exception:
                    pass
            if hasattr(parent, "append_log"):
                parent.append_log("[+] Pengaturan di-reset ke default.\n")
            self.destroy()
            parent.open_advanced_settings()

        ctk.CTkButton(
            default_row, text="SIMPAN SEBAGAI DEFAULT", height=30,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, command=save_current_as_default,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 3))

        ctk.CTkButton(
            default_row, text="RESET KE DEFAULT", height=30,
            font=FONT_BUTTON_XS, text_color=COLOR_TEXT,
            fg_color=COLOR_DARK_BTN, hover_color=COLOR_DARK_BTN_HOVER,
            border_width=1, border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CONTROL, command=reset_to_default,
        ).grid(row=0, column=1, sticky="ew", padx=(3, 0))

        self.protocol("WM_DELETE_WINDOW", self.destroy)

        self.after(100, self.deiconify)
