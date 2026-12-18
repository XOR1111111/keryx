import customtkinter as ctk

from keryx.gui.theme import (
    COLOR_CARD, COLOR_CARD_HOVER, COLOR_INPUT, COLOR_BORDER,
    COLOR_BORDER_STRONG, COLOR_ACCENT, COLOR_TEXT, COLOR_MUTED,
    COLOR_DARK_BTN_HOVER, RADIUS_CONTROL, RADIUS_SMALL,
    FONT_UI, FONT_SMALL,
)


class QueueWriteDescriptor:
    def __init__(self, queue_put, original_stream=None):
        self.queue_put = queue_put
        self.original_stream = original_stream

    def write(self, string):
        self.queue_put(string)
        if self.original_stream:
            try:
                self.original_stream.write(string)
                self.original_stream.flush()
            except Exception:
                pass

    def flush(self):
        if self.original_stream:
            try:
                self.original_stream.flush()
            except Exception:
                pass


class RetroOptionMenu(ctk.CTkFrame):
    """Compact themed dropdown that visually matches CTkEntry controls."""

    def __init__(
        self, master, values, command=None, height=32, font=FONT_SMALL,
        max_visible=6, **kwargs
    ):
        super().__init__(
            master, fg_color=COLOR_INPUT, border_width=1,
            border_color=COLOR_BORDER, corner_radius=RADIUS_CONTROL,
            height=height, **kwargs
        )
        self.grid_propagate(False)

        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=0)
        self.grid_rowconfigure(0, weight=1)

        self.values = list(values)
        self.command = command
        self.current_value = self.values[0] if self.values else ""
        self.font = font
        self.max_visible = max_visible
        self.popup = None
        self._click_bind = None
        self._enabled = True

        self.lbl_val = ctk.CTkLabel(
            self, text=self.current_value, font=self.font,
            text_color=COLOR_TEXT, fg_color="transparent", anchor="w",
        )
        self.lbl_val.grid(row=0, column=0, sticky="nsew", padx=(11, 0), pady=1)

        self.lbl_arrow = ctk.CTkLabel(
            self, text="▾", font=(FONT_UI, 12),
            text_color=COLOR_MUTED, fg_color="transparent",
        )
        self.lbl_arrow.grid(row=0, column=1, sticky="ns", padx=(0, 10), pady=1)

        for widget in (self, self.lbl_val, self.lbl_arrow):
            widget.bind("<Enter>", self.on_enter)
            widget.bind("<Leave>", self.on_leave)
            widget.bind("<Button-1>", self.on_click)

    def on_enter(self, event=None):
        if not self._enabled:
            return
        self.configure(fg_color=COLOR_CARD_HOVER, border_color=COLOR_BORDER_STRONG)

    def on_leave(self, event=None):
        if not self._enabled:
            return
        if not self.popup:
            self.configure(fg_color=COLOR_INPUT, border_color=COLOR_BORDER)

    def on_click(self, event=None):
        if not self._enabled:
            return
        self.toggle_popup()

    def set_enabled(self, enabled):
        """Grey out the menu and ignore clicks when disabled."""
        self._enabled = bool(enabled)
        color = COLOR_TEXT if self._enabled else COLOR_MUTED
        self.lbl_val.configure(text_color=color)
        self.lbl_arrow.configure(text_color=COLOR_MUTED if self._enabled else color)
        self.configure(fg_color=COLOR_INPUT, border_color=COLOR_BORDER)
        if not self._enabled and self.popup:
            self.close_popup()

    def set(self, value):
        self.current_value = value
        self.lbl_val.configure(text=value)

    def get(self):
        return self.current_value

    def toggle_popup(self):
        if self.popup and self.popup.winfo_exists():
            self.close_popup()
        else:
            self.open_popup()

    def open_popup(self):
        self.lbl_arrow.configure(text="▴", text_color=COLOR_ACCENT)
        self.configure(border_color=COLOR_ACCENT)

        self.popup = ctk.CTkToplevel(self)
        self.popup.withdraw()
        self.popup.overrideredirect(True)
        self.popup.configure(fg_color=COLOR_BORDER_STRONG)
        self.popup.transient(self.winfo_toplevel())

        num_visible = min(len(self.values), self.max_visible)
        row_height = 29

        if len(self.values) > self.max_visible:
            container = ctk.CTkScrollableFrame(
                self.popup, fg_color=COLOR_CARD, corner_radius=0,
                scrollbar_button_color=COLOR_BORDER_STRONG,
                scrollbar_button_hover_color=COLOR_MUTED,
            )
            container.pack(padx=1, pady=1, fill="both", expand=True)
        else:
            container = ctk.CTkFrame(self.popup, fg_color=COLOR_CARD, corner_radius=0)
            container.pack(padx=1, pady=1, fill="both", expand=True)

        for val in self.values:
            btn_opt = ctk.CTkButton(
                container, text=f"  {val}", font=self.font, text_color=COLOR_TEXT,
                fg_color=COLOR_CARD, hover_color=COLOR_DARK_BTN_HOVER,
                corner_radius=RADIUS_SMALL, height=row_height - 2,
                anchor="w", command=lambda v=val: self.select_value(v),
            )
            btn_opt.pack(fill="x", padx=4, pady=2)

        self.update_idletasks()
        self.popup.update_idletasks()
        x = self.winfo_rootx()
        y = self.winfo_rooty() + self.winfo_height() + 3
        try:
            # Popup adalah CTkToplevel: scaling-nya milik window popup sendiri.
            scale = float(self.popup._get_window_scaling() or 1.0)
        except Exception:
            scale = 1.0
        if scale <= 0:
            scale = 1.0
        # winfo_width() sudah dalam piksel fisik, sedangkan geometry()
        # CTkToplevel mengalikan lebar/tinggi dengan window scaling.
        w_log = max(1, round(self.winfo_width() / scale))
        h_log = max(1, int(num_visible * row_height + 8))
        self.popup.geometry(f"{w_log}x{h_log}+{x}+{y}")
        self.popup.deiconify()

        self._click_bind = self.winfo_toplevel().bind(
            "<Button-1>", self.check_click_outside, add="+"
        )
        self.popup.bind("<Escape>", lambda e: self.close_popup())

    def check_click_outside(self, event):
        if self.popup and self.popup.winfo_exists():
            x = event.x_root
            y = event.y_root

            px = self.popup.winfo_rootx()
            py = self.popup.winfo_rooty()
            pw = self.popup.winfo_width()
            ph = self.popup.winfo_height()

            if not (px <= x <= px + pw and py <= y <= py + ph):
                bx = self.winfo_rootx()
                by = self.winfo_rooty()
                bw = self.winfo_width()
                bh = self.winfo_height()
                if bx <= x <= bx + bw and by <= y <= by + bh:
                    return
                self.close_popup()

    def select_value(self, value):
        self.set(value)
        self.close_popup()
        if self.command:
            self.command(value)

    def close_popup(self):
        if self.popup:
            try:
                self.popup.destroy()
            except Exception:
                pass
            self.popup = None

        if self._click_bind:
            try:
                self.winfo_toplevel().unbind("<Button-1>", self._click_bind)
            except Exception:
                pass
            self._click_bind = None

        self.lbl_arrow.configure(text="▾", text_color=COLOR_MUTED)
        self.configure(fg_color=COLOR_INPUT, border_color=COLOR_BORDER)
