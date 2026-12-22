"""Styled modal dialogs for keryx (replaces native white Tk message boxes)."""
from __future__ import annotations

import math
import time

import customtkinter as ctk

from keryx.gui.theme import (
    COLOR_ACCENT,
    COLOR_ACCENT_FG,
    COLOR_ACCENT_HOVER,
    COLOR_BG,
    COLOR_BLUE,
    COLOR_BORDER_STRONG,
    COLOR_CARD,
    COLOR_DARK_BTN,
    COLOR_DARK_BTN_HOVER,
    COLOR_GREEN,
    COLOR_RED,
    COLOR_RED_BTN,
    COLOR_RED_BTN_HOVER,
    COLOR_TEXT,
    COLOR_WHITE,
    COLOR_YELLOW,
    FONT_BODY,
    FONT_BUTTON,
    FONT_UI,
    RADIUS_CARD,
    RADIUS_CONTROL,
)

_KIND_STYLE = {
    "question": ("?", COLOR_ACCENT, COLOR_ACCENT_FG),
    "warning": ("!", COLOR_YELLOW, COLOR_ACCENT_FG),
    "danger": ("!", COLOR_RED, COLOR_ACCENT_FG),
    "info": ("i", COLOR_BLUE, COLOR_ACCENT_FG),
    "success": ("✓", COLOR_GREEN, COLOR_ACCENT_FG),
}


def place_toplevel(win, parent, width: int, height: int) -> None:
    """Place a CTkToplevel (logical width/height) centered over its parent.

    CTkToplevel.geometry() scales width/height by the window scaling factor,
    while winfo_*() geometry is already in physical pixels. Centering with the
    logical size against physical parent coordinates drifts off-center on
    HiDPI displays, so convert to physical pixels for the position only.
    """
    try:
        scale = float(win._get_window_scaling() or 1.0)
    except Exception:
        scale = 1.0
    if scale <= 0:
        scale = 1.0
    phys_w = max(1, round(width * scale))
    phys_h = max(1, round(height * scale))
    screen_w = win.winfo_screenwidth()
    screen_h = win.winfo_screenheight()
    try:
        parent.update_idletasks()
        px, py = parent.winfo_rootx(), parent.winfo_rooty()
        pw, ph = parent.winfo_width(), parent.winfo_height()
        if pw <= 1 or ph <= 1:
            raise ValueError
        x = px + (pw - phys_w) // 2
        y = py + (ph - phys_h) // 2
    except Exception:
        x = (screen_w - phys_w) // 2
        y = (screen_h - phys_h) // 2
    x = min(max(0, x), max(0, screen_w - phys_w))
    y = min(max(0, y), max(0, screen_h - phys_h))
    win.geometry(f"{width}x{height}+{x}+{y}")


def lock_toplevel_size(win, width: int, height: int, x: int, y: int,
                       hold_seconds: float = 2.0) -> float:
    """Pin a freshly shown toplevel to its intended size for a short period.

    Hyprland (XWayland) re-applies the main window's geometry to newly mapped
    toplevels during the first ~50 ms, stretching small dialogs to full window
    size. While the window is still settling, re-assert the locked geometry.
    Returns the monotonic time until which the guard stays active.
    """
    until = time.monotonic() + hold_seconds

    def _guard(event=None):
        if event is not None and event.widget is not win:
            return
        try:
            if not win.winfo_exists():
                return
            if time.monotonic() > until:
                return
            if win.winfo_width() != width or win.winfo_height() != height:
                win.geometry(f"{width}x{height}+{x}+{y}")
        except Exception:
            pass

    try:
        win.bind("<Configure>", _guard, add="+")
    except Exception:
        pass
    # Extra explicit checks cover WMs that only resize after the first map.
    for delay in (50, 120, 250, 500, 900):
        try:
            win.after(delay, _guard)
        except Exception:
            pass
    return until


class KeryxMessageDialog(ctk.CTkToplevel):
    """Controlled modal dialog matching the Gruvbox theme."""

    def __init__(
        self,
        parent,
        title: str,
        message: str,
        *,
        kind: str = "question",
        confirm_text: str = "YA",
        cancel_text: str | None = "TIDAK",
        danger: bool = False,
    ):
        super().__init__(parent)
        self.result = False
        self._finished = False

        self.withdraw()
        self.title(f"Keryx · {title}")
        self.configure(fg_color=COLOR_BG)
        self.resizable(False, False)
        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self._cancel)

        icon_char, icon_bg, icon_fg = _KIND_STYLE.get(
            "danger" if danger else kind, _KIND_STYLE["question"]
        )

        card = ctk.CTkFrame(
            self,
            fg_color=COLOR_CARD,
            border_width=1,
            border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CARD,
        )
        card.pack(fill="both", expand=True, padx=8, pady=8)

        content = ctk.CTkFrame(card, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=18, pady=(14, 12))
        content.grid_columnconfigure(1, weight=1)

        badge = ctk.CTkLabel(
            content,
            text=icon_char,
            width=40,
            height=40,
            corner_radius=20,
            fg_color=icon_bg,
            text_color=icon_fg,
            font=(FONT_UI, 17, "bold"),
        )
        badge.grid(row=0, column=0, sticky="nw", padx=(0, 12), pady=(1, 0))

        header = ctk.CTkLabel(
            content,
            text=title,
            font=(FONT_UI, 15, "bold"),
            text_color=COLOR_WHITE,
            anchor="w",
            justify="left",
        )
        header.grid(row=0, column=1, sticky="ew", pady=(1, 3))

        body = ctk.CTkLabel(
            content,
            text=message,
            font=FONT_BODY,
            text_color=COLOR_TEXT,
            anchor="w",
            justify="left",
            wraplength=360,
        )
        body.grid(row=1, column=1, sticky="ew")

        actions = ctk.CTkFrame(card, fg_color="transparent")
        actions.pack(fill="x", padx=18, pady=(0, 14))

        if cancel_text:
            cancel_btn = ctk.CTkButton(
                actions,
                text=cancel_text,
                width=104,
                height=33,
                font=FONT_BUTTON,
                fg_color=COLOR_DARK_BTN,
                hover_color=COLOR_DARK_BTN_HOVER,
                border_width=1,
                border_color=COLOR_BORDER_STRONG,
                text_color=COLOR_TEXT,
                corner_radius=RADIUS_CONTROL,
                command=self._cancel,
            )
            cancel_btn.pack(side="right", padx=(8, 0))

        confirm_fg = COLOR_RED_BTN if danger else COLOR_ACCENT
        confirm_hover = COLOR_RED_BTN_HOVER if danger else COLOR_ACCENT_HOVER
        confirm_fg_text = COLOR_WHITE if danger else COLOR_ACCENT_FG
        confirm_btn = ctk.CTkButton(
            actions,
            text=confirm_text,
            width=118,
            height=33,
            font=FONT_BUTTON,
            fg_color=confirm_fg,
            hover_color=confirm_hover,
            text_color=confirm_fg_text,
            corner_radius=RADIUS_CONTROL,
            command=self._confirm,
        )
        confirm_btn.pack(side="right")

        self.bind("<Return>", lambda _event: self._confirm())
        self.bind("<KP_Enter>", lambda _event: self._confirm())
        self.bind("<Escape>", lambda _event: self._cancel())

        self.update_idletasks()

        # CTkToplevel.geometry() multiplies width/height by the window scaling
        # factor, while winfo_req*() already returns physical (widget-scaled)
        # pixels. Convert back to logical units first, otherwise the dialog is
        # double-scaled and leaves a huge empty area on HiDPI displays.
        try:
            win_scale = float(self._get_window_scaling() or 1.0)
        except Exception:
            win_scale = 1.0
        if win_scale <= 0:
            win_scale = 1.0

        req_w = max(1, self.winfo_reqwidth())
        req_h = max(1, self.winfo_reqheight())
        width = max(450, int(math.ceil(req_w / win_scale)))
        height = max(1, int(math.ceil(req_h / win_scale)))
        phys_w = max(1, round(width * win_scale))
        phys_h = max(1, round(height * win_scale))

        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        try:
            parent.update_idletasks()
            px, py = parent.winfo_rootx(), parent.winfo_rooty()
            pw, ph = parent.winfo_width(), parent.winfo_height()
            if pw <= 1 or ph <= 1:
                raise ValueError
            x = px + (pw - phys_w) // 2
            y = py + (ph - phys_h) // 2
        except Exception:
            x = (screen_w - phys_w) // 2
            y = (screen_h - phys_h) // 2
        x = min(max(0, x), max(0, screen_w - phys_w))
        y = min(max(0, y), max(0, screen_h - phys_h))
        self.geometry(f"{width}x{height}+{x}+{y}")
        self._locked_size = (width, height)
        self._locked_pos = (x, y)
        lock_toplevel_size(self, width, height, x, y)
        self.deiconify()
        self.lift()
        try:
            self.grab_set()
        except Exception:
            pass
        try:
            self.focus_force()
        except Exception:
            pass
        if danger and cancel_text:
            try:
                cancel_btn.focus_set()
            except Exception:
                pass
        else:
            try:
                confirm_btn.focus_set()
            except Exception:
                pass

    def _finish(self, result: bool):
        if self._finished:
            return
        self._finished = True
        self.result = bool(result)
        try:
            self.grab_release()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass

    def _confirm(self):
        self._finish(True)

    def _cancel(self):
        self._finish(False)


class KeryxChoiceDialog(ctk.CTkToplevel):
    """Modal dialog with two or more explicit choices.

    ``choices`` is a list of ``(label, value, tone)`` where ``tone`` is one of
    ``"accent"``, ``"dark"`` or ``"danger"``.  Closing the dialog or pressing
    Escape returns ``None`` so callers can distinguish cancel from a choice.
    """

    def __init__(
        self,
        parent,
        title: str,
        message: str,
        choices,
        *,
        kind: str = "question",
    ):
        super().__init__(parent)
        self.result = None
        self._finished = False
        self._choices = list(choices or [])
        if not self._choices:
            raise ValueError("choices tidak boleh kosong")

        self.withdraw()
        self.title(f"Keryx · {title}")
        self.configure(fg_color=COLOR_BG)
        self.resizable(False, False)
        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self._cancel)

        icon_char, icon_bg, icon_fg = _KIND_STYLE.get(
            kind, _KIND_STYLE["question"]
        )

        card = ctk.CTkFrame(
            self,
            fg_color=COLOR_CARD,
            border_width=1,
            border_color=COLOR_BORDER_STRONG,
            corner_radius=RADIUS_CARD,
        )
        card.pack(fill="both", expand=True, padx=8, pady=8)

        content = ctk.CTkFrame(card, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=18, pady=(14, 12))
        content.grid_columnconfigure(1, weight=1)

        badge = ctk.CTkLabel(
            content,
            text=icon_char,
            width=40,
            height=40,
            corner_radius=20,
            fg_color=icon_bg,
            text_color=icon_fg,
            font=(FONT_UI, 17, "bold"),
        )
        badge.grid(row=0, column=0, sticky="nw", padx=(0, 12), pady=(1, 0))

        header = ctk.CTkLabel(
            content,
            text=title,
            font=(FONT_UI, 15, "bold"),
            text_color=COLOR_WHITE,
            anchor="w",
            justify="left",
        )
        header.grid(row=0, column=1, sticky="ew", pady=(1, 3))

        body = ctk.CTkLabel(
            content,
            text=message,
            font=FONT_BODY,
            text_color=COLOR_TEXT,
            anchor="w",
            justify="left",
            wraplength=420,
        )
        body.grid(row=1, column=1, sticky="ew")

        actions = ctk.CTkFrame(card, fg_color="transparent")
        actions.pack(fill="x", padx=18, pady=(0, 14))

        styles = {
            "accent": (COLOR_ACCENT, COLOR_ACCENT_HOVER, COLOR_ACCENT_FG),
            "dark": (
                COLOR_DARK_BTN,
                COLOR_DARK_BTN_HOVER,
                COLOR_TEXT,
            ),
            "danger": (
                COLOR_RED_BTN,
                COLOR_RED_BTN_HOVER,
                COLOR_WHITE,
            ),
        }
        buttons = []
        for label, value, tone in self._choices:
            fg, hover, text_color = styles.get(tone, styles["dark"])
            button = ctk.CTkButton(
                actions,
                text=str(label),
                width=150,
                height=33,
                font=FONT_BUTTON,
                fg_color=fg,
                hover_color=hover,
                border_width=0 if tone != "dark" else 1,
                border_color=COLOR_BORDER_STRONG,
                text_color=text_color,
                corner_radius=RADIUS_CONTROL,
                command=lambda v=value: self._finish(v),
            )
            button.pack(side="right", padx=(8, 0))
            buttons.append(button)

        self.bind("<Return>", lambda _event: self._finish(self._choices[0][1]))
        self.bind("<KP_Enter>", lambda _event: self._finish(self._choices[0][1]))
        self.bind("<Escape>", lambda _event: self._cancel())

        self.update_idletasks()

        try:
            win_scale = float(self._get_window_scaling() or 1.0)
        except Exception:
            win_scale = 1.0
        if win_scale <= 0:
            win_scale = 1.0

        req_w = max(1, self.winfo_reqwidth())
        req_h = max(1, self.winfo_reqheight())
        width = max(560, int(math.ceil(req_w / win_scale)))
        height = max(1, int(math.ceil(req_h / win_scale)))
        phys_w = max(1, round(width * win_scale))
        phys_h = max(1, round(height * win_scale))

        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        try:
            parent.update_idletasks()
            px, py = parent.winfo_rootx(), parent.winfo_rooty()
            pw, ph = parent.winfo_width(), parent.winfo_height()
            if pw <= 1 or ph <= 1:
                raise ValueError
            x = px + (pw - phys_w) // 2
            y = py + (ph - phys_h) // 2
        except Exception:
            x = (screen_w - phys_w) // 2
            y = (screen_h - phys_h) // 2
        x = min(max(0, x), max(0, screen_w - phys_w))
        y = min(max(0, y), max(0, screen_h - phys_h))
        self.geometry(f"{width}x{height}+{x}+{y}")
        lock_toplevel_size(self, width, height, x, y)
        self.deiconify()
        self.lift()
        try:
            self.grab_set()
        except Exception:
            pass
        try:
            self.focus_force()
            buttons[0].focus_set()
        except Exception:
            pass

    def _finish(self, value):
        if self._finished:
            return
        self._finished = True
        self.result = value
        try:
            self.grab_release()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass

    def _cancel(self):
        self._finish(None)


def choose(
    parent,
    title: str,
    message: str,
    choices,
    *,
    kind: str = "question",
):
    """Show a themed multi-choice dialog and return the chosen value."""
    dialog = KeryxChoiceDialog(parent, title, message, choices, kind=kind)
    try:
        parent.wait_window(dialog)
    except Exception:
        pass
    return dialog.result


def confirm(
    parent,
    title: str,
    message: str,
    *,
    confirm_text: str = "YA",
    cancel_text: str = "TIDAK",
    kind: str = "question",
    danger: bool = False,
) -> bool:
    """Show a themed confirmation dialog and return True if confirmed."""
    dialog = KeryxMessageDialog(
        parent,
        title,
        message,
        kind=kind,
        confirm_text=confirm_text,
        cancel_text=cancel_text,
        danger=danger,
    )
    try:
        parent.wait_window(dialog)
    except Exception:
        pass
    return bool(dialog.result)


def notify(parent, title: str, message: str, *, kind: str = "info") -> None:
    """Show a themed one-button information dialog."""
    dialog = KeryxMessageDialog(
        parent,
        title,
        message,
        kind=kind,
        confirm_text="OK",
        cancel_text=None,
    )
    try:
        parent.wait_window(dialog)
    except Exception:
        pass
