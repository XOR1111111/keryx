"""
keryx/gui/theme.py
✦ Centralized Gruvbox Theme Tokens ✦

Single source of truth for all color, spacing, and font constants used across
the GUI. The palette follows Gruvbox Dark (warm retro tones) with a clean
modern-retro hierarchy: orange for primary actions, blue for information,
green/yellow/red for semantic states.
"""

# ==========================================
# ✦ GRUVBOX DARK PALETTE ✦
# ==========================================
# Surfaces (dark -> light)
COLOR_BG = "#1d2021"              # Outer window background (Gruvbox dark0_hard)
COLOR_BG_SOFT = "#282828"         # Secondary background / splash (dark0)
COLOR_CARD = "#282828"            # Card containers (dark0)
COLOR_CARD_HOVER = "#32302f"      # Hover on subdued surfaces (dark0_soft)
COLOR_WIDGET = "#1d2021"          # Recessed inputs / dropdowns / log
COLOR_INPUT = "#1d2021"           # Input background
COLOR_BORDER = "#3c3836"          # Subtle border lines (dark1)
COLOR_BORDER_STRONG = "#504945"   # Stronger dividers / focus (dark2)

# Brand / accents (legacy names kept for compatibility)
COLOR_PINK = "#fe8019"            # Primary accent: bright Gruvbox orange
COLOR_PINK_HOVER = "#d65d0e"      # Primary accent hover: orange
COLOR_ACCENT = COLOR_PINK
COLOR_ACCENT_HOVER = COLOR_PINK_HOVER
COLOR_ACCENT_FG = "#1d2021"       # Text on orange accent (high contrast)
COLOR_PURPLE = "#d3869b"          # Secondary accent (bright purple)
COLOR_BLUE = "#83a598"            # Info / links (bright blue)
COLOR_AQUA = "#8ec07c"            # Secondary success / cool accent
COLOR_YELLOW = "#fabd2f"          # Warnings / highlights

# Text
COLOR_WHITE = "#fbf1c7"           # Titles and high-emphasis text (light0)
COLOR_TEXT = "#ebdbb2"            # Default body / console-log text (light1)
COLOR_GRAY = "#bdae93"            # Subdued labels (light3)
COLOR_MUTED = "#928374"           # Timestamps / dim hints (gray)

# Controls
COLOR_DARK_BTN = "#3c3836"        # Secondary buttons / controls (dark1)
COLOR_DARK_BTN_HOVER = "#504945"  # Secondary button hover (dark2)
COLOR_MUTED_BTN = "#665c54"       # Disabled / scrollbar hover (dark3)
COLOR_SELECTED = "#3c3836"        # Selected row / list item

# Activity feed / log surfaces
COLOR_LOG_BG = "#282828"          # Log body blends with cards (no black terminal box)
COLOR_LOG_CHIP = "#3c3836"        # Stage-label chip background
COLOR_LOG_ERROR_BG = "#3b2622"    # Error row tint
COLOR_LOG_OK_BG = "#2b3324"       # Success row tint

# Semantic states
COLOR_GREEN = "#b8bb26"           # Ready / success (bright green)
COLOR_GREEN_BTN_HOVER = "#98971a"  # Hover for success buttons
COLOR_CYAN = "#83a598"            # Info log lines / info tags (bright blue)
COLOR_ORANGE = "#fabd2f"          # Processing / warnings (bright yellow)
COLOR_RED = "#fb4934"             # Error / danger (bright red)
COLOR_RED_BTN = "#cc241d"         # Destructive button
COLOR_RED_BTN_HOVER = "#9d0006"   # Destructive button hover

# ==========================================
# ✦ SPACING & RADII ✦
# ==========================================
RADIUS_CARD = 12
RADIUS_CONTROL = 8
RADIUS_SMALL = 6
SPACE_XS = 4
SPACE_SM = 8
SPACE_MD = 12
SPACE_LG = 16

# ==========================================
# ✦ FONT PRESETS ✦
# ==========================================
# Sans-serif (Inter) for readable UI chrome; monospace (Fira Code) for logs,
# technical fields, timestamps, and compact metadata.
FONT_UI = "Inter"
FONT_MONO_FAMILY = "Fira Code"
FONT_DISPLAY = "Inter"

FONT_TITLE = (FONT_DISPLAY, 22, "bold")
FONT_DIALOG_TITLE = (FONT_UI, 17, "bold")
FONT_SUBTITLE = (FONT_UI, 11)
FONT_SECTION = (FONT_UI, 11, "bold")
FONT_LABEL = (FONT_UI, 9, "bold")
FONT_BODY = (FONT_UI, 11)
FONT_BODY_BOLD = (FONT_UI, 11, "bold")
FONT_SMALL = (FONT_UI, 10)
FONT_CAPTION = (FONT_UI, 9)
FONT_BUTTON = (FONT_UI, 11, "bold")
FONT_BUTTON_LG = (FONT_UI, 12, "bold")
FONT_BUTTON_SM = (FONT_UI, 10, "bold")
FONT_BUTTON_XS = (FONT_UI, 9, "bold")

FONT_MONO = (FONT_MONO_FAMILY, 11)
FONT_MONO_MD = (FONT_MONO_FAMILY, 10)
FONT_MONO_SM = (FONT_MONO_FAMILY, 9)
FONT_MONO_XS = (FONT_MONO_FAMILY, 8)
FONT_MONO_BOLD = (FONT_MONO_FAMILY, 10, "bold")
FONT_LOG = (FONT_UI, 11)
FONT_LOG_TIME = (FONT_MONO_FAMILY, 8)

# Legacy aliases kept so older call sites continue to resolve to the new fonts.
FONT_TERMINAL_SM = FONT_LABEL
FONT_TERMINAL_MD = FONT_BODY
FONT_TERMINAL_MD_BOLD = FONT_BODY_BOLD
FONT_TERMINAL_LG = FONT_BUTTON_LG
FONT_CONSOLAS_SM = FONT_MONO_SM
