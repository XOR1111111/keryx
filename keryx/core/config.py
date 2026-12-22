"""
keryx/core/config.py
✦ Centralized Configuration Management ✦

All application settings, provider definitions, and tweakable parameters
are managed through a single `ConfigManager` instance. Provider metadata
is defined once here and consumed by both CLI and GUI — adding a new
provider only requires adding one entry to PROVIDER_REGISTRY.
"""
import json
import os
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from dotenv import load_dotenv

from keryx.core.types import APIKey


# ==========================================
# ✦ PATH RESOLUTION ✦
# ==========================================
CORE_DIR = os.path.dirname(os.path.abspath(__file__))

if getattr(sys, 'frozen', False):
    ROOT_DIR = os.path.dirname(sys.executable)
    ASSETS_DIR = os.path.join(getattr(sys, '_MEIPASS', ROOT_DIR), "assets")
else:
    ROOT_DIR = os.path.abspath(os.path.join(CORE_DIR, "..", ".."))
    ASSETS_DIR = os.path.join(ROOT_DIR, "assets")

load_dotenv(os.path.join(ROOT_DIR, ".env"))


# ==========================================
# ✦ PROVIDER REGISTRY — Single Source of Truth ✦
# ==========================================
@dataclass(frozen=True)
class ProviderMeta:
    """Immutable metadata descriptor for a single LLM provider."""
    key: str                # Internal identifier (e.g. "gemini")
    display_name: str       # Human-readable name (e.g. "Google Gemini")
    env_key: str            # Environment variable for API key
    model_env_key: str      # Environment variable for model name
    default_model: str      # Default model name
    url: str = ""           # URL to get API key
    desc: str = ""          # Short description
    requires_key: bool = True   # Whether API key is required


PROVIDER_REGISTRY: Dict[str, ProviderMeta] = {}

def _register_providers():
    """Register all built-in providers."""
    defs = [
        ProviderMeta(
            key="gemini", display_name="Google Gemini",
            env_key="GEMINI_API_KEY", model_env_key="MODEL_GEMINI",
            default_model="gemini-3.1-flash-lite",
            url="https://aistudio.google.com/",
            desc="Free tier available",
        ),
        ProviderMeta(
            key="openai", display_name="OpenAI",
            env_key="OPENAI_API_KEY", model_env_key="MODEL_OPENAI",
            default_model="gpt-5.4-mini",
            url="https://platform.openai.com/api-keys",
            desc="GPT-5.4, GPT-5.4-mini",
        ),
        ProviderMeta(
            key="zen", display_name="Zen (opencode.ai)",
            env_key="ZEN_API_KEY", model_env_key="MODEL_ZEN",
            default_model="minimax-m3-free",
            url="https://opencode.ai/auth",
            desc="Free models, optional API key for more quota",
            requires_key=False,
        ),
        ProviderMeta(
            key="opencodego", display_name="OpenCode Go",
            env_key="OPENCODEGO_API_KEY", model_env_key="MODEL_OPENCODEGO",
            default_model="mimo-v2.5",
            url="https://opencode.ai/auth",
            desc="API key required, high-performance models",
        ),
        ProviderMeta(
            key="tokenlab", display_name="AMD Token Lab",
            env_key="TOKENLAB_API_KEY", model_env_key="MODEL_TOKENLAB",
            default_model="Gemma-4-31B-IT",
            url="https://api.tokenlab.amd.com",
            desc="AMD-hosted models with Vision support (Gemma 4, etc.)",
        ),
        ProviderMeta(
            key="openrouter", display_name="OpenRouter",
            env_key="OPENROUTER_API_KEY", model_env_key="MODEL_OPENROUTER",
            default_model="qwen/qwen2.5-vl-72b-instruct:free",
            url="https://openrouter.ai/keys",
            desc="Access 100+ models (Claude, Llama, Mistral, etc.)",
        ),
        ProviderMeta(
            key="custom", display_name="Custom",
            env_key="CUSTOM_API_KEY", model_env_key="MODEL_CUSTOM",
            default_model="gpt-5.4-mini",
            url="",
            desc="OpenAI-compatible API, custom base URL",
            requires_key=False,
        ),
    ]
    for p in defs:
        PROVIDER_REGISTRY[p.key] = p

_register_providers()


# ==========================================
# ✦ LANGUAGE DEFINITIONS ✦
# ==========================================
LANG_CODES = {
    "english": "en", "indonesian": "id", "spanish": "es",
    "portuguese": "pt", "javanese": "jv", "japanese": "jp",
    "jepang": "jp", "korean": "kr", "korea": "kr",
    "chinese": "cn", "chinese (simplified)": "cn",
    "chinese (traditional)": "tw", "mandarin": "cn",
    "thai": "th", "vietnamese": "vi", "russian": "ru",
    "arabic": "ar", "hindi": "hi", "malay": "ms", "tagalog": "tl",
}

LANGUAGE_CHOICES = [
    "English", "Indonesian", "Japanese", "Mandarin",
    "Spanish", "Portuguese", "Javanese", "Korean", "Russian", "Thai",
]

PROMPT_STYLE_CHOICES = {
    "adult": "Adult (18+)",
    "romance": "Romance",
}


# ==========================================
# ✦ STATIC CONSTANTS ✦
# ==========================================
MODEL_YOLO = os.path.join(ASSETS_DIR, "eyekeryx.onnx")

def _resolve_asset_font(filename: str) -> str:
    """Resolve a bundled font: assets/font/ first, assets/ root as fallback."""
    for base in (os.path.join(ASSETS_DIR, "font"), ASSETS_DIR):
        candidate = os.path.join(base, filename)
        if os.path.isfile(candidate):
            return candidate
    return os.path.join(ASSETS_DIR, "font", filename)

DEFAULT_FONT_MANGA = _resolve_asset_font("Komika Axis.ttf")
REQUEST_TIMEOUT = 60 * 2  # 120s
SUPPORTED_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


# ==========================================
# ✦ TWEAKABLE PARAMETERS DEFINITION ✦
# ==========================================
TWEAKABLE_PARAMS = {
    "max_bubbles": {
        "attr": "max_bubbles_per_request", "type": "int", "default": 10,
        "min": 1, "max": 50,
        "desc": "Maximum speech bubbles per AI mosaic request (prevents API limits/skipped IDs).",
        "effect": "10 keeps every crop large inside a 3072 px mosaic; 20 is the old default and makes small CJK lettering blurry. Larger pages are chunked automatically."
    },
    "request_delay": {
        "attr": "min_request_delay", "type": "float", "default": 4.5,
        "min": 0.0, "max": 10.0,
        "desc": "Minimum delay (seconds) between API requests to provider.",
        "effect": "Set to 4.5s for Gemini Free Tier (15 RPM limit) to prevent HTTP 429 Too Many Requests."
    },
    "sfx_mode": {
        "attr": "filter_sfx_mode", "type": "str", "default": "ringan",
        "options": ["ringan", "sedang", "berat"],
        "desc": (
            "Seberapa banyak teks SFX/onomatope yang dibuang. "
            "ringan = paling sedikit dibuang (dialog paling aman), "
            "berat = paling banyak dibuang (paling agresif)."
        ),
        "effect": (
            "'ringan' hanya membuang onomatope sangat pendek (<=4 huruf); "
            "'sedang' <=6 huruf; 'berat' <=8 huruf. Dialog asli (dikenali via OCR) "
            "tidak pernah difilter."
        )
    },
    "pad_x": {
        "attr": "pad_x_ratio", "type": "float", "default": 0.40,
        "min": 0.0, "max": 1.5,
        "desc": "Horizontal padding ratio for bubble crops sent to AI.",
        "effect": "Only used as fallback when a unit has no text hint. LARGER = prevents text clipping for AI OCR, but may overlap adjacent text."
    },
    "pad_y": {
        "attr": "pad_y_ratio", "type": "float", "default": 0.25,
        "min": 0.0, "max": 1.5,
        "desc": "Vertical padding ratio for bubble crops sent to AI.",
        "effect": "Only used as fallback when a unit has no text hint. LARGER = prevents text clipping for AI OCR, but may overlap vertical text."
    },
    "skala_potongan": {
        "attr": "skala_potongan_mosaik", "type": "float", "default": 2.0,
        "min": 1.0, "max": 5.0,
        "desc": "Image magnification factor before sending to AI.",
        "effect": "LARGER = small text is clearer to AI, but slightly slower upload/processing."
    },
    "min_pad": {
        "attr": "min_pad", "type": "int", "default": 35,
        "min": 0, "max": 150,
        "desc": "Minimum padding (in pixels) for crops sent to AI.",
        "effect": "Only used as fallback when a unit has no text hint. LARGER = prevents crop bounds from being too tight on small text."
    },
    "export_format": {
        "attr": "export_format", "type": "str", "default": "pdf",
        "options": ["pdf", "auto", "cbz", "none"],
        "desc": "Export format for translated pages.",
        "effect": "'auto' matches input format, 'none' keeps PNGs, 'cbz' packs to CBZ."
    },
    "output_image_format": {
        "attr": "output_image_format", "type": "str", "default": "png",
        "options": ["auto", "png", "webp"],
        "desc": "Per-page image format for translated pages.",
        "effect": "'auto' follows the source format (webp stays webp, saved without re-compression loss; jpg stays jpg). 'png' forces PNG (default). 'webp' compresses every page (default quality 90). Packed archives (cbz/pdf) use these files as-is."
    },
    "output_webp_quality": {
        "attr": "output_webp_quality", "type": "int", "default": 90,
        "min": 50, "max": 100,
        "desc": "WEBP compression quality for translated pages.",
        "effect": "Only used when the page image format is 'webp' (or 'auto' with a WEBP source). Higher = better quality but bigger files."
    },
    "custom_font_path": {
        "attr": "custom_font_path", "type": "str", "default": "",
        "desc": "Custom font file (.ttf / .otf) path from PC for rendering translated text.",
        "effect": "Empty = default Komika Axis.ttf font."
    },
    "retry_untranslated": {
        "attr": "retry_untranslated", "type": "bool", "default": True,
        "desc": "Retry bubbles whose IDs the vision model forgot to return.",
        "effect": "Each missing bubble is sent alone at full resolution; costs a few extra API calls."
    },
    "max_bubble_retries": {
        "attr": "max_bubble_retries", "type": "int", "default": 2,
        "min": 1, "max": 4,
        "desc": "Attempts per missing bubble when retrying alone.",
        "effect": "Higher = more robust against model omissions, more API calls."
    },
    "retry_skipped_bubbles": {
        "attr": "retry_skipped_bubbles", "type": "bool", "default": True,
        "desc": "Retry SKIP answers that look like real lettering.",
        "effect": "Prevents English dialogue from being silently skipped as SFX."
    },
    "detect_cache": {
        "attr": "detect_cache", "type": "bool", "default": True,
        "desc": "Reuse detected bubble units for an identical page instead of re-running the detector.",
        "effect": "Detection is deterministic for the same pixels, so a re-render (mask tweak, failed translation, restarted app) skips the detector pass. Keyed by page pixels + model id + model revision; delete data/cache/detect to force a fresh scan."
    },
    "translate_cache": {
        "attr": "translate_cache", "type": "bool", "default": True,
        "desc": "Reuse cached page translations instead of calling the API again.",
        "effect": "Re-rendering a translated page (font, export format, mask tweaks) costs zero API calls. Disable to force a fresh translation."
    },
    "max_skip_retries_per_page": {
        "attr": "max_skip_retries_per_page", "type": "int", "default": 4,
        "min": 0, "max": 12,
        "desc": "Maximum SKIP retries allowed for one batch request.",
        "effect": "Caps extra API calls when a page is mostly sound effects."
    },
    "bubble_detector": {
        "attr": "bubble_detector", "type": "str", "default": "rtdetr_v2",
        "options": ["rtdetr_v2", "mangalens", "eyecyre"],
        "desc": "Which speech-bubble detector is used for page analysis.",
        "effect": "'rtdetr_v2' = RT-DETR comic text+bubble, mendeteksi teks di luar balon (default); 'mangalens' = segmentasi kontur detail; 'eyecyre' = detektor box lama, fallback offline."
    },
    "detector_device": {
        "attr": "detector_device", "type": "str", "default": "auto",
        "options": ["auto", "cuda", "cpu"],
        "desc": "Device for the RT-DETR detector; the model is unloaded before LaMa inpaint runs.",
        "effect": "'auto' = CUDA kalau tersedia (model dilepas setelah deteksi supaya LaMa tetap dapat VRAM penuh); 'cpu' = deteksi tanpa memakai GPU; 'cuda' = paksa GPU (gagal -> CPU)."
    },
    "detect_conf": {
        "attr": "detect_conf", "type": "float", "default": 0.25,
        "min": 0.05, "max": 0.9,
        "desc": "Confidence threshold for bubble/text detection (RT-DETR).",
        "effect": "Lower = catches small/faint balloons too, but also raises false positives (art/texture misread as bubbles). 0.25 default; try 0.15-0.20 for smaller balloons."
    },
    "detect_iou": {
        "attr": "detect_iou", "type": "float", "default": 0.5,
        "min": 0.1, "max": 0.9,
        "desc": "IoU threshold for merging overlapping detection boxes (NMS).",
        "effect": "Lower = merges more aggressively (fewer duplicate balloons); higher = keeps more separate boxes. 0.5 default."
    },
    "bubble_mask_source": {
        "attr": "bubble_mask_source", "type": "str", "default": "hybrid",
        "options": ["hybrid", "flood", "none"],
        "desc": "Source of the balloon outline mask used by AI Inpaint cleanup.",
        "effect": "'hybrid' = Hybrid (MangaLens): RT-DETR units + kontur MangaLens (paling akurat, perlu model segmen); 'flood' = Flood lokal: kontur dari paper flood + GrabCut (ringan, tanpa model segmen); 'none' = Tanpa mask: kotak inset saja tanpa mask kontur (mode no-mask lama)."
    },
    "flood_mask_dilate": {
        "attr": "flood_mask_dilate", "type": "int", "default": 4,
        "min": 0, "max": 8,
        "desc": "Extra dilation (px) for the lightweight flood balloon mask.",
        "effect": "Applied only when Bubble mask source is 'flood'. Larger values erase lettering closer to the rim but can nibble the balloon outline; 0 keeps the raw flood contour, 4 is the tested default."
    },
    "inpaint_model": {
        "attr": "inpaint_model", "type": "str", "default": "lama_manga_torch",
        "options": ["lama_manga_torch", "lama_manga", "lama_fp32", "migan_512", "aotgan_512"],
        "desc": "Which model is used when Text Cleanup method is AI Inpaint.",
        "effect": "'lama_manga_torch' = Big-LaMa SafeTensors on PyTorch CUDA (default, CPU fallback); 'lama_manga' = ONNX fallback, dipakai otomatis kalau torch/model tidak tersedia; 'lama_fp32' = file FP32 lokal eksperimental; 'migan_512' dan 'aotgan_512' = model ringan opsional yang diunduh saat dibutuhkan."
    },
    "clean_mode": {
        "attr": "clean_mode", "type": "str", "default": "lama",
        "options": ["lama", "off"],
        "desc": "How original text is erased before drawing the translation.",
        "effect": "'lama' = AI Inpaint with the selected inpaint model (OpenCV fallback if the model is unavailable); 'off' = keep the original text and only overlay the translation."
    },
    "mask_dilate": {
        "attr": "mask_dilate", "type": "int", "default": 3,
        "min": 0, "max": 4,
        "desc": "Extra text-mask dilation and outline guard for AI Inpaint.",
        "effect": "Effective range is 0-4: the guard is capped at 4 and the final dilation at 2, so higher values cannot erase more."
    },
    "mask_feather": {
        "attr": "mask_feather", "type": "float", "default": 2.0,
        "min": 0.0, "max": 2.0,
        "desc": "Gaussian feather radius for the final inpainting mask edge.",
        "effect": "Effective range is 0-2 px; the value is clipped to the balloon interior so it cannot soften the outline."
    },
    "letter_mask_diff": {
        "attr": "letter_mask_diff", "type": "int", "default": 22,
        "min": 5, "max": 60,
        "desc": "Contrast threshold for the light-bubble lettering detector.",
        "effect": "Lower = more faint grey glyph strokes are detected as letters, so the mask covers more of the original text edge (cleaner), but risks masking faint art/tones. Default 28 upstream; 22 is a bit more sensitive for cleaner text."
    },
    "inpaint_cache": {
        "attr": "inpaint_cache", "type": "bool", "default": True,
        "desc": "Cache cleaned pages on disk to skip repeated LaMa inference.",
        "effect": "Disable to force a fresh inpaint after editing mask settings by hand."
    },
    "inpaint_debug_masks": {
        "attr": "inpaint_debug_masks", "type": "bool", "default": False,
        "desc": "Save bubble/text/protected/final mask images for AI Inpaint.",
        "effect": "Writes diagnostic images to data/cache/debug_masks. Useful for checking that the bubble outline is protected."
    },
    "dark_text_detect": {
        "attr": "dark_text_detect", "type": "bool", "default": True,
        "desc": "Extra inverted pass to catch white-on-black narration boxes.",
        "effect": "Disable to save one detector pass per page at the cost of missed black caption strips."
    },
    "parallel_workers": {
        "attr": "parallel_workers", "type": "int", "default": 4,
        "min": 1, "max": 8,
        "desc": "How many mosaic requests are translated at the same time.",
        "effect": "Chisa-parity default is 4. Raise only if your API tier allows it."
    },
    "batch_chunk_pages": {
        "attr": "batch_chunk_pages", "type": "int", "default": 50,
        "min": 0, "max": 500,
        "desc": "Halaman per gelombang auto-chunk (0 = matikan auto-chunk).",
        "effect": (
            "Batch besar dipecah menjadi beberapa gelombang: deteksi -> "
            "terjemah -> render -> tulis, lalu memori gelombang dilepas. "
            "500 halaman jadi aman di RAM kecil. Kualitas, cache, dan skip "
            "'sudah diterjemahkan' tidak berubah. Nilai 0 memproses semua "
            "halaman sekaligus seperti perilaku lama."
        )
    },
    "webtoon_split": {
        "attr": "webtoon_split", "type": "bool", "default": True,
        "desc": "Pecah strip webtoon/manhwa vertikal menjadi beberapa segmen.",
        "effect": (
            "Halaman yang sangat tinggi (rasio tinggi/lebar >= 2.5) dipotong "
            "pada celah kosong antar panel, diterjemahkan per segmen, lalu "
            "digabung kembali dengan dimensi asli. Tanpa ini, teks pada strip "
            "panjang terlalu kecil untuk dideteksi model."
        )
    },
    "webtoon_segment_height": {
        "attr": "webtoon_segment_height", "type": "int", "default": 1600,
        "min": 600, "max": 4000,
        "desc": "Tinggi target satu segmen webtoon (piksel).",
        "effect": (
            "Potongan ditempelkan ke celah kosong terdekat, jadi tinggi "
            "sebenarnya bisa sedikit berbeda. 1600 px cocok untuk strip "
            "lebar ~720 px; turunkan bila teks tetap kecil, naikkan bila "
            "ingin lebih sedikit segmen."
        )
    },
    "max_mosaik_dim": {
        "attr": "max_mosaik_dim", "type": "int", "default": 3072,
        "min": 512, "max": 6000,
        "desc": "Longest side (px) of the combined mosaic sent to the AI.",
        "effect": "3072 keeps small kana/hanzi strokes readable; 2048 (Chisa default) blurs them. Higher = fewer OCR mistakes but more tokens per request."
    },
    "lama_min_font": {
        "attr": "lama_min_font", "type": "int", "default": 14,
        "min": 6, "max": 48,
        "desc": "Minimum translated text size (px) for every cleanup mode.",
        "effect": "Prevents long translations from shrinking to unreadable 6-8 px text in any mode. Raises the floor only, so short text can still be larger; capped so a tiny bubble never gets a font bigger than it can physically hold."
    },
    "placement_min_font": {
        "attr": "placement_min_font", "type": "int", "default": -1,
        "min": -1, "max": 48,
        "desc": "Minimum translated text size (px) for narrow boxes widened by PlacementBox.",
        "effect": "-1 = auto: follows FONT MINIMAL (lama_min_font - 6, so 14 -> 8 and 18 -> 12). A value >= 0 pins its own floor, e.g. 8 for very small JP lettering columns. Only applies to narrow vertical boxes that PlacementBox widens."
    },
    "text_placement": {
        "attr": "text_placement", "type": "str", "default": "balloon",
        "options": ["balloon", "original"],
        "desc": "How the translated text box is sized inside a balloon.",
        "effect": "'balloon' = fill the balloon's real width/height (text follows the balloon, no narrow column); 'original' = size from the detected lettering box (may clip long text)."
    },
    "widen_narrow_box": {
        "attr": "widen_narrow_box", "type": "bool", "default": True,
        "desc": "Auto-handle tall narrow boxes: short words vertically, others widened.",
        "effect": "When ON, a short single word (4-6 ASCII chars) in a genuinely narrow balloon (width <= max, height/width > 2) is rendered as a centred vertical column inside the bubble. Longer text stays horizontal and much taller-than-wide boxes are widened so it does not collapse into a 1-letter-per-line stack. When OFF, boxes are left as-is."
    },
    "widen_narrow_max_width": {
        "attr": "widen_narrow_max_width", "type": "int", "default": 120,
        "min": 40, "max": 400,
        "desc": "Max absolute box width (px) for narrow-box vertical/widen handling.",
        "effect": "Only boxes that are BOTH much taller than wide AND at most this many px wide get handled (short words stacked vertically, longer text box widened). A 245x557 box (ratio 2.27) is excluded because 245px is already wide enough. Lower = fewer boxes handled."
    },
    "larang_potong_per_huruf": {
        "attr": "larang_potong_per_huruf", "type": "bool", "default": False,
        "desc": "Do not split long words into single-letter vertical columns.",
        "effect": "When ON, an over-long word in a narrow bubble is allowed to overflow horizontally (readable) instead of being hyphen-split into 1-letter lines ('H-1-2-3'). Prevents unreadable vertical stacks; text may poke slightly outside the balloon."
    },
    "faktor_meluber_teks": {
        "attr": "faktor_meluber_teks", "type": "float", "default": 1.5,
        "min": 1.0, "max": 3.0, "step": 0.1,
        "desc": "How far over-long words may overflow the bubble horizontally.",
        "effect": "1.0 = never overflow (word is shrunk to fit); >1.0 = allow the wrapped line to use up to this many times the bubble width, so long Indonesian words stay readable instead of becoming single-letter columns."
    },
    "free_text_color_mode": {
        "attr": "free_text_color_mode", "type": "str", "default": "auto",
        "options": ["auto", "manual"],
        "desc": "Color mode for translated FREE text (narration outside balloons).",
        "effect": "'auto' = pick a readable color from the cleaned background; 'manual' = use the colors set below."
    },
    "free_text_color": {
        "attr": "free_text_color", "type": "str", "default": "000000",
        "desc": "Text color (hex RRGGBB) for FREE text when free text mode is 'manual'.",
        "effect": "Only used when 'manual'."
    },
    "free_stroke_color": {
        "attr": "free_stroke_color", "type": "str", "default": "FFFFFF",
        "desc": "Outline/stroke color (hex RRGGBB) for FREE text when free text mode is 'manual'.",
        "effect": "Only used when 'manual'."
    },
}


# ==========================================
# ✦ APP CONFIG DATACLASS ✦
# ==========================================
@dataclass
class AppConfig:
    """Holds all mutable application state. Single source of truth."""

    llm_provider: str = "gemini"
    target_language: str = ""
    source_language: str = "English"
    prompt_style: str = "adult"

    gemini_api_key: APIKey = ""
    api_key_pools: Dict[str, list[str]] = field(default_factory=dict)
    openai_api_key: APIKey = ""
    openrouter_api_key: APIKey = ""
    zen_api_key: APIKey = ""
    opencodego_api_key: APIKey = ""
    tokenlab_api_key: APIKey = ""
    custom_api_key: APIKey = ""

    model_gemini: str = "gemini-3.1-flash-lite"
    model_openai: str = "gpt-5.4-mini"
    model_openrouter: str = "qwen/qwen2.5-vl-72b-instruct:free"
    model_zen: str = "minimax-m3-free"
    model_opencodego: str = "mimo-v2.5"
    model_tokenlab: str = "Gemma-4-31B-IT"
    model_custom: str = "gpt-5.4-mini"

    custom_base_url: str = ""

    # --- Batching & Rate Limiting ---
    max_bubbles_per_request: int = 10
    min_request_delay: float = 4.5

    max_tinggi_mosaik: int = 6000
    max_mosaik_dim: int = 3072
    pad_x_ratio: float = 0.40
    pad_y_ratio: float = 0.25
    min_pad: int = 35
    skala_potongan_mosaik: float = 2.0
    overlap_batas_crop: float = 0.35
    # Crop diambil dari kotak TEKS (hints), bukan kotak balon. Balon yang
    # bertumpuk selalu menyeret teks tetangga ke dalam crop; kotak teks tidak.
    crop_dari_teks: bool = True

    mask_area_luar_box: bool = True
    mask_margin: int = 18

    # --- Model selection ---
    bubble_detector: str = "rtdetr_v2"
    detector_device: str = "auto"
    detect_conf: float = 0.25
    detect_iou: float = 0.5
    bubble_mask_source: str = "hybrid"
    # Diffusion of the model-free flood mask before it is used as the balloon
    # boundary.  ``build_inpaint_masks`` erodes this mask by a small guard, so a
    # little dilation keeps lettering near the rim inside the erase area without
    # reaching the ink outline.  4 px was the best visual setting in testing.
    flood_mask_dilate: int = 4
    inpaint_model: str = "lama_manga_torch"

    # --- Text removal (Chisa-parity LaMa inpaint) ---
    clean_mode: str = "lama"
    mask_dilate: int = 3
    mask_feather: float = 2.0
    letter_mask_diff: int = 22
    inpaint_cache: bool = True
    inpaint_debug_masks: bool = False
    dark_text_detect: bool = True
    lama_min_font: int = 14
    # -1 = auto: follows lama_min_font (normal - 6, so 14 -> 8).  >=0 = fixed.
    placement_min_font: int = -1
    text_placement: str = "balloon"
    widen_narrow_box: bool = True
    widen_narrow_max_width: int = 120
    larang_potong_per_huruf: bool = False
    faktor_meluber_teks: float = 1.5
    free_text_color_mode: str = "auto"
    free_text_color: str = "000000"
    free_stroke_color: str = "FFFFFF"

    # --- Parallel translation (multi-chunk workers) ---
    parallel_workers: int = 4

    # --- Auto-chunk & webtoon strip handling ---
    batch_chunk_pages: int = 50
    webtoon_split: bool = True
    webtoon_segment_height: int = 1600

    jarak_antar_potongan: int = 10

    filter_sfx_aktif: bool = True
    filter_sfx_mode: str = "ringan"
    simpan_debug_filter_sfx: bool = True

    manual_translation_override: Dict[str, str] = field(default_factory=dict)
    cancel_translation: bool = False
    last_opened_dir: str = ""
    export_format: str = "pdf"
    output_image_format: str = "png"
    output_webp_quality: int = 90
    custom_font_path: str = ""

    # --- English -> Indonesian OCR/translation robustness ---
    retry_untranslated: bool = True
    max_bubble_retries: int = 2
    retry_skipped_bubbles: bool = True
    max_skip_retries_per_page: int = 4
    translate_cache: bool = True
    detect_cache: bool = True

    def get_provider_config(self, provider_name: str = "") -> Tuple[APIKey, str]:
        provider = (provider_name or self.llm_provider).lower()
        meta = PROVIDER_REGISTRY.get(provider)
        if meta is None:
            return "", ""
        key_attr = meta.env_key.lower()
        model_attr = meta.model_env_key.lower()
        api_key = getattr(self, key_attr, "")
        model_name = getattr(self, model_attr, meta.default_model)
        return api_key, model_name

    def set_provider_api_key(self, provider_name: str, value: str):
        meta = PROVIDER_REGISTRY.get(provider_name.lower())
        if meta:
            setattr(self, meta.env_key.lower(), value)

    def set_provider_model(self, provider_name: str, value: str):
        meta = PROVIDER_REGISTRY.get(provider_name.lower())
        if meta:
            setattr(self, meta.model_env_key.lower(), value)


_SETTINGS_FIELDS = [
    "llm_provider", "target_language", "source_language", "prompt_style",
    "api_key_pools",
    "gemini_api_key", "model_gemini",
    "openai_api_key", "model_openai",
    "openrouter_api_key", "model_openrouter",
    "zen_api_key", "model_zen",
    "opencodego_api_key", "model_opencodego",
    "tokenlab_api_key", "model_tokenlab",
    "custom_api_key", "custom_base_url", "model_custom",
    "min_request_delay", "max_bubbles_per_request", "last_opened_dir",
    "pad_x_ratio", "pad_y_ratio", "min_pad", "skala_potongan_mosaik",
    "crop_dari_teks",
    "filter_sfx_mode", "filter_sfx_aktif",
    "export_format", "output_image_format", "output_webp_quality", "custom_font_path",
    "retry_untranslated", "max_bubble_retries",
    "retry_skipped_bubbles", "max_skip_retries_per_page",
    "translate_cache",
    "detect_cache",
    "bubble_detector", "detector_device", "detect_conf", "detect_iou", "bubble_mask_source", "flood_mask_dilate", "inpaint_model",
    "clean_mode", "mask_dilate", "mask_feather", "letter_mask_diff", "inpaint_cache",
    "inpaint_debug_masks", "dark_text_detect",
    "simpan_debug_filter_sfx",
    "parallel_workers",
    "batch_chunk_pages",
    "webtoon_split",
    "webtoon_segment_height",
    "max_mosaik_dim",
    "lama_min_font",
    "placement_min_font",
    "text_placement",
    "widen_narrow_box",
    "widen_narrow_max_width",
    "larang_potong_per_huruf", "faktor_meluber_teks",
    "free_text_color_mode", "free_text_color", "free_stroke_color",
]

# Fields that must NOT participate in the reset baseline: they are automatic
# UI state (last opened folder) and resetting them would be surprising.
BASELINE_EXCLUDE_FIELDS = {"last_opened_dir"}


class ConfigManager:
    """Thread-safe centralized configuration manager."""

    def __init__(self):
        self._lock = threading.Lock()
        self._config = AppConfig()
        self._data_dir: str = ""
        self._settings_file: str = ""

        self._resolve_data_dir()
        self._load_from_env()
        self._load_settings()
        # Make sure a reset baseline always exists. On first launch it is
        # captured from the current (fresh) settings, so "Reset ke Default"
        # restores exactly what was active when the app was first run.
        self._ensure_baseline()

    @property
    def config(self) -> AppConfig:
        return self._config

    @property
    def data_dir(self) -> str:
        return self._data_dir

    @property
    def settings_file(self) -> str:
        return self._settings_file

    def _resolve_data_dir(self):
        local_data_dir = os.path.join(ROOT_DIR, "data")
        local_settings_file = os.path.join(local_data_dir, "settings.json")

        appdata_dir = os.path.join(
            os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "keryx"
        )
        appdata_settings_file = os.path.join(appdata_dir, "settings.json")

        in_program_files = "program files" in ROOT_DIR.lower()

        if os.path.exists(appdata_settings_file) or in_program_files:
            self._data_dir = appdata_dir
            self._settings_file = appdata_settings_file
        else:
            is_writable = True
            try:
                os.makedirs(local_data_dir, exist_ok=True)
                test_file = os.path.join(local_data_dir, ".write_test")
                with open(test_file, "w") as f:
                    f.write("test")
                os.remove(test_file)
            except Exception:
                is_writable = False

            if is_writable:
                self._data_dir = local_data_dir
                self._settings_file = local_settings_file
            else:
                self._data_dir = appdata_dir
                self._settings_file = appdata_settings_file

        os.makedirs(self._data_dir, exist_ok=True)

    def _load_from_env(self):
        c = self._config
        c.llm_provider = os.getenv("LLM_PROVIDER", "gemini").lower()
        c.target_language = os.getenv("TARGET_LANGUAGE", "")

        for meta in PROVIDER_REGISTRY.values():
            env_val = os.getenv(meta.env_key, "")
            if env_val:
                setattr(c, meta.env_key.lower(), env_val)
            model_val = os.getenv(meta.model_env_key, "")
            if model_val:
                setattr(c, meta.model_env_key.lower(), model_val)

        c.custom_base_url = os.getenv("CUSTOM_BASE_URL", "")

    def _normalize_values(self):
        """Clamp retired/out-of-range values so the GUI and code agree."""
        c = self._config
        try:
            c.mask_dilate = max(0, min(4, int(c.mask_dilate)))
            c.mask_feather = max(0.0, min(2.0, float(c.mask_feather)))
        except (TypeError, ValueError):
            pass
        # Only two cleanup modes exist: AI Inpaint ("lama") and "off".
        # Anything else (old settings) resolves to AI Inpaint.
        try:
            mode = str(c.clean_mode or "").strip().lower()
            c.clean_mode = "off" if mode in ("off", "none") else "lama"
        except (TypeError, ValueError):
            c.clean_mode = "lama"

        # Batch/chunk settings are user-editable strings in older settings
        # files; clamp them so the batch planner never gets a bad value.
        try:
            c.batch_chunk_pages = max(0, min(500, int(c.batch_chunk_pages)))
        except (TypeError, ValueError):
            c.batch_chunk_pages = 50
        try:
            c.webtoon_segment_height = max(600, min(4000, int(c.webtoon_segment_height)))
        except (TypeError, ValueError):
            c.webtoon_segment_height = 1600
        if isinstance(c.webtoon_split, str):
            c.webtoon_split = c.webtoon_split.strip().lower() not in (
                "", "0", "false", "no", "off"
            )
        else:
            c.webtoon_split = bool(c.webtoon_split)

    def _load_settings(self):
        with self._lock:
            if not os.path.exists(self._settings_file):
                return
            try:
                with open(self._settings_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                c = self._config
                for key in _SETTINGS_FIELDS:
                    if key in data:
                        setattr(c, key, data[key])

                self._normalize_values()

                for meta in PROVIDER_REGISTRY.values():
                    val = getattr(c, meta.env_key.lower(), "")
                    if val:
                        os.environ[meta.env_key] = val
                if c.custom_base_url:
                    os.environ["CUSTOM_BASE_URL"] = c.custom_base_url

            except Exception as e:
                print(f"[!] Error loading settings: {e}")

    def save_settings(self) -> bool:
        with self._lock:
            data = {}
            c = self._config
            for key in _SETTINGS_FIELDS:
                data[key] = getattr(c, key, "")
            try:
                tmp_file = self._settings_file + ".tmp"
                with open(tmp_file, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=4)
                os.replace(tmp_file, self._settings_file)
                return True
            except Exception as e:
                print(f"[!] Error saving settings: {e}")
                return False

    # ==========================================
    # ✦ RESET BASELINE (default snapshot) ✦
    # ==========================================
    def _baseline_file(self) -> str:
        """Path of the JSON file holding the user-chosen default settings."""
        return os.path.join(self._data_dir, "settings.baseline.json")

    def _baseline_fields(self):
        return [k for k in _SETTINGS_FIELDS if k not in BASELINE_EXCLUDE_FIELDS]

    def save_current_as_default(self) -> bool:
        """Snapshot the current settings as the reset baseline.

        This is the "Simpan sebagai Default" action: whatever is active right
        now becomes the reference that "Reset ke Default" restores later.
        """
        with self._lock:
            data = {}
            c = self._config
            for key in self._baseline_fields():
                data[key] = getattr(c, key, "")
        try:
            tmp_file = self._baseline_file() + ".tmp"
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            os.replace(tmp_file, self._baseline_file())
            return True
        except Exception as e:
            print(f"[!] Error saving settings baseline: {e}")
            return False

    def reset_to_default(self) -> bool:
        """Restore every setting from the saved baseline and persist it.

        If no baseline exists yet, the current settings are captured first and
        then restored, so a first-time reset is always a no-op that succeeds.
        """
        baseline = self._baseline_file()
        if not os.path.exists(baseline):
            if not self.save_current_as_default():
                return False
        try:
            with open(baseline, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[!] Error loading settings baseline: {e}")
            return False

        with self._lock:
            c = self._config
            for key in _SETTINGS_FIELDS:
                if key in data:
                    setattr(c, key, data[key])
            self._normalize_values()

        # Persist outside the lock: threading.Lock is not reentrant and
        # save_settings() takes the same lock again.
        return self.save_settings()

    def _ensure_baseline(self):
        """Create the baseline file from the current settings on first run."""
        if not os.path.exists(self._baseline_file()):
            try:
                self.save_current_as_default()
            except Exception:
                pass

    def load_local_profile(self) -> bool:
        profile_path = os.path.join(os.getcwd(), "keryx_profile.json")
        if not os.path.exists(profile_path):
            return False
        try:
            with open(profile_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            c = self._config
            for key, val in data.items():
                if key in TWEAKABLE_PARAMS:
                    attr = TWEAKABLE_PARAMS[key]["attr"]
                    setattr(c, attr, val)
            return True
        except Exception as e:
            print(f"[!] Error loading local profile: {e}")
            return False

    def save_local_profile(self) -> bool:
        profile_path = os.path.join(os.getcwd(), "keryx_profile.json")
        data = {}
        c = self._config
        for key, meta in TWEAKABLE_PARAMS.items():
            data[key] = getattr(c, meta["attr"], meta["default"])
        try:
            tmp_path = profile_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            os.replace(tmp_path, profile_path)
            return True
        except Exception as e:
            print(f"[!] Error saving local profile: {e}")
            return False

    @staticmethod
    def save_to_env(env_path: str, key: str, value: str):
        existing_lines = []
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as f:
                existing_lines = f.readlines()

        key_found = False
        new_lines = []
        for line in existing_lines:
            if line.strip().startswith(f"{key}="):
                new_lines.append(f"{key}={value}\n")
                key_found = True
            else:
                new_lines.append(line)
        if not key_found:
            new_lines.append(f"{key}={value}\n")

        with open(env_path, "w", encoding="utf-8") as f:
            f.writelines(new_lines)

    @staticmethod
    def env_has_key(env_path: str, key: str) -> bool:
        if not os.path.exists(env_path):
            return False
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith(f"{key}="):
                    return True
        return False


config_manager = ConfigManager()


class _ConfigProxy:
    """
    A module-level proxy that redirects attribute access to the AppConfig instance.
    Provides backwards compatibility with the old `config.ATTR_NAME` pattern.
    """

    _MODULE_ATTRS = (
        "ROOT_DIR", "ASSETS_DIR", "CORE_DIR", "MODEL_YOLO",
        "REQUEST_TIMEOUT", "SUPPORTED_IMAGE_EXTENSIONS", "LANG_CODES",
        "LANGUAGE_CHOICES", "PROVIDER_REGISTRY", "TWEAKABLE_PARAMS",
    )

    ROOT_DIR = ROOT_DIR
    ASSETS_DIR = ASSETS_DIR
    CORE_DIR = CORE_DIR
    MODEL_YOLO = MODEL_YOLO
    DEFAULT_FONT_MANGA = DEFAULT_FONT_MANGA
    REQUEST_TIMEOUT = REQUEST_TIMEOUT
    SUPPORTED_IMAGE_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS
    LANG_CODES = LANG_CODES
    LANGUAGE_CHOICES = LANGUAGE_CHOICES
    PROMPT_STYLE_CHOICES = PROMPT_STYLE_CHOICES
    PROVIDER_REGISTRY = PROVIDER_REGISTRY
    TWEAKABLE_PARAMS = TWEAKABLE_PARAMS
    config_manager = config_manager

    _UPPER_TO_LOWER = {
        "MAX_BUBBLES_PER_REQUEST": "max_bubbles_per_request",
        "MIN_REQUEST_DELAY": "min_request_delay",
        "LLM_PROVIDER": "llm_provider",
        "TARGET_LANGUAGE": "target_language",
        "SOURCE_LANGUAGE": "source_language",
        "PROMPT_STYLE": "prompt_style",
        "GEMINI_API_KEY": "gemini_api_key",
        "MODEL_GEMINI": "model_gemini",
        "OPENAI_API_KEY": "openai_api_key",
        "MODEL_OPENAI": "model_openai",
        "OPENROUTER_API_KEY": "openrouter_api_key",
        "MODEL_OPENROUTER": "model_openrouter",
        "ZEN_API_KEY": "zen_api_key",
        "MODEL_ZEN": "model_zen",
        "OPENCODEGO_API_KEY": "opencodego_api_key",
        "MODEL_OPENCODEGO": "model_opencodego",
        "TOKENLAB_API_KEY": "tokenlab_api_key",
        "MODEL_TOKENLAB": "model_tokenlab",
        "CUSTOM_API_KEY": "custom_api_key",
        "CUSTOM_BASE_URL": "custom_base_url",
        "MODEL_CUSTOM": "model_custom",
        "MAX_TINGGI_MOSAIK": "max_tinggi_mosaik",
        "MAX_MOSAIK_DIM": "max_mosaik_dim",
        "PAD_X_RATIO": "pad_x_ratio",
        "PAD_Y_RATIO": "pad_y_ratio",
        "MIN_PAD": "min_pad",
        "SKALA_POTONGAN_MOSAIK": "skala_potongan_mosaik",
        "OVERLAP_BATAS_CROP": "overlap_batas_crop",
        "CROP_DARI_TEKS": "crop_dari_teks",
        "MASK_AREA_LUAR_BOX": "mask_area_luar_box",
        "MASK_MARGIN": "mask_margin",
        "BUBBLE_DETECTOR": "bubble_detector",
        "DETECTOR_DEVICE": "detector_device",
        "DETECT_CONF": "detect_conf",
        "DETECT_IOU": "detect_iou",
        "BUBBLE_MASK_SOURCE": "bubble_mask_source",
        "FLOOD_MASK_DILATE": "flood_mask_dilate",
        "DETECT_CACHE": "detect_cache",
        "INPAINT_MODEL": "inpaint_model",
        "CLEAN_MODE": "clean_mode",
        "MASK_DILATE": "mask_dilate",
        "MASK_FEATHER": "mask_feather",
        "LETTER_MASK_DIFF": "letter_mask_diff",
        "INPAINT_CACHE": "inpaint_cache",
        "INPAINT_DEBUG_MASKS": "inpaint_debug_masks",
        "DARK_TEXT_DETECT": "dark_text_detect",
        "PARALLEL_WORKERS": "parallel_workers",
        "BATCH_CHUNK_PAGES": "batch_chunk_pages",
        "WEBTOON_SPLIT": "webtoon_split",
        "WEBTOON_SEGMENT_HEIGHT": "webtoon_segment_height",
        "LAMA_MIN_FONT": "lama_min_font",
        "PLACEMENT_MIN_FONT": "placement_min_font",
        "TEXT_PLACEMENT": "text_placement",
        "WIDEN_NARROW_BOX": "widen_narrow_box",
        "WIDEN_NARROW_MAX_WIDTH": "widen_narrow_max_width",
        "LARANG_POTONG_PER_HURUF": "larang_potong_per_huruf",
        "FAKTOR_MELUBER_TEKS": "faktor_meluber_teks",
        "FREE_TEXT_COLOR_MODE": "free_text_color_mode",
        "FREE_TEXT_COLOR": "free_text_color",
        "FREE_STROKE_COLOR": "free_stroke_color",
        "JARAK_ANTAR_POTONGAN": "jarak_antar_potongan",
        "FILTER_SFX_AKTIF": "filter_sfx_aktif",
        "FILTER_SFX_MODE": "filter_sfx_mode",
        "SIMPAN_DEBUG_FILTER_SFX": "simpan_debug_filter_sfx",
        "MANUAL_TRANSLATION_OVERRIDE": "manual_translation_override",
        "CANCEL_TRANSLATION": "cancel_translation",
        "EXPORT_FORMAT": "export_format",
        "OUTPUT_IMAGE_FORMAT": "output_image_format",
        "OUTPUT_WEBP_QUALITY": "output_webp_quality",
        "RETRY_UNTRANSLATED": "retry_untranslated",
        "MAX_BUBBLE_RETRIES": "max_bubble_retries",
        "RETRY_SKIPPED_BUBBLES": "retry_skipped_bubbles",
        "MAX_SKIP_RETRIES_PER_PAGE": "max_skip_retries_per_page",
        "TRANSLATE_CACHE": "translate_cache",
        "DETECT_CACHE": "detect_cache",
        "DATA_DIR": None,
        "SETTINGS_FILE": None,
    }

    def __getattr__(self, name: str) -> Any:
        if name == "FONT_MANGA":
            cfg_path = getattr(config_manager.config, "custom_font_path", "")
            if cfg_path and os.path.isfile(cfg_path):
                return cfg_path
            return DEFAULT_FONT_MANGA

        if name in self._UPPER_TO_LOWER:
            lower = self._UPPER_TO_LOWER[name]
            if lower is None:
                if name == "DATA_DIR":
                    return config_manager.data_dir
                if name == "SETTINGS_FILE":
                    return config_manager.settings_file
            return getattr(config_manager.config, lower)

        try:
            return getattr(config_manager.config, name)
        except AttributeError:
            pass

        raise AttributeError(f"module 'keryx.core.config' has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any):
        if name.startswith("_") or name == "config_manager" or name in self._MODULE_ATTRS:
            super().__setattr__(name, value)
            return
        lower = self._UPPER_TO_LOWER.get(name)
        if lower:
            setattr(config_manager.config, lower, value)
            return
        if hasattr(config_manager.config, name):
            setattr(config_manager.config, name, value)
            return
        super().__setattr__(name, value)

    def get_provider_config(self, provider_name: str = ""):
        return config_manager.config.get_provider_config(provider_name)

    def save_settings(self):
        return config_manager.save_settings()

    def load_settings(self):
        return config_manager._load_settings()

    def save_local_profile(self):
        return config_manager.save_local_profile()

    def load_local_profile(self):
        return config_manager.load_local_profile()


_proxy = _ConfigProxy()
_proxy.__name__ = __name__
_proxy.__package__ = __package__
_proxy.__file__ = __file__
_proxy.__spec__ = globals().get("__spec__")
_proxy.__loader__ = globals().get("__loader__")
_proxy.__path__ = globals().get("__path__", [])
sys.modules[__name__] = _proxy
