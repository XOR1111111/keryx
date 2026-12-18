"""
keryx/core/services/inpaint_service.py
✦ LaMa Inpainting Service — Chisa-parity text removal ✦

Ported from Chisa Translate's ``MangaInpaintingService`` (v3.0.3).
The pipeline is intentionally identical so the visual result matches:

  1. Group mask pixels into clusters (48px grid, 8-neighbour BFS).
  2. For each cluster crop a region with context padding (max(48, size/4)).
  3. Pad the crop up to a multiple of 32 (min 64) and fill the padding with
     the crop's corner colour instead of black.
  4. Feed image (1,3,H,W, RGB/255) + mask (1,1,H,W, 0/1) to LaMa ONNX.
  5. Auto-detect whether the model output is 0-1 or 0-255.
  6. Alpha-blend the prediction back using ``mask_alpha / 180`` as weight, so
     only feathered mask pixels are touched and the seam stays invisible.

Inference device is chosen automatically: CUDA when the installed
onnxruntime-gpu build can actually run on the machine (driver, CUDA/cuDNN
libraries and GPU compute capability), otherwise CPU. ``LAMA_DEVICE=cpu`` or
``LAMA_DEVICE=cuda`` forces one device; ``LAMA_THREADS`` overrides the CPU
thread count. The session is created lazily so importing this module costs
nothing.
"""
import os
import threading
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

import keryx.core.config as config
from keryx.core.inpaint_models import (
    download_inpaint_model,
    inpaint_spec,
    resolve_inpaint_path,
)

# ==========================================
# ✦ MODEL LOCATION / DOWNLOAD ✦
# ==========================================
MODEL_FILENAME = "lama_manga.onnx"
MODEL_URL = (
    "https://huggingface.co/CyberTimon/RapidRAW-Models/resolve/main/lama_fp16.onnx"
)
MODEL_SIZE_HINT = "≈107 MB"

# Grid used by Chisa to cluster mask pixels.
_CLUSTER_GRID = 48
# Mask alpha above this counts as "needs inpainting".
_ALPHA_FLOOR = 20
# Blend weight saturates at this alpha (soft edge).
_BLEND_ALPHA = 180.0

# Device selection: "auto" (CUDA when usable, else CPU), "cpu", or "cuda".
_DEVICE_ENV = "LAMA_DEVICE"
_THREADS_ENV = "LAMA_THREADS"

# Conservative CUDA EP settings for small VRAM cards (e.g. GT 1030 2 GB):
# no exhaustive cuDNN search, no unbounded arena growth, one stream.
_CUDA_PROVIDER_OPTIONS = {
    "arena_extend_strategy": "kSameAsRequested",
    "cudnn_conv_algo_search": "HEURISTIC",
    "do_copy_in_default_stream": "1",
}


def _requested_device() -> str:
    return (os.environ.get(_DEVICE_ENV, "auto") or "auto").strip().lower()


def _cpu_threads() -> int:
    """Threads for CPU inference (4 was fastest on the i7-2600 benchmark)."""
    raw = os.environ.get(_THREADS_ENV, "").strip()
    if raw:
        try:
            return max(1, min(64, int(raw)))
        except ValueError:
            pass
    return max(1, min(4, os.cpu_count() or 1))


def default_model_path(model_id: Optional[str] = None) -> str:
    """Return the local path for an inpaint model.

    ``LAMA_MODEL_PATH`` remains a backwards-compatible override for the
    original LaMa model.  Other models are resolved by the registry.
    """
    model_id = (
        model_id
        or getattr(config, "INPAINT_MODEL", "lama_manga_torch")
        or "lama_manga_torch"
    ).lower()
    if model_id == "lama_manga":
        env_path = os.environ.get("LAMA_MODEL_PATH", "").strip()
        if env_path:
            return env_path
    return resolve_inpaint_path(model_id)


def download_model(dest: Optional[str] = None, force: bool = False) -> str:
    """Download the default/current inpainting model once."""
    model_id = getattr(config, "INPAINT_MODEL", "lama_manga_torch") or "lama_manga_torch"
    if model_id == "lama_fp32":
        path = default_model_path(model_id)
        if os.path.isfile(path):
            return path
        raise FileNotFoundError(
            "LaMa FP32 is a local experimental model; place lama_fp32b.onnx in data/models."
        )

    print(f"[Inpaint] Downloading {model_id} ({inpaint_spec(model_id).size_hint})...")
    path = download_inpaint_model(model_id, progress=_console_progress, force=force)
    if dest and os.path.abspath(path) != os.path.abspath(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        import shutil
        shutil.copy2(path, dest)
        return dest
    print(f"[Inpaint] Model ready: {path}")
    return path


def _console_progress(done: int, total: int):
    if total:
        pct = done * 100.0 / total
        print(f"\r[Inpaint] {pct:5.1f}%  {done / 1048576:6.1f} MB", end="")
    else:
        print(f"\r[Inpaint] {done / 1048576:6.1f} MB", end="")


# ==========================================
# ✦ MASK CLUSTERING (Chisa: GetMaskClusters) ✦
# ==========================================
def mask_clusters(mask: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Split a mask into tight bounding boxes of connected mask regions.

    Returns a list of ``(x1, y1, x2, y2)`` with exclusive right/bottom edges,
    matching SkiaSharp's ``SKRectI`` semantics used by Chisa.
    """
    if mask is None or mask.size == 0:
        return []

    if mask.ndim == 3:
        mask = mask[:, :, 0]

    height, width = mask.shape[:2]
    if width <= 0 or height <= 0:
        return []

    grid = _CLUSTER_GRID
    cols = (width + grid - 1) // grid
    rows = (height + grid - 1) // grid

    occupied = np.zeros((rows, cols), dtype=bool)
    for gy in range(rows):
        y0 = gy * grid
        y1 = min(height, y0 + grid)
        for gx in range(cols):
            x0 = gx * grid
            x1 = min(width, x0 + grid)
            # Chisa samples every 2nd pixel per axis (fast occupancy test).
            block = mask[y0:y1:2, x0:x1:2]
            occupied[gy, gx] = bool((block > _ALPHA_FLOOR).any())

    visited = np.zeros((rows, cols), dtype=bool)
    boxes: List[Tuple[int, int, int, int]] = []

    for gy in range(rows):
        for gx in range(cols):
            if not occupied[gy, gx] or visited[gy, gx]:
                continue

            # Flood fill the 8-connected cell cluster.
            stack = [(gx, gy)]
            visited[gy, gx] = True
            cells = []
            min_gx = max_gx = gx
            min_gy = max_gy = gy

            while stack:
                cx, cy = stack.pop()
                cells.append((cx, cy))
                min_gx = min(min_gx, cx)
                max_gx = max(max_gx, cx)
                min_gy = min(min_gy, cy)
                max_gy = max(max_gy, cy)

                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        nx, ny = cx + dx, cy + dy
                        if 0 <= nx < cols and 0 <= ny < rows:
                            if occupied[ny, nx] and not visited[ny, nx]:
                                visited[ny, nx] = True
                                stack.append((nx, ny))

            # Tighten the cluster box to real mask pixels.
            rx1 = min_gx * grid
            ry1 = min_gy * grid
            rx2 = min(width, (max_gx + 1) * grid)
            ry2 = min(height, (max_gy + 1) * grid)

            roi = mask[ry1:ry2, rx1:rx2]
            ys, xs = np.nonzero(roi > _ALPHA_FLOOR)
            if xs.size == 0:
                continue

            boxes.append(
                (
                    int(rx1 + xs.min()),
                    int(ry1 + ys.min()),
                    int(rx1 + xs.max() + 1),
                    int(ry1 + ys.max() + 1),
                )
            )

    if not boxes:
        ys, xs = np.nonzero(mask > _ALPHA_FLOOR)
        if xs.size:
            boxes.append(
                (int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1))
            )
    return boxes


# ==========================================
# ✦ LAMA SESSION ✦
# ==========================================
class LamaInpainter:
    """Singleton wrapper around the LaMa ONNX session."""

    _instances: dict = {}
    _instance_lock = threading.Lock()

    def __init__(self, model_path: Optional[str] = None, model_id: str = "lama_manga"):
        self._model_path = model_path
        self.model_id = model_id
        self._session = None
        self._input_names: List[str] = []
        self._provider_name = "unloaded"
        self._provider_note = ""
        self._lock = threading.Lock()

    @classmethod
    def instance(cls, model_id: str = "lama_manga") -> "LamaInpainter":
        model_id = (model_id or "lama_manga").lower()
        with cls._instance_lock:
            inst = cls._instances.get(model_id)
            if inst is None:
                inst = cls(model_id=model_id)
                cls._instances[model_id] = inst
            return inst

    # --- state ---
    @property
    def model_path(self) -> str:
        return self._model_path or default_model_path(self.model_id)

    @property
    def is_available(self) -> bool:
        return os.path.isfile(self.model_path)

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def provider_name(self) -> str:
        """Active execution provider ("CPUExecutionProvider", "CUDAExecutionProvider"...)."""
        return self._provider_name

    @property
    def provider_note(self) -> str:
        """Human-readable reason for the selected provider (for GUI/logs)."""
        return self._provider_note

    @staticmethod
    def _session_options(ort, for_gpu: bool):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # CUDA EP has its own streams; CPU threads only serve fallback nodes.
        opts.intra_op_num_threads = max(1, min(2, os.cpu_count() or 1)) if for_gpu else _cpu_threads()
        return opts

    def _cpu_session(self, ort, path: str):
        return ort.InferenceSession(
            path,
            sess_options=self._session_options(ort, for_gpu=False),
            providers=["CPUExecutionProvider"],
        )

    @staticmethod
    def _probe_cuda(session) -> str:
        """Run one tiny inference so unsupported GPUs fail loudly at startup.

        onnxruntime only reports "no kernel image is available" on the first
        real kernel launch, not when the session is created. Probing here lets
        the caller fall back to CPU instead of crashing mid-page.
        """
        inputs = session.get_inputs()
        if len(inputs) < 2:
            return "model input tidak sesuai (butuh image + mask)"
        try:
            image = np.zeros((1, 3, 64, 64), dtype=np.float32)
            mask = np.ones((1, 1, 64, 64), dtype=np.float32)
            session.run(None, {inputs[0].name: image, inputs[1].name: mask})
            return ""
        except Exception as exc:
            return str(exc).strip().splitlines()[0][:180]

    def _open_session(self, ort, path: str, device: str):
        if device != "cuda":
            return self._cpu_session(ort, path)
        try:
            session = ort.InferenceSession(
                path,
                sess_options=self._session_options(ort, for_gpu=True),
                providers=[
                    ("CUDAExecutionProvider", dict(_CUDA_PROVIDER_OPTIONS)),
                    "CPUExecutionProvider",
                ],
            )
        except Exception as exc:
            reason = str(exc).strip().splitlines()[0][:180]
            print(f"  [Inpaint] CUDA tidak bisa dipakai ({reason}); fallback ke CPU.")
            self._provider_note = f"fallback CPU: {reason}"
            return self._cpu_session(ort, path)

        reason = self._probe_cuda(session)
        if reason:
            print(f"  [Inpaint] CUDA probe gagal ({reason}); fallback ke CPU.")
            self._provider_note = f"fallback CPU: {reason}"
            return self._cpu_session(ort, path)
        return session

    def ensure_loaded(self) -> bool:
        """Load the ONNX session once. Returns False when the model is missing."""
        if self._session is not None:
            return True

        path = self.model_path
        if not os.path.isfile(path):
            return False

        try:
            import onnxruntime as ort
        except ImportError:
            print("  [!] onnxruntime tidak terpasang; jalankan: pip install onnxruntime")
            return False

        requested = _requested_device()
        available = list(ort.get_available_providers())
        has_cuda = "CUDAExecutionProvider" in available

        if requested == "cpu":
            device = "cpu"
            note = "CPU dipilih manual (LAMA_DEVICE=cpu)"
        elif requested == "cuda":
            note = "CUDA dipaksa manual (LAMA_DEVICE=cuda)"
            if has_cuda:
                device = "cuda"
            else:
                # Don't even build a CUDA session: onnxruntime would warn about
                # an unavailable provider before failing.
                device = "cpu"
                note = "CUDA diminta tapi onnxruntime-gpu tidak terpasang; pakai CPU"
        elif has_cuda:
            device = "cuda"
            note = "CUDA tersedia"
        else:
            device = "cpu"
            note = "CPU (CUDAExecutionProvider tidak tersedia)"

        print(
            f"  [Inpaint] memuat {inpaint_spec(self.model_id).label} "
            f"({device.upper()})..."
        )
        try:
            session = self._open_session(ort, path, device)
        except Exception as exc:
            print(
                f"  [!] Gagal memuat model: "
                f"{str(exc).strip().splitlines()[0][:180]}"
            )
            return False

        inputs = session.get_inputs()
        if len(inputs) < 2:
            print("  [!] Input model tidak sesuai; butuh (image, mask).")
            return False

        active = session.get_providers()
        self._provider_name = active[0] if active else "unknown"

        if self._provider_name == "CUDAExecutionProvider":
            note = f"{note} | GPU aktif"
        elif device == "cuda":
            note = self._provider_note or f"{note} | GPU tidak aktif"
        self._provider_note = note

        try:
            device_kind = ort.get_device()
        except Exception:
            device_kind = "?"
        print(
            f"  [Inpaint] model siap: {self._provider_name} "
            f"({device_kind}) — {note}"
        )

        self._input_names = [inputs[0].name, inputs[1].name]
        self._session = session
        return True

    # --- public API ---
    def inpaint(self, image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Remove everything marked in ``mask`` from ``image_bgr`` (BGR uint8)."""
        if image_bgr is None or mask is None:
            return image_bgr
        if not self.ensure_loaded():
            return image_bgr

        boxes = mask_clusters(mask)
        if not boxes:
            return image_bgr

        with self._lock:  # one page at a time, like Chisa
            result = image_bgr.copy()
            for box in boxes:
                patched = self._inpaint_crop(result, mask, box)
                if patched is not None:
                    result = patched
            return result

    # --- internals ---
    def _inpaint_crop(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        bounds: Tuple[int, int, int, int],
    ) -> Optional[np.ndarray]:
        x1, y1, x2, y2 = bounds
        if x2 <= x1 or y2 <= y1:
            return None

        height, width = image_bgr.shape[:2]
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        # 1) Context padding around the cluster.
        pad = max(48, max(x2 - x1, y2 - y1) // 4)
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(width, x2 + pad)
        cy2 = min(height, y2 + pad)
        crop_w = cx2 - cx1
        crop_h = cy2 - cy1
        if crop_w <= 0 or crop_h <= 0:
            return None

        # 2) Round the working size up to a multiple of 32 (min 64).
        canvas_w = max(64, (crop_w + 31) // 32 * 32)
        canvas_h = max(64, (crop_h + 31) // 32 * 32)
        deficit_w = canvas_w - crop_w
        deficit_h = canvas_h - crop_h

        extra = min(width - cx2, deficit_w)
        cx2 += extra
        deficit_w -= extra
        if deficit_w > 0:
            shift = min(cx1, deficit_w)
            cx1 -= shift
            deficit_w -= shift

        extra = min(height - cy2, deficit_h)
        cy2 += extra
        deficit_h -= extra
        if deficit_h > 0:
            shift = min(cy1, deficit_h)
            cy1 -= shift
            deficit_h -= shift

        crop_w = cx2 - cx1
        crop_h = cy2 - cy1
        if crop_w <= 0 or crop_h <= 0:
            return None

        # 3) Canvas filled with the crop corner colour (avoids black borders).
        canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
        try:
            edge_color = image_bgr[
                int(np.clip(cy1, 0, height - 1)), int(np.clip(cx1, 0, width - 1))
            ]
        except Exception:
            edge_color = np.array([255, 255, 255], dtype=np.uint8)
        canvas[:] = edge_color
        canvas[:crop_h, :crop_w] = image_bgr[cy1:cy2, cx1:cx2]

        mask_canvas = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        mask_canvas[:crop_h, :crop_w] = mask[cy1:cy2, cx1:cx2]

        # 4) Tensors: RGB/255 image, 0/1 mask.
        rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
        image_tensor = np.transpose(rgb, (2, 0, 1))[None, ...]

        mask_flags = (mask_canvas > _ALPHA_FLOOR).astype(np.float32)
        mask_tensor = mask_flags[None, None, ...]

        feed = {
            self._input_names[0]: image_tensor,
            self._input_names[1]: mask_tensor,
        }
        outputs = self._session.run(None, feed)
        if not outputs:
            return None
        raw = outputs[0]

        # 5) Normalise output layout + value range.
        if raw.ndim == 4 and raw.shape[1] == 3:
            pred = np.transpose(raw[0], (1, 2, 0))
        elif raw.ndim == 4 and raw.shape[3] == 3:
            pred = raw[0]
        else:
            pred = raw.reshape(canvas_h, canvas_w, 3)

        out_max = float(pred.max())
        in_max = float(rgb.max())
        scale = 255.0 if (out_max <= 1.05 and in_max > 0.2) else 1.0

        pred = np.clip(np.rint(pred * scale), 0, 255).astype(np.uint8)
        pred = np.ascontiguousarray(pred[:, :, ::-1])  # RGB -> BGR

        # 6) Feathered alpha blend (mask alpha / 180).
        region = image_bgr[cy1:cy2, cx1:cx2]
        pred_crop = pred[:crop_h, :crop_w]
        alpha = np.clip(
            mask_canvas[:crop_h, :crop_w].astype(np.float32) / _BLEND_ALPHA, 0.0, 1.0
        )[..., None]

        blended = region.astype(np.float32) * (1.0 - alpha) + pred_crop.astype(
            np.float32
        ) * alpha
        blended = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

        # Clusters are disjoint, so the prediction can be written in place
        # instead of copying the whole page once per cluster.
        select = (mask_canvas[:crop_h, :crop_w] > _ALPHA_FLOOR)[..., None]
        np.copyto(region, blended, where=select)
        return image_bgr


class TorchLamaInpainter:
    """Big-LaMa safetensors inference on PyTorch (CUDA when available).

    Same public surface as :class:`LamaInpainter`, so ``clean_page`` can swap
    the backend without touching mask building or blending.  PyTorch and
    safetensors are imported lazily: the ONNX path stays usable when the
    optional torch dependencies are not installed.
    """

    MAX_SIDE = 1024  # cap large crops on small-VRAM cards

    _instances: dict = {}
    _instance_lock = threading.Lock()

    def __init__(self, model_id: str = "lama_manga_torch"):
        self.model_id = model_id
        self._model = None
        self._device = "unloaded"
        self._torch = None
        self._provider_name = "unloaded"
        self._provider_note = ""
        self._lock = threading.Lock()

    @classmethod
    def instance(cls, model_id: str = "lama_manga_torch") -> "TorchLamaInpainter":
        model_id = (model_id or "lama_manga_torch").lower()
        with cls._instance_lock:
            inst = cls._instances.get(model_id)
            if inst is None:
                inst = cls(model_id=model_id)
                cls._instances[model_id] = inst
            return inst

    @property
    def model_path(self) -> str:
        return resolve_inpaint_path(self.model_id)

    @property
    def is_available(self) -> bool:
        return os.path.isfile(self.model_path)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def provider_note(self) -> str:
        return self._provider_note

    @staticmethod
    def _pick_device(torch) -> Tuple[str, str]:
        requested = _requested_device()
        if requested == "cpu":
            return "cpu", "PyTorch CPU (LAMA_DEVICE=cpu)"
        if requested == "cuda":
            if torch.cuda.is_available():
                return "cuda", "PyTorch CUDA (LAMA_DEVICE=cuda)"
            return "cpu", "CUDA diminta tapi torch tidak mendeteksi GPU; pakai CPU"
        if torch.cuda.is_available():
            return "cuda", "PyTorch CUDA"
        return "cpu", "PyTorch CPU (CUDA tidak tersedia)"

    def ensure_loaded(self) -> bool:
        """Load the Big-LaMa generator once. Returns False when unavailable."""
        if self._model is not None:
            return True

        path = self.model_path
        if not os.path.isfile(path):
            return False

        try:
            import torch
            from safetensors.torch import load_file
        except ImportError:
            print(
                "  [!] PyTorch/safetensors belum terpasang; "
                "jalankan: pip install torch safetensors"
            )
            return False

        try:
            from keryx.core.services.lama_ffc import FFCResNetGenerator
        except Exception as exc:
            print(f"  [!] Gagal impor arsitektur LaMa: {exc}")
            return False

        device, note = self._pick_device(torch)
        print(
            f"  [Inpaint] memuat {inpaint_spec(self.model_id).label} "
            f"({device})..."
        )
        try:
            model = FFCResNetGenerator(
                input_nc=4,
                output_nc=3,
                ngf=64,
                n_downsampling=3,
                n_blocks=18,
                add_out_act="sigmoid",
                max_features=1024,
                init_conv_kwargs=dict(ratio_gin=0, ratio_gout=0, enable_lfu=False),
                downsample_conv_kwargs=dict(ratio_gin=0, ratio_gout=0, enable_lfu=False),
                resnet_conv_kwargs=dict(ratio_gin=0.75, ratio_gout=0.75, enable_lfu=False),
            )
            state = load_file(path, device="cpu")
            model.load_state_dict(state, strict=True)
            model.eval()
            model.to(device)
        except Exception as exc:
            print(
                f"  [!] Gagal memuat model: "
                f"{str(exc).strip().splitlines()[0][:180]}"
            )
            return False

        if device == "cuda":
            try:
                note = f"{note} | {torch.cuda.get_device_name(0)}"
            except Exception:
                pass

        self._torch = torch
        self._model = model
        self._device = device
        self._provider_name = f"torch-{device}"
        self._provider_note = note
        print(f"  [Inpaint] model siap: {self._provider_name} — {note}")
        return True

    def inpaint(self, image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Remove everything marked in ``mask`` from ``image_bgr`` (BGR uint8)."""
        if image_bgr is None or mask is None:
            return image_bgr
        if not self.ensure_loaded():
            return image_bgr

        boxes = mask_clusters(mask)
        if not boxes:
            return image_bgr

        with self._lock:
            result = image_bgr.copy()
            for box in boxes:
                try:
                    self._inpaint_crop(result, mask, box, self._device)
                except Exception as exc:
                    if self._device != "cuda" or not self._is_oom(exc):
                        raise
                    print(f"  [Inpaint] CUDA OOM pada box {box}; fallback ke CPU.")
                    try:
                        self._torch.cuda.empty_cache()
                    except Exception:
                        pass
                    self._model.cpu()
                    self._device = "cpu"
                    self._provider_name = "torch-cpu"
                    self._provider_note = "PyTorch CPU (CUDA OOM fallback)"
                    self._inpaint_crop(result, mask, box, "cpu")
            return result

    @staticmethod
    def _is_oom(exc: BaseException) -> bool:
        return "out of memory" in str(exc).lower()

    def _prepare_tensor(self, rgb: np.ndarray, holes: np.ndarray, device: str):
        """RGB uint8 + binary hole mask -> (1, 4, H, W) Big-LaMa input."""
        torch = self._torch
        height, width = holes.shape
        pad_h = max(16, (height + 7) // 8 * 8) - height
        pad_w = max(16, (width + 7) // 8 * 8) - width
        rgb_p = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")
        holes_p = np.pad(holes, ((0, pad_h), (0, pad_w)), mode="symmetric")

        image_t = (
            torch.from_numpy(rgb_p.copy()).permute(2, 0, 1).float().unsqueeze(0)
            / 255.0
        )
        mask_t = torch.from_numpy(holes_p.copy())[None, None]
        tensor = torch.cat((image_t * (1.0 - mask_t), mask_t), dim=1)
        return tensor.to(device)

    def _inpaint_crop(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        bounds: Tuple[int, int, int, int],
        device: str,
    ) -> Optional[np.ndarray]:
        x1, y1, x2, y2 = bounds
        if x2 <= x1 or y2 <= y1:
            return None

        height, width = image_bgr.shape[:2]
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        # Same context padding as the ONNX path.
        pad = max(48, max(x2 - x1, y2 - y1) // 4)
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(width, x2 + pad)
        cy2 = min(height, y2 + pad)
        crop_w, crop_h = cx2 - cx1, cy2 - cy1
        if crop_w < 2 or crop_h < 2:
            return None

        crop = image_bgr[cy1:cy2, cx1:cx2]
        mask_crop = mask[cy1:cy2, cx1:cx2]

        # Downscale very large crops (2 GB VRAM); prediction is resized back.
        scale = min(1.0, self.MAX_SIDE / float(max(crop_h, crop_w)))
        if scale < 1.0:
            nw = max(1, int(round(crop_w * scale)))
            nh = max(1, int(round(crop_h * scale)))
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            small_mask = cv2.resize(
                mask_crop, (nw, nh), interpolation=cv2.INTER_AREA
            )
        else:
            nw, nh = crop_w, crop_h
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            small_mask = mask_crop

        holes = (small_mask > _ALPHA_FLOOR).astype(np.float32)
        tensor = self._prepare_tensor(rgb, holes, device)
        with self._torch.inference_mode():
            prediction = self._model(tensor)[0, :, :nh, :nw]

        pred = prediction.permute(1, 2, 0).clamp(0, 1).float().cpu().numpy()
        pred = cv2.resize(pred, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
        pred_bgr = cv2.cvtColor(
            (pred * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR
        )

        # Identical feathered alpha blend to the ONNX path.
        alpha = np.clip(
            mask_crop.astype(np.float32) / _BLEND_ALPHA, 0.0, 1.0
        )[..., None]
        region = image_bgr[cy1:cy2, cx1:cx2]
        blended = region.astype(np.float32) * (1.0 - alpha) + pred_bgr.astype(
            np.float32
        ) * alpha
        blended = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        select = (mask_crop > _ALPHA_FLOOR)[..., None]
        np.copyto(region, blended, where=select)
        return image_bgr


class FixedInpaintModel:
    """Adapter for 512x512 image+mask inpainting models (MI-GAN/AOT-GAN).

    The current LaMa path stays in :class:`LamaInpainter` untouched.  These
    models have a fixed square input, so the crop is padded/resized to 512,
    inferred, then mapped back and blended with the same feathered mask.
    """

    _instances: dict = {}
    _instance_lock = threading.Lock()

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.spec = inpaint_spec(model_id)
        self._session = None
        self._inputs = []
        self._provider_name = "unloaded"
        self._lock = threading.Lock()

    @classmethod
    def instance(cls, model_id: str) -> "FixedInpaintModel":
        with cls._instance_lock:
            inst = cls._instances.get(model_id)
            if inst is None:
                inst = cls(model_id)
                cls._instances[model_id] = inst
            return inst

    @property
    def model_path(self) -> str:
        return resolve_inpaint_path(self.model_id)

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def provider_name(self) -> str:
        return self._provider_name

    @property
    def is_available(self) -> bool:
        path = self.model_path
        if not os.path.isfile(path):
            return False
        # AOT-GAN stores its weights in an external .data file next to the
        # tiny ONNX graph.  Do not report ready when that file is missing.
        for item in self.spec.files:
            if item.filename != self.spec.filename:
                companion = os.path.join(os.path.dirname(path), item.filename)
                if not os.path.isfile(companion):
                    return False
        return True

    def ensure_loaded(self) -> bool:
        if self._session is not None:
            return True
        if not self.is_available:
            return False
        try:
            import onnxruntime as ort
        except ImportError:
            print("  [!] onnxruntime tidak terpasang; jalankan: pip install onnxruntime")
            return False

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = _cpu_threads()
        print(f"  [Inpaint] memuat {self.spec.label} (CPU)...")
        try:
            self._session = ort.InferenceSession(
                self.model_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._inputs = self._session.get_inputs()
            self._provider_name = "CPUExecutionProvider"
        except Exception as exc:
            print(f"  [!] Gagal memuat {self.model_id}: {str(exc).strip()[:180]}")
            self._session = None
            return False
        print(f"  [Inpaint] model siap: {self._provider_name} — {self.spec.label}")
        return True

    def inpaint(self, image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if image_bgr is None or mask is None or not self.ensure_loaded():
            return image_bgr
        boxes = mask_clusters(mask)
        if not boxes:
            return image_bgr
        with self._lock:
            result = image_bgr.copy()
            for box in boxes:
                patched = self._inpaint_crop(result, mask, box)
                if patched is not None:
                    result = patched
            return result

    def _prepare_feed(self, rgb01: np.ndarray, holes: np.ndarray):
        """Build model inputs from RGB/255 and a 0/1 hole mask."""
        known = 1.0 - holes
        img01 = np.transpose(rgb01, (2, 0, 1))[None, ...]
        img_m11 = img01 * 2.0 - 1.0
        mask = holes[None, None, ...]
        known_t = known[None, None, ...]

        if len(self._inputs) >= 2:
            # Standard image+mask contract (AOT-GAN and most exports).
            first = self._inputs[0]
            second = self._inputs[1]
            shape0 = first.shape
            shape1 = second.shape
            # Assign by channel count; names are intentionally not assumed.
            c0 = shape0[1] if len(shape0) == 4 and isinstance(shape0[1], int) else 3
            c1 = shape1[1] if len(shape1) == 4 and isinstance(shape1[1], int) else 1
            if c0 == 1 and c1 == 3:
                image_t, mask_t = img01, mask
                if self.spec.family == "migan":
                    image_t, mask_t = img_m11, known_t
                return {first.name: mask_t, second.name: image_t}
            if self.spec.family == "migan":
                return {first.name: img_m11, second.name: known_t}
            return {first.name: img01, second.name: mask}

        # Single-tensor exports.
        shape = self._inputs[0].shape if self._inputs else []
        channels = shape[1] if len(shape) == 4 and isinstance(shape[1], int) else 4
        if channels == 7:
            # Original MI-GAN preprocess: [mask - 0.5, image * mask].
            tensor = np.concatenate([known_t - 0.5, img_m11 * known_t], axis=1)
        elif channels == 4:
            # MI-GAN inference export: RGB ([-1,1]) + known mask.
            tensor = np.concatenate([img_m11, known_t], axis=1)
        elif channels == 3:
            tensor = img01
        else:
            # Last-resort image+mask concatenation; the error message will make
            # an unsupported export obvious.
            tensor = np.concatenate([img01, mask], axis=1)
        return {self._inputs[0].name: tensor}

    def _inpaint_crop(self, image_bgr, mask, bounds):
        x1, y1, x2, y2 = bounds
        if x2 <= x1 or y2 <= y1:
            return None
        height, width = image_bgr.shape[:2]
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        pad = max(48, max(x2 - x1, y2 - y1) // 4)
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(width, x2 + pad)
        cy2 = min(height, y2 + pad)
        crop_w, crop_h = cx2 - cx1, cy2 - cy1
        if crop_w < 2 or crop_h < 2:
            return None

        size = int(self.spec.fixed_size or 512)
        scale = min(size / float(crop_w), size / float(crop_h))
        nw = max(1, int(round(crop_w * scale)))
        nh = max(1, int(round(crop_h * scale)))
        ox, oy = (size - nw) // 2, (size - nh) // 2

        crop = image_bgr[cy1:cy2, cx1:cx2]
        mask_crop = mask[cy1:cy2, cx1:cx2]
        resized_crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        resized_mask = cv2.resize(mask_crop, (nw, nh), interpolation=cv2.INTER_NEAREST)

        try:
            edge_color = image_bgr[
                int(np.clip(cy1, 0, height - 1)), int(np.clip(cx1, 0, width - 1))
            ]
        except Exception:
            edge_color = np.array([255, 255, 255], dtype=np.uint8)
        canvas = np.empty((size, size, 3), dtype=np.uint8)
        canvas[:] = edge_color
        canvas[oy:oy + nh, ox:ox + nw] = resized_crop
        mask_canvas = np.zeros((size, size), dtype=np.uint8)
        mask_canvas[oy:oy + nh, ox:ox + nw] = resized_mask

        rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
        holes = (mask_canvas > _ALPHA_FLOOR).astype(np.float32)
        feed = self._prepare_feed(rgb, holes)
        outputs = self._session.run(None, feed)
        if not outputs:
            return None
        raw = np.asarray(outputs[0])
        if raw.ndim == 4:
            raw = raw[0]
        if raw.ndim != 3:
            return None
        if raw.shape[0] == 3:
            pred = np.transpose(raw, (1, 2, 0))
        elif raw.shape[-1] == 3:
            pred = raw
        else:
            return None

        lo, hi = float(np.nanmin(pred)), float(np.nanmax(pred))
        if lo < -0.15:
            pred = (pred + 1.0) * 0.5
        elif hi > 1.5:
            pred = pred / 255.0
        pred = np.clip(pred, 0.0, 1.0)
        pred = (pred * 255.0).round().astype(np.uint8)

        pred_inner = pred[oy:oy + nh, ox:ox + nw]
        pred_crop = cv2.resize(pred_inner, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
        pred_crop = np.ascontiguousarray(pred_crop[:, :, ::-1])  # RGB -> BGR

        region = image_bgr[cy1:cy2, cx1:cx2]
        alpha = np.clip(
            mask_crop.astype(np.float32) / _BLEND_ALPHA, 0.0, 1.0
        )[..., None]
        blended = region.astype(np.float32) * (1.0 - alpha) + pred_crop.astype(
            np.float32
        ) * alpha
        blended = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        select = (mask_crop > _ALPHA_FLOOR)[..., None]
        np.copyto(region, blended, where=select)
        return image_bgr


# ==========================================
# ✦ MASK BUILDER (bubble boxes -> feathered mask) ✦
# ==========================================
# Lossless WebP entries average ~0.6 MB per page, so 1200 files stay well
# under the 1.5 GB byte cap while keeping far more pages eligible for reuse.
_CACHE_MAX_FILES = 1200
_CACHE_MAX_BYTES = 1_500_000_000


def _cache_dir() -> str:
    data_dir = getattr(getattr(config, "config_manager", None), "data_dir", "")
    if not data_dir:
        data_dir = os.path.join(config.ROOT_DIR, "data")
    return os.path.join(data_dir, "cache", "inpaint")


def _cache_key(
    image_pil: Image.Image,
    boxes,
    shapes,
    masks=None,
    model_id: Optional[str] = None,
    box_modes=None,
    text_hints=None,
) -> str:
    import hashlib

    digest = hashlib.sha1()
    # v5: final masks are always text-only and clipped away from the outline.
    # v6: border-touching components that are not long outlines are kept, so
    #     clear letters near the box edge are erased instead of skipped.
    # v7: interior ink supplement recovers glyphs whose component merged with
    #     the balloon rim on small/dense bubbles.
    # v8: bubble erase is clipped to the detector text hints (plus a small
    #     hint-relative pad) before dilation/feather, so faces and artwork
    #     inside a balloon are preserved.
    digest.update(b"mask-v8")
    digest.update(b"paper-v1" if bool(getattr(config, "PAPER_FLATTEN", True)) else b"paper-off")
    digest.update(b"freelines-v2" if bool(getattr(config, "FREE_LINE_RECTS", False)) else b"freelines-off")
    model_id = str(
        model_id
        or getattr(config, "INPAINT_MODEL", "lama_manga_torch")
        or "lama_manga_torch"
    ).lower()
    digest.update(model_id.encode())
    try:
        model_path = default_model_path(model_id)
        digest.update(os.path.basename(model_path).encode())
        digest.update(str(os.path.getsize(model_path)).encode())
    except OSError:
        pass
    digest.update(str(int(getattr(config, "MASK_DILATE", 2))).encode())
    digest.update(str(float(getattr(config, "MASK_FEATHER", 2.0))).encode())
    # Legacy cache-key component kept as a literal: the former MASK_MARGIN_RATIO
    # setting was removed, but changing the digest would re-inpaint every page.
    digest.update(b"0.12")
    digest.update(str(int(getattr(config, "LETTER_MASK_DIFF", 28) or 28)).encode())
    digest.update(repr([tuple(int(v) for v in box) for box in boxes]).encode())
    digest.update(repr([str(shape) for shape in (shapes or [])]).encode())
    digest.update(repr([str(mode) for mode in (box_modes or [])]).encode())
    if text_hints:
        digest.update(b"text-hints")
        for hints in text_hints:
            digest.update(repr([tuple(int(v) for v in hb) for hb in (hints or [])]).encode())
    if masks:
        digest.update(b"seg-masks")
        for mask in masks:
            if mask is None:
                digest.update(b"none")
                continue
            arr = np.ascontiguousarray(np.asarray(mask))
            digest.update(str(arr.shape).encode())
            digest.update(arr.tobytes())
    digest.update(image_pil.convert("RGB").tobytes())
    return digest.hexdigest()


def _prune_cache(cache_dir: str, max_files: int = _CACHE_MAX_FILES,
                 max_bytes: int = _CACHE_MAX_BYTES):
    """Keep the inpaint cache bounded (oldest files first).

    Entries are lossless WebP since the cache-format switch (~40% of the PNG
    size), but older PNG files stay readable and are pruned in the same pass.
    """
    try:
        entries = []
        total = 0
        for name in os.listdir(cache_dir):
            if not name.lower().endswith((".png", ".webp")):
                continue
            path = os.path.join(cache_dir, name)
            try:
                stat = os.stat(path)
            except OSError:
                continue
            entries.append((stat.st_mtime, stat.st_size, path))
            total += stat.st_size
        if len(entries) <= max_files and total <= max_bytes:
            return
        entries.sort()
        while entries and (len(entries) > max_files or total > max_bytes):
            _mtime, size, path = entries.pop(0)
            try:
                os.remove(path)
                total -= size
            except OSError:
                pass
    except Exception:
        pass


def _dark_box_letter_mask(image_bgr: np.ndarray, box: Sequence[int]):
    """Mask only the bright lettering inside a dark narration box.

    Chisa masks the text polygon, not the whole bubble, so the black caption
    strip keeps its design. Filling the entire dark box would erase it to
    white paper, which is what a plain inset mask does.
    """
    page_h, page_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(page_w, x2), min(page_h, y2)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None

    crop = image_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    dark = (gray < 90).astype(np.uint8)
    if float(dark.sum()) / gray.size < 0.45:
        return None

    # Solid box interior: close the gap left by bright lettering, then fill.
    dark_u8 = (dark * 255).astype(np.uint8)
    dark_u8 = cv2.morphologyEx(dark_u8, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(dark_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    interior = np.zeros_like(dark_u8)
    cv2.drawContours(interior, contours, -1, 255, cv2.FILLED)

    bright = ((gray > 180).astype(np.uint8) * 255)
    letters = cv2.bitwise_and(bright, interior)
    letters = cv2.morphologyEx(letters, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if cv2.countNonZero(letters) < gray.size * 0.004:
        return None

    total, _labels, _stats, _centroids = cv2.connectedComponentsWithStats(letters, connectivity=8)
    if total - 1 < 4:
        return None

    # Cover anti-aliased glyph edges so no grey ghost letters remain.
    letters = cv2.dilate(letters, np.ones((3, 3), np.uint8), iterations=2)
    return x1, y1, letters


def _light_ink_strokes(gray: np.ndarray, reject_long=None):
    """High-contrast ink strokes inside a light bubble (dark text on paper).

    Shared by the lettering detector and the interior supplement in
    :func:`build_inpaint_masks`.  A median-blur background estimate plus a
    positive difference isolates glyph strokes from flat paper; artwork with
    low local contrast (screentone) is mostly ignored.

    ``reject_long`` drops components spanning most of the crop.  The local
    ``flood`` mask can be wider than the real balloon, so a long outline or
    panel rule inside it would otherwise be re-added as if it were lettering.
    Hybrid masks are tight enough that this pass is unnecessary; the default
    therefore only enables it for the flood source.
    """
    if reject_long is None:
        reject_long = (
            str(getattr(config, "BUBBLE_MASK_SOURCE", "hybrid") or "hybrid").lower()
            == "flood"
        )
    height, width = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    ksize = max(15, min(41, (min(height, width) // 2) * 2 + 1))
    background = cv2.medianBlur(blur, ksize)
    diff = cv2.subtract(background, blur)  # positive where darker than local paper
    diff_thresh = max(1, int(getattr(config, "LETTER_MASK_DIFF", 28) or 28))
    strokes = ((diff > diff_thresh).astype(np.uint8) * 255)
    strokes = cv2.morphologyEx(strokes, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
    if reject_long:
        total, labels, stats, _ = cv2.connectedComponentsWithStats(
            strokes, connectivity=8
        )
        for i in range(1, total):
            _x, _y, cw, ch, _area = stats[i]
            if ch > height * 0.50 or cw > width * 0.70:
                strokes[labels == i] = 0
    return strokes


def _light_box_letter_mask(image_bgr: np.ndarray, box: Sequence[int], shape: str = "rect"):
    """Mask the lettering inside a light bubble; paper, tone and outline stay.

    Unlike the old inset/ellipse interior, this scans the *whole* detected box
    and only rejects ink that belongs to the drawing: long components that touch
    the box border (balloon outline, panel rules, speed lines) and oversized
    artwork blobs. Glyphs anywhere in the box are kept — including punctuation,
    letters hugging the rim, and the second balloon when one box covers two.
    That is what stops the original English from surviving under the translation.
    """
    page_h, page_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(page_w, x2), min(page_h, y2)
    if x2 - x1 < 20 or y2 - y1 < 20:
        return None

    crop = image_bgr[y1:y2, x1:x2]
    height, width = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if float((gray < 90).sum()) / gray.size >= 0.45:
        return None  # dark narration strip: handled by _dark_box_letter_mask

    strokes = _light_ink_strokes(gray)

    total, labels, stats, _centroids = cv2.connectedComponentsWithStats(strokes, connectivity=8)
    kept = np.zeros_like(strokes)
    kept_count = 0
    for i in range(1, total):
        x, y, cw, ch, area = stats[i]
        if area < 4:
            continue
        if area > gray.size * 0.25:
            continue  # artwork spur
        touches_border = x <= 1 or y <= 1 or x + cw >= width - 1 or y + ch >= height - 1
        long_line = ch > height * 0.50 or cw > width * 0.70
        if touches_border and long_line:
            continue  # long outline / panel rule touching the box edge, not a letter
        kept[labels == i] = 255
        kept_count += 1

    if kept_count < 1:
        return None
    coverage = cv2.countNonZero(kept) / float(gray.size)
    if coverage < 0.002 or coverage > 0.35:
        return None

    # Absorb nearby thin fragments (dots, quotes, glyph edges) so nothing is left.
    near = cv2.dilate(kept, np.ones((7, 7), dtype=np.uint8), iterations=1)
    kept = cv2.bitwise_or(kept, cv2.bitwise_and(strokes, near))
    # Cover anti-aliased glyph edges: no grey ghost lettering survives.
    kept = cv2.dilate(kept, np.ones((3, 3), dtype=np.uint8), iterations=2)
    # Never touch the 2px border — that is where the ink outline lives.
    kept[:2, :] = 0
    kept[-2:, :] = 0
    kept[:, :2] = 0
    kept[:, -2:] = 0
    if not kept.any():
        return None
    return x1, y1, kept


def _fit_local_mask(local, box_h: int, box_w: int):
    """Return a box-sized uint8 mask, resizing only when necessary."""
    arr = np.asarray(local)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    arr = (arr > _ALPHA_FLOOR).astype(np.uint8) * 255
    if arr.shape[:2] != (box_h, box_w):
        arr = cv2.resize(arr, (box_w, box_h), interpolation=cv2.INTER_NEAREST)
    return arr


def _hint_pad(hint_w: int, hint_h: int) -> int:
    """Padding around a text hint, relative to its short side (4..10 px)."""
    return max(4, min(10, int(min(hint_w, hint_h) * 0.05)))


def _hint_region(box, hints):
    """Union of the detector text hints, expanded by a hint-relative pad.

    The returned mask is local to ``box``.  It is the hard boundary for the
    bubble erase stage, so a face or artwork that happens to sit in the same
    balloon but outside the text hint can never reach the final LaMa mask.
    """
    x1, y1, x2, y2 = [int(v) for v in box]
    box_h, box_w = y2 - y1, x2 - x1
    region = np.zeros((box_h, box_w), dtype=np.uint8)
    for hb in hints:
        hx1, hy1, hx2, hy2 = [int(v) for v in hb]
        pad = _hint_pad(hx2 - hx1, hy2 - hy1)
        ax1, ay1 = max(0, hx1 - x1 - pad), max(0, hy1 - y1 - pad)
        ax2, ay2 = min(box_w, hx2 - x1 + pad), min(box_h, hy2 - y1 + pad)
        if ax2 > ax1 and ay2 > ay1:
            region[ay1:ay2, ax1:ax2] = 255
    return region


def _page_glyph_scale(image_bgr, boxes, bubble_masks, box_modes, guard):
    """Estimate one glyph size for the whole page.

    A per-bubble median is fragile: tiny punctuation fragments drag it down,
    while a balloon holding only one or two merged columns pushes it up.
    Pooling every balloon and taking the 75th percentile of each component's
    short side gives a stable, resolution-independent text scale.  Faces and
    brush SFX have a much larger short side and stay above the filter.
    """
    height, width = image_bgr.shape[:2]
    dims, areas = [], []
    for idx, raw_box in enumerate(boxes):
        if box_modes is not None and idx < len(box_modes) and box_modes[idx]:
            if str(box_modes[idx]).strip().lower() == "free":
                continue
        x1, y1, x2, y2 = [int(v) for v in raw_box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        box_h, box_w = y2 - y1, x2 - x1
        if box_h < 20 or box_w < 20:
            continue
        bubble_local = None
        if bubble_masks is not None and idx < len(bubble_masks) and bubble_masks[idx] is not None:
            raw = np.asarray(bubble_masks[idx])
            if raw.ndim == 3:
                raw = raw[:, :, 0]
            if raw.shape[:2] == (height, width):
                raw = raw[y1:y2, x1:x2]
            bubble_local = _fit_local_mask(raw, box_h, box_w)
        if bubble_local is not None and cv2.countNonZero(bubble_local) >= 8:
            allowed = cv2.erode(
                bubble_local, np.ones((3, 3), np.uint8), iterations=guard
            )
            if cv2.countNonZero(allowed) < 8:
                allowed = cv2.erode(
                    bubble_local, np.ones((3, 3), np.uint8), iterations=1
                )
        else:
            allowed = np.zeros((box_h, box_w), dtype=np.uint8)
            if box_h > 2 * guard + 2 and box_w > 2 * guard + 2:
                allowed[guard:box_h - guard, guard:box_w - guard] = 255
            else:
                allowed[:, :] = 255
        gray = cv2.cvtColor(image_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        if float((gray < 90).mean()) >= 0.45:
            continue  # dark narration strip: bright letters, different scale
        strokes = _light_ink_strokes(gray)
        inside = cv2.bitwise_and(strokes, allowed)
        total, _labels, stats, _cent = cv2.connectedComponentsWithStats(
            (inside > 20).astype(np.uint8), connectivity=8
        )
        for i in range(1, total):
            x, y, w, h, area = [int(v) for v in stats[i]]
            if area < 8:
                continue
            touches = x <= 1 or y <= 1 or x + w >= box_w - 1 or y + h >= box_h - 1
            long_line = h > box_h * 0.45 or w > box_w * 0.65
            if touches and long_line:
                continue
            dims.append(min(w, h))
            areas.append(area)
    if not dims:
        return max(8.0, min(height, width) * 0.012), 300.0
    return (
        max(8.0, float(np.percentile(dims, 75))),
        max(50.0, float(np.median(areas))),
    )


def _filter_artwork_components(
    local_text, strokes, allowed, box_w: int, box_h: int,
    glyph_dim: float, page_med_area: float,
):
    """Fallback for hint-less bubbles: drop components that are clearly art.

    Thresholds follow the page glyph scale, never the bubble box, so a wide
    balloon does not make a face look "small" and a narrow one does not make a
    normal glyph look "large".  Long thin lines are skipped entirely; clearing
    their bounding box would eat neighbouring lettering.
    """
    inside = cv2.bitwise_and(strokes, allowed)
    total, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        (inside > 20).astype(np.uint8), connectivity=8
    )
    comps = []
    for i in range(1, total):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < 4:
            continue
        comps.append((i, x, y, w, h, area, float(centroids[i][0]), float(centroids[i][1])))
    if not comps:
        return local_text

    artwork = []
    for _i, x, y, w, h, area, _cx, _cy in comps:
        touches_border = x <= 1 or y <= 1 or x + w >= box_w - 1 or y + h >= box_h - 1
        long_line = h > box_h * 0.45 or w > box_w * 0.65
        thin_long = (
            (h > box_h * 0.45 and w <= 1.6 * glyph_dim)
            or (w > box_w * 0.65 and h <= 1.6 * glyph_dim)
        )
        if (touches_border and long_line) or thin_long:
            continue  # balloon outline / panel rule, never a lettering target
        if long_line and area < 0.15 * w * h:
            continue  # thin line: clearing its bbox would eat text
        big = min(w, h) >= 2.5 * glyph_dim and area >= 2.0 * page_med_area
        wide = w >= 3.5 * glyph_dim and area >= 2.0 * page_med_area
        hollow = (
            w >= 3.0 * glyph_dim and h >= 3.0 * glyph_dim and area < 0.15 * w * h
        )
        cut_head = (
            touches_border and w >= 3.0 * glyph_dim and area >= 2.0 * page_med_area
        )
        if big or wide or hollow or cut_head:
            artwork.append((x, y, w, h))

    if not artwork:
        return local_text

    out = local_text.copy()
    margin = 4
    for x, y, w, h in artwork:
        ax1, ay1 = max(0, x - margin), max(0, y - margin)
        ax2, ay2 = min(box_w, x + w + margin), min(box_h, y + h + margin)
        out[ay1:ay2, ax1:ax2] = 0
    return out


def _free_text_line_rects(image_bgr, box):
    """Split a free-text box into one tight rectangle per text line, or return None.

    The lettering colour is found by comparing the colours inside the box with the
    ring just outside it: a colour class (hue bin / white / black) that is common
    inside but (almost) absent outside is the text fill.  Rows of that colour are
    grouped into lines.  Any doubt returns None, so the caller keeps the full box.
    """
    if not bool(getattr(config, "FREE_LINE_RECTS", False)):
        return None
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 40 or bh < 24:
        return None
    m = max(12, int(min(bw, bh) * 0.10))
    wx1, wy1, wx2, wy2 = max(0, x1 - m), max(0, y1 - m), min(width, x2 + m), min(height, y2 + m)
    win = image_bgr[wy1:wy2, wx1:wx2]
    hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0].astype(np.int32), hsv[:, :, 1], hsv[:, :, 2]
    cls = np.zeros(hh.shape, dtype=np.int32)
    chroma = (ss > 140) & (vv > 140)
    cls[chroma] = 1 + hh[chroma] // 8            # 1..23 hue bins
    cls[(vv > 235) & (ss < 35)] = 24             # white
    cls[vv < 45] = 25                            # black
    inside = np.zeros(hh.shape, dtype=bool)
    inside[y1 - wy1:y2 - wy1, x1 - wx1:x2 - wx1] = True
    n_in, n_out = int(inside.sum()), int((~inside).sum())
    if n_out < 200:
        return None
    share_in = np.bincount(cls[inside], minlength=26) / float(n_in)
    share_out = np.bincount(cls[~inside], minlength=26) / float(n_out)

    picked = np.zeros(26, dtype=bool)
    for c in range(1, 26):
        if share_in[c] >= 0.03 and share_in[c] >= 3.0 * max(share_out[c], 0.002):
            picked[c] = True
    # antialiased edges of a picked hue spill into the neighbouring bins
    for c in range(1, 24):
        if picked[c]:
            for nb in (c - 1, c + 1):
                if 1 <= nb <= 23 and share_in[nb] >= 0.004 and share_in[nb] >= 3.0 * max(share_out[nb], 0.002):
                    picked[nb] = True
    if not picked.any():
        return None
    cand = picked[cls[y1 - wy1:y2 - wy1, x1 - wx1:x2 - wx1]].astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros_like(cand)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 12:
            keep[lab == i] = 1
    cand = keep
    if int(cand.sum()) < max(120, int(0.003 * bw * bh)):
        return None

    rows = cand.sum(1) >= max(3, int(0.015 * bw))
    bands, s = [], None
    for i, v in enumerate(list(rows) + [False]):
        if v and s is None:
            s = i
        if (not v) and s is not None:
            bands.append([s, i]); s = None
    bands = [b for b in bands if b[1] - b[0] >= 6]
    if not bands:
        return None
    typical = float(np.median([b[1] - b[0] for b in bands]))
    # 1) bands split only by a hairline gap belong to the same line
    close = []
    for b in bands:
        if close and b[0] - close[-1][1] < 0.35 * typical:
            close[-1][1] = b[1]
        else:
            close.append(list(b))
    # 2) a gap clearly bigger than a text line probably hides a line the colour
    #    test missed, so it is filled rather than kept as untouched art
    merged = []
    for b in close:
        if merged and b[0] - merged[-1][1] > 1.3 * typical:
            merged[-1][1] = b[1]
        else:
            merged.append(list(b))
    # coverage guard: the lines must span most of the detector's box
    top, bottom = merged[0][0], merged[-1][1]
    cols_all = np.flatnonzero(cand.sum(0) > 0)
    if (bottom - top) < 0.80 * bh or (cols_all[-1] - cols_all[0]) < 0.40 * bw:
        return None

    rects = []
    for a, b in merged:
        band_h = b - a
        my = max(8, int(0.35 * band_h))
        # full box width: trimming sideways saves little and risks leaving the
        # first/last letters of a line behind
        rects.append((x1, max(y1, y1 + a - my), x2, min(y2, y1 + b + my)))
    return rects or None


def build_inpaint_masks(
    image_bgr: np.ndarray,
    boxes: Sequence[Tuple[int, int, int, int]],
    shapes: Optional[Sequence[str]] = None,
    bubble_masks: Optional[Sequence[np.ndarray]] = None,
    debug: bool = False,
    box_modes: Optional[Sequence[str]] = None,
    text_hints: Optional[Sequence[Sequence[Tuple[int, int, int, int]]]] = None,
):
    """Build the final LaMa mask without ever using the full bubble mask.

    Three independent masks are maintained:

    - ``bubble_mask``: detector segmentation, used only as a boundary.
    - ``text_mask``: existing dark/light lettering detectors.
    - ``protected_mask``: the outline ring between the eroded bubble interior
      and the original bubble boundary.

    ``final = text_mask AND bubble_interior AND NOT protected``.  The mask is
    never replaced with the whole bubble when text detection fails; that case
    is left for debugging instead of reconstructing the balloon outline.

    Returns ``(final_mask, debug_masks)``.  ``debug_masks`` is ``None`` unless
    ``debug`` is true.
    """
    height, width = image_bgr.shape[:2]
    final = np.zeros((height, width), dtype=np.uint8)
    bubble_page = np.zeros((height, width), dtype=np.uint8)
    text_page = np.zeros((height, width), dtype=np.uint8)
    protected_page = np.zeros((height, width), dtype=np.uint8)
    allowed_page = np.zeros((height, width), dtype=np.uint8)
    box_page = np.zeros((height, width), dtype=np.uint8)
    legacy_box_page = np.zeros((height, width), dtype=np.uint8)

    base_dilate = int(getattr(config, "MASK_DILATE", 2) or 0)
    # The outline guard is deliberately bounded.  A large user dilation should
    # not be allowed to consume the balloon border.
    guard = max(2, min(4, base_dilate))
    # Letter detectors already expand glyphs by 2px.  Keep the extra pass small
    # so the final mask stays text-shaped instead of becoming a bubble fill.
    final_dilate = max(0, min(2, base_dilate - 1))

    # One glyph scale for the page, used only by the hint-less fallback.  Doing
    # it once keeps the estimate stable and avoids per-bubble box-ratio traps.
    glyph_dim, page_med_area = _page_glyph_scale(
        image_bgr, boxes, bubble_masks, box_modes, guard
    )

    # ``box_modes`` splits one page into two masking stages:
    #   "bubble" (default) -> letters-only inside a balloon (outline preserved)
    #   "free"             -> full rectangle, for text outside any balloon
    # Bubble boxes are locked first; free rectangles are then clipped against
    # that lock, so stage 2 can never eat a balloon outline.
    modes = []
    for idx in range(len(boxes)):
        mode = "bubble"
        if box_modes is not None and idx < len(box_modes) and box_modes[idx]:
            mode = str(box_modes[idx]).strip().lower()
        modes.append(mode)

    locked = np.zeros((height, width), dtype=np.uint8)
    for idx, raw_box in enumerate(boxes):
        if modes[idx] == "free":
            continue
        lx1, ly1, lx2, ly2 = [int(v) for v in raw_box]
        lx1, ly1 = max(0, lx1), max(0, ly1)
        lx2, ly2 = min(width, lx2), min(height, ly2)
        grow = guard + 2
        locked[max(0, ly1 - grow):min(height, ly2 + grow),
               max(0, lx1 - grow):min(width, lx2 + grow)] = 255

    found_text = 0
    for idx, raw_box in enumerate(boxes):
        if modes[idx] == "free":
            continue
        x1, y1, x2, y2 = [int(v) for v in raw_box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        box_h, box_w = y2 - y1, x2 - x1
        if box_h < 8 or box_w < 8:
            continue
        box_page[y1:y2, x1:x2] = 255

        shape = "rect"
        if shapes is not None and idx < len(shapes) and shapes[idx]:
            shape = str(shapes[idx]).lower()

        # Detector text hints are the primary erase boundary.  Compute them
        # before the balloon interior so the clip also constrains the interior
        # ink supplement and every later dilation/feather pass.
        hint_boxes = []
        if text_hints is not None and idx < len(text_hints) and text_hints[idx]:
            hint_boxes = [tuple(int(v) for v in hb) for hb in text_hints[idx]]
        hint_local = _hint_region((x1, y1, x2, y2), hint_boxes) if hint_boxes else None
        if hint_local is not None and cv2.countNonZero(hint_local) < 32:
            hint_local = None

        bubble_local = None
        if bubble_masks is not None and idx < len(bubble_masks) and bubble_masks[idx] is not None:
            raw_bubble = np.asarray(bubble_masks[idx])
            if raw_bubble.ndim == 3:
                raw_bubble = raw_bubble[:, :, 0]
            # ``clean_page`` receives local crops, but accepting a full-page
            # mask here keeps the helper safe for direct/legacy callers.
            if raw_bubble.shape[:2] == (height, width):
                raw_bubble = raw_bubble[y1:y2, x1:x2]
            bubble_local = _fit_local_mask(raw_bubble, box_h, box_w)

        if bubble_local is not None and cv2.countNonZero(bubble_local) >= 8:
            bubble_region = bubble_page[y1:y2, x1:x2]
            np.maximum(bubble_region, bubble_local, out=bubble_region)
            allowed = cv2.erode(
                bubble_local, np.ones((3, 3), dtype=np.uint8), iterations=guard
            )
            if cv2.countNonZero(allowed) < 8:
                # Very small/faint balloon: keep at least a 1px guard.
                allowed = cv2.erode(
                    bubble_local, np.ones((3, 3), dtype=np.uint8), iterations=1
                )
        else:
            # Legacy detector (eyecyre) has no segmentation mask.  Keep the old
            # box fallback, but still protect a border ring.
            legacy_box_page[y1:y2, x1:x2] = 255
            allowed = np.zeros((box_h, box_w), dtype=np.uint8)
            if box_h > 2 * guard + 2 and box_w > 2 * guard + 2:
                allowed[guard:box_h - guard, guard:box_w - guard] = 255
            else:
                allowed[:, :] = 255

        # Primary fix: lock the balloon interior to the detector's text hints.
        # This happens before ``allowed_page`` is updated, so the interior ink
        # supplement, per-box dilation, the global ``final_dilate`` pass and the
        # Gaussian feather are all confined to the hint region.  A face or any
        # artwork inside the same balloon can no longer reach the final mask.
        use_hint_clip = False
        if hint_local is not None:
            clipped = cv2.bitwise_and(allowed, hint_local)
            if cv2.countNonZero(clipped) >= 8:
                allowed = clipped
                use_hint_clip = True

        allowed_region = allowed_page[y1:y2, x1:x2]
        np.maximum(allowed_region, allowed, out=allowed_region)

        # Reuse KERYX's existing lettering detectors; do not introduce OCR.
        letter_mask = _dark_box_letter_mask(image_bgr, (x1, y1, x2, y2))
        if letter_mask is None:
            letter_mask = _light_box_letter_mask(image_bgr, (x1, y1, x2, y2), shape)

        # Some detectors label a big block of lettering printed over artwork as
        # a balloon.  Letters-only cannot erase that (no paper, no dark strip),
        # so retry inside the child ``text_bubble`` box, which is the real text.
        from_hint = False
        if letter_mask is None and hint_boxes:
            for hb in hint_boxes:
                hm = _dark_box_letter_mask(image_bgr, hb)
                if hm is None:
                    hm = _light_box_letter_mask(image_bgr, hb, "rect")
                if hm is not None:
                    letter_mask = hm
                    from_hint = True
                    break
        crop_gray = cv2.cvtColor(image_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        light_box = float((crop_gray < 90).mean()) < 0.45

        if letter_mask is None:
            # A dense/small bubble can make the component filters reject the
            # whole lettering block.  For a light bubble the interior ink
            # supplement below still recovers it; a dark narration strip has
            # no such fallback, so keep the old skip there.
            if not light_box:
                continue
            local_text = np.zeros((box_h, box_w), dtype=np.uint8)
        else:
            mx, my, local_text = letter_mask
            if from_hint:
                # Hint masks are already at their true size; never rescale them.
                placed = np.zeros((box_h, box_w), dtype=np.uint8)
                ox, oy = max(0, mx - x1), max(0, my - y1)
                hh = min(local_text.shape[0], box_h - oy)
                ww = min(local_text.shape[1], box_w - ox)
                if hh <= 0 or ww <= 0:
                    continue
                placed[oy:oy + hh, ox:ox + ww] = local_text[:hh, :ww]
                local_text = placed
            else:
                local_text = _fit_local_mask(local_text, box_h, box_w)
                # Existing detectors always return a crop anchored at the box
                # origin.  Keep an explicit offset path for future letter-mask
                # implementations.
                if (mx, my) != (x1, y1):
                    placed = np.zeros((box_h, box_w), dtype=np.uint8)
                    ox, oy = max(0, mx - x1), max(0, my - y1)
                    hh = min(local_text.shape[0], box_h - oy)
                    ww = min(local_text.shape[1], box_w - ox)
                    if hh <= 0 or ww <= 0:
                        continue
                    placed[oy:oy + hh, ox:ox + ww] = local_text[:hh, :ww]
                    local_text = placed

        # Interior ink supplement.  On small or tightly-packed bubbles the
        # glyphs touch the balloon rim, so the connected component merges with
        # the outline and the letter detector drops it as a border line —
        # leaving the original English behind.  ``allowed`` is the eroded
        # balloon interior (the rim is excluded), so any high-contrast stroke
        # inside it is lettering, not the outline.  Add those strokes back.
        strokes = _light_ink_strokes(crop_gray)
        if light_box:
            supplement = cv2.bitwise_and(strokes, allowed)
            total_cc, cc_labels, cc_stats, _cc = cv2.connectedComponentsWithStats(
                supplement, connectivity=8
            )
            cleaned = np.zeros_like(supplement)
            for cc_idx in range(1, total_cc):
                if cc_stats[cc_idx, cv2.CC_STAT_AREA] >= 3:
                    cleaned[cc_labels == cc_idx] = 255
            n_allowed = cv2.countNonZero(allowed)
            if n_allowed:
                coverage = cv2.countNonZero(cleaned) / float(n_allowed)
                # Do not swallow a genuine drawing that fills the interior.
                if 0.0 < coverage <= 0.60:
                    local_text = cv2.bitwise_or(local_text, cleaned)

        # Fallback only when no usable hint exists.  It rejects artwork-sized
        # components relative to the page glyph scale, so a face in a balloon
        # without a text hint is still protected.  It is deliberately NOT used
        # inside hints: large brush SFX there look like artwork and must remain
        # erasable.
        if light_box and not use_hint_clip:
            local_text = _filter_artwork_components(
                local_text, strokes, allowed, box_w, box_h,
                glyph_dim, page_med_area,
            )

        text_region = text_page[y1:y2, x1:x2]
        np.maximum(text_region, local_text, out=text_region)
        final_local = cv2.bitwise_and(local_text, allowed)
        if cv2.countNonZero(final_local) < 4:
            continue
        # The letter detector only catches the dense ink, so the faint smear /
        # tint ghost left at each glyph's edge survives and shows as a dirty
        # residue.  Grow the letters a little, still clipped to the bubble
        # interior, so that residue is erased too without touching the outline.
        final_local = cv2.dilate(
            final_local, np.ones((3, 3), dtype=np.uint8), iterations=3
        )
        final_local = cv2.bitwise_and(final_local, allowed)
        found_text += 1
        final_region = final[y1:y2, x1:x2]
        np.maximum(final_region, final_local, out=final_region)

    # Stage 2: free text (outside balloons) -> full rectangle, minus the lock.
    for idx, raw_box in enumerate(boxes):
        if modes[idx] != "free":
            continue
        fx1, fy1, fx2, fy2 = [int(v) for v in raw_box]
        fx1, fy1 = max(0, fx1), max(0, fy1)
        fx2, fy2 = min(width, fx2), min(height, fy2)
        if fx2 - fx1 < 8 or fy2 - fy1 < 8:
            continue
        pad = max(3, int(min(fx2 - fx1, fy2 - fy1) * 0.03))
        rx1, ry1 = max(0, fx1 - pad), max(0, fy1 - pad)
        rx2, ry2 = min(width, fx2 + pad), min(height, fy2 + pad)
        rect = np.zeros((height, width), dtype=np.uint8)
        # Prefer one tight rectangle per text line (the lettering colour is found
        # automatically); fall back to the whole detector box when in doubt, so
        # unusual SFX styles are still erased completely.
        line_rects = _free_text_line_rects(image_bgr, (fx1, fy1, fx2, fy2))
        if line_rects:
            line_pad = min(pad, 3)  # line rectangles already carry their own margin
            for lx1, ly1, lx2, ly2 in line_rects:
                rect[max(ry1, ly1 - line_pad):min(ry2, ly2 + line_pad),
                     max(rx1, lx1 - line_pad):min(rx2, lx2 + line_pad)] = 255
        else:
            rect[ry1:ry2, rx1:rx2] = 255
        full_area = cv2.countNonZero(rect)
        rect = cv2.bitwise_and(rect, cv2.bitwise_not(locked))
        # A "free" detection that mostly sits on a balloon is a class conflict,
        # not outside text: drop it instead of nibbling the balloon.
        if cv2.countNonZero(rect) < max(50, int(full_area * 0.5)):
            continue
        np.maximum(final, rect, out=final)
        # ``allowed_page`` clips dilation/feather later, so free pixels must be
        # allowed; the lock already kept them off every balloon outline.
        np.maximum(allowed_page, rect, out=allowed_page)
        np.maximum(box_page, rect, out=box_page)
        found_text += 1

    # Build the protected mask from the union after all boxes have been seen;
    # overlapping balloons must not mark each other's interior as protected.
    protected_page = np.where(
        (box_page > 0) & (allowed_page == 0), 255, 0
    ).astype(np.uint8)

    if found_text == 0:
        debug_masks = None
        if debug:
            debug_masks = {
                "bubble": bubble_page,
                "text": text_page,
                "protected": protected_page,
                "allowed": allowed_page,
                "final": final,
            }
        return final, debug_masks

    if final_dilate > 0:
        final = cv2.dilate(
            final, np.ones((3, 3), dtype=np.uint8), iterations=final_dilate
        )
    # Never let dilation or feathering cross into the outline ring.
    final = cv2.bitwise_and(final, allowed_page)
    feather = float(getattr(config, "MASK_FEATHER", 2.0) or 0.0)
    feather = max(0.0, min(2.0, feather))
    if feather > 0:
        softened = cv2.GaussianBlur(final, (0, 0), feather)
        final = np.minimum(softened, allowed_page)

    debug_masks = None
    if debug:
        debug_masks = {
            "bubble": bubble_page,
            "text": text_page,
            "protected": protected_page,
            "allowed": allowed_page,
            "final": final,
        }
    return final, debug_masks


def _save_mask_debug(
    image_bgr: np.ndarray,
    masks: dict,
    cleaned_bgr: Optional[np.ndarray] = None,
    key: Optional[str] = None,
):
    """Write inspectable debug images for one page."""
    try:
        data_dir = getattr(getattr(config, "config_manager", None), "data_dir", "")
        if not data_dir:
            data_dir = os.path.join(config.ROOT_DIR, "data")
        out_dir = os.path.join(data_dir, "cache", "debug_masks")
        os.makedirs(out_dir, exist_ok=True)
        stem = str(key or "page")[:16]
        cv2.imwrite(os.path.join(out_dir, f"{stem}_original.png"), image_bgr)
        for name in ("bubble", "text", "protected", "allowed", "final"):
            arr = masks.get(name)
            if arr is not None:
                cv2.imwrite(os.path.join(out_dir, f"{stem}_{name}.png"), arr)

        overlay = image_bgr.copy()
        colors = {
            "bubble": (0, 255, 0),      # green
            "text": (0, 0, 255),        # red
            "protected": (255, 0, 0),   # blue
            "final": (255, 0, 255),     # magenta
        }
        for name, color in colors.items():
            arr = masks.get(name)
            if arr is None:
                continue
            hit = arr > _ALPHA_FLOOR
            overlay[hit] = color
        cv2.imwrite(os.path.join(out_dir, f"{stem}_overlay.png"), overlay)
        if cleaned_bgr is not None:
            cv2.imwrite(os.path.join(out_dir, f"{stem}_cleaned.png"), cleaned_bgr)
    except Exception as exc:
        print(f"  [Inpaint] Debug mask write failed: {exc}")


def _inpainter_for(spec):
    """Create the inpainter for a registry spec without loading the model."""
    if spec.family == "lama":
        return LamaInpainter.instance(spec.model_id)
    if spec.family == "lama_torch":
        return TorchLamaInpainter.instance(spec.model_id)
    return FixedInpaintModel.instance(spec.model_id)


def unload_inpaint_models() -> bool:
    """Release cached inpaint model sessions and CUDA weights after a batch."""
    import gc

    released = False
    for model_class in (LamaInpainter, TorchLamaInpainter, FixedInpaintModel):
        with model_class._instance_lock:
            instances = list(model_class._instances.values())
        for instance in instances:
            with instance._lock:
                if isinstance(instance, TorchLamaInpainter):
                    model = instance._model
                    if model is not None:
                        released = True
                        try:
                            model.to("cpu")
                        except Exception:
                            pass
                    instance._model = None
                    torch = instance._torch
                    instance._device = "unloaded"
                    instance._provider_name = "unloaded"
                    instance._provider_note = ""
                    if torch is not None:
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
                elif isinstance(instance, LamaInpainter):
                    if instance._session is not None:
                        released = True
                    instance._session = None
                    instance._input_names = []
                    instance._provider_name = "unloaded"
                    instance._provider_note = ""
                else:
                    if instance._session is not None:
                        released = True
                    instance._session = None
                    instance._inputs = []
                    instance._provider_name = "unloaded"
    gc.collect()
    return released


def _onnx_fallback(spec):
    """Return (spec, inpainter) for the ONNX fallback, or None.

    Only the torch backend falls back automatically.  If the user explicitly
    selected ONNX (or another model), a missing file is reported as usual.
    """
    if spec.family != "lama_torch":
        return None
    fallback_spec = inpaint_spec("lama_manga")
    fallback = LamaInpainter.instance(fallback_spec.model_id)
    if not fallback.is_available:
        return None
    return fallback_spec, fallback


def _flatten_paper_bubbles(
    image_bgr: np.ndarray,
    cleaned_bgr: np.ndarray,
    final_mask: np.ndarray,
    boxes: Sequence[Tuple[int, int, int, int]] = (),
    masks: Optional[Sequence[np.ndarray]] = None,
    box_modes: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Fill erased lettering with flat paper colour where the paper is plain white.

    LaMa invents strokes (eyes, lines, smears) when it fills a large masked
    block inside an empty white balloon, because it borrows context from the
    artwork outside the balloon.  The decision is made per connected piece of
    the final mask: a ring of original pixels just outside the piece is
    sampled (restricted to the balloon interior when a segmentation mask is
    known, so outline and outside artwork do not count), and when that ring is
    flat paper the piece is overwritten with the paper colour.  Pieces over
    screentone or artwork have a mixed ring and keep the LaMa result.
    """
    if not bool(getattr(config, "PAPER_FLATTEN", True)):
        return cleaned_bgr

    hard = (np.asarray(final_mask) > 0).astype(np.uint8)
    if not hard.any():
        return cleaned_bgr
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    kernel = np.ones((3, 3), np.uint8)

    # Free-text rectangles (text outside balloons, usually SFX over artwork) must
    # keep the plain LaMa result: painting them with a flat colour would turn the
    # faint lines/tone inside the rectangle into a visible white box.  Only the
    # lettering of real balloons is flattened.
    if box_modes is not None:
        for idx, raw_box in enumerate(boxes or ()):
            if idx >= len(box_modes) or not box_modes[idx]:
                continue
            if str(box_modes[idx]).strip().lower() != "free":
                continue
            fx1, fy1, fx2, fy2 = [int(v) for v in raw_box]
            pad = max(3, int(min(fx2 - fx1, fy2 - fy1) * 0.03)) + 3
            hard[max(0, fy1 - pad):min(height, fy2 + pad),
                 max(0, fx1 - pad):min(width, fx2 + pad)] = 0
        if not hard.any():
            return cleaned_bgr

    # Page-level balloon interior (segmentation mask eroded off the outline).
    interior_page = np.zeros((height, width), dtype=np.uint8)
    for idx, raw_box in enumerate(boxes or ()):
        if masks is None or idx >= len(masks) or masks[idx] is None:
            continue
        if box_modes is not None and idx < len(box_modes) and box_modes[idx]:
            if str(box_modes[idx]).strip().lower() == "free":
                continue
        x1, y1, x2, y2 = [int(v) for v in raw_box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        arr = np.asarray(masks[idx])
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        if arr.shape[:2] == (height, width):
            arr = arr[y1:y2, x1:x2]
        local = _fit_local_mask(arr, y2 - y1, x2 - x1)
        if cv2.countNonZero(local) < 64:
            continue
        local = cv2.erode(local, kernel, iterations=2)
        region = interior_page[y1:y2, x1:x2]
        np.maximum(region, local, out=region)
    have_interior = bool(interior_page.any())

    # Merge pieces separated by a few px so one lettering block is judged once.
    joined = cv2.morphologyEx(hard, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    total, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)

    out = cleaned_bgr.astype(np.float32)
    soft = np.asarray(final_mask).astype(np.float32) / 255.0
    changed = False

    for comp in range(1, total):
        x, y, w, h, area = [int(v) for v in stats[comp]]
        if area < 20:
            continue
        ring_px = 6 if have_interior else 4
        pad = ring_px + 4
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(width, x + w + pad), min(height, y + h + pad)
        piece = (labels[y1:y2, x1:x2] == comp).astype(np.uint8)
        erased = piece & hard[y1:y2, x1:x2]
        grown = cv2.dilate(piece, kernel, iterations=ring_px)
        others = hard[y1:y2, x1:x2] & (1 - piece)
        ring = (grown > 0) & (piece == 0) & (others == 0)
        g = gray[y1:y2, x1:x2]

        inside = ring & (interior_page[y1:y2, x1:x2] > 0) if have_interior else None
        if inside is not None and int(inside.sum()) >= 60:
            ring, bright_min, mid_max, dark_max = inside, 0.85, 0.10, 0.10
        else:
            bright_min, mid_max, dark_max = 0.80, 0.10, 0.20
        if int(ring.sum()) < 60:
            continue
        ring_gray = g[ring]
        bright = float((ring_gray >= 200).mean())
        mid = float(((ring_gray >= 100) & (ring_gray < 200)).mean())
        dark = float((ring_gray < 100).mean())
        if bright < bright_min or mid > mid_max or dark > dark_max:
            continue  # screentone / artwork: keep the LaMa result
        paper = ring & (g >= 200)
        if int(paper.sum()) < 40 or float(g[paper].std()) > 12.0:
            continue
        colour = np.median(
            image_bgr[y1:y2, x1:x2][paper].reshape(-1, 3), axis=0
        ).astype(np.float32)
        alpha = (soft[y1:y2, x1:x2] * (erased > 0))[:, :, None]
        region = out[y1:y2, x1:x2]
        out[y1:y2, x1:x2] = alpha * colour[None, None, :] + (1.0 - alpha) * region
        changed = True

    if not changed:
        return cleaned_bgr
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# Cache status counters for compact per-wave logging.
_inpaint_stats_lock = threading.Lock()
_inpaint_stats = {"hits": 0, "misses": 0, "saved": 0}


def reset_inpaint_cache_stats() -> None:
    with _inpaint_stats_lock:
        _inpaint_stats.update(hits=0, misses=0, saved=0)


def get_inpaint_cache_stats() -> dict:
    with _inpaint_stats_lock:
        return dict(_inpaint_stats)


def _bump_inpaint_stat(name: str) -> None:
    with _inpaint_stats_lock:
        _inpaint_stats[name] = _inpaint_stats.get(name, 0) + 1


def clean_page(
    image_pil: Image.Image,
    boxes: Sequence[Tuple[int, int, int, int]],
    shapes: Optional[Sequence[str]] = None,
    masks: Optional[Sequence[np.ndarray]] = None,
    box_modes: Optional[Sequence[str]] = None,
    text_hints: Optional[Sequence[Sequence[Tuple[int, int, int, int]]]] = None,
) -> Optional[Image.Image]:
    """Inpaint every bubble box on one page. Returns None when unavailable.

    ``box_modes`` selects the masking stage per box: ``"bubble"`` (default)
    keeps the balloon and erases only its lettering; ``"free"`` erases the
    whole box, for text printed outside any balloon.  Bubble boxes are locked
    first so free rectangles can never touch a balloon outline.

    Results are cached on disk (``data/cache/inpaint``) keyed by page pixels,
    boxes, mask settings and model file, so iterating on translation settings
    does not re-run LaMa (10-20 s per page).  Cache images are lossless: WebP
    by default, PNG as fallback (and for entries written by older versions).
    """
    model_id = str(
        getattr(config, "INPAINT_MODEL", "lama_manga_torch") or "lama_manga_torch"
    ).lower()
    spec = inpaint_spec(model_id)
    inpainter = _inpainter_for(spec)

    # Torch is the primary backend, but ONNX is the safety net.  If the
    # SafeTensors file is missing, pick ONNX before the cache key so the
    # cached result also belongs to the backend that really ran.
    if spec.family == "lama_torch" and not inpainter.is_available:
        fallback = _onnx_fallback(spec)
        if fallback is not None:
            print(
                f"  [Inpaint] {spec.label} tidak tersedia; "
                f"fallback ke {fallback[0].label}."
            )
            spec, inpainter = fallback
    if not inpainter.is_available:
        return None

    use_cache = bool(getattr(config, "INPAINT_CACHE", True))
    cache_base = None
    if use_cache:
        cache_base = os.path.join(
            _cache_dir(),
            _cache_key(
                image_pil, boxes, shapes, masks=masks, model_id=spec.model_id,
                box_modes=box_modes, text_hints=text_hints,
            ),
        )
        # New entries are lossless WebP (same pixels, ~40% of PNG size); files
        # written by older versions are still PNG, so look for both.
        for ext in (".webp", ".png"):
            candidate = cache_base + ext
            if os.path.isfile(candidate):
                try:
                    cached = Image.open(candidate).convert("RGB")
                    _bump_inpaint_stat("hits")
                    return cached
                except Exception:
                    pass

    image_rgb = np.array(image_pil.convert("RGB"))
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    debug = bool(getattr(config, "INPAINT_DEBUG_MASKS", False))
    mask, debug_masks = build_inpaint_masks(
        image_bgr, boxes, shapes=shapes, bubble_masks=masks, debug=debug,
        box_modes=box_modes, text_hints=text_hints,
    )
    if not mask.any():
        if debug and debug_masks is not None:
            key = os.path.basename(cache_base) if cache_base else None
            _save_mask_debug(image_bgr, debug_masks, key=key)
        return None

    _bump_inpaint_stat("misses")

    # Loading can fail even when the file exists (torch/safetensors missing,
    # incompatible weights, etc.).  In that case use ONNX once, and do not
    # write its result under the torch cache key.
    if not inpainter.ensure_loaded():
        fallback = _onnx_fallback(spec)
        if fallback is not None and fallback[1].ensure_loaded():
            print(
                f"  [Inpaint] {spec.label} gagal dimuat; "
                f"fallback ke {fallback[0].label}."
            )
            spec, inpainter = fallback
            cache_base = None
        else:
            return None

    try:
        cleaned_bgr = inpainter.inpaint(image_bgr, mask)
    except Exception as exc:
        fallback = _onnx_fallback(spec)
        if fallback is None:
            raise
        print(
            f"  [Inpaint] {spec.label} gagal ({exc}); "
            f"fallback ke {fallback[0].label}."
        )
        if not fallback[1].ensure_loaded():
            return None
        spec, inpainter = fallback
        cache_base = None
        cleaned_bgr = inpainter.inpaint(image_bgr, mask)

    try:
        cleaned_bgr = _flatten_paper_bubbles(
            image_bgr, cleaned_bgr, mask, boxes, masks=masks, box_modes=box_modes
        )
    except Exception as exc:
        print(f"  [Inpaint] paper flatten dilewati ({exc}).")

    cleaned_rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)
    cleaned = Image.fromarray(cleaned_rgb)

    if debug and debug_masks is not None:
        key = os.path.basename(cache_base) if cache_base else None
        _save_mask_debug(image_bgr, debug_masks, cleaned_bgr=cleaned_bgr, key=key)

    if cache_base:
        try:
            os.makedirs(os.path.dirname(cache_base), exist_ok=True)
            _save_cache_image(cleaned, cache_base)
            _prune_cache(os.path.dirname(cache_base))
            _bump_inpaint_stat("saved")
        except Exception:
            pass
    return cleaned


def _save_cache_image(image: Image.Image, cache_base: str) -> str:
    """Write one cleaned page losslessly, preferring WebP over PNG.

    WebP lossless keeps the exact same pixels at roughly 40% of PNG's size.
    The PNG fallback covers builds without libwebp and pages taller than
    WebP's 16383 px limit.
    """
    try:
        image.save(cache_base + ".webp", format="WEBP", lossless=True, method=6)
        return cache_base + ".webp"
    except Exception:
        image.save(cache_base + ".png")
        return cache_base + ".png"


def inpaint_page_cv2(
    image_pil: Image.Image,
    boxes: Sequence[Tuple[int, int, int, int]],
    shapes: Optional[Sequence[str]] = None,
    masks: Optional[Sequence[np.ndarray]] = None,
    box_modes: Optional[Sequence[str]] = None,
    text_hints: Optional[Sequence[Sequence[Tuple[int, int, int, int]]]] = None,
) -> Optional[Image.Image]:
    """Model-free cleanup used when the selected AI Inpaint model is missing.

    Uses exactly the same lettering-only mask as :func:`clean_page`, but fills
    it with OpenCV's Telea inpaint.  This is intentionally not cached: once the
    real model is available the page must be reprocessed by LaMa.
    """
    image_rgb = np.array(image_pil.convert("RGB"))
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    mask, _ = build_inpaint_masks(
        image_bgr, boxes, shapes=shapes, bubble_masks=masks,
        box_modes=box_modes, text_hints=text_hints,
    )
    if not mask.any():
        return None
    cleaned_bgr = cv2.inpaint(image_bgr, mask, 3.0, cv2.INPAINT_TELEA)
    return Image.fromarray(cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB))


# ==========================================
# ✦ CLI HELPER ✦
# ==========================================
if __name__ == "__main__":
    import sys

    if "--download" in sys.argv:
        download_model(force="--force" in sys.argv)
    else:
        model_id = str(
            getattr(config, "INPAINT_MODEL", "lama_manga_torch") or "lama_manga_torch"
        ).lower()
        spec = inpaint_spec(model_id)
        path = default_model_path(spec.model_id)
        print(f"Inpaint model   : {spec.label} ({spec.model_id})")
        print(f"path            : {path}")
        print(f"installed       : {os.path.isfile(path)}")
        inpainter = _inpainter_for(spec)
        if inpainter.ensure_loaded():
            print(f"provider        : {inpainter.provider_name}")
            print(f"device note     : {inpainter.provider_note}")
        print("download with   : python -m keryx.core.services.inpaint_service --download")
