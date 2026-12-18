"""KERYX bubble detector backends.

``YOLOONNX`` (in :mod:`keryx.core.yolo_onnx`) remains the original OpenCV-DNN
detect backend.  This module adds ONNX Runtime segmentation backends for the
newer MangaLens models while preserving the old ``predict()`` contract:

    detector.predict(source, conf=..., iou=...) -> [ONNXResult(boxes)]

Every box still exposes ``box.xyxy[0]``.  Segmentation boxes additionally carry
``box.mask`` (full-page uint8) and ``box.polygon`` (N x 2 int32) for the later
polygon/erase phases; the current translator can ignore them safely.
"""
from __future__ import annotations

import os
import threading
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

import keryx.core.config as config
from keryx.core.detector_models import (
    DetectorSpec,
    detector_spec,
    download_detector,
    is_detector_ready,
    resolve_detector_path,
)
from keryx.core.yolo_onnx import ONNXBox, ONNXResult, YOLOONNX


class OrtSegDetector:
    """YOLO segmentation detector backed by onnxruntime."""

    def __init__(self, model_path: str, spec: DetectorSpec, input_size: Optional[int] = None):
        self.model_path = model_path
        self.spec = spec
        self.model_id = spec.model_id
        self.model_label = spec.label
        self.is_segmentation = True
        self._input_size = int(input_size or spec.input_size or 640)
        self._session = None
        self._session_lock = threading.Lock()
        self._input_name = ""
        self._input_height = self._input_size
        self._input_width = self._input_size
        self._cache_key = None
        self._cache_outputs = None
        self._cache_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Session / preprocessing
    # ------------------------------------------------------------------
    def _ensure_session(self):
        if self._session is not None:
            return
        with self._session_lock:
            if self._session is not None:
                return
            try:
                import onnxruntime as ort
            except ImportError as exc:  # pragma: no cover - depends on install
                raise RuntimeError(
                    "onnxruntime is required for segmentation detection"
                ) from exc

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
            self._session = ort.InferenceSession(
                self.model_path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inp = self._session.get_inputs()[0]
            self._input_name = inp.name
            shape = inp.shape
            if len(shape) == 4:
                h, w = shape[2], shape[3]
                if isinstance(h, int) and isinstance(w, int):
                    self._input_height, self._input_width = h, w
                else:
                    self._input_height = self._input_width = int(self._input_size or 640)
            else:
                self._input_height = self._input_width = int(self._input_size or 640)

    @staticmethod
    def _read_image(source):
        if isinstance(source, str):
            img = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Could not read image from path: {source}")
            return img, ("path", os.path.abspath(source), os.path.getmtime(source))
        if hasattr(source, "convert"):  # PIL image
            return cv2.cvtColor(np.asarray(source.convert("RGB")), cv2.COLOR_RGB2BGR), ("pil", id(source))
        if not isinstance(source, np.ndarray):
            raise TypeError("source must be a path, PIL image, or numpy array")
        try:
            ptr = int(source.__array_interface__["data"][0])
        except Exception:
            ptr = id(source)
        return source, ("array", id(source), source.shape, str(source.dtype), ptr)

    def _letterbox(self, img):
        h, w = img.shape[:2]
        new_w, new_h = self._input_width, self._input_height
        r = min(new_w / max(1, w), new_h / max(1, h))
        resized_w = max(1, int(round(w * r)))
        resized_h = max(1, int(round(h * r)))
        pad_w = new_w - resized_w
        pad_h = new_h - resized_h
        dw, dh = pad_w / 2.0, pad_h / 2.0
        if (w, h) != (resized_w, resized_h):
            img = cv2.resize(img, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(
            img, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )
        return img, (r, r), (dw, dh)

    @staticmethod
    def _cache_matches(cache_key, key) -> bool:
        if cache_key is None or key is None:
            return False
        if cache_key[0] != key[0]:
            return False
        return cache_key == key

    def _run(self, img):
        key = getattr(img, "_keryx_cache_key", None)
        with self._cache_lock:
            if self._cache_matches(self._cache_key, key):
                return self._cache_outputs

        letterboxed, ratio, (dw, dh) = self._letterbox(img)
        rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
        tensor = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        tensor = np.ascontiguousarray(tensor)
        outputs = self._session.run(None, {self._input_name: tensor})

        with self._cache_lock:
            self._cache_key = key
            self._cache_outputs = outputs
        return outputs

    # ------------------------------------------------------------------
    # Postprocessing
    # ------------------------------------------------------------------
    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
        if len(boxes) == 0:
            return []
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.maximum(1.0, x2 - x1) * np.maximum(1.0, y2 - y1)
        order = scores.argsort()[::-1]
        keep: List[int] = []
        while order.size:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / np.maximum(1e-9, areas[i] + areas[rest] - inter)
            order = rest[iou <= iou_threshold]
        return keep

    @staticmethod
    def _clean_mask(binary: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Remove speckles, keep the largest component, fill holes."""
        if binary is None or binary.size == 0:
            return binary, None
        binary = (binary > 0).astype(np.uint8) * 255
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
        )
        total, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if total <= 1:
            return np.zeros_like(binary), None
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cleaned = (labels == best).astype(np.uint8) * 255
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(cleaned, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
        return cleaned, contours

    def _make_mask(self, proto: np.ndarray, coeffs: np.ndarray, box_input, box_original, page_shape):
        """Build a page-sized mask and polygon for one detection."""
        page_h, page_w = page_shape
        ox1, oy1, ox2, oy2 = [int(round(v)) for v in box_original]
        ox1, oy1 = max(0, ox1), max(0, oy1)
        ox2, oy2 = min(page_w, ox2), min(page_h, oy2)
        if ox2 - ox1 < 2 or oy2 - oy1 < 2:
            return None, None

        # Keep a small margin so a mask that touches the box edge is not clipped.
        bw, bh = ox2 - ox1, oy2 - oy1
        mx, my = max(3, int(round(bw * 0.10))), max(3, int(round(bh * 0.10)))
        ex1, ey1 = max(0, ox1 - mx), max(0, oy1 - my)
        ex2, ey2 = min(page_w, ox2 + mx), min(page_h, oy2 + my)
        ew, eh = ex2 - ex1, ey2 - ey1
        if ew < 2 or eh < 2:
            return None, None

        # Proto coordinates are a fixed fraction of the letterboxed input.
        # ``box_input`` is already in letterbox space; using the expanded
        # original box here would apply the inverse letterbox twice and shift
        # the mask into a different balloon.
        ph, pw = proto.shape[1:3]
        bx1, by1, bx2, by2 = [float(v) for v in box_input]
        scale_x = pw / float(max(1, self._input_width))
        scale_y = ph / float(max(1, self._input_height))
        in_w, in_h = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
        mx_in = max(2.0, in_w * 0.10)
        my_in = max(2.0, in_h * 0.10)
        ix1 = max(0.0, bx1 - mx_in)
        iy1 = max(0.0, by1 - my_in)
        ix2 = min(float(self._input_width), bx2 + mx_in)
        iy2 = min(float(self._input_height), by2 + my_in)
        px1 = max(0, min(pw - 1, int(np.floor(ix1 * scale_x))))
        py1 = max(0, min(ph - 1, int(np.floor(iy1 * scale_y))))
        px2 = max(px1 + 1, min(pw, int(np.ceil(ix2 * scale_x))))
        py2 = max(py1 + 1, min(ph, int(np.ceil(iy2 * scale_y))))

        mask_flat = coeffs.reshape(-1).astype(np.float32) @ proto.reshape(proto.shape[0], -1).astype(np.float32)
        mask_prob = 1.0 / (1.0 + np.exp(-np.clip(mask_flat, -40.0, 40.0)))
        mask_prob = mask_prob.reshape(ph, pw)[py1:py2, px1:px2]
        if mask_prob.size == 0:
            return None, None

        local_prob = cv2.resize(mask_prob, (ew, eh), interpolation=cv2.INTER_LINEAR)
        binary = (local_prob > 0.5).astype(np.uint8) * 255
        cleaned, _ = self._clean_mask(binary)

        if cv2.countNonZero(cleaned) < max(8, int(0.005 * ew * eh)):
            # Fall back to the expanded box; a segmentation model can lose a
            # very small or very faint balloon, but the detector still found it.
            local_mask = np.full((eh, ew), 255, dtype=np.uint8)
            polygon = np.array(
                [[ex1, ey1], [ex2 - 1, ey1], [ex2 - 1, ey2 - 1], [ex1, ey2 - 1]],
                dtype=np.int32,
            )
        else:
            local_mask = cleaned
            contours, _ = cv2.findContours(
                local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                return None, None
            contour = max(contours, key=cv2.contourArea)
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, max(0.5, 0.002 * peri), True)
            if approx is None or len(approx) < 3:
                approx = cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.int32)
            polygon = approx.reshape(-1, 2).astype(np.int32)
            polygon[:, 0] += ex1
            polygon[:, 1] += ey1

        full_mask = np.zeros((page_h, page_w), dtype=np.uint8)
        full_mask[ey1:ey2, ex1:ex2] = local_mask[:eh, :ew]
        return full_mask, polygon

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def predict(self, source, conf=0.25, iou=0.45, verbose=False):
        self._ensure_session()
        img, cache_key = self._read_image(source)
        # Store the key on a tiny wrapper-free side channel for _run(); the
        # attribute is not added to numpy arrays, which keeps callers' data
        # untouched.
        key = cache_key
        with self._cache_lock:
            cached = self._cache_matches(self._cache_key, key)
            outputs = self._cache_outputs if cached else None
        if outputs is None:
            letterboxed, ratio, pad = self._letterbox(img)
            self._last_ratio = ratio
            self._last_pad = pad
            rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
            tensor = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
            tensor = np.ascontiguousarray(tensor)
            outputs = self._session.run(None, {self._input_name: tensor})
            with self._cache_lock:
                self._cache_key = key
                self._cache_outputs = outputs
        else:
            # The cache is reused for the three confidence stages.  The
            # letterbox transform is deterministic, but it is cheap to rebuild
            # the padding values rather than storing them with the cache.
            h, w = img.shape[:2]
            r = min(self._input_width / max(1, w), self._input_height / max(1, h))
            self._last_ratio = (r, r)
            self._last_pad = (
                (self._input_width - w * r) / 2.0,
                (self._input_height - h * r) / 2.0,
            )

        # Locate the detection tensor and the mask prototype by shape.  The
        # standard Ultralytics export order is detect then proto, but checking
        # shapes makes dynamic/export variants harmless.
        det = None
        proto = None
        for out in outputs:
            arr = np.asarray(out)
            if arr.ndim == 4 and arr.shape[1] == 32:
                proto = arr[0]
            elif arr.ndim == 3:
                det = arr[0]
        if det is None:
            return [ONNXResult([])]
        if det.shape[0] < det.shape[1] and det.shape[0] < 256:
            det = det.T
        if det.shape[1] < 5:
            return [ONNXResult([])]

        boxes_raw = det[:, :4].astype(np.float32)
        scores = det[:, 4].astype(np.float32)
        if det.shape[1] >= 5 + 32:
            coeffs_all = det[:, 5:5 + 32].astype(np.float32)
        else:
            coeffs_all = None

        valid = scores >= float(conf)
        boxes_raw = boxes_raw[valid]
        scores = scores[valid]
        if coeffs_all is not None:
            coeffs_all = coeffs_all[valid]
        if boxes_raw.size == 0:
            return [ONNXResult([])]

        cx, cy, bw, bh = (
            boxes_raw[:, 0], boxes_raw[:, 1], boxes_raw[:, 2], boxes_raw[:, 3],
        )
        xyxy = np.stack(
            [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], axis=1
        ).astype(np.float32)
        keep = self._nms(xyxy, scores, float(iou))
        if not keep:
            return [ONNXResult([])]

        h_orig, w_orig = img.shape[:2]
        r, _ = self._last_ratio
        dw, dh = self._last_pad
        onnx_boxes = []
        for idx in keep:
            ix1, iy1, ix2, iy2 = xyxy[idx]
            x1 = (ix1 - dw) / max(1e-9, r)
            y1 = (iy1 - dh) / max(1e-9, r)
            x2 = (ix2 - dw) / max(1e-9, r)
            y2 = (iy2 - dh) / max(1e-9, r)
            x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
            x2, y2 = min(w_orig, int(round(x2))), min(h_orig, int(round(y2)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue

            mask = None
            polygon = None
            if proto is not None and coeffs_all is not None:
                try:
                    mask, polygon = self._make_mask(
                        proto, coeffs_all[idx], (ix1, iy1, ix2, iy2),
                        (x1, y1, x2, y2), (h_orig, w_orig),
                    )
                except Exception as exc:
                    if verbose:
                        print(f"[detector] mask extraction failed: {exc}")
            if polygon is None:
                polygon = np.array(
                    [[x1, y1], [x2 - 1, y1], [x2 - 1, y2 - 1], [x1, y2 - 1]],
                    dtype=np.int32,
                )
            onnx_boxes.append(
                ONNXBox([x1, y1, x2, y2], score=float(scores[idx]), mask=mask, polygon=polygon)
            )

        return [ONNXResult(onnx_boxes)]


class LegacyDetector(YOLOONNX):
    """The original eyecyre detector with a stable metadata surface."""

    is_segmentation = False

    def __init__(self, model_path: str, spec: Optional[DetectorSpec] = None):
        super().__init__(model_path)
        self.model_id = (spec.model_id if spec else "eyecyre")
        self.model_label = (spec.label if spec else "eyecyre (fast, fallback)")


class RTDetrDetector:
    """Class-aware RT-DETR v2 detector (bubble / text_bubble / text_free).

    Returns the same ``ONNXResult`` contract as the ONNX backends, but every
    box carries ``class_id`` so the translator can build translation units:
    a balloon plus the text inside it is one unit, while ``text_free`` is text
    printed outside any balloon.
    """

    is_segmentation = False
    is_class_aware = True

    def __init__(self, model_dir: str, spec: Optional[DetectorSpec] = None):
        self.model_dir = model_dir
        self.spec = spec
        self.model_id = spec.model_id if spec else "rtdetr_v2"
        self.model_label = spec.label if spec else "RTDetrV2"
        self.is_class_aware = True
        self.is_segmentation = False
        self._processor = None
        self._model = None
        self._torch = None
        self._device = "cpu"
        self._device_override: Optional[str] = None
        # The inverted white-on-black narration pass runs on the same page as
        # the normal detection, before the model is unloaded.  Set by the
        # translator so a batch never re-loads the whole model for it.
        self._dark_pass_done = False
        self._lock = threading.Lock()

    def _pick_device(self, has_cuda: bool, torch) -> str:
        """Pick CPU or CUDA for detection.

        Detection is a single forward pass per page, while LaMa only runs
        after it.  ``translator`` unloads this model as soon as the page's
        units are built, so on a small GPU (GT 1030, 2 GB) the detector and
        LaMa take turns instead of competing: ``auto`` therefore means CUDA
        whenever CUDA exists, and a detection OOM retries on CPU instead of
        failing the page.
        """
        if not has_cuda:
            return "cpu"
        if self._device_override:
            return self._device_override
        requested = str(getattr(config, "DETECTOR_DEVICE", "auto") or "auto").lower()
        if requested == "cpu":
            return "cpu"
        return "cuda"

    def _ensure_loaded(self):
        """Make the weights and the processor ready on the target device.

        ``unload`` keeps the weights in CPU RAM but drops the CUDA copy, so a
        model that is already in memory still has to be *re-placed* on the
        GPU.  Checking only ``self._model`` here used to skip that (and skip
        rebuilding a dropped processor), which made the next page fail with
        ``'NoneType' object is not callable``.
        """
        with self._lock:
            import torch
            from transformers import (
                RTDetrImageProcessor,
                RTDetrV2ForObjectDetection,
            )

            target = self._pick_device(torch.cuda.is_available(), torch)
            if self._processor is None:
                self._processor = RTDetrImageProcessor.from_pretrained(
                    self.model_dir
                )
            if self._model is None:
                self._model = RTDetrV2ForObjectDetection.from_pretrained(
                    self.model_dir
                ).eval()
                self._model.to(target)
                self._device = target
                print(
                    f"[Detector] {self.model_label}: RT-DETR di {self._device} "
                    f"({self.model_dir})"
                )
            elif self._device != target:
                # Weights survived unload in RAM: only move them back.
                self._model.to(target)
                self._device = target
                print(f"[Detector] {self.model_label}: RT-DETR kembali di {target}")
            self._torch = torch

    def unload(self):
        """Move the weights out of VRAM so LaMa can use the whole GPU.

        The weights stay in CPU RAM on purpose (the processor too), so the
        next page only copies them back to the GPU instead of re-reading
        171 MB from disk and re-importing transformers.  ``unload`` never
        remembers a device choice, so a later page still runs on CUDA.

        Safe to call repeatedly and from any thread.
        """
        with self._lock:
            if self._model is None:
                return True
            # CPU copy first: dropping the CUDA one then needs no allocator
            # headroom, and the next page loads straight from CPU.
            try:
                self._model.to("cpu")
            except Exception:
                # Out of RAM as well: drop everything and reload from disk.
                self._model = None
                self._processor = None
            if self._device == "cuda" and self._torch is not None:
                try:
                    self._torch.cuda.empty_cache()
                except Exception:
                    pass
            self._device = "cpu"
        try:
            import gc

            gc.collect()
        except Exception:
            pass
        return True

    @property
    def is_loaded(self) -> bool:
        """True while the weights are resident (RAM or VRAM)."""
        return self._model is not None

    @property
    def dark_pass_done(self) -> bool:
        """True once the inverted narration pass ran (and was unloaded)."""
        return self._dark_pass_done

    @dark_pass_done.setter
    def dark_pass_done(self, value) -> None:
        self._dark_pass_done = bool(value)

    @staticmethod
    def _is_oom(exc: BaseException, torch) -> bool:
        oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if oom is not None and isinstance(exc, oom):
            return True
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

    def predict(self, source, conf=0.25, iou=0.5, verbose=False, **kwargs):
        img, _signature = OrtSegDetector._read_image(source)
        try:
            self._ensure_loaded()
            return self._predict_on_device(img, conf)
        except Exception as exc:
            torch = self._torch
            if torch is None or not self._is_oom(exc, torch):
                raise
            # OOM can come from the GPU copy *or* the forward pass.  Either
            # way a CPU retry is far cheaper than losing the page, and LaMa
            # keeps the GPU it needs later.
            print(f"[Detector] {self.model_label}: CUDA OOM saat deteksi; ulang di CPU.")
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            with self._lock:
                self._device_override = "cpu"
                if self._model is not None and self._device != "cpu":
                    try:
                        self._model.to("cpu")
                    except Exception:
                        self._model = None
                        self._processor = None
                self._device = "cpu"
            self._ensure_loaded()
            return self._predict_on_device(img, conf)

    def _predict_on_device(self, img, conf):
        torch = self._torch
        from PIL import Image as _PILImage

        pil = _PILImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        inputs = self._processor(images=pil, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self._model(**inputs)

        target_sizes = torch.tensor([pil.size[::-1]], device=self._device)
        results = self._processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=float(conf)
        )

        boxes = []
        for result in results:
            for score, label, box in zip(
                result["scores"], result["labels"], result["boxes"]
            ):
                x1, y1, x2, y2 = [int(v) for v in box.tolist()]
                boxes.append(
                    ONNXBox(
                        [x1, y1, x2, y2],
                        score=float(score),
                        class_id=int(label),
                    )
                )
        return [ONNXResult(boxes)]


class YoloPtSegDetector:
    """PyTorch YOLO segmentation detector backed by Ultralytics (CUDA + unload)."""

    is_segmentation = True
    is_class_aware = False

    def __init__(self, model_path: str, spec: Optional[DetectorSpec] = None):
        self.model_path = model_path
        self.spec = spec
        self.model_id = spec.model_id if spec else "mangalens"
        self.model_label = spec.label if spec else "MangaLens (segmentasi PyTorch)"
        self._input_size = int(spec.input_size if spec and spec.input_size else 1600)
        self._model = None
        self._torch = None
        self._device = "cpu"
        self._device_override: Optional[str] = None
        self._lock = threading.Lock()

    def _pick_device(self, has_cuda: bool) -> str:
        if not has_cuda:
            return "cpu"
        if self._device_override:
            return self._device_override
        requested = str(getattr(config, "DETECTOR_DEVICE", "auto") or "auto").lower()
        return "cpu" if requested == "cpu" else "cuda"

    def _ensure_loaded(self):
        with self._lock:
            import torch
            from ultralytics import YOLO

            target = self._pick_device(torch.cuda.is_available())
            if self._model is None:
                self._model = YOLO(self.model_path)
                self._model.to(target)
                self._device = target
                print(
                    f"[Detector] {self.model_label}: PyTorch di {self._device} "
                    f"({self.model_path})"
                )
            elif self._device != target:
                self._model.to(target)
                self._device = target
            self._torch = torch

    def unload(self):
        """Move weights out of VRAM so LaMa / RT-DETR keep full GPU memory."""
        with self._lock:
            if self._model is None:
                return True
            try:
                self._model.to("cpu")
            except Exception:
                self._model = None
            if self._device == "cuda" and self._torch is not None:
                try:
                    self._torch.cuda.empty_cache()
                except Exception:
                    pass
            self._device = "cpu"
        try:
            import gc

            gc.collect()
        except Exception:
            pass
        return True

    def predict(self, source, conf=0.25, iou=0.5, verbose=False, **kwargs):
        img, _signature = OrtSegDetector._read_image(source)
        try:
            self._ensure_loaded()
            return self._predict_on_device(img, conf, iou, verbose)
        except Exception as exc:
            torch = self._torch
            if torch is None or not RTDetrDetector._is_oom(exc, torch):
                raise
            print(f"[Detector] {self.model_label}: CUDA OOM saat segmentasi; ulang di CPU.")
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            with self._lock:
                self._device_override = "cpu"
                if self._model is not None and self._device != "cpu":
                    try:
                        self._model.to("cpu")
                    except Exception:
                        self._model = None
                self._device = "cpu"
            self._ensure_loaded()
            return self._predict_on_device(img, conf, iou, verbose)

    def _predict_on_device(self, img, conf, iou, verbose):
        h_orig, w_orig = img.shape[:2]
        results = self._model.predict(
            img,
            imgsz=self._input_size,
            conf=float(conf),
            iou=float(iou),
            device=self._device,
            verbose=bool(verbose),
        )
        res = results[0]
        onnx_boxes = []
        if res.boxes is None or len(res.boxes) == 0:
            return [ONNXResult(onnx_boxes)]

        masks_data = res.masks.data if res.masks is not None else None
        xyxy_list = res.boxes.xyxy.cpu().numpy()
        conf_list = res.boxes.conf.cpu().numpy()
        cls_list = res.boxes.cls.cpu().numpy()

        for idx in range(len(xyxy_list)):
            x1, y1, x2, y2 = [int(round(v)) for v in xyxy_list[idx]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_orig, x2), min(h_orig, y2)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue

            mask = None
            polygon = None
            if masks_data is not None and idx < len(masks_data):
                m_np = (masks_data[idx].cpu().numpy() >= 0.5).astype(np.uint8) * 255
                if m_np.shape[:2] != (h_orig, w_orig):
                    m_np = cv2.resize(m_np, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
                mask = m_np
                contours, _ = cv2.findContours(
                    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if contours:
                    biggest = max(contours, key=cv2.contourArea)
                    eps = 0.015 * cv2.arcLength(biggest, True)
                    approx = cv2.approxPolyDP(biggest, eps, True).reshape(-1, 2)
                    if len(approx) >= 3:
                        polygon = approx.astype(np.int32)

            if polygon is None:
                polygon = np.array(
                    [[x1, y1], [x2 - 1, y1], [x2 - 1, y2 - 1], [x1, y2 - 1]],
                    dtype=np.int32,
                )

            onnx_boxes.append(
                ONNXBox(
                    [x1, y1, x2, y2],
                    score=float(conf_list[idx]),
                    mask=mask,
                    polygon=polygon,
                    class_id=int(cls_list[idx]),
                )
            )
        return [ONNXResult(onnx_boxes)]


def create_detector(
    model_id: Optional[str] = None,
    *,
    auto_download: bool = False,
    allow_fallback: bool = True,
    progress=None,
):
    """Create the configured detector, with a safe eyecyre fallback.

    ``auto_download`` is opt-in.  The GUI asks before downloading a large
    model; the command line can pass ``--download`` explicitly.
    """
    requested = (model_id or getattr(config, "BUBBLE_DETECTOR", "rtdetr_v2") or "rtdetr_v2").lower()
    spec = detector_spec(requested)

    if spec.model_id == "eyecyre":
        return LegacyDetector(resolve_detector_path("eyecyre"), spec)

    path = resolve_detector_path(spec.model_id)

    if spec.kind == "rtdetr":
        if not is_detector_ready(spec.model_id):
            if auto_download and spec.url:
                try:
                    path = download_detector(spec.model_id, progress=progress)
                except Exception as exc:
                    print(f"[Detector] Download {spec.model_id} gagal: {exc}")
            if not is_detector_ready(spec.model_id):
                if allow_fallback:
                    print(
                        f"[Detector] {spec.label} belum tersedia; memakai eyecyre. "
                        f"Unduh: python -m keryx.core.detector_models --download {spec.model_id}"
                    )
                    return LegacyDetector(
                        resolve_detector_path("eyecyre"), detector_spec("eyecyre")
                    )
                raise FileNotFoundError(f"Detector model not found: {path}")
        try:
            return RTDetrDetector(path, spec)
        except Exception as exc:
            if allow_fallback:
                print(f"[Detector] Gagal memuat {spec.label} ({exc}); memakai eyecyre.")
                return LegacyDetector(
                    resolve_detector_path("eyecyre"), detector_spec("eyecyre")
                )
            raise

    if not os.path.isfile(path):
        if auto_download and spec.url:
            try:
                path = download_detector(spec.model_id, progress=progress)
            except Exception as exc:
                print(f"[Detector] Download {spec.model_id} gagal: {exc}")
        if not os.path.isfile(path):
            if allow_fallback:
                print(
                    f"[Detector] {spec.label} belum tersedia; memakai eyecyre. "
                    f"Unduh: python -m keryx.core.detector_models --download {spec.model_id}"
                )
                return LegacyDetector(resolve_detector_path("eyecyre"), detector_spec("eyecyre"))
            raise FileNotFoundError(f"Detector model not found: {path}")

    if spec.kind == "yolo_pt":
        try:
            return YoloPtSegDetector(path, spec)
        except Exception as exc:
            if allow_fallback:
                print(f"[Detector] Gagal memuat {spec.label} ({exc}); memakai eyecyre.")
                return LegacyDetector(
                    resolve_detector_path("eyecyre"), detector_spec("eyecyre")
                )
            raise

    try:
        return OrtSegDetector(path, spec)
    except Exception as exc:
        if allow_fallback:
            print(f"[Detector] Gagal memuat {spec.label} ({exc}); memakai eyecyre.")
            return LegacyDetector(resolve_detector_path("eyecyre"), detector_spec("eyecyre"))
        raise


def detector_choices() -> List[Tuple[str, str]]:
    """Return ``(id, label)`` pairs for GUI combo boxes."""
    from keryx.core.detector_models import DETECTOR_SPECS

    return [(spec.model_id, spec.label) for spec in DETECTOR_SPECS.values()]
