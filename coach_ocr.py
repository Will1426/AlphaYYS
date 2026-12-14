"""Select the local Windows OCR accelerator for the live coach."""
from functools import cached_property
from importlib import import_module
from pathlib import Path
import sys
from time import perf_counter


DIRECTML_DIR = Path(__file__).resolve().parent / ".venv" / "coach-directml"


def activate_directml():
    """Select the optional wheel before the vision readers import ONNX Runtime."""
    if sys.platform != "win32" or "onnxruntime" in sys.modules or not (DIRECTML_DIR / "onnxruntime").is_dir():
        return
    sys.path.insert(0, str(DIRECTML_DIR))
    try:
        import_module("onnxruntime")
    except (ImportError, OSError):
        # A wheel with an incompatible ABI must not shadow the project's CPU runtime.
        for key in tuple(sys.modules):
            if key.startswith("onnxruntime."):
                sys.modules.pop(key)
    finally:
        sys.path.remove(str(DIRECTML_DIR))


class CoachOCR:
    def __init__(self, device="auto"):
        from onnxruntime import get_available_providers
        from rapidocr_onnxruntime import RapidOCR
        self.require_gpu = device == 'dml'
        self.fallback_reason = None
        self.create = RapidOCR
        self.options = dict(intra_op_num_threads=1, inter_op_num_threads=1, rec_batch_num=24)
        if device != "cpu" and "DmlExecutionProvider" in get_available_providers():
            try:
                self.engine = self.create(**self.options, det_use_dml=True, cls_use_dml=True, rec_use_dml=True)
                if self.backend != "CPU":
                    return
            except Exception:
                # A provider may be listed even when this adapter rejects the model.
                pass
            self.fallback_reason = "DirectML 加载失败"
        if self.require_gpu:
            raise RuntimeError("指定的 DirectML 识别不可用")
        self.engine = self.create(**self.options)

    @property
    def backend(self):
        primary = self.engine.text_rec.session.session.get_providers()[0]
        return "GPU · DirectML" if primary == "DmlExecutionProvider" else "CPU"

    def verify_digits(self):
        """Exercise a real batch, including drivers that return empty text without raising."""
        import cv2 as cv
        import numpy as np
        expected = ("0/8", "3/8", "7/8")
        images = [cv.putText(np.zeros((64,142,3),np.uint8), text, (10,50),
                             cv.FONT_HERSHEY_SIMPLEX, 1.9, (255,255,255), 3, cv.LINE_AA)
                  for text in expected]
        for _ in range(2):
            start = perf_counter()
            results = self.text_rec(images)[0]
            elapsed = round(1000 * (perf_counter()-start))
            if (len(results)==len(expected) and all(
                    text==truth and confidence >= .90
                    for (text, confidence), truth in zip(results,expected))):
                return elapsed
            if self.backend == "CPU" or self.require_gpu:
                break
            self.fallback_reason = "DirectML 数字自检未通过"
            self.engine = self.create(**self.options)
        raise ValueError("文字识别数字自检未通过，请检查安装目录或显卡驱动。")

    @cached_property
    def roster_recognizer(self):
        # Nameplates also decode per-glyph probabilities against the roster.
        # Keep that decoder and its original CPU numerics for close matches.
        if self.require_gpu or self.backend == "CPU":
            return self.engine.text_rec
        return self.create(**self.options).text_rec

    def _read(self, inputs, *, crops):
        try:
            return self.engine.text_rec(inputs) if crops else self.engine(inputs)
        except Exception:
            if self.require_gpu or self.backend == "CPU":
                raise
            # Retry this observation if Windows resets the adapter during a match.
            self.fallback_reason = "DirectML 运行异常"
            self.engine = self.create(**self.options)
            return self.engine.text_rec(inputs) if crops else self.engine(inputs)

    def text_rec(self, crops):
        return self._read(crops, crops=True)

    def __call__(self, image):
        return self._read(image, crops=False)
