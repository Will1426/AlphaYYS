from functools import cached_property
from time import perf_counter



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
        elif device != "cpu":
            self.fallback_reason = "DirectML 不可用"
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

    def warmup(self):
        """Prepare the HUD crop sizes and batch counts before consuming a live frame."""
        if self.backend == 'CPU':
            return
        import cv2 as cv
        import numpy as np
        # RapidOCR pads short text to a common width, but the batch dimension
        # changes when some tiles are already cached. verify_digits covers three.
        crops = [cv.putText(np.zeros((h, w, 3), np.uint8), '3', (w//4, h*3//4),
                            cv.FONT_HERSHEY_SIMPLEX, h/36, (255, 255, 255), 2, cv.LINE_AA)
                 for h, w in ((70, 124), (108, 134), (114, 408), (64, 142))]
        for count in (12, 10, 8, 7, 6, 5, 4, 2, 1):
            self.text_rec((crops * 3)[:count])
            if self.backend == 'CPU':
                self.verify_digits()
                break

    @property
    def label(self):
        return self.backend + (' · 已回退（G04）' if self.fallback_reason else '')

    @cached_property
    def roster_recognizer(self):
        # Nameplates also decode per-glyph probabilities against the roster.
        # Keep that decoder and its original CPU numerics for close matches.
        if self.require_gpu or self.backend == "CPU":
            return self.engine.text_rec
        return self.create(**self.options).text_rec

    def _read(self, inputs, *, crops):
        accelerated = self.backend != "CPU"
        try:
            result = self.engine.text_rec(inputs) if crops else self.engine(inputs)
            if accelerated and self.backend == "CPU":
                self.fallback_reason = "DirectML 已停用"
            return result
        except Exception:
            if self.require_gpu or not accelerated:
                raise
            # Retry this observation if Windows resets the adapter during a match.
            self.fallback_reason = "DirectML 运行异常"
            self.engine = self.create(**self.options)
            return self.engine.text_rec(inputs) if crops else self.engine(inputs)

    def text_rec(self, crops):
        return self._read(crops, crops=True)

    def __call__(self, image):
        return self._read(image, crops=False)
