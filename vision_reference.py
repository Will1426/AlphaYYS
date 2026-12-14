"""Read only the shipped numeric calibration. Missing or modified data gives no evidence."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

FILE = "vision-signatures.npz"
SIZE = 4122547
DIGEST = "50bc5c5c1e8e404f140e42597bfa77373f72b10bc7f8788f54eac6907b76eb54"


def verified(blob):
    return len(blob) == SIZE and sha256(blob).hexdigest() == DIGEST


def load(path):
    import numpy as np
    try:
        if path.is_symlink() or path.stat().st_size != SIZE:
            return {}
        blob = path.read_bytes()
        if not verified(blob):
            return {}
        with np.load(BytesIO(blob), allow_pickle=False) as data:
            return dict(data)
    except (OSError, ValueError, EOFError):
        return {}


@lru_cache(maxsize=1)
def bank():
    return load(Path(__file__).with_name(FILE))


@lru_cache(maxsize=5)
def vectors(key):
    # Quantized PCA coefficients for the same centered, normalized feature
    # space used by the live detectors. Keep the original thresholds.
    import cv2 as cv
    import numpy as np
    data = bank()
    def restore(part):
        name = key + "_" + part
        return data[name].astype(np.float32) * data[name + "_unit"]
    x = cv.gemm(restore("scores"), restore("basis"), 1., None, 0., flags=cv.GEMM_2_T)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    x.setflags(write=False)
    return x


def levels(key, step=16):
    data = bank().get(key)
    if data is not None:
        return data * step + step // 2


@lru_cache(maxsize=1)
def anchors():
    import cv2 as cv
    out = {}
    for key in bank():
        if key.startswith("ui_"):
            name = key[3:]
            x = levels(key)
            out[name] = cv.cvtColor(x, cv.COLOR_GRAY2BGR) if name in ("draft", "detail", "gear") else x
    return out


def skill_data():
    info = bank().get("skills")
    if info is None:
        return [], None
    rows = [dict(owner=unit, name=name, type=kind, source_skill_id=source,
                 source_image_id=icon, official_skill_id=sid,
                 mean_level=int(mean), bright_level=int(high))
            for unit, name, kind, source, icon, sid, mean, high in info.tolist()]
    return rows, vectors("skill").reshape(len(rows), 45, 144)
