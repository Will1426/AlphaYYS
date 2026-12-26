from functools import lru_cache
from pathlib import Path
import os
import re
import numpy as np
from PIL import Image, ImageFont
SYSTEM_WORDS = frozenset("反击 协战 抵抗 免疫 追击 暴击 效果抵抗 效果免疫 伤害吸收 吸收 驱散 行动结束 额外回合 伤害 免伤 反弹".split())



def literal(text):
    return "".join(re.findall(r"[\u3400-\u9fff?？□]", text or "")).replace("？", "?")



def skill_fragment(raw, skills):
    word = (raw or "").strip()
    return len(word) >= 2 and any(word in name for name in skills)



def conflicts(raw, skills):
    return literal(raw) in SYSTEM_WORDS or skill_fragment(raw, skills)



@lru_cache(maxsize=1)
def font():
    if os.name == "nt":
        windows = os.environ.get("SystemRoot")
        paths = [Path(windows) / "Fonts" / family for family in ("msyh.ttc", "simhei.ttf")] if windows else []
    else:
        paths = [Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]
    for path in paths:
        if path.is_file():
            return ImageFont.truetype(path, 40)
    return None



@lru_cache(maxsize=1024)
def glyph(char):
    face = font()
    if not face or char in "?□":
        return None
    mask = face.getmask(char, mode="L")
    image = Image.frombytes("L", mask.size, bytes(mask))
    bounds = image.getbbox()
    if bounds is None:
        return None
    vector = np.asarray(image.crop(bounds).resize((24, 24), Image.Resampling.BILINEAR), np.float32).ravel()
    return vector / max(1., np.linalg.norm(vector))



def rank_souls(raw, names, skills=(), icon_scores=None, correction=None):
    """Exact dictionary words take precedence over literal skill fragments. Scores rank review options only."""
    word = literal(raw)
    if word in SYSTEM_WORDS:
        return []
    if word in names:
        return [(word, 1.)]
    if conflicts(raw, skills) or correction == "" or not 2 <= len(word) <= 3:
        return []
    ranking = []
    for name in names:
        if len(name) != len(word):
            continue
        diff = [(a,b) for a,b in zip(word,name) if a != b]
        if len(diff) != 1:
            continue
        a,b = map(glyph,diff[0])
        shape = float(np.dot(a,b)) if a is not None and b is not None else 0.
        icon = max(0., min(1., (icon_scores or {}).get(name, 0.)))
        score = min(.84, .42 + .17*shape + .19*icon + .12*(correction == name))
        ranking.append((name, round(score, 4)))
    return sorted(ranking, key=lambda pair: (-pair[1], pair[0]))[:5]
