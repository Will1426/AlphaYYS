"""Read the player's visible skill row. No roster guess from the moving rail."""
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from panel_profile import BUTTON_X, BUTTON_Y
from coach_commanders import PRESETS


@lru_cache(maxsize=1)
def _references():
    # 16x16 luminance features of the central 75% of each equipped icon.
    path = Path(__file__).with_name("coach_command_icons.npz")
    if not path.is_file():
        from vision_reference import bank, levels
        if not bank():
            return {}
        return dict(zip(bank()["commands"].tolist(), levels("centers").reshape(-1,3,16,16)))
    with np.load(path, allow_pickle=False) as data:
        blocks = data["features"].reshape(-1,3,16,16)
        return dict(zip(data["owners"].tolist(),blocks))


def button_patches(frame):
    """Use interiors, avoiding labels, costs, gold rims and moving highlights."""
    y = round(BUTTON_Y + 2)
    return tuple(cv.resize(cv.cvtColor(frame[y-27:y+27,x-27:x+27], cv.COLOR_BGR2GRAY),
                           (22,22), interpolation=cv.INTER_AREA) for x in BUTTON_X)


def match_icon(patch, ref):
    _, score, _, (x,y) = cv.minMaxLoc(cv.matchTemplate(patch,ref,cv.TM_CCOEFF_NORMED))
    inside = patch[y:y+16,x:x+16]
    # Correlation alone cannot tell a disabled, darkened icon from a usable one.
    enabled = inside.mean() >= .65*ref.mean() and inside.std() >= .48*ref.std()
    return score, enabled


def command_menu(patches):
    """Require the basic and independent matching artwork from the same kit."""
    best = None
    for owner, refs in _references().items():
        for start in (1,0):
            score, enabled = match_icon(patches[start],refs[0])
            if score < .80:
                continue
            basic, *others = PRESETS[owner]
            paths = {basic:"1"} if enabled else {}
            count = 1
            seen = set()
            for i,patch in enumerate(patches[start+1:],2):
                (similar,ready),name = max((match_icon(patch,ref),skill)
                                           for ref,skill in zip(refs[1:],others))
                if similar < .76 or name in seen:
                    continue
                seen.add(name)
                score += similar
                count = i
                if ready:
                    paths[name] = str(i)
            if seen and (best is None or score>best[0]):
                best = score,owner,paths,count
    return best[1:] if best else None


def same_buttons(old,new):
    # Allow a cursor/animation on one button. Never bridge different open menus.
    return sum(float(cv.matchTemplate(a,b,cv.TM_CCOEFF_NORMED)[0,0])>.81
               for a,b in zip(old[-3:],new[-3:])) >= 2
