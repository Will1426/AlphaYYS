"""Button evidence independent of the cursor, the cost plate and the adjacent icons."""
from functools import lru_cache
import cv2 as cv
import numpy as np
from coach_release import pointer
from panel_profile import BUTTON_Y


def tip(frame):
    # The arena itself can contain thousands of orange pixels. Limit the
    # arrow-and-dot detector to the controls where it is used here.
    hit = pointer(frame[381:, 570:])
    return (hit[0]+570, hit[1]+381) if hit else None


def exposed(x, point):
    if not point:
        return None
    left, top = point[0]-(x-15), point[1]-433
    if left > 31 or left < -14 or top > 31 or top < -20:
        return None
    covered = np.zeros((31,31), np.float32)
    cv.rectangle(covered, (left-2,top-2), (left+12,top+18), 1, -1)
    return cv.resize(covered, (12,12), interpolation=cv.INTER_AREA).ravel() < .12


def matches(frame, x, point, refs):
    valid = exposed(x, point)
    if valid is None or valid.sum() < 72:
        return False
    gray = cv.cvtColor(frame[433:464,x-15:x+16], cv.COLOR_BGR2GRAY)
    vec = cv.resize(gray.astype(np.float32), (12,12), interpolation=cv.INTER_AREA).ravel()[valid]
    vec -= vec.mean()
    vec /= max(1.e-5, float(np.linalg.norm(vec)))
    table = refs.reshape(-1,144)[:,valid]
    table -= table.mean(1,keepdims=True)
    score = (table @ vec)/np.maximum(.001, np.linalg.norm(table,axis=1))
    return float(score.max()) >= .79


@lru_cache(maxsize=1)
def rim():
    y,x = np.indices((65,65))-32
    r = np.hypot(y,x)
    # Exclude the deep-red price label and require coverage around the disk.
    keep = (r>=22)&(r<28)&(y<17)
    return keep, ((np.arctan2(y[keep], x[keep])+np.pi)*8/np.pi).astype(np.int32) % 16


def red_rim(image, x):
    y = round(BUTTON_Y)
    z = image[y-32:y+33,x-32:x+33]
    hue,sat,val = cv.split(cv.cvtColor(z, cv.COLOR_BGR2HSV))
    red = ((hue <= 10)|(hue >= 170)) & (sat > 115) & (val > 144)
    keep,angles = rim()
    ink = red[keep]
    if ink.sum() < 164:
        return False
    return bool((np.bincount(angles[ink], minlength=16) >= 6).sum() >= 8)


@lru_cache(maxsize=1)
def bronze_arc():
    y,x = np.indices((72,63))
    radius = np.hypot(y-37,x-31)
    return (radius>=22)&(radius<=28)&(y<51)


def illumination(frame, x):
    """Tri-state evidence from the tag and metal rim, independent of dark spell art."""
    tile = frame[408:480,x-31:x+32]
    if tile.shape[:2] != (72,63):
        return None
    h,s,v = cv.split(cv.cvtColor(tile,cv.COLOR_BGR2HSV))
    bronze = (h>5)&(h<34)&(v>115)&(s>62)
    arc = int(bronze[bronze_arc()].sum())
    field = np.s_[55:,14:49]
    tag = int(bronze[field].sum())
    ink = int(((v[field]>161)&(s[field]<118)).sum())
    if arc<135 and tag<245 and ink<20:
        return False
    if arc>205 and tag>310 and ink>=22:
        return True
    return None


def same_leader(patches, owner):
    from coach_command_menu import _references, match_icon
    refs = _references()
    if owner not in refs:
        return False
    score,ready = match_icon(patches[1],refs[owner][0])
    if not ready or score < .84:
        return False
    return all(score >= match_icon(patches[1],r[0])[0]+.075
               for name,r in refs.items() if name != owner)
