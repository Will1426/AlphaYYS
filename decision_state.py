from functools import lru_cache
from pathlib import Path
import re
import cv2 as cv
import numpy as np
from catalog import ROOT



@lru_cache(maxsize=1)
def _counter_eight():
    # Fixed denominator of the HUD counter, independent of the unit and video.
    from vision_reference import anchors
    path = Path(ROOT) / "data" / "replay-ui.npz"
    if not path.is_file():
        return anchors().get("battle_orbs")
    with np.load(path, allow_pickle=False) as templates:
        return templates["battle_orbs"]



@lru_cache(maxsize=1)
def _number_reader():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1).text_rec



def hud_balance(frame, recognize):
    """Read only the ordinary counter in normalized game pixels, without an art index."""
    if frame.shape[:2] != (480, 852):
        return None
    # Require the denominator too. A bare digit may be a countdown or an orb gain.
    crops = [cv.resize(frame[top:bottom, left:right], None, fx=3, fy=3, interpolation=cv.INTER_CUBIC)
             for left, top, right, bottom in ((352,451,398,477), (355,455,398,479), (357,451,399,477))]
    votes = []
    for raw, confidence in recognize(crops)[0]:
        match = re.fullmatch(r"([0-8])[/／]8", raw.replace(" ", ""))
        if match and confidence >= .90:
            votes.append(int(match[1]))
    if len(votes) >= 2 and len(set(votes)) == 1:
        # The progress cells need a separate anchor. Do not assume zero progress.
        return {"current": votes[0], "maximum": 8, "progress": None}
    return None



def read_orbs(frame, recognizer=None):
    """Read current/max and the five progress cells relative to the matched /8."""
    result = {"current": None, "maximum": None, "progress": None, "cells": [],
              "anchor_xy": None, "ocr_text": None, "ocr_confidence": None}
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    search = gray[448:480, 290:407]
    ref = _counter_eight()
    if ref is None:
        return result
    score, where = cv.minMaxLoc(cv.matchTemplate(search, ref, cv.TM_CCOEFF_NORMED))[1::2]
    if score < .67:
        return result
    x, y = where[0] + 290, where[1] + 448
    crop = frame[y-2:min(480, y+18), x-21:x+13]
    rec = recognizer if recognizer is not None else _number_reader()
    image = cv.resize(crop, None, fx=3, fy=3, interpolation=cv.INTER_CUBIC)
    readings = rec([image])[0]
    if not readings:
        return result
    raw, confidence = readings[0]
    result.update(ocr_text=raw, ocr_confidence=round(float(confidence), 3))
    match = re.fullmatch(r"([0-8])[/／]8", raw.replace(" ", ""))
    if not match or confidence < .80:
        return result
    result.update(current=int(match[1]), maximum=8, anchor_xy=[x, y])
    if y+15 >= 480:
        return result
    cells = []
    for index in range(5):
        cx = x + 46 + 43 * index
        patch = frame[y+11:y+15, cx-7:cx+8]
        levels = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
        luminance = float(np.median(levels))
        if np.percentile(levels, 85) - np.percentile(levels, 15) > 40:
            cells.append(None)
        elif luminance >= 128:
            cells.append(1)
        elif luminance <= 80:
            cells.append(0)
        else:
            cells.append(None)
    result["cells"] = cells
    if None not in cells and cells == sorted(cells, reverse=True):
        result["progress"] = sum(cells)
    return result



def wish_crescents(frame, current):
    """Inaba's additional cells follow /8's normal balance. Selected costs turn gold."""
    if type(current) is not int or not 0 <= current <= 8:
        return None
    strip = cv.cvtColor(frame[430:451, 405:615], cv.COLOR_BGR2HSV)
    count = 0
    for i in range(current, 8):
        x = round(14 + 26.1*i)
        h, s, v = strip[:, x-10:x+10].transpose(2, 0, 1)
        blue = (h >= 72) & (h <= 112) & (s > 42) & (v > 128)
        gold = (h > 8) & (h < 37) & (s > 60) & (v > 138)
        if not (65 <= int(blue.sum()) <= 260 or 160 <= int(gold.sum()) <= 420):
            break
        count += 1
    return count



def _length_reference(bars):
    # Estimate maximum length only with multiple agreeing long HP fills in this
    # frame; never divide by the damaged unit's own current (partial) fill.
    widths = [b[2] for b in bars if 65 <= b[2] <= 71]
    if len(widths) >= 2 and np.ptp(widths) <= 5:
        return int(round(float(np.median(widths))))
    return None



def _track_length(frame, x, y, filled, height):
    """Find the endcap of the narrow capsule among plausible normalized HUD widths."""
    strip = frame[y+1:y+height-1, x:x+80].astype(np.float32)
    lefts = strip[:, 62:74]
    rights = strip[:, 65:77]
    edges = np.mean(np.abs(lefts-rights), axis=2)
    # All interior scanlines must transition at the same cap. When background
    # obscures that boundary the caller records a separate estimated denominator.
    edge = np.min(edges, axis=0)
    widths = np.arange(64,76)
    valid = (widths >= filled-1) & (edge >= 18)
    if not valid.any():
        return None
    boundary = int(widths[np.argmax(np.where(valid, edge, -1))])
    return max(boundary, filled)



def _shield(frame, x, y, height, width):
    """Candidate secondary strip separated from HP fill. Absence is unknown."""
    if y < 10 or x < 0 or y+height+10>frame.shape[0] or x+width>frame.shape[1]:
        return None, None
    gray = cv.cvtColor(frame[y-10:y+height+10, x:x+width], cv.COLOR_BGR2GRAY)
    hsv = cv.cvtColor(frame[max(0,y-10):y+height+10, x:x+width], cv.COLOR_BGR2HSV)
    # A distinct white strip must begin at the left edge and be bordered above
    # and below. The glowing cap at the end of the HP fill is on a different row.
    candidates = []
    for cy in range(11+height, 14+height):
        center = gray[cy:cy+2].mean(axis=0)
        white = ((center >= 174) & (hsv[cy:cy+2,:,1].max(axis=0) < 61)
                 & (gray[cy-2].astype(float) + 17 < center) & (gray[cy+3].astype(float) + 17 < center))
        locations = np.flatnonzero(white[:5])
        if len(locations) == 0:
            continue
        start = int(locations[0])
        holes = np.flatnonzero(~white[start:])
        length = int(holes[0]) if len(holes) else width-start
        # Icon tiles above HP and moving dark-on-light textures under a unit
        # often yield a short horizontal run. Demand a coherent secondary lane.
        if length >= 11 and np.std(center[start:start+length]) <= 14:
            candidates.append((length, cy-10))
    # A narrow mint fill stays coloured under the blue arena filter. Demand
    # two distinct edges and a neutral-green core, even for a nearly spent shield.
    for cy in range(11+height,15+height):
        center = gray[cy:cy+2].mean(axis=0)
        b,g,r = frame[y-10+cy:y-8+cy,x:x+width].mean(axis=0).T
        mint = ((g>=154) & (g>=r+7) & (g>=b-6) & (b>=r-14)
                & (np.maximum(gray[cy-2],gray[cy+3])+20. < center))
        start = np.flatnonzero(mint[:4])
        if start.size:
            i=int(start[0])
            end=np.flatnonzero(~mint[i:])
            n=int(end[0]) if end.size else width-i
            if n>=4 and np.std(center[i:i+n])<23 and np.mean(g[i:i+n]-r[i:i+n])>=13:
                candidates.append((n,cy-10))
        # On sand the translucent lane has a dark straight lower edge and
        # a much brighter rounded end. Do not match the bright HP cap above it.
        if cy<12+height:
            continue
        line = gray[cy].astype(float)
        shadow = ((gray[cy+2]>line+27) & (gray[cy-2]>line+9) & (line>76) & (line<182))
        holes = np.flatnonzero(~shadow[2:])
        n = int(holes[0])+2 if holes.size else width
        if (n>=18 and n<=width-4 and np.std(line[2:n])<21 and
                line[n:n+4].mean()-line[n-5:n].mean()>27 and
                gray[cy+2,2:n].mean()>161 and np.mean(np.abs(np.diff(line[2:n])))<6):
            candidates.append((n,cy-10))
    return max(candidates, default=(None, None))
