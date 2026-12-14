"""Locate mirrored pick rows by the repeated rarity marks at the foot of the ally portraits."""
from itertools import combinations

import cv2 as cv
import numpy as np


def card_row(frame):
    height, width = frame.shape[:2]
    top = frame[:round(height * .16)]
    h, s, v = cv.split(cv.cvtColor(top, cv.COLOR_BGR2HSV))
    local_light = np.percentile(v[:,round(width*.06):round(width*.36)], 82)
    marks = (h > 122) & (h < 177) & (s > 52) & (v > max(12, min(48, local_light*.40)))
    left_edge, right_edge = round(width * .045), round(width * .42)
    counts = marks[:, left_edge:right_edge].sum(axis=1)
    counts[:round(height * .04)] = 0
    y = int(np.argmax(counts))
    if counts[y] < width * .068:
        return None
    half_strip = max(1, round(height * .006))
    strip = marks[y-half_strip:y+half_strip+1].mean(axis=0)
    ink = (strip > .14).astype('uint8').reshape(1, -1)
    kernel = np.ones((1, max(2, round(width * .006))), np.uint8)
    ink = cv.morphologyEx(ink, cv.MORPH_CLOSE, kernel)
    regions = [cv.boundingRect(c) for c in cv.findContours(ink, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]]
    centres = sorted(x + w / 2 for x, _, w, _ in regions
                     if left_edge <= x and x+w <= right_edge and width*.024 < w < width*.058)
    candidates = []
    for first, last in combinations(centres, 2):
        for steps in range(1, 5):
            pitch = (last-first)/steps
            if not width*.044 < pitch < width*.074:
                continue
            for offset in range(5-steps):
                start = first-offset*pitch
                xs = start + np.arange(5)*pitch
                if xs[0] < left_edge or xs[-1] > right_edge:
                    continue
                residuals = [min(abs(c-x) for c in centres) for x in xs]
                support = sum(d < pitch*.14 for d in residuals)
                if support < 3:
                    continue
                strength = [strip[round(x-pitch*.31):round(x+pitch*.31)].mean() for x in xs]
                if min(strength) < .10:
                    continue
                candidates.append(((support, sum(strength)-sum(min(d/pitch,.2) for d in residuals)), xs, pitch))
    if not candidates:
        return None
    _, xs, pitch = max(candidates, key=lambda c: c[0])
    xs = xs[::-1]
    def rectangles(centres):
        side = round(pitch*.96)
        return [(round(x-side/2), max(0, round(y+.13*pitch-side)), side, side) for x in centres]
    reds = [strip[round(x-pitch*.34):round(x+pitch*.34)].mean() for x in width-xs]
    lit = [value > .25 for value in reds]
    if lit != sorted(lit, reverse=True):
        return None
    return {"ally":rectangles(xs), "enemy":rectangles(width-xs), "count":int(sum(lit))}


def retained_count(frame, geometry):
    """Reuse a measured layout during a brief fade, with the ally stars as the local exposure reference."""
    if not geometry:
        return None
    h,s,v = cv.split(cv.cvtColor(frame,cv.COLOR_BGR2HSV))
    strengths = {}
    for camp in ("ally","enemy"):
        values = []
        for x,y,w,height in geometry[camp]:
            region = np.s_[y+round(.78*height):y+round(.99*height),x+round(w*.12):x+round(w*.89)]
            hh,ss,vv=h[region],s[region],v[region]
            values.append(float(np.mean((hh>122)&(hh<177)&(ss>48)&(vv>12))))
        strengths[camp]=np.asarray(values)
    ally = strengths["ally"]
    if np.count_nonzero(ally>.12)<4:
        return None
    lit = strengths["enemy"] > max(.09,np.median(ally)*.36)
    return int(lit.sum()) if list(lit)==sorted(lit,reverse=True) else None
