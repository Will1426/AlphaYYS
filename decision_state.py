"""Measure decision-time HUD features in registered 852 x 480 game pixels."""
from functools import lru_cache
from pathlib import Path
import re

import cv2 as cv
import numpy as np

from battle_hud import turn_order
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


def action_order(frame):
    """Sorted top to bottom. Positions are display coordinates, not speed estimates."""
    centers = turn_order(cv.cvtColor(frame, cv.COLOR_BGR2GRAY))
    return [{"x": x, "y": y, "y_norm": round(y / (frame.shape[0]-1), 5)} for x, y in centers]


def detect_health_bars(frame):
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    masks = {
        "red": cv.inRange(hsv, (0, 84, 70), (10, 255, 255)) | cv.inRange(hsv, (170, 84, 70), (179, 255, 255)),
        "gold": cv.inRange(hsv, (13, 58, 83), (44, 255, 255)),
        "green": cv.inRange(hsv, (45, 85, 66), (89, 255, 255)),
    }
    bars = []
    for color, mask in masks.items():
        # Limit detection to the battlefield, excluding the rail, portraits and HUD.
        roi = mask[94:428, 124:725]
        lines = cv.morphologyEx(roi, cv.MORPH_OPEN, np.ones((1, 9), np.uint8))
        for x, y, width, height, area in cv.connectedComponentsWithStats(lines)[2][1:]:
            if 9 <= width <= 72 and 3 <= height <= 7 and area >= .66 * width * height:
                bars.append((int(x+124), int(y+94), int(width), int(height), color))
    return bars


def _assign(slots, bars):
    pairs = []
    for i, slot in enumerate(slots):
        point = slot.get("bar_xy")
        if point:
            sx, sy = point[0]+33, point[1]+36
        elif slot.get("xy"):
            sx, sy = slot["xy"]
        else:
            continue
        for j, (x, y, width, height, color) in enumerate(bars):
            dx, dy = sx-(x+33), sy-(y+36)
            if abs(dx) <= 22 and abs(dy) <= 20:
                expected = "enemy" if color == "red" else "ally"
                if slot.get("side") in ("enemy", "ally") and slot["side"] != expected:
                    continue
                pairs.append((dx*dx + dy*dy, i, j))
    chosen, claimed = {}, set()
    for distance, i, j in sorted(pairs):
        if i not in chosen and j not in claimed:
            chosen[i] = j
            claimed.add(j)
    return chosen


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


def _slot_record(slot):
    return {"slot_id": slot.get("slot_id", slot.get("id")), "side": slot.get("side"),
            "unit": slot.get("unit") or slot.get("name"), "slot_xy": slot.get("xy"),
            "bar_xy": None, "hp_fill_px": None, "hp_track_px": None, "hp_ratio": None,
            "white_shield_px": None, "white_shield_ratio": None, "shield_row_offset": None,
            "track_source": None, "measurement": "unseen_or_occluded"}


def _slot_snapshot(frame, slots):
    candidates = detect_health_bars(frame)
    matches = _assign(slots, candidates)
    selected = [candidates[j] for j in matches.values()]
    full = _length_reference(selected)
    records = []
    for i, slot in enumerate(slots):
        record = _slot_record(slot)
        if i in matches:
            x,y,filled,height,color = candidates[matches[i]]
            record.update(bar_xy=[x,y], hp_fill_px=filled, bar_color=color, measurement="color_run")
            measured = _track_length(frame, x, y, filled, height)
            denominator = measured or full
            if denominator is not None and filled <= denominator+3:
                shield, offset = _shield(frame, x, y, height, denominator)
                record.update(hp_track_px=denominator, hp_ratio=round(min(1., filled/denominator), 4),
                              track_source="visible_endcap" if measured else "same_frame_long_bars_estimate",
                              white_shield_px=shield, shield_row_offset=offset,
                              white_shield_ratio=round(shield/denominator, 4) if shield is not None else None)
        records.append(record)
    return records


def _compare(first, second):
    """Only confirm individual measurements when two nearby frames agree."""
    result = []
    stable_count = 0
    for a,b in zip(first,second):
        r = dict(b)
        stable = (a["bar_xy"] is not None and b["bar_xy"] is not None
                  and np.linalg.norm(np.subtract(a["bar_xy"], b["bar_xy"])) <= 8
                  and abs(a["hp_fill_px"]-b["hp_fill_px"]) <= 3)
        if stable:
            stable_count += 1
            r["measurement"] = "stable_color_run"
        elif r["hp_fill_px"] is not None:
            r["measurement"] = "unstable_color_run"
        # Require spatial & temporal agreement before reporting a shield ratio.
        if not (stable and a["white_shield_px"] is not None and b["white_shield_px"] is not None
                and abs(a["white_shield_px"]-b["white_shield_px"]) <= 3
                and abs(a["shield_row_offset"]-b["shield_row_offset"]) <= 2):
            r.update(white_shield_px=None, white_shield_ratio=None, shield_row_offset=None)
        result.append(r)
    return stable_count, result


def extract_state(before_frames, settlement_frames, slots, recognizer=None):
    """Current/settlement features plus timestamps in absolute video seconds.

    Call with normalized BGR samples and only slots from this battle. Unknown
    names/health/shields are null. The HP ratio uses a visible full-width estimate.
    """
    before_frames = sorted(before_frames, key=lambda v:v[0])
    settlement_frames = sorted(settlement_frames, key=lambda v:v[0])
    empty = [_slot_record(slot) for slot in slots]
    pre = {"time_s": None, "orbs": None, "action_order": [], "slots": empty}
    post = {"time_s": None, "previous_time_s": None, "stable_slots": 0,
            "stable": False, "slots": empty}
    if before_frames:
        t, frame = before_frames[-1]
        hist = [_slot_snapshot(f, slots) for _, f in before_frames[-2:]]
        rows = _compare(*hist)[1] if len(hist) == 2 else hist[0]
        if len(hist) == 1:
            for row in rows:
                row.update(white_shield_px=None, white_shield_ratio=None, shield_row_offset=None)
        orb = read_orbs(frame, recognizer)
        if orb["current"] is None and len(before_frames) > 1:
            orb = read_orbs(before_frames[-2][1], recognizer)
            orb["time_s"] = round(before_frames[-2][0], 3)
        else:
            orb["time_s"] = round(t, 3)
        pre.update(time_s=round(t,3), orbs=orb, action_order=action_order(frame), slots=rows)
    previous = None
    best = None
    for time,frame in settlement_frames:
        rows = _slot_snapshot(frame, slots)
        if previous:
            previous_time, old = previous
            if .04 <= time-previous_time <= .55:
                count, checked = _compare(old, rows)
                visible = sum(a["bar_xy"] is not None or b["bar_xy"] is not None for a,b in zip(old,rows))
                stable = count >= 1 and count / max(1, visible) >= .7
                score = (stable, count, visible, time)
                if best is None or score > best:
                    best = score
                    post.update(time_s=round(time,3), previous_time_s=round(previous_time,3),
                                stable_slots=count, stable=stable, slots=checked)
        previous = time, rows
    # Pixel observations remain available when a persistent roster seat cannot be assigned.
    from decision_unbound_state import supplement
    observations = supplement(before_frames, settlement_frames, slots)
    return {"before": pre, "settlement": post, "bar_observations": observations,
            "coordinates": "normalized 852x480 pixels; action_order.y_norm = y/479 top to bottom",
            "ratio_basis": "visible bar pixels; see track_source for detected or estimated track length; white shield is a repeated secondary-strip estimate"}
