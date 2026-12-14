"""Per-event screen measurements independent of match-roster coverage.

Track numbers describe spatial correspondences within one decision only. They
are not battle identities. Similar scenery can also produce a colored bar.
"""
from collections import defaultdict
from functools import lru_cache
from math import dist

import cv2 as cv
import numpy as np

from battle_hud import circle_edge
from decision_state import detect_health_bars, _length_reference, _shield, _track_length


@lru_cache(maxsize=4)
def _status_box(size):
    kernel = np.ones((size, size), np.float32)
    kernel[1:-1, 1:-1] = 0
    return kernel / kernel.sum()


def _hud_neighbors(edges, x, y):
    # Left of the fill is often a round portrait. Other presentation styles
    # instead show a row of adjacent square status badges just above the fill.
    portrait = edges[y-20:y+18, x-40:x-1]
    ring_score = max(float(cv.matchTemplate(portrait, circle_edge(r), cv.TM_CCORR).max())
                     for r in (12, 13, 14))
    above = edges[y-26:y, x-5:x+66]
    badge_score = 0.
    for size in (16, 18, 20):
        matches = cv.matchTemplate(above, _status_box(size), cv.TM_CCORR)
        # Require two adjacent aligned tiles. A single patch of clothing or a
        # fragment of a nameplate often resembles a square.
        for step in (size, size+1, size+2):
            pair = np.minimum(matches[:, :-step], matches[:, step:])
            badge_score = max(badge_score, float(pair.max()))
    return {"portrait_ring_score": round(ring_score, 3),
            "adjacent_status_pair_score": round(badge_score, 3),
            "portrait_ring": ring_score >= .90, "adjacent_status_pair": badge_score >= .85}


def _measure(frame):
    candidates = detect_health_bars(frame)
    fallback_width = _length_reference(candidates)
    edges = cv.Canny(cv.cvtColor(frame,cv.COLOR_BGR2GRAY), 60, 135)
    edges = (cv.dilate(edges,np.ones((2,2),np.uint8)) > 0).astype(np.float32)
    readings = []
    for x, y, fill, height, color in candidates:
        measured = _track_length(frame, x, y, fill, height)
        width = measured or fallback_width
        if width is not None and fill > width + 3:
            width = None
        white, offset = _shield(frame, x, y, height, width) if width else (None, None)
        source = "visible_endcap" if measured else "same_frame_long_bars_estimate" if width else None
        evidence = _hud_neighbors(edges, x, y)
        readings.append({
            "slot_id": None, "bar_xy": [x, y], "bar_color": color, "height_px": height,
            "hp_fill_px": fill, "hp_track_px": width, "track_source": source,
            "hp_ratio": round(min(1., fill/width), 4) if width else None,
            "white_strip_candidate_px": white, "white_strip_row_offset": offset,
            "white_strip_candidate_ratio": round(white/width, 4) if white is not None else None,
            "white_shield_ratio": None, "repeat": False, "stable_hp": False,
            "hud_supported": evidence["portrait_ring"] or evidence["adjacent_status_pair"],
            "hud_evidence": evidence,
        })
    return readings


def _unique_pairs(left, right, compatible):
    """Retain only bidirectionally unambiguous correspondences."""
    left_matches, right_counts = defaultdict(list), defaultdict(int)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if compatible(a, b):
                left_matches[i].append(j)
                right_counts[j] += 1
    return [(i, js[0]) for i, js in left_matches.items()
            if len(js) == 1 and right_counts[js[0]] == 1]


def _same_screen_location(a, b):
    return a["bar_color"] == b["bar_color"] and dist(a["bar_xy"], b["bar_xy"]) <= 8


def _matches_slot(bar, slot):
    side = "enemy" if bar["bar_color"] == "red" else "ally"
    if slot.get("side") != side or slot.get("status") not in (None, "visible"):
        return False
    # Match left endpoints when available to avoid a dependence on fill length.
    xy = slot.get("bar_xy")
    if xy is None and slot.get("xy") is not None:
        sx, sy = slot["xy"]
        xy = [sx-34, sy-37]
    return xy is not None and dist(xy, bar["bar_xy"]) <= 9


def _agree(a, b):
    return (a["white_strip_candidate_px"] is not None and b["white_strip_candidate_px"] is not None
            and abs(a["white_strip_candidate_px"] - b["white_strip_candidate_px"]) <= 3
            and abs(a["white_strip_row_offset"] - b["white_strip_row_offset"]) <= 2)


def _phase(frames, slots, first_id):
    records, tracks = [], defaultdict(list)
    next_id = first_id
    for time, frame in sorted(frames, key=lambda item: item[0]):
        if records and time <= records[-1]["time_s"] + .0005:
            continue
        bars = _measure(frame)
        for i, j in _unique_pairs(bars, slots, _matches_slot):
            bars[i]["slot_id"] = slots[j].get("slot_id", slots[j].get("id"))
        if records and .02 <= time-records[-1]["time_s"] <= .55:
            previous = records[-1]["bars"]
            for i, j in _unique_pairs(previous, bars, _same_screen_location):
                a, b = previous[i], bars[j]
                if a["slot_id"] and b["slot_id"] and a["slot_id"] != b["slot_id"]:
                    continue
                b["track_id"] = a["track_id"]
                b["repeat"] = True
                b["stable_hp"] = abs(a["hp_fill_px"] - b["hp_fill_px"]) <= 3
                if b["stable_hp"] and _agree(a, b):
                    b["white_shield_ratio"] = b["white_strip_candidate_ratio"]
        for bar in bars:
            if "track_id" not in bar:
                bar["track_id"] = next_id
                next_id += 1
            tracks[bar["track_id"]].append((time, bar))
        records.append({"time_s": round(float(time), 3), "bars": bars})
    return records, tracks, next_id


def _summary(observations):
    if not observations:
        return None
    time, bar = max(observations, key=lambda p:(p[1]["stable_hp"], p[1]["repeat"], p[0]))
    return {"time_s": round(float(time), 3), **bar}


def _can_link(a, b):
    if not (a["stable_hp"] and b["stable_hp"] and _same_screen_location(a, b)):
        return False
    if not 0 < b["time_s"] - a["time_s"] <= 3.0:
        return False
    return not (a["slot_id"] and b["slot_id"] and a["slot_id"] != b["slot_id"])


def supplement(before_frames, settlement_frames, slots):
    """Return observed HP/white-strip pixels in normalized game frames.

    Input samples are (absolute video seconds, normalized 852x480 BGR frame).
    slot_id is optional. Missing bounds/shields stay null. Each separate time
    window requires two neighboring agreeing observations for a stable read.
    """
    before, before_tracks, next_id = _phase(before_frames, slots, 1)
    settlement, after_tracks, _ = _phase(settlement_frames, slots, next_id)
    left = [_summary(items) for items in before_tracks.values()]
    right = [_summary(items) for items in after_tracks.values()]
    # Only bridge local, repeated measurements. A post-only sighting remains
    # post-only even if it falls at the last known location of an absent unit.
    for i, j in _unique_pairs(left, right, _can_link):
        old, shared = right[j]["track_id"], left[i]["track_id"]
        after_tracks[shared] = after_tracks.pop(old)
        for _, bar in after_tracks[shared]:
            bar["track_id"] = shared
    tracks = []
    for track in sorted(before_tracks.keys() | after_tracks.keys()):
        a, b = before_tracks.get(track, []), after_tracks.get(track, [])
        first, last = _summary(a), _summary(b)
        seat_ids = {row["slot_id"] for _, row in a+b if row["slot_id"] is not None}
        across = bool(a and b)
        tracks.append({
            "track_id": track, "slot_id": next(iter(seat_ids)) if len(seat_ids) == 1 else None,
            "before_count": len(a), "settlement_count": len(b), "before": first,
            "settlement": last, "linked_across_windows": across,
            "hp_delta_px_or_null": last["hp_fill_px"] - first["hp_fill_px"] if across else None,
        })
    return {
        "before_frames": before, "settlement_frames": settlement, "tracks": tracks,
        "basis": "852x480 screen candidates; track_id is local to this event; a stable bar can be scenery. "
                 "white_shield_ratio is an estimate from a repeated secondary strip; null means unmeasured.",
    }
