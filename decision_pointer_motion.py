"""Temporal input evidence for replay targets, measured in normalized game coordinates."""
from itertools import combinations
from math import dist

import cv2 as cv
import numpy as np

from decision_pointer import pointer_candidates
from replay_actions import red_glove


HISTORY_OFFSETS = (-3., -2.)
MOTION_OFFSETS = (-3., -2., -1.60, -1.10, -.85, -.65, -.50, -.40, -.33, -.27, -.18, -.14, -.10, -.05, 0., .03, .07, .13, .17, .20)
RIPPLE_OFFSETS = (-.10, -.05, -.03, 0., .03, .07, .13, .20)
_FLASH_HISTORY = (-.40, -.33, -.27, -.18, -.14)
_FLASH_AT_CLICK = (-.10, -.05, -.03, 0., .03)
_FLASH_AFTER = (.07, .13, .17, .20)
_NMS = np.ones((11, 11), np.uint8)
_ANGLE = np.linspace(0., 2*np.pi, 64, endpoint=False)
_RADIUS = np.arange(2, 35, dtype=np.float32)[:, None]
_CIRCLE_X = (_RADIUS*np.cos(_ANGLE)).astype(np.float32)
_CIRCLE_Y = (_RADIUS*np.sin(_ANGLE)).astype(np.float32)


def ripple_trace(frames, center):
    """New annular contrast must travel outwards across independently sampled native frames."""
    x, y = center
    mx, my = x+_CIRCLE_X, y+_CIRCLE_Y
    def radial(frame):
        # Remap just this small arena region, not the entire scene, for each candidate.
        tile = frame[y-36:y+37, x-36:x+37]
        gray = cv.cvtColor(tile, cv.COLOR_BGR2GRAY)
        return cv.remap(gray, mx-(x-36), my-(y-36), cv.INTER_LINEAR).astype(np.float32)
    reference = [radial(frames[t]) for t in (-.27, -.18, -.14) if t in frames]
    if len(reference) < 2:
        return None
    baseline = np.median(reference, axis=0)
    noise = np.median(np.abs(reference-baseline), axis=0)
    states = {1: [], -1: []}
    prior = None
    for t in RIPPLE_OFFSETS:
        if t not in frames:
            continue
        now = radial(frames[t])
        if prior is not None and np.array_equal(prior, now):
            continue
        prior = now
        delta = now-baseline
        ring = delta[3:-3] - .5*(delta[:-6]+delta[6:])
        for polarity in (1, -1):
            # A single edge from the disappearing target disc cannot explain a
            # narrow ridge which moves through multiple larger radii.
            active = (polarity*ring >= 16+noise[3:-3]) & (polarity*delta[3:-3] >= 19)
            angular = active.reshape(len(active), 8, 8).mean(axis=2)
            support = active.mean(axis=1)
            eligible = (support >= .59) & ((angular >= .50).sum(axis=1) >= 6)
            choices = [i for i in np.where(eligible)[0] if support[i] == support[max(i-2, 0):i+3].max()]
            previous = states[polarity][:]
            for i in choices:
                radius = int(i+5)
                row = (t, radius, round(float(support[i]), 3))
                candidates = [p for p in previous if .02 <= t-p[-1][0] <= .105
                              and 1 <= radius-p[-1][1] <= 1+260*(t-p[-1][0])]
                if candidates:
                    path = max(candidates, key=lambda p:(len(p), radius-p[0][1], sum(a[2] for a in p)))
                    states[polarity].append(path+[row])
                states[polarity].append([row])
    paths = [path for bank in states.values() for path in bank
             if len(path) >= 3 and path[-1][1]-path[0][1] >= 7 and path[0][0] <= .07
             and path[-1][0]-path[0][0] >= .06]
    if not paths:
        return None
    best = max(paths, key=lambda path:(len(path), path[-1][1]-path[0][1], sum(a[2] for a in path)))
    return [{"offset_s": t, "radius_px": radius, "angular_support": support} for t, radius, support in best]


def _flash_trace(frames, xy, side):
    """Measure a brief increase in the contrast of a pre-existing selection rim."""
    x, y = xy
    margin = 23
    if not (margin <= x < 852-margin and margin <= y < 480-margin):
        return None
    samples = {}
    for dt in _FLASH_HISTORY + _FLASH_AT_CLICK + _FLASH_AFTER:
        if dt not in frames:
            continue
        patch = frames[dt][y-margin:y+margin+1, x-margin:x+margin+1]
        b, g, r = cv.split(cv.remap(patch, margin+_CIRCLE_X[:21], margin+_CIRCLE_Y[:21], cv.INTER_LINEAR).astype(np.float32))
        luma = .114*b + .587*g + .299*r
        chroma = np.minimum(r-b, .5*(r+g)-b) if side == "enemy" else np.minimum(b-r, g-.89*r)
        samples[dt] = np.stack([luma, chroma])
    history = [samples[t] for t in _FLASH_HISTORY if t in samples]
    if len(history) < 3 or len({frames[t].ctypes.data for t in _FLASH_HISTORY if t in samples}) < 3:
        return None
    reference = np.median(history, axis=0)
    noise = np.max(np.abs(history-reference), axis=0)
    # Test thin rings of 7–14 px at 852x480. Adjacent inner and outer radii
    # are local controls for a brightening face, moving camera or spell animation.
    radii = np.arange(7, 15)
    idx = radii-2
    fits = {}
    for t in _FLASH_AT_CLICK + _FLASH_AFTER:
        if t not in samples:
            continue
        delta = samples[t]-reference
        contrast = delta[:,idx] - .5*(delta[:,idx-4]+delta[:,idx+4])
        active = (delta[:,idx] >= 25.+noise[:,idx]) & (contrast >= 17.)
        sectors = active.reshape(2, len(radii), 8, 8).mean(axis=-1)
        coverage = active.mean(axis=-1)
        coverage[(sectors >= .5).sum(axis=-1) < 6] = 0
        fits[t] = coverage
    best = None
    for first, last in combinations([t for t in _FLASH_AT_CLICK if t in fits], 2):
        if first > 0 or not .025 <= last-first <= .11 or frames[first] is frames[last]:
            continue
        # The same channel and nearly the same rim must change across two frames.
        paired = np.minimum(fits[first], np.maximum.reduce([fits[last],
            np.pad(fits[last][:,1:], ((0,0),(0,1))), np.pad(fits[last][:,:-1], ((0,0),(1,0)))]))
        channel, j = np.unravel_index(np.argmax(paired), paired.shape)
        score = float(paired[channel,j])
        if score < .64:
            continue
        late = [t for t in _FLASH_AFTER if t in fits and t >= .10]
        cleared = [t for t in late if fits[t][channel,max(j-1,0):j+2].max() <= .25]
        if len({frames[t].ctypes.data for t in cleared}) < 2 or not late or late[-1] not in cleared:
            continue
        if best is None or score > best['angular_support']:
            best = {"channel": ("luminance", "side_chroma")[channel], "radius_px": int(radii[j]),
                    "angular_support": score, "on_offsets_s": [first, last], "cleared_offsets_s": cleared}
    return best


class MotionTargetReader:
    def __init__(self, selection_reader):
        self.pointer = selection_reader
        self.references = []
        hand = selection_reader.hand
        silhouette = red_glove(hand)
        for size in (13, 16, 19, 23, 28, 34):
            tile = cv.resize(hand, (size, size), interpolation=cv.INTER_AREA)
            mask = (cv.resize(silhouette, (size, size), interpolation=cv.INTER_AREA) > 105).astype(np.uint8)
            self.references.append((tile, mask, mask.astype(bool)))

    def _gloves(self, frame):
        left, top = 75, 60
        region = frame[top:442, left:821]
        gray = cv.cvtColor(region, cv.COLOR_BGR2GRAY)
        red = red_glove(region) > 0
        found = []
        for tile, mask, core in self.references:
            size = len(tile)
            variance = cv.matchTemplate(region, tile, cv.TM_SQDIFF, mask=mask)/(3*mask.sum())
            error = np.sqrt(np.maximum(variance, 0.))
            ys, xs = np.nonzero((error == cv.erode(error, _NMS)) & (error < 38))
            for y, x in zip(ys, xs):
                shape = red[y:y+size, x:x+size]
                overlap = (shape & core).sum()/max(1, (shape | core).sum())
                finger = np.percentile(gray[y:y+max(2, size//3), x:x+max(2, size//4)], 80)
                score = .50*(1-float(error[y, x])/85) + .40*overlap + .10*np.clip((finger-60)/130, 0, 1)
                if score >= .62:
                    found.append((float(score), (int(left+x), int(top+y)), size))
        kept = []
        for item in sorted(found, reverse=True):
            if all(dist(item[1], k[1]) >= 8 for k in kept):
                kept.append(item)
            if len(kept) == 7:
                break
        return kept

    @staticmethod
    def _view(frame):
        region = cv.cvtColor(frame[75:399, 115:716], cv.COLOR_BGR2GRAY)
        return cv.resize(region, (40, 24), interpolation=cv.INTER_AREA).astype(np.float32)

    @staticmethod
    def _history(xy, quality, by_time, comparisons):
        observations = []
        for t, comparable in comparisons.items():
            close = [p for p in by_time.get(t, ()) if dist(p[1], xy) <= 9]
            score = round(float(max((p[0] for p in close), default=0.)), 3)
            observations.append({"offset_s": t, "same_camera_view": comparable, "shape_score_at_dwell": score,
                                 "present": bool(comparable and score >= quality-.055)})
        return observations

    @staticmethod
    def _relocation(by_time, frames, kind, expected):
        """Validate a parked cursor by its arrival from, or departure to, another location."""
        if expected is None:
            return None
        parked = []
        for t, points in by_time.items():
            if not -.4 <= t <= 0:
                continue
            pts = [p for p in points if dist(expected, p[1]) <= 8]
            if pts:
                parked.append((t, max(pts)))
        if len(parked) < 3 or parked[-1][0] < -.18:
            return None
        xy = np.rint(np.median([p[1] for _, p in parked], axis=0)).astype(int).tolist()
        quality = float(np.median([p[0] for _, p in parked]))
        x, y = xy
        reference = frames[parked[-1][0]][y-2:y+22, x-2:x+22]
        other = []
        for dt, points in by_time.items():
            if parked[0][0] <= dt <= parked[-1][0] or not points:
                continue
            if any(dist(xy, p[1]) < 8 and p[0] >= quality-.06 for p in points):
                continue
            sample = frames[dt][y-2:y+22, x-2:x+22]
            if reference.shape != sample.shape or not sample.size:
                continue
            delta = cv.absdiff(reference, sample).max(axis=2)
            if np.mean(delta > 24) < .15:
                continue
            other.extend((dt, p) for p in points if dist(p[1], xy) >= 11 and p[0] >= quality-.12)
        for (a, first), (b, second) in combinations(other, 2):
            if not .035 <= b-a <= .52 or (a < 0 < b):
                continue
            if dist(first[1], second[1]) > max(16, .22*dist(xy, second[1])):
                continue
            if any(dist(first[1], p[1]) <= 8 and p[0] >= first[0]-.04
                   for t, _ in parked for p in by_time[t]):
                continue
            points = sorted([(a, first), (b, second), *parked], key=lambda v:v[0])
            return {"style": kind, "xy": xy, "shape_score": round(quality, 3),
                    "approach_px": round(dist(xy, second[1]), 1),
                    "movement": "departure" if a > 0 else "arrival", "dwell_start": parked[0][0],
                    "dwell_end": parked[-1][0], "path": [
                        {"offset_s": dt, "xy": list(p[1]), "shape_score": round(p[0], 3)} for dt, p in points]}
        return None

    @staticmethod
    def _tracks(by_time, kind, expected=None):
        """Require a dwell, an approach from two earlier moving points, and an empty old endpoint."""
        endpoints = []
        for t, points in by_time.items():
            if -.28 <= t <= .03:
                endpoints.extend(p for p in points if expected is None or dist(p[1], expected) <= 17)
        tracks = []
        for score, point, size in sorted(endpoints, reverse=True):
            if any(dist(point, track["xy"]) < 15 for track in tracks):
                continue
            hits = []
            for t, points in by_time.items():
                if not -.40 <= t <= .03:
                    continue
                similar = [p for p in points if dist(point, p[1]) <= 10]
                if similar:
                    hits.append((t, max(similar)))
            if len(hits) < 2 or hits[-1][0] < -.18 or hits[-1][0]-hits[0][0] < .045:
                continue
            xy = np.rint(np.median([p[1] for _, p in hits], axis=0)).astype(int).tolist()
            quality = float(np.median([p[0] for _, p in hits]))
            if quality < .64:
                continue
            past = []
            for t, points in by_time.items():
                if t >= hits[-1][0]-.045 or any(dist(xy, p[1]) < 11 and p[0] >= quality-.055 for p in points):
                    continue
                past.extend((t, p) for p in points if p[0] >= quality-.13 and dist(p[1], xy) > 12)
            best = None
            for (ta, a), (tb, b) in combinations(past, 2):
                if not .035 <= tb-ta <= .48 or hits[0][0]-tb > .55:
                    continue
                da, db, step = dist(a[1], xy), dist(b[1], xy), dist(a[1], b[1])
                if not (da >= 30 and da-db >= 12 and step <= 2200*(tb-ta)+9 and db < 175):
                    continue
                pa, pb, pe = np.asarray(a[1]), np.asarray(b[1]), np.asarray(xy)
                direct = pe-pa
                across = abs(direct[0]*(pb[1]-pa[1]) - direct[1]*(pb[0]-pa[0]))/da
                if across > max(15, .24*da) or not .01 < np.dot(pb-pa, direct)/(da*da) < 1.10:
                    continue
                usable = [(t, p) for t, p in hits if t > tb]
                if len(usable) < 2 or usable[0][0]-tb > .55:
                    continue
                if kind == "glove" and max(size, a[2], b[2])/min(size, a[2], b[2]) > 1.85:
                    continue
                rank = .35*(a[0]+b[0]) + .15*min(1, da/75) - .0015*across
                if best is None or rank > best[0]:
                    best = (rank, [(ta, a), (tb, b)], usable)
            if best:
                _, prior, dwell = best
                rows = prior + dwell
                tracks.append({"style": kind, "xy": xy, "shape_score": round(quality, 3),
                               "approach_px": round(dist(prior[0][1][1], xy), 1),
                               "dwell_start": dwell[0][0], "dwell_end": dwell[-1][0],
                               "path": [{"offset_s": t, "xy": list(p[1]), "shape_score": round(p[0], 3)}
                                        for t, p in rows]})
        return tracks

    def _rings(self, frame, changes, slots):
        """Remove duplicate décor maxima and count genuinely selectable peers of each side."""
        peers = {"ally": [], "enemy": []}
        for candidate in changes:
            side, xy = candidate["side"], candidate["xy"]
            if candidate["colour_change"] < 19:
                continue
            close = any(s.get("xy") and s["side"] == side and dist(s["xy"], xy) < 25 for s in slots)
            match = self.pointer.ring_at(frame, xy, radius=6, tracking=side)
            if not (match or (close and candidate["colour_change"] >= 25)):
                continue
            if all(dist(xy, p) > 28 for p in peers[side]):
                peers[side].append(xy)
        return peers

    def _touch(self, frames, pre, changes, peers, slots):
        hits = []
        for ring in changes:
            xy, side = ring["xy"], ring["side"]
            if (len(peers[side]) < 2 or any(dist(xy, found["xy"]) < 16 for found in hits)
                    or not any(s.get("xy") and s["side"] == side and dist(s["xy"], xy) <= 38 for s in slots)):
                continue
            match = self.pointer.ring_at(pre, xy, radius=6, tracking=side)
            if not match:
                continue
            for center in (list(match[0]), xy):
                if not 36 <= center[0] < 816 or not 36 <= center[1] < 444:
                    continue
                path = ripple_trace(frames, center)
                if path:
                    hits.append({"xy": center, "side": side, "path": path, "pre_ring_score": round(match[2], 3)})
                    break
        return hits

    def _unique_flash(self, frames, pre, peers, slots):
        # Every same-side reference is inspected, including rings without a
        # registered seat. A shared pulse is a panel effect, not a target tap.
        plausible = []
        for side, points in peers.items():
            rings = []
            for xy in points:
                match = self.pointer.ring_at(pre, xy, radius=6, tracking=side)
                if match and all(dist(match[0], other) > 28 for other in rings):
                    rings.append(list(match[0]))
            if len(rings) < 3:
                continue
            flashed = [(xy, trace) for xy in rings if (trace := _flash_trace(frames, xy, side))]
            if len(flashed) != 1:
                if flashed:
                    return None
                continue
            xy, trace = flashed[0]
            seats = [s for s in slots if s.get('xy') and s.get('status') not in {'dead', 'absent'}
                     and s['side'] == side and dist(s['xy'], xy) <= 38]
            if len(seats) != 1:
                continue
            gone = [t for t in trace['cleared_offsets_s'] if not self.pointer.ring_at(
                frames[t], xy, radius=4, tracking=side)]
            if len({frames[t].ctypes.data for t in gone}) >= 2:
                plausible.append({"xy": xy, "side": side, "selectable_peers": rings,
                                  "seat_id": seats[0].get('slot_id'), "ring_gone_offsets_s": gone, **trace})
        return plausible[0] if len(plausible) == 1 else None

    def _at_dwell(self, track, frame, changes, peers, slots, legacy):
        xy = track["xy"]
        if (legacy and legacy.get("method") in (None, "pointer_ring_and_match_slot")
                and legacy.get("pointer_xy") and dist(xy, legacy["pointer_xy"]) <= 12):
            return 3.5, {"xy": list(legacy["xy"]), "side": legacy["side"], "pointer_xy": xy,
                         "method": "moving_pointer_and_target", "input_style": track["style"],
                         "input_support": "pointer_and_disappearing_ring"}, track
        candidates = []
        for side in ("ally", "enemy"):
            ring = self.pointer.ring_at(frame, xy, radius=31, tracking=side)
            near = sorted([r for r in changes if r["side"] == side and dist(r["xy"], xy) <= 34],
                          key=lambda r: dist(r["xy"], xy))
            if ring and near and dist(ring[0], near[0]["xy"]) <= 19:
                point, mode, strength = near[0]["xy"], "local_ring_changed", 3
            elif near and len(peers[side]) >= 2 and near[0]["colour_change"] >= 23:
                point, mode, strength = near[0]["xy"], "coincident_ring_changes", 2
            else:
                continue
            candidates.append((strength+.015*min(4, len(peers[side]))-dist(point, xy)/90.,
                               side, list(map(int, point)), mode))
        if not candidates:
            # Covered target: same-side peers must clear, the pointer must stop
            # at an isolated seat, and an opposing selection must be unsupported.
            ordered = sorted((dist(xy, s["xy"]), idx, s) for idx, s in enumerate(slots)
                             if s.get("xy") and s.get("status") not in {"dead", "absent"})
            if ordered:
                distance, _, seat = ordered[0]
                side = seat["side"]
                other = "enemy" if side == "ally" else "ally"
                rival = min((d for d, _, s in ordered if s["side"] == other), default=1000)
                if (distance <= 55 and rival-distance >= 13 and len(peers[side]) >= 2
                        and (len(peers[other]) <= 1 or len(peers[side]) >= 2*len(peers[other]))):
                    candidates.append((.7-distance/140, side, xy, "occluded_seat_and_visible_peers"))
        if not candidates and legacy and legacy.get("pointer_xy") and dist(legacy["pointer_xy"], xy) <= 19:
            if dist(legacy["xy"], xy) <= 39:
                candidates.append((1., legacy["side"], legacy["xy"], "prior_ring_geometry_at_moving_pointer"))
        if not candidates:
            return None
        candidates.sort(reverse=True)
        if len(candidates) > 1 and candidates[0][0]-candidates[1][0] < .18:
            return None
        strength, side, point, mode = candidates[0]
        return strength, {"xy": point, "side": side, "pointer_xy": xy, "method": "moving_pointer_and_target",
                          "input_style": track["style"], "input_support": mode,
                          "target_icon_occluded": mode == "occluded_seat_and_visible_peers"}, track

    def read(self, frames, slots, changed_rings, legacy=None):
        native_frames = frames.get("native_pointer_frames", {})
        new_target, native = (native_selection(native_frames, self.pointer, changed_rings)
                              if native_frames else (None, {"reason":"native_window_unavailable"}))
        # A red hand in direct overlap at closure outranks another circle crossed
        # during its approach. Desktop arrows and mobile touch keep their own evidence.
        if new_target is None or new_target["input_style"] == "glove":
            original, diagnostics = self._read_sparse(frames, slots, changed_rings, legacy)
            diagnostics["native"] = native
            direct_glove = (original and original.get("input_style") == "glove" and
                            original.get("input_support") == "pointer_and_disappearing_ring")
            if new_target is None or direct_glove:
                return original, diagnostics
        track = native["accepted"]["track"]
        return new_target, {"method":"native_pointer_and_vanishing_ring", "cursor_tracks":[track],
                            "tap_candidates":[], "native":native, "rejection":None,
                            "accepted":{"mode":new_target["input_support"], "style":track["style"],
                                        "dwell_xy":track["xy"], "shape_score":track["shape_score"]}}

    def _read_sparse(self, frames, slots, changed_rings, legacy):
        before = [(dt, frames[dt]) for dt in (-.27, -.18, -.10) if dt in frames]
        after = [frames[dt] for dt in (.07, .13, .20) if dt in frames]
        diagnostics = {"method": "temporal_pointer_and_touch", "cursor_tracks": [], "tap_candidates": [],
                       "accepted": None, "rejection": None}
        if len(before) < 2 or not after:
            diagnostics["rejection"] = "insufficient_native_frames"
            return None, diagnostics
        pre = np.median([f for _, f in before], axis=0).astype(np.uint8)
        post = np.median(after, axis=0).astype(np.uint8)
        changes = changed_rings(pre, post)
        peers = self._rings(pre, changes, slots)
        diagnostics["peer_rings"] = peers
        offsets = []
        seen_frames = set()
        for dt in MOTION_OFFSETS:
            if dt in frames and id(frames[dt]) not in seen_frames:
                offsets.append(dt)
                seen_frames.add(id(frames[dt]))
        view = self._view(pre)
        same_view = {}
        for dt in HISTORY_OFFSETS:
            if dt not in frames:
                continue
            earlier = self._view(frames[dt])
            centered_a, centered_b = view-view.mean(), earlier-earlier.mean()
            correlation = float((centered_a*centered_b).sum()/max(1., np.linalg.norm(centered_a)*np.linalg.norm(centered_b)))
            same_view[dt] = correlation >= .38 and float(np.median(np.abs(view-earlier))) <= 36.
        diagnostics["input_observation_offsets_s"] = offsets
        diagnostics["observed_pre_seconds"] = -min(offsets) if offsets else 0.
        diagnostics["background_history_views"] = [{"offset_s": t, "same_camera_view": ok} for t, ok in same_view.items()]
        # Multi-second history is solely a persistence check. Never stitch it into a gesture.
        gesture_times = [dt for dt in offsets if dt not in HISTORY_OFFSETS]
        red_all = {dt: self._gloves(frames[dt]) for dt in offsets if same_view.get(dt, True)}
        red = {dt: red_all[dt] for dt in gesture_times}
        red = {dt: [p for p in points if p[0] >= points[0][0]-.055] for dt, points in red.items()}
        traces = self._tracks(red, "glove")
        expected = legacy.get("pointer_xy") if legacy else None
        if expected and not any(dist(t["xy"], expected) < 17 for t in traces):
            moved = self._relocation(red, frames, "glove", expected)
            if moved:
                traces.append(moved)
        arrow_all = {}
        def arrows_at(dt):
            if dt not in arrow_all:
                arrow_all[dt] = [(float(score), (x, y), 1) for score, x, y in pointer_candidates(frames[dt])]
            return arrow_all[dt]
        check_blue = bool(expected and not any(dist(t["xy"], expected) < 17 for t in traces))
        if not traces and not expected:
            # A full trajectory search is warranted only when the arrow itself
            # occurs at a consistent location near the panel closure.
            probes = [arrows_at(dt) for dt in (-.18, -.05) if dt in frames]
            check_blue = len(probes) == 2 and any(
                min(a[0], b[0]) >= .68 and dist(a[1], b[1]) < 10 for a in probes[0] for b in probes[1])
        if check_blue:
            arrow = {dt: arrows_at(dt) for dt in gesture_times}
            blue_traces = self._tracks(arrow, "arrow", expected)
            if expected and not blue_traces:
                moved = self._relocation(arrow, frames, "arrow", expected)
                if moved:
                    blue_traces.append(moved)
            traces += blue_traces
        if any(tr["style"] == "arrow" for tr in traces) or (check_blue and expected):
            for dt, comparable in same_view.items():
                if comparable:
                    arrows_at(dt)
        suspect = []
        for tr in traces:
            observations = red_all if tr["style"] == "glove" else arrow_all
            tr["history_at_dwell"] = self._history(tr["xy"], tr["shape_score"], observations, same_view)
            stays = sum(h["present"] for h in tr["history_at_dwell"])
            if stays >= 2 and tr.get("movement") != "departure":
                # A genuine pointer might have revisited an old position. It must
                # visibly vacate the old patch at a recorded movement location.
                origin = tr["path"][0]["offset_s"]
                x, y = tr["xy"]
                old = frames[origin][y:y+17, x:x+17]
                landed = frames[tr["dwell_end"]][y:y+17, x:x+17]
                change = cv.absdiff(old, landed).max(axis=2)
                if np.mean(change > 26) < .24:
                    suspect.append(tr)
        diagnostics["rejected_persistent_shapes"] = suspect
        traces = [tr for tr in traces if tr not in suspect]
        if expected:
            for style, values in (("glove", red_all), ("arrow", arrow_all)):
                close = [p for t in (-.18, -.10, -.05) for p in values.get(t, ()) if dist(p[1], expected) <= 9]
                if close:
                    quality = float(np.median([p[0] for p in close]))
                    diagnostics.setdefault("legacy_dwell_history", {})[style] = self._history(expected, quality, values, same_view)
        if traces:
            best = max(tr["shape_score"] for tr in traces)
            traces = [tr for tr in traces if tr["shape_score"] >= best-.085]
        diagnostics["cursor_tracks"] = traces
        outcomes = []
        for track in traces:
            t, glimpse = min(before, key=lambda f: abs(f[0]-track["dwell_end"]))
            out = self._at_dwell(track, glimpse, changes, peers, slots, legacy)
            if out:
                strength, target, used = out
                rank = strength + 1.4*track["shape_score"] + .2*min(track["approach_px"]/70, 1)
                outcomes.append((rank, target, used))
        if outcomes:
            outcomes.sort(key=lambda row: -row[0])
            rank, target, used = outcomes[0]
            if not any(rank-other[0] < .26 and dist(target["xy"], other[1]["xy"]) > 30 for other in outcomes[1:]):
                diagnostics["accepted"] = {"mode": target["input_support"], "style": used["style"],
                                           "dwell_xy": used["xy"], "shape_score": used["shape_score"]}
                return target, diagnostics
        taps = self._touch(frames, pre, changes, peers, slots)
        diagnostics["tap_candidates"] = taps
        if len(taps) == 1 and not outcomes:
            tap = taps[0]
            diagnostics["accepted"] = {"mode": "native_expanding_annulus", "style": "touch", "xy": tap["xy"]}
            return {"xy": tap["xy"], "side": tap["side"], "method": "native_expanding_annulus",
                    "input_support": "new_outward_ridge_on_selectable_ring", "input_style": "touch"}, diagnostics
        if not taps and not outcomes and not diagnostics['cursor_tracks']:
            flash = self._unique_flash(frames, pre, peers, slots)
            diagnostics['native_ring_flash'] = flash
            if flash:
                diagnostics['accepted'] = {'mode': 'unique_transient_ring_highlight', 'style': 'native_ui', 'xy': flash['xy']}
                return {'xy': flash['xy'], 'side': flash['side'], 'method': 'native_ring_highlight',
                        'input_support': 'unique_transient_ring_highlight', 'input_style': 'native_ui'}, diagnostics
        diagnostics["rejection"] = "ambiguous_target" if outcomes or len(taps) > 1 else "no_dynamic_input_at_selectable_target"
        return None, diagnostics

def _camera_motion(first, second):
    """Estimate camera motion from arena scenery; UI/mouse movement is an outlier."""
    if first is second:
        return np.eye(2,3,dtype=float)
    a,b=[cv.cvtColor(im[55:410,90:736],cv.COLOR_BGR2GRAY) for im in (first,second)]
    corners=cv.goodFeaturesToTrack(a,95,.025,12)
    if corners is None or len(corners)<12:return None
    points,valid,_=cv.calcOpticalFlowPyrLK(a,b,corners,None,winSize=(19,19),maxLevel=2)
    if points is None:return None
    good=valid.ravel().astype(bool)
    if good.sum()<10:return None
    offset=np.array([90,55],np.float32)
    fit,inliers=cv.estimateAffinePartial2D(corners[good,0]+offset,points[good,0]+offset,method=cv.RANSAC,
                                           ransacReprojThreshold=2.6,maxIters=400)
    return fit if fit is not None and inliers.sum()>=max(9,.5*good.sum()) else None


_POLAR_R=np.arange(3,17,dtype='float32')[:,None]
_POLAR_ANGLE=np.linspace(0.,2*np.pi,32,endpoint=False)
_PX=(_POLAR_R*np.cos(_POLAR_ANGLE)).astype('float32')
_PY=(_POLAR_R*np.sin(_POLAR_ANGLE)).astype('float32')


def _annulus_geometry(frame,xy):
    x,y=xy
    img=frame[y-22:y+23,x-22:x+23]
    if img.shape[:2]!=(45,45):return 0
    g=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    rays=cv.remap(g,22+_PX,22+_PY,cv.INTER_LINEAR).astype('float32')
    edge=rays[2:-2]-.5*(rays[:-4]+rays[4:])
    # Arc support is measured around a whole circle, including the upper hemisphere.
    return float((edge[2:]>9).mean(axis=1).max())


def _ring_signal(frame,xy,side):
    x,y=xy
    img=frame[y-17:y+18,x-17:x+18]
    if img.shape[:2]!=(35,35):return None
    rays=cv.remap(img,17+_PX[:8],17+_PY[:8],cv.INTER_LINEAR).astype('float32')
    b,g,r=cv.split(rays)
    tint=np.minimum(r-b,(r+g)*.5-b) if side=="enemy" else np.minimum(b-r,g-.89*r)
    return np.mean(np.clip(tint,-25,95),axis=0).reshape(8,4).mean(axis=1)


def _native_rings(frames,changed_rings):
    early=[im for t,im in frames.items() if -.38<=t<=-.16]
    later=[im for t,im in frames.items() if .035<=t<=.16]
    if len(early)<2 or len(later)<2:return [],None
    before=np.median(early[::max(1,len(early)//4)],axis=0).astype('uint8')
    after=np.median(later[::max(1,len(later)//3)],axis=0).astype('uint8')
    camera=_camera_motion(before,after)
    if camera is None:return [],None
    transformed=np.linalg.norm(camera[:,:2]-np.eye(2))>0.014 or np.linalg.norm(camera[:,2])>3
    aligned=cv.warpAffine(after,camera,(852,480),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP) if transformed else after
    changes=changed_rings(before,aligned)
    notes=[]
    for change in changes:
        if change['colour_change']<16:continue
        x,y=change['xy'];side=change['side']
        options=[(_annulus_geometry(before,(x+dx,y+dy)),abs(dx)+abs(dy),x+dx,y+dy)
                 for dx in range(-3,4) for dy in range(-3,4)]
        arc,_,x,y=max(options,key=lambda z:(z[0],-z[1]))
        if arc<.57:continue
        old=_ring_signal(before,(x,y),side);new=_ring_signal(aligned,(x,y),side)
        if old is None or new is None:continue
        dropped=old-new
        if np.median(dropped)<10 or (dropped>7).sum()<5:continue
        camera_shift=float(np.linalg.norm(camera@np.array([x,y,1.])-np.array([x,y])))
        if camera_shift>11:continue
        # Verify on native frames that the colour loss persisted after closure.
        # All centres share the same camera check; fast unregistered pans are rejected.
        contrast=float(np.median(dropped));clock=[]
        for t,im in frames.items():
            if not -.16<=t<=.16:continue
            sig=_ring_signal(im,(x,y),side)
            frac=float(np.median((sig-new)[dropped>7]))/contrast
            clock.append((t,frac))
        disappear=next((t for i,(t,v) in enumerate(clock[:-1]) if v<.44 and clock[i+1][1]<.51
                        and any(w>.65 for _,w in clock[:i])),None)
        if disappear is None or not -.12<=disappear<=.12:continue
        notes.append({'xy':[x,y],'side':side,'arc_fraction':round(arc,3),'colour_drop':round(contrast,2),
                      'vanished_s':round(disappear,4),'camera_shift_px':round(camera_shift,2)})
    return notes,camera


def _cursor_change(old,new,xy):
    x,y=xy
    a=old[y:y+18,x:x+12];b=new[y:y+18,x:x+12]
    if a.shape[:2]!=(18,12):return 0.
    return float(np.mean(cv.absdiff(a,b).max(axis=2)>38))


def _arrow_ink(image, point):
    """Local appearance of one opaque, connected arrow and its dark outline."""
    x,y=point
    if x<3 or y<3 or y+36>image.shape[0] or x+30>image.shape[1]:
        return None
    tile=image[y-3:y+36,x-3:x+30]
    gray=cv.cvtColor(tile,cv.COLOR_BGR2GRAY)
    yy,xx=np.indices(gray.shape)
    roi=(yy>=3)&(xx>=2)&(xx<=yy+5)&(yy<34)
    white=(roi&(gray>173)&(tile.max(axis=2).astype(int)-tile.min(axis=2)<80)).astype('uint8')
    _,labels,stats,_=cv.connectedComponentsWithStats(white)
    seeds=labels[5:11,3:8];counts=np.bincount(seeds.ravel())
    if len(counts)<2:return None
    group=int(np.argmax(counts[1:])+1)
    if counts[group]<4:return None
    left,top,width,height,area=stats[group]
    if not (4<=width<=24 and 6<=height<=30 and left<=6 and top<=8 and area>=19):return None
    body=(labels==group).astype('uint8')
    border=(cv.dilate(body,np.ones((3,3),np.uint8))>0)&(body==0)&(gray<116)
    inside=(body>0)&(gray>185)
    if border.sum()<10 or inside.sum()<12:return None
    return tile,inside,border


def _sprite_agreement(template,image,point):
    """Opaque fill and rim must move together; allow anti-aliasing and one-pixel jitter."""
    if template is None:return 0.
    x,y=point
    if x<4 or y<4 or y+37>image.shape[0] or x+31>image.shape[1]:
        return 0.
    tile,inside,border=template
    best=0.
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            other=image[y+dy-3:y+dy+36,x+dx-3:x+dx+30]
            difference=cv.absdiff(tile,other).max(axis=2)
            grade=min(np.mean(difference[inside]<59),np.mean(difference[border]<65))
            best=max(best,float(grade))
    return best


def _native_gesture(observed,frames,ring,style,camera_cache):
    xy=ring['xy'];vanished=ring['vanished_s']; times=sorted(observed)
    near=[]
    for t in times:
        if not vanished-.54<=t<=vanished+.035:continue
        picks=[p for p in observed[t] if p[0]>=.73 and dist(p[1],xy)<=28]
        if picks:near.append((t,max(picks,key=lambda p:p[0]-.004*dist(p[1],xy))))
    if len(near)<2:return None
    hypotheses=[]
    for t,p in near:
        dwell=[(u,q) for u,q in near if abs(t-u)<=.22 and dist(q[1],p[1])<=8]
        if len(dwell)<2 or dwell[-1][0]-dwell[0][0]<.031:continue
        if vanished-dwell[-1][0]>.38:continue
        tip=np.rint(np.median([q[1] for _,q in dwell],axis=0)).astype(int).tolist()
        quality=float(np.median([q[0] for _,q in dwell]))
        if quality<.765:continue
        for direction,anchor in [('departure',dwell[-1]),('arrival',dwell[0])]:
            at,seed=anchor
            # Multiple native samples of the same icon after it leaves (or before
            # it reaches) the target distinguish a cursor from a static white glyph.
            previous=[]
            cache=camera_cache.setdefault("sprites",{})
            def resemblance(u,choice):
                if style=="glove":
                    return 1.
                key=(at,seed[1],u,choice[1])
                if key not in cache:
                    anchor=(at,seed[1])
                    if anchor not in cache:
                        cache[anchor]=_arrow_ink(frames[at],seed[1])
                    cache[key]=_sprite_agreement(cache[anchor],frames[u],choice[1])
                return cache[key]
            for u in (times if direction=='departure' else reversed(times)):
                dt=abs(u-at)
                if not ((u-at)*(1 if direction=='departure' else -1)>0 and dt<=.32):
                    continue
                if any(dist(tip,item[1])<=7 and item[0]>=quality-.065 for item in observed[u]):
                    continue
                if _cursor_change(frames[at],frames[u],tip)<.25:
                    continue
                current=[]
                for choice in observed[u]:
                    score,point,size=choice
                    travel=dist(tip,point)
                    if score<max(.74,quality-.14) or not 12<=travel<=min(660,44+4700*dt):
                        continue
                    if max(seed[2],size)/max(1,min(seed[2],size))>1.9:
                        continue
                    if any(dist(point,item[1])<8 and item[0]>=score-.08 for item in observed[at]):
                        continue
                    agreement=resemblance(u,choice)
                    if agreement<.54:
                        continue
                    current.append((u,choice,agreement))
                    for v,q,prior_agreement in previous:
                        if abs(u-v)>.09 or travel<23 or dist(point,q[1])<5:
                            continue
                        if agreement+prior_agreement<1.20:
                            continue
                        pa=np.array(q[1])-tip
                        pb=np.array(point)-tip
                        if np.dot(pa,pb)<.78*np.linalg.norm(pa)*travel or travel+10<np.linalg.norm(pa):
                            continue
                        if dist(point,q[1])>20+4400*abs(u-v):
                            continue
                        pair=(at,u)
                        if pair not in camera_cache:
                            camera_cache[pair]=_camera_motion(frames[at],frames[u])
                        camera=camera_cache[pair]
                        if camera is None:
                            continue
                        projected=camera@np.array([*tip,1.])
                        independent=float(np.linalg.norm(projected-point))
                        if independent<20 or independent<.62*travel:
                            continue
                        path=[(at,seed),(v,q),(u,choice)]
                        motion_agreement=min(agreement,prior_agreement)
                        rank=(quality+.13*min(1,len(dwell)/4)+.08*min(1,travel/70)
                              -.006*dist(tip,xy)+.18*motion_agreement)
                        hypotheses.append((rank,{'style':style,'xy':tip,'shape_score':round(quality,3),
                            'dwell_start':dwell[0][0],'dwell_end':dwell[-1][0],'movement':direction,
                            'sprite_agreement':round(motion_agreement,3),
                            'approach_px':round(travel,1),'camera_relative_travel_px':round(independent,1),
                            'path':[{'offset_s':tt,'xy':list(qq[1]),'shape_score':round(float(qq[0]),3)} for tt,qq in sorted(path)]}))
                previous=[row for row in previous if abs(u-row[0])<=.09]+current
    return max(hypotheses,key=lambda x:x[0]) if hypotheses else None

def native_selection(frames, selection_reader, changed_rings):
    """Associate a moving cursor with the group of rings that vanish at selection."""
    from decision_pointer import outline_candidates
    rings,_=_native_rings(frames,changed_rings)
    result={'rings':rings,'style':None,'tracks':[],'reason':None}
    candidates=[r for r in rings if any(
        p is not r and p['side']==r['side'] and abs(p['vanished_s']-r['vanished_s'])<=.085
        and dist(r['xy'],p['xy'])>=30 for p in rings)]
    if not candidates:
        result['reason']='no_synchronous_group_of_selectable_rings'
        return None,result
    samples={t:im for t,im in frames.items() if -.6<=t<=.16}
    camera_cache={}
    for style in ('outlined_arrow','glove'):
        if style=='outlined_arrow':
            seen={t:outline_candidates(im) for t,im in samples.items()}
        else:
            seen={}
            for t,im in samples.items():
                hit=selection_reader.cursor_at(im)
                seen[t]=[(hit[1],hit[0],selection_reader.hand.shape[0])] if hit and hit[1]>=.68 else []
        outcomes=[]
        for ring in candidates:
            motion=_native_gesture(seen,samples,ring,style,camera_cache)
            if motion is None:continue
            rank,track=motion
            outcomes.append((rank+.42*ring['arc_fraction'],ring,track))
        if not outcomes:continue
        outcomes.sort(reverse=True,key=lambda o:o[0])
        result['tracks']=[dict(track,ring_xy=ring['xy'],rank=round(rank,3)) for rank,ring,track in outcomes]
        rank,ring,track=outcomes[0]
        result['style']=style
        if len(outcomes)>1 and rank-outcomes[1][0]<.11:
            result['reason']='multiple_native_destinations'
            return None,result
        result['accepted']={'ring':ring,'track':track}
        return {'xy':ring['xy'],'side':ring['side'],'pointer_xy':track['xy'],'method':'moving_pointer_and_target',
                'input_style':style,'input_support':'native_cursor_and_vanishing_ring'},result
    result['reason']='no_camera_independent_cursor_motion_at_ring'
    return None,result
