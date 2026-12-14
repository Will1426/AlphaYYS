"""Read the nearest waiting portrait independently of floor-seat registration."""
from functools import lru_cache
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from draft_card_rows import card_row
from match_tracker import PICK_SEAT

_Y, _X = np.ogrid[-10.5:11, -10.5:11]
_MASK = (_X*_X + _Y*_Y < 105) & (_Y < 8)
_Y, _X = np.ogrid[-14.5:15, -14.5:15]
_RIM = (np.hypot(_X, _Y) >= 12) & (np.hypot(_X, _Y) < 14)


def disk(frame, x, y, radius):
    crop = frame[y-radius:y+radius, x-radius:x+radius]
    tile = cv.resize(crop, (22, 22), interpolation=cv.INTER_AREA)
    pixels = tile[_MASK].astype(np.float32)
    pixels -= pixels.mean(axis=0)
    v = pixels.ravel()
    norm = float(np.linalg.norm(v))
    return v/norm if norm > 200 else np.zeros_like(v)


@lru_cache(maxsize=1)
def local_faces():
    # Optional descriptors from independent, manually identified holder portraits.
    path = Path(__file__).parent / "private" / "rail-faces.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as bank:
            return {name: bank[name] for name in bank.files if bank[name].shape == (int(_MASK.sum())*3,)}
    from vision_reference import bank
    if not bank():
        return {}
    return dict(zip(bank()["local_labels"].tolist(), bank()["local_refs"].astype(np.float32) / 512))


@lru_cache(maxsize=1)
def client_faces():
    from vision_reference import bank, vectors
    if not bank():
        return None
    # Anonymous portraits remain competitors, never positive identifications.
    return bank()["rims"], vectors("rail")


def client_name(frame, views):
    bank = client_faces()
    if bank is None:
        return None
    names, refs = bank
    # Lighting, crop and subpixel scaling vary. Compare all skins, including
    # unknown owners, before imposing any roster restriction.
    query = np.vstack([views, [disk(frame, x, y, r) for x in (819,820,821)
                              for r in (10,11,12) for y in (290,291,292)]])
    scores = np.einsum("ij,kj->ik", refs, query).max(axis=1)
    i = int(scores.argmax())
    name = str(names[i])
    if name and scores[i] >= .84 and scores[i] - scores[names != name].max(initial=0.) >= .09:
        return name


def neighbours(frame):
    return np.stack([frame[y-8:y+8, 812:828] for y in (99,126,154,181,209,236,264)])


def isolated_flash(frame, stable):
    """Require stationary neighbours and a local disappearance or zoom of the same face."""
    _, (side, _, _), before, portrait = stable
    after = neighbours(frame)
    changes = np.abs(before.astype(np.int16) - after).mean(axis=(1,2,3))
    if np.count_nonzero(before.std(axis=(1,2)).mean(axis=1) >= 22) < 2 or changes.max() > 16:
        return False
    current = frame[280:302,809:831]
    texture = portrait.std(axis=(0,1)).mean()
    if texture < 24 or cv.absdiff(portrait, current).mean() < 20:
        return False
    camp = rim_camp(frame)
    if camp and camp != side:
        return False
    if not camp and current[2:-2,2:-2].std(axis=(0,1)).mean() < .52*texture:
        return True
    original = disk(portrait,11,11,11)
    return any(float(original @ disk(frame,820,y,r)) >= .86
               for r in (14,13,15) for y in (291,290,292))


def unique(scores, floor, margin):
    ordered = sorted(scores.items(), key=lambda pair: -pair[1])
    if ordered and ordered[0][1] >= floor and (
            len(ordered) < 2 or ordered[0][1]-ordered[1][1] >= margin):
        return ordered[0][0]


def mirror_rim(frame, camp):
    # Reflections from the ornament below the portrait can contaminate the
    # mean. A mirror needs independent support on both sides of the disk.
    ring = frame[276:306,805:835]
    if ring.shape[:2] != (30,30):
        return None
    for portion in (_X < -4, _X > 4):
        b,g,r = ring[_RIM & portion].mean(axis=0)
        if abs(r-b)<42:
            return None
        fraction = (g-min(r,b))/abs(r-b)
        if (camp=="ally" and fraction<.49) or (camp=="enemy" and fraction>.45):
            return None
    return camp


def rim_camp(frame, *, mirror=False):
    # The entire HUD can be tinted blue. The inner red rim has substantially
    # less green than a friendly gold rim, even under that colour transform.
    b, g, r = frame[276:306, 805:835][_RIM].mean(axis=0)
    if abs(r-b) < 62:
        return None
    fraction = (g-min(r,b))/abs(r-b)
    if fraction > .54:
        return mirror_rim(frame,"ally") if mirror else "ally"
    if fraction < .32:
        return mirror_rim(frame,"enemy") if mirror else "enemy"
    return None


class QueueFaces:
    def __init__(self):
        self.cards = {}
        self.inferred = {}
        self.previous = None
        self.panel = self.stable = self.countdown = None
        self.last_draft = None
        self.portrait_vote = None
        self.learned = {}
        self.disputed = set()

    def draft(self, frame, stamp):
        if self.cards:
            return
        group = card_row(frame)
        if not group or group["count"] != 5:
            self.last_draft = None
            return
        if self.last_draft is None or not 0 < stamp-self.last_draft <= 1:
            self.last_draft = stamp
            return
        cards = {}
        for side in ("ally", "enemy"):
            for order, (x, y, w, h) in enumerate(group[side], 1):
                cx, cy = x+w//2, y+h//2
                if not (43 <= w <= 49 and cy >= 26):
                    return
                cards[f"{side}-{PICK_SEAT[order]}"] = np.stack([
                    disk(frame, cx+dx, cy+dy, r) for r in (15, 17, 19, 21, 23)
                    for dx in (-2, 0, 2) for dy in (-3, -1, 1, 3)])
        self.cards = cards
        for slot, views in cards.items():
            scores = {name: float(np.max(views @ ref)) for name, ref in local_faces().items()}
            name = unique(scores, .83, .095)
            if name:
                self.inferred[slot] = name

    def identity(self, row, key):
        seat = next((s for s in row.get("slots", ()) if s["slot"] == key), None)
        if not seat or seat.get("conflict") or seat.get("life") == "dead":
            return None
        if seat.get("unit") and seat.get("identity"):
            return seat["unit"]
        if key in self.disputed:
            return None
        name = self.learned.get(key) or self.inferred.get(key)
        if not name or seat.get("unit") not in (None, name):
            return None
        side = key.split("-")[0]
        if any(s["slot"] != key and s["slot"].startswith(side+"-") and
               (s.get("unit") or self.inferred.get(s["slot"])) == name for s in row["slots"]):
            return None
        return name

    def holder_scores(self, frame):
        views = np.stack([disk(frame, 820, y, r) for y in (333, 334, 335) for r in (17, 19, 21)])
        return {k: float(np.einsum("ij,kj->ik", v, views).max()) for k, v in self.cards.items()}

    def draft_holder(self, frame, row, candidates):
        """Match the current portrait against this match's five friendly draft cards."""
        if (not self.cards or row.get("side") != "ally" or not row.get("panel")
                or row.get("auto") or row.get("nonstandard") or row.get("skill_conflict")):
            return None
        scores = self.holder_scores(frame)
        allies = {k: s for k, s in scores.items() if k.startswith("ally-")}
        # Even an unnamed card competes. Only the manual panel disambiguates a mirror.
        key = unique(allies, .85, .10)
        if not key or max(scores.values()) > allies[key] + .04:
            return None
        name = candidates.get(key)
        if (not name or row.get("actor") not in (None, name)
                or self.identity(row, key) != name or key in self.disputed):
            return None
        return key, name

    def bind_owner(self, frame, row):
        """Name anonymous pick cards only after two matching, identified skill panels."""
        if not self.cards or not row.get("actor"):
            return
        scores = {k: v for k, v in self.holder_scores(frame).items() if k.startswith("ally-")}
        key = unique(scores, .88, .10)
        actor = row["actor"]
        old = self.portrait_vote
        self.portrait_vote = row["timestamp"], key, actor
        if (not key or not old or old[1:] != (key, actor)
                or not 0 < row["timestamp"]-old[0] <= .8 or row.get("actor_slot") not in (None, key)):
            return
        if (self.inferred.get(key, actor) != actor or self.learned.get(key, actor) != actor
                or any(name == actor and k != key for k, name in self.learned.items())):
            self.disputed.add(key)
            return
        self.learned[key] = actor

    def backfill(self, row, events):
        """Retrospective annotation only. Do not alter an already emitted decision snapshot."""
        for event in events:
            point = event.get("command_target")
            if (not isinstance(point, dict) or point.get("unit") or point.get("side") != "ally"
                    or not event.get("release_check") or not event.get("confirmed")):
                continue
            key = point.get("slot_id")
            if key not in self.learned or self.identity(row, key) != self.learned[key]:
                continue
            event["command_target"] = dict(point, unit=self.learned[key])
            event["release_check"] = dict(event["release_check"], named_at=row["timestamp"])
            for item in row.get("actions", ()):
                if item.get("turn") == event["turn"] and item.get("frame") == event["frame"]:
                    item.update(event)

    def first(self, frame, row):
        views = np.stack([disk(frame, 820, y, 11) for y in (290, 291, 292, 293)])
        scores = {key: float((samples @ views.T).max()) for key, samples in self.cards.items()}
        key = unique(scores, .79, .085)
        side = rim_camp(frame)
        if not key and side and scores and max(scores.values()) >= .86:
            # Mirror picks may use the very same skin. The rim can break a
            # tie across camps only when both cards resolve to the same name.
            rivals = [k for k,v in scores.items() if max(scores.values())-v < .085]
            if len(rivals)==2 and len({k.split("-")[0] for k in rivals})==2:
                owners = []
                for k in rivals:
                    camp,seat=k.split("-")
                    order=next(i for i,n in PICK_SEAT.items() if str(n)==seat)
                    picks=row.get("picks",{}).get(camp,{})
                    owners.append(picks.get(order) or picks.get(str(order)) or self.identity(row,k))
                if owners[0] and owners[0]==owners[1]:
                    if rim_camp(frame,mirror=True)!=side:
                        return None
                    key=next(k for k in rivals if k.startswith(side+"-"))
                    if scores[key]<.86:
                        return None
        if key:
            camp = key.split("-")[0]
            if side and camp != side:
                return None
            # A conflicted floor bar cannot identify a click. A matching locked
            # draft card can still name the disk without assigning any HP to it.
            picks = row.get("picks", {}).get(camp, {})
            order = next(i for i, seat in PICK_SEAT.items() if str(seat) == key.split("-")[1])
            name = picks.get(order) or picks.get(str(order)) or self.identity(row, key)
            if not name and key not in self.disputed:
                # Even an unnamed draft disk can be identified independently.
                found = client_name(frame, views)
                if (found and found != "神乐" and found not in picks.values()
                        and not any(s["slot"].startswith(camp+"-") and s["slot"] != key
                                    and s.get("unit") == found for s in row.get("slots", ()))):
                    name = found
            return camp, name, key
        # A commander has no shikigami pick card. Without card evidence
        # require both a reliable colour and a strong independent portrait.
        if side:
            scores = {n: float((views @ v).max()) for n, v in local_faces().items()}
            name = unique(scores, .85, .10)
            if not name and (not scores or not self.cards or max(scores.values())<.83):
                candidate = client_name(frame, views)
                if not self.cards or candidate in ("神乐","源赖光","八百比丘尼","晴明","源博雅","藤原道长"):
                    name = candidate
            if name:
                matches = [s for s in row.get("slots", ()) if s["slot"].startswith(side+"-")
                           and self.identity(row, s["slot"]) == name
                           and not (s.get("life_proof") == "rail_conflict" or
                                    s["slot"] in row.get("rail_disputes", ()))]
                if len(matches) == 1:
                    return side, name, matches[0]["slot"]
                if name in ("神乐","源赖光","八百比丘尼","晴明","源博雅","藤原道长") and all(s.get("unit") in (None, name) and not s.get("conflict")
                                        and s.get("life") != "dead" for s in row.get("slots", ())
                                        if s["slot"] == side+"-4"):
                    return side, name, side+"-4"
                if not self.cards and name != "神乐":
                    # A portrait supplies a camp and owner, never a guessed floor seat.
                    return side, name, None

    def observe(self, frame, row):
        stamp = row["timestamp"]
        if row["scene"] == "draft":
            self.draft(frame, stamp)
        # A waiting portrait is independent of a partially covered skill row.
        # Only bind a new card name below when the menu itself was verified.
        holder = (row.get("panel_owner") or row.get("release_owner") or
                  (row.get("actor_slot") and row.get("button_check")
                   and row.get("phase") in ("pre_turn","waiting")))
        if (row["scene"]=="battle" and not row.get("panel") and self.stable and self.panel
                and self.panel[:2]==(row.get("match_id"),row.get("turn"))
                and 0<stamp-self.stable[0]<=.30 and row.get("phase")=="waiting_rail"
                and not row.get("auto") and not row.get("nonstandard") and not row.get("detail")
                and frame.shape[:2]==(480,852) and self.first(frame,row)==self.stable[1]
                and cv.absdiff(neighbours(frame).reshape(-1,3),self.stable[2].reshape(-1,3)).mean()<6):
            # A fresh second reading at the edge. No old position or HP survives.
            row["rail_front"]=self.stable[1][:2]
            row["rail_front_slot"]=None
        if (row["scene"] != "battle" or not holder or not row.get("panel")
                or row.get("auto") or row.get("side") != "ally" or not row.get("actor")
                or row.get("nonstandard") or row.get("skill_conflict") or frame.shape[:2] != (480, 852)):
            self.previous = self.portrait_vote = self.panel = self.stable = self.countdown = None
            return
        panel = row.get("match_id"), row.get("turn"), row["actor"]
        clock = row.get("countdown")
        if panel != self.panel:
            self.previous = self.stable = self.portrait_vote = None
            self.countdown = None
        self.panel = panel
        # OCR can alternate 5/15 or 6/16 on the very same menu. A clock
        # jump vetoes carry-over, not a matching disk actually visible now.
        if clock is not None and self.countdown is not None and clock > self.countdown + 1:
            self.stable = None
        if clock is not None:
            self.countdown = clock
        if row.get("panel_owner"):
            self.bind_owner(frame, row)
        result = self.first(frame, row)
        prev = self.previous
        if not result:
            if prev and not 0 < stamp-prev[0] < .55:
                self.previous = None
            # Never renew the timestamp on a held sample. No old vote crosses
            # a queue advance, a new face or the end of this manual panel.
            if not self.stable:
                return
            result = self.stable[1]
            conflict = any(p.get("unit") and abs(p["y"]-.608) <= .012
                           and (p.get("side"), p["unit"]) != result[:2] for p in row.get("rail", ()))
            if conflict or not 0 < stamp-self.stable[0] <= .40 or not isolated_flash(frame, self.stable):
                self.stable = self.previous = None
                return
            row["rail_front_held"] = True
        else:
            self.previous = stamp, result
            self.stable = None
            if not prev or not 0 < stamp-prev[0] <= .55 or prev[1][:2] != result[:2]:
                return
            if prev[1][2] != result[2]:
                result = (*result[:2], None)
            if result[1]:
                self.stable = stamp, result, neighbours(frame), frame[280:302,809:831].copy()
        side, name, key = result
        if key and any(s["slot"] == key and (s.get("life") == "dead" or s.get("conflict")
                      or s.get("unit") not in (None, name)) for s in row.get("slots", ())):
            key = None
        row["rail_front"] = (side, name)
        row["rail_front_slot"] = key
        if name:
            row["rail"] = [p for p in row.get("rail", ()) if abs(p["y"]-.608) > .026
                           and (p["side"], p["unit"]) != (side, name)]
            if key:
                row["rail"].append(dict(side=side, unit=name, y=.608))
