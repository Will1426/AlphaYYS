"""Causal enemy cast evidence. A reaction need not advance the normal turn clock."""
from collections import deque
from math import isfinite

import cv2 as cv
import numpy as np

from coach_queue import client_faces, disk, unique
from coach_gust import kagura_face
from replay_vision import cjk

_y, _x = np.ogrid[-23.5:24, -23.5:24]
_ring = (np.hypot(_x, _y) >= 18) & (np.hypot(_x, _y) < 23)
_ARCS = tuple(_ring & (_x * sx > 0) & (_y * sy > 0)
              for sx in (-1, 1) for sy in (-1, 1))


def red_current(frame, y):
    # The empty current socket is also red. Never use this vote by itself.
    region = frame[y-24:y+24, 796:844]
    if region.shape[:2] != (48, 48):
        return False
    votes = 0
    for arc in _ARCS:
        b, g, r = region[arc].mean(0)
        votes += int(r-b > 43 and (g-b) < .40*(r-b))
    return votes >= 3


def current_holder(frame, row, queue):
    """Read the regular and raised (reaction) disks, never the waiting row."""
    heights = [h for h in (334, 319) if red_current(frame, h)]
    if not heights:
        return None
    if queue.cards:
        views = np.stack([disk(frame, 820, h+dy, rad)
                          for h in heights for dy in (-2, 0, 2) for rad in (17, 19, 21)])
        scores = {k: cv.gemm(ref, views.T, 1, None, 0).max(axis=0)
                  for k, ref in queue.cards.items()}
        rivals = {k: float(v.max()) for k, v in scores.items() if k.startswith("enemy-")}
        key = unique(rivals, .79, .075)
        if key:
            seat = next((s for s in row["slots"] if s["slot"] == key), {})
            name = queue.identity(row, key)
            # Same skin on both teams is possible. Only a known mirror may tie.
            for other, values in scores.items():
                if other.startswith("ally-") and values.max() > rivals[key]-.055:
                    if (values.max() > rivals[key]+.04 or queue.identity(row, other) != name):
                        return None
            if name and seat.get("identity") and not seat.get("conflict"):
                return key, name, heights[int(scores[key].argmax())//9]
    bank = client_faces()
    for h in heights:
        commander = None
        if bank is not None:
            names, refs = bank
            probe = np.stack([disk(frame,820,h+dy,rad) for dy in (-2,0,2) for rad in (17,19,21)])
            sims = np.einsum("ij,kj->ik",refs,probe).max(1)
            ix = int(sims.argmax())
            name = str(names[ix])
            if (name in ("神乐","晴明","八百比丘尼","源博雅","源赖光","藤原道长")
                    and sims[ix]>=.86 and sims[ix]-sims[names!=name].max(initial=0.)>=.09):
                commander = name
        if not commander and kagura_face(frame, dict(x=820, y=h, radius=22)):
            commander = "神乐"
        if commander:
            seat = next((s for s in row["slots"] if s["slot"] == "enemy-4"), {})
            if (not seat.get("conflict") and seat.get("life") != "dead"
                    and seat.get("unit") in (None, commander)):
                return "enemy-4", commander, h


def plaque_boxes(frame, cx, cy):
    """Search for high-frequency gold letters on a rust coloured brush stroke."""
    x0, y0 = max(0, cx-100), max(52, cy-12)
    patch = frame[y0:min(cy+85, 316), x0:cx+100]
    if min(patch.shape[:2]) < 20:
        return []
    b,g,r = cv.split(patch.astype(np.int16))
    ink = ((r > 152) & (g > 112) & (g-b > 25) & (r-b > 48)
           & (g-cv.blur(g,(7,7)) > 14))
    base = (r-g > 25) & (r-b > 36) & (g < 137)
    linked = cv.morphologyEx(ink.astype(np.uint8), cv.MORPH_CLOSE,
                             np.ones((4,10), np.uint8))
    boxes = []
    for a,t,w,h,_ in cv.connectedComponentsWithStats(linked)[2][1:]:
        if not (16 <= w <= 136 and 7 <= h <= 23):
            continue
        x,y = int(a+w//2+x0), int(t+h//2+y0)
        if abs(x-cx) > 37 or y < cy+3:
            continue
        cover = float(base[t:t+h, a:a+w].mean())
        if cover < .27:
            continue
        # Long titles may break into two components at a punctuation mark.
        boxes.append((cover + .002*w - .006*abs(cx-x),
                      (int(x0+a-3), y-11, int(x0+a+w+3), y+11)))
    return [b for _,b in sorted(boxes, reverse=True)[:2]]


def local_words(frame, native, xy, recognize):
    if recognize is None:
        return []
    src = frame if native is None else native
    sx,sy = src.shape[1]/852,src.shape[0]/480
    boxes = plaque_boxes(frame, *xy)
    if not boxes:
        return []
    crops = []
    for x,y,u,v in boxes:
        title = src[round(y*sy):round(v*sy),round(x*sx):round(u*sx)]
        crops.append(cv.resize(title,(round(2.4*(u-x)),52),interpolation=cv.INTER_CUBIC))
    values,_ = recognize(crops)
    return [(text,float(score),box) for (text,score),box in zip(values,boxes)]


def matches(owner, words, captions, xy):
    """Match exact commands or join two horizontally adjacent OCR pieces."""
    result = {}
    pieces = []
    for raw,score,(x,y,u,v) in captions:
        if (not isfinite(score) or score < .77 or abs((x+u)/2-xy[0]) > 62
                or not -5 <= (y+v)/2-xy[1] <= 96):
            continue
        token = cjk(raw)
        if token:
            pieces.append((token,score,x,u,(y+v)/2))
    joined = [(a+b,min(sa,sb)) for a,sa,x,u,y in pieces for b,sb,l,r,t in pieces
              if -8<=l-u<=11 and abs(y-t)<=4 and x<l and u<r and r-x<146]
    for token,score in [(p[0],p[1]) for p in pieces]+joined:
        if len(token)<2:
            continue
        for title,unit,kind,_ in words.get(token, ()):
            if unit == owner and kind in ("普攻", "技能", "形态") and cjk(title)==token:
                result[title] = max(score, result.get(title, 0))
    return result


class EnemyCasts:
    """Recognize the observable spell, not an assumed clicked target or a new turn."""
    def __init__(self):
        self.frames = deque(maxlen=10)
        self.last = {}
        self.bursts = {}
        self.previous = None
        self.holders = 0
        self.health = {}
        self.last_orbs = None

    def observe(self, frame, row, queue, words, captions, native=None, recognize=None):
        t = row["timestamp"]
        if (frame.shape[:2]!=(480,852) or row.get("scene") != "battle" or row.get("panel") or row.get("detail")
                or row.get("phase") == "exit_dialog" or not words):
            self.frames.clear()
            self.previous = self.last_orbs = None
            self.health.clear()
            return
        holder = current_holder(frame, row, queue)
        if not holder:
            return
        key, unit, y = holder
        pos = next((s.get("position") for s in row["slots"] if s["slot"] == key), None)
        if not pos or pos[1]>245:
            from coach_capsules import LAYOUTS
            x, y0 = LAYOUTS[0]["enemy"][int(key[-1])-1]
            pos = (x+33, y0-22)
        if not self.previous or self.previous[1] != holder or not 0<t-self.previous[0]<=.55:
            self.frames.clear()
            self.holders += 1
            self.health.clear()
            self.last_orbs = None
        self.previous = (t,holder)
        row["enemy_holder"] = dict(unit=unit, slot=key, y=y)
        # Opponent resources are often hidden. Our orb counter is not theirs.
        orbs = (row.get("orbs") or {}).get("enemy")
        if type(orbs) is int and 0<=orbs<=8:
            if self.last_orbs is None:
                self.last_orbs = orbs
        for s in row["slots"]:
            if (s.get("identity") and s.get("registered") and not s.get("conflict")
                    and s.get("hp") is not None and s["slot"].startswith("ally-")):
                self.health.setdefault((s["slot"],s["unit"]), s["hp"])
        hits = {}
        if pos and 105<=pos[0]<=725 and 55<=pos[1]<=245:
            xy = tuple(int(v) for v in pos)
            hits = matches(unit, words, captions, xy)
            if not hits:
                hits = matches(unit, words, local_words(frame,native,xy,recognize), xy)
        self.vote(row, holder, hits, orbs)

    def vote(self, row, holder, hits, orbs=None):
        t = row["timestamp"]
        key,unit,y = holder
        # A portrait can stay down through an earned extra turn. Track the
        # visible title separately so a long banner cannot retrigger itself.
        for name in hits:
            old = self.bursts.get((unit, name))
            first = old[0] if old and 0 <= t-old[1] < 1.5 else t
            self.bursts[unit, name] = (first, t)
        self.frames.append((t,hits))
        if len(self.frames)<2:
            return
        evidence = [(a,k,p) for a,b in self.frames if t-a<=.8 for k,p in b.items()]
        if len({k for _,k,_ in evidence})!=1:
            return
        start,skill,_ = evidence[0]
        confidence = max(s for _,_,s in evidence)
        if len(evidence)<2 and confidence < .95:
            return
        prev = self.last.get((unit,skill))
        if prev and t-prev[1]<2.25:
            return
        if prev and prev[0]==self.holders:
            # Require the independent turn clock to advance, a fresh title
            # after a long quiet interval, and two new reads of the command.
            if (row["turn"]<=prev[2] or self.bursts[unit,skill][0]-prev[1]<3.5
                    or len(evidence)<2):
                return
        self.last[unit,skill] = self.holders,t,row["turn"]
        cast = dict(turn=row["turn"], side="enemy", actor=unit, slot=key, skill=skill,
                    timestamp=start, observed_at=t, confirmed=True, basis="red_holder_and_title",
                    raised=y==319, score=round(confidence,4), title_frames=len(evidence))
        if (self.last_orbs is not None and type(orbs) is int and 0<=orbs<self.last_orbs):
            cast["spent"] = self.last_orbs-orbs
        # This only documents a concurrent drop. Splash, sharing, recoil and
        # delayed damage make it unsafe to call this a selected target.
        cast["coincident_drops"] = [
            s["slot"] for s in row.get("slots", ()) if s.get("identity") and not s.get("conflict")
            and s.get("registered") and s.get("hp") is not None
            and self.health.get((s["slot"],s.get("unit")),0)-s["hp"] >= .045]
        row["enemy_cast"] = cast
