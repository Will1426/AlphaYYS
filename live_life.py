"""Confirm defeat from continuous, independent floor and action-rail observations."""
from collections import defaultdict
import numpy as np


TEMPORARY_CUES = frozenset(("雷冢","归源术","离殇","雪折","川怒","幻化"))


class SeatLife:
    def __init__(self, hz):
        self.max_gap = max(.45, 1.6/hz)
        self.last = None
        self.view = None
        self.seen = {}
        self.absent = {}
        self.rail_refs = defaultdict(list)
        self.away = set()
        self.transition_until = {}

    def update(self, tracker, stamp, frame, seats, points, face, motion, hud, reads):
        current = tracker.snapshot()
        view = current.get("camera_view")
        stable = motion.get("kind") in ("stable", "local_motion")
        field = frame[80:394:8,110:725:8]
        clear = field.size and field.std()>14 and np.mean(field.min(axis=2)>235)<.65
        if self.last is None or not 0<stamp-self.last<=self.max_gap or self.view!=view:
            self.absent.clear()
        self.last, self.view = stamp, view
        slots = {s["slot_id"]:s for s in current["slots"] if s.get("unit")}
        self.absent = {k:t for k,t in self.absent.items() if k in slots}
        bars = {s["slot_id"] for s in seats if s.get("registered") and s.get("hp_px",0)
                and not s.get("projected")}
        bars.update(k for k,s in slots.items() if s.get("hp_anchor_observed") and
                    s.get("last_seen_s")==round(stamp,3) and s.get("projection_quality",0)>=.65)
        if not stable or not clear or hud.get("exit_dialog"):
            self.absent.clear()
            return
        # Real in-battle captions can mark a substitute/temporary disappearance. A
        # directly reacquired bar restores the original seat, including a revived occupant.
        held = set()
        for s in slots.values():
            if s.get("temporary_absence") or s.get("occupant_state") in ("absent","feigned","tomb","merged"):
                held.add(s["slot_id"])
        for read in reads:
            if read.get("name") in TEMPORARY_CUES:
                key = read.get("target_slot")
                if not key and read["name"]!="归源术":
                    key = read.get("slot_id")
                if key in slots:
                    covered = (key,)
                elif read["name"] in ("雷冢","归源术","幻化"):
                    covered = slots
                else:
                    continue
                for seat in covered:
                    self.transition_until[seat] = stamp+2.
        self.transition_until = {k:t for k,t in self.transition_until.items() if t>=stamp}
        held.update(self.transition_until.keys()-bars)
        self.away.update(held)
        for k in bars & slots.keys():
            s = slots[k]
            self.seen[k] = (s["unit"],s.get("generation"),view)
            self.absent.pop(k,None)
            if k not in held:
                self.away.discard(k)
                if s.get("life_state") in ("defeated","dead"):
                    tracker.observe_occupant(s["side"], k, "revived")
        rail = [p for p in points if not p.get("action_class")]
        for p in rail:
            if p.get("unit") and p.get("vector") is not None:
                refs = self.rail_refs[p["unit"]]
                if not any(float(p["vector"]@v)>.88 for v in refs):
                    refs.append(p["vector"])
                    del refs[:-4]
        heights = sorted(p["y"] for p in points if p.get("y") is not None)
        gaps = np.diff(heights)
        incomplete = len(gaps)>=3 and max(gaps)>max(19.,1.9*float(np.median(gaps)))
        if not face or len(rail)<2 or incomplete:
            self.absent.clear()
            return
        conflicts = {s.get("slot_id") for s in current.get("identity_conflicts",())}
        for k,s in slots.items():
            side,name = s["side"],s["unit"]
            possible = (self.seen.get(k)==(name,s.get("generation"),view) and k not in bars|conflicts|self.away
                        and any(key.startswith(side+"-") for key in bars))
            # Never infer a KO from an obscured right edge. The cut-in can
            # remain longer than the absence timeout, even on a steady camera.
            if k == "ally-6" and hud.get("panel") and not hud.get("auto_cards"):
                self.absent.pop(k, None)
                continue
            refs = self.rail_refs.get(name,())
            refs = (*refs, *(v for seat,v in getattr(tracker,"menu_refs",{}).items() if seat==(k,name)))
            # Unknown queue portraits are negative evidence only if their pixels can
            # exclude a known portrait of this occupant. A missing/obscured queue is neutral.
            missing = possible and all(p.get("unit")!=name and (p.get("unit") or
                      (refs and p.get("vector") is not None and max(float(p["vector"]@v) for v in refs)<.62))
                      for p in rail)
            if not missing:
                self.absent.pop(k,None)
            elif stamp-self.absent.setdefault(k,stamp)>=1.5 and s.get("life_state") not in ("dead","defeated"):
                tracker.observe_occupant(side,k,"defeated")
