"""Read only physical, anchored opening-bar travel and confirmed sets."""
from collections import Counter

from match_tracker import FLOOR_PICK


def equipment_fact(eq):
    name = eq.get("set")
    if eq.get("status") in {"confirmed","high-confidence"} and name and name != "无生效套装":
        return name
    return None


def record_equipment(seat, name, origin=None):
    if not name:
        return
    history=seat.setdefault("soul_history",[])
    if name not in history:history.append(name)
    # A transferred or sealed set is a battle observation, not loadout evidence.
    if not seat.get("soul") and origin!="soul_state_change":
        seat.update(soul=name,soul_confirmed=True)


class OpeningTravel:
    """Compare simultaneous displacements before the first natural turn; no post-turn inference."""
    def __init__(self, references=None, error=.006):
        self.references = references or {}
        self.error = error
        self.first = None
        self.closed = False

    def measure(self, points, opening, timestamp):
        if not opening:
            self.closed = True
        if self.closed or not self.references:
            return []
        counts = Counter((p.get("side"),p.get("unit")) for p in points)
        current = {(p["side"],p["unit"]):float(p["y"]) for p in points
                   if p.get("unit") and counts[p.get("side"),p["unit"]]==1 and 0.02<float(p["y"])<.98}
        if self.first is None or timestamp < self.first[0] or timestamp-self.first[0]>2:
            self.first = (timestamp,current)
            return []
        if timestamp==self.first[0]:
            return []
        previous=self.first[1]
        if not previous.keys() <= current.keys() or len(previous)<3:
            self.first=(timestamp,current)
            return []
        delta={k:current[k]-y for k,y in previous.items()}
        # A rail rearrangement, common translation or unmeasurable drift is not a speed sample.
        if any(v < -self.error for v in delta.values()) or max(delta.values())-min(delta.values())<2*self.error:
            return []
        output=[]
        for (side,ref),travel in delta.items():
            if side!="ally" or ref not in self.references or travel < 6*self.error:
                continue
            speed=self.references[ref]
            for (camp,name),distance in delta.items():
                if camp!="enemy" or distance<6*self.error:
                    continue
                lower=speed*(distance-2*self.error)/(travel+2*self.error)
                upper=speed*(distance+2*self.error)/(travel-2*self.error)
                if 0 < lower <= upper and upper/lower<=1.5:
                    output.append(dict(unit=name,side="enemy",lower=lower,upper=upper,method="opening_gauge"))
        return output


def record_speed(seats, picks, obs):
    if obs.get("side")!="enemy" or obs.get("method") not in {"opening_gauge","opening_order","direct_panel"}:
        return
    name=obs.get("unit")
    if not name or picks.count(name)!=1:
        return
    lo,hi=obs.get("lower"),obs.get("upper")
    from match_learner import speed_observation
    bounds=speed_observation(lo,hi)
    if not bounds:
        return
    seat=seats.setdefault(str(picks.index(name)+1),dict(name=name))
    if seat.get("speed"):
        old_lo,old_hi=seat["speed"]
        lows=[v for v in (old_lo,lo) if v is not None]
        highs=[v for v in (old_hi,hi) if v is not None]
        bounds=speed_observation(max(lows,default=None),min(highs,default=None))
    if bounds:
        seat.update(speed=bounds,speed_measured=True)


def replay_opening(att, mid, references):
    if not references:
        return []
    start=att.get("opening_start_frames",{}).get(str(mid))
    turns=[t["start_frame"] for t in att.get("turns",()) if str(t["turn_id"]).split("/")[0]==str(mid)]
    if start is None or not turns:
        return []
    stop=min(turns)
    travel=OpeningTravel(references)
    results=[]
    for sample in att.get("rail_observations",()):
        if sample.get("match_id")!=mid or not start<=sample["frame"]<stop:
            continue
        points=[dict(side={"gold":"ally","red":"enemy"}.get(p.get("colour")),unit=p.get("unit"),y=p["y_norm"])
                for p in sample["positions"]]
        results.extend(travel.measure(points,True,sample["frame"]/att["fps"]))
    return results
