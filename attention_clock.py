"""The two-sided HUD clock. Frame numbers always refer to the source recording."""
from collections import Counter, defaultdict
from math import dist

import cv2 as cv
import numpy as np

from battle_hud import current_referee, turn_order
from match_tracker import patch, signature


# Colours of the team rim on a rail portrait, in the recording player's camp.
RIM_SIDES = {"red": "enemy", "gold": "ally"}


def rim_side(colour, palette=None):
    if colour in RIM_SIDES:
        return RIM_SIDES[colour]
    return (palette or {}).get(colour)


def frame_colour(frame, x, y, radius):
    """Vote on the annulus, requiring colour in several sectors rather than hair colour."""
    r = int(radius)
    cut = patch(frame, (x, y), r + 2)
    if cut.shape[:2] != (2*r+4, 2*r+4):
        return None
    yy, xx = np.indices(cut.shape[:2]) - (r+2)
    rad = np.hypot(xx, yy)
    annulus = (rad >= .84*r) & (rad <= 1.04*r)
    h, s, v = cv.split(cv.cvtColor(cut, cv.COLOR_BGR2HSV))
    vivid = annulus & (s > 65) & (v > 80)
    sectors = np.floor((np.arctan2(yy, xx)+np.pi)*8/(2*np.pi)).astype(int) % 8
    masks = {"red": (h < 10) | (h >= 164), "blue": (h >= 89) & (h <= 124),
             "gold": (h >= 11) & (h <= 38)}
    votes = []
    for name, mask in masks.items():
        counts = np.bincount(sectors[vivid & mask], minlength=8)
        votes.append((sum(counts >= max(2,r//6)), int(counts.sum()), name))
    a,b = sorted(votes, reverse=True)[:2]
    return a[2] if a[0] >= 4 and a[1] >= 1.35*b[1] else None


def rim_consensus(frame,x,y,r):
    # Hough can find the outer UI ornament instead of the coloured inner rim.
    # A clipped portrait at the edge still has a visible left and top arc.
    pad=max(0,x+r+3-frame.shape[1])
    local=cv.copyMakeBorder(frame[max(0,y-r-4):y+r+5,max(0,x-r-4):min(frame.shape[1],x+r+5)],
                            0,0,0,pad+4,cv.BORDER_CONSTANT)
    cx=x-max(0,x-r-4)
    cy=y-max(0,y-r-4)
    radii=range(max(12,round(.74*r)),r+1,2)
    votes=Counter(frame_colour(local,cx,cy,k) for k in radii)
    votes.pop(None,None)
    best=votes.most_common(2)
    return best[0][0] if best and best[0][1]>=2 and (len(best)==1 or best[0][1]>best[1][1]) else None


def rail_sample(frame, icons=None, roster=None, *, refine_rim=False):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    centers = turn_order(gray)
    if len(centers) < 2:
        return None, []
    height,width = gray.shape
    cx = int(np.median([x for x,y in centers]))
    # The column and the scale come from the small repeating portraits. Search
    # below their upper ranks for the distinctly larger current portrait.
    left,right = max(0,cx-37), min(width,cx+38)
    top,bottom = int(.36*height), int(.88*height)
    crop = gray[top:bottom,left:right]
    referee = current_referee(frame,centers)
    circles = None if referee else cv.HoughCircles(crop,cv.HOUGH_GRADIENT,1,18,param1=95,param2=22,
                               minRadius=18,maxRadius=30)
    choices = []
    for px,py,pr in (() if circles is None else circles[0]):
        x,y,r = int(round(px))+left,int(round(py))+top,int(round(pr))
        above = sum(cy < y-r for _,cy in centers)
        if abs(x-cx)>10 or above<2 or centers[-1][1]>y+r*1.25:
            continue
        col = rim_consensus(frame,x,y,r) if refine_rim else frame_colour(frame,x,y,r)
        choices.append((bool(col),-abs(x-cx),y,r,x,col))
    points=[]
    def portrait(x,y,r,col,action_class=None):
        face=patch(frame,(x,y),max(6,round(.75*r)))
        vec=signature(face)
        known=icons.read(face, roster or ()) if not action_class and icons is not None and (roster or refine_rim) and vec is not None else None
        row={"x":x,"y":y,"y_norm":round(y/(height-1),5),"radius":r,"colour":col,
             "vector":vec,"unit":known["unit"] if known else None}
        if action_class:row["action_class"]=action_class
        return row
    current=None
    if referee:
        current=portrait(*referee,None,"duel_referee")
    elif choices:
        _,_,y,r,x,col=max(choices)
        current=portrait(x,y,r,col)
    if current and not referee and current["vector"] is None:
        current=None
    for x,y in centers:
        if current and dist((x,y),(current["x"],current["y"])) < current["radius"]+5:
            continue
        points.append(portrait(x,y,14,frame_colour(frame,x,y,14)))
    if current:
        points.append(current)
    return current,points


class RailClock:
    """Keep the last proven portrait through flicker and explicitly mark gaps."""
    def __init__(self, fps, stable_seconds=0):
        self.fps=fps
        self.stable_frames=round(stable_seconds*fps)
        self.active=None
        self.pending=None
        self.turns=[]
        self.previous=[]
        self.counter=0
        self.last_seen=None
        self.lost=None

    def track(self, points, frame):
        pairs=[]
        for i,p in enumerate(points):
            if p["vector"] is None and not p.get("action_class"):
                continue
            for j,q in enumerate(self.previous):
                if p.get("action_class")!=q.get("action_class"):continue
                if frame-q["frame"] > self.fps*.7 or (p["colour"] and q["colour"] and p["colour"]!=q["colour"]):
                    continue
                sim=1.0 if p.get("action_class") else float(p["vector"] @ q["vector"])
                if sim >= .76:
                    pairs.append((sim-.08*abs(p["y_norm"]-q["y_norm"]),i,j))
        mapped={}
        used=set()
        for _,i,j in sorted(pairs,reverse=True):
            if i not in mapped and j not in used:
                mapped[i]=self.previous[j]
                used.add(j)
        rows=[]
        for i,p in enumerate(points):
            q=mapped.get(i)
            if not q:
                self.counter+=1
            p.update(track_id=q["track_id"] if q else self.counter,frame=frame)
            row={k:p[k] for k in ("track_id","unit","y_norm","colour")}
            if p.get("action_class"):row["action_class"]=p["action_class"]
            row["dy_norm"]=round(p["y_norm"]-q["y_norm"],5) if q else None
            rows.append(row)
        # A queued portrait takes the large slot while its former holder re-enters the queue.
        # Compare tracked identities, not camera coordinates or a single moving small portrait.
        large=[p for p in points if p.get("radius",0)>=18]
        old=[p for p in self.previous if p.get("radius",0)>=18]
        if len(large)==len(old)==1:
            new_id=large[0]["track_id"]; old_id=old[0]["track_id"]
            if (new_id!=old_id and any(p["track_id"]==new_id for p in self.previous if p is not old[0])
                    and any(p["track_id"]==old_id for p in points if p is not large[0])):
                large[0]["queue_advanced"]=True
        self.previous=[p for p in points if p["vector"] is not None or p.get("action_class")]
        return rows

    @staticmethod
    def same(a,b):
        if a.get("action_class") or b.get("action_class"):
            return a.get("action_class")==b.get("action_class")
        sides = (rim_side(a["colour"]), rim_side(b["colour"]))
        if all(sides) and sides[0] != sides[1]:
            return False
        similarity=float(a["vector"] @ b["vector"])
        if a["colour"] and b["colour"] and a["colour"]!=b["colour"]:
            return similarity>=.90
        return similarity>=.68

    def step(self, frame, face, match_id):
        if self.active and (match_id!=self.active["match_id"] or frame-self.last_seen>self.fps*.85):
            self.active["end_frame"]=self.last_seen+1
            self.lost=self.active
            self.active=self.pending=None
        if face is None:
            self.pending=None
            return
        advanced=face.get("queue_advanced") or (self.pending and self.pending[1].get("queue_advanced") and
                 face.get("track_id")==self.pending[1].get("track_id"))
        if self.active and not advanced and self.same(self.active["anchor"],face):
            if frame-self.last_seen>self.fps*.30:
                self.active["unseen_intervals"].append([self.last_seen+1,frame])
            self.last_seen=frame
            self.active["last_frame"]=frame
            self.active["colours"][face["colour"]]+=1
            if face["unit"]: self.active["names"][face["unit"]]+=1
            self.pending=None
            return
        if not self.pending or not self.same(self.pending[1],face) or self.pending[2]!=match_id or (advanced and self.pending[1].get("track_id")!=face.get("track_id")):
            self.pending=(frame,face,match_id)
            return
        first,initial,_=self.pending
        if frame-first<self.stable_frames and face.get("action_class")!="duel_referee":
            return
        boundary=("rail_advance" if initial.get("queue_advanced") else "portrait_change") if self.active else "first_visible"
        if not self.active and self.lost and self.lost["match_id"]==match_id:
            boundary="reacquired_same_face" if self.same(self.lost["anchor"],initial) else "changed_after_gap"
        if self.active:
            self.active["end_frame"]=first
        self.active={"start_frame":first,"last_frame":frame,"match_id":match_id,
                     "anchor":initial,"track_id":initial["track_id"],"boundary":boundary,"unseen_intervals":[],
                     "face_box":[max(0,initial["x"]-initial["radius"]),max(0,initial["y"]-initial["radius"]),
                                 min(852,initial["x"]+initial["radius"]+1),min(480,initial["y"]+initial["radius"]+1)],
                     "colours":Counter(c for c in (initial["colour"],face["colour"]) if c),
                     "names":Counter(n for n in (initial["unit"],face["unit"]) if n)}
        self.turns.append(self.active)
        if initial.get("action_class"):self.active["action_class"]=initial["action_class"]
        self.last_seen=frame
        self.pending=None

    def finish(self,descriptors=False):
        for t in self.turns:
            t.setdefault("end_frame",t["last_frame"]+1)
            anchor=t.pop("anchor",None)
            if descriptors and anchor is not None:t["descriptor"]=anchor["vector"]
            t["colours"].pop(None,None)
        return self.turns


def dominant_rim(turn):
    votes = Counter(turn["colours"]).most_common(2)
    if not votes or votes[0][1] < 2 or (len(votes)>1 and votes[0][1] < 2*votes[1][1]):
        return None
    return votes[0][0]


def side_of(turn, palette=None):
    return rim_side(dominant_rim(turn), palette)


def pair_panels(turns, events, fps):
    """Only an in-interval panel may corroborate a turn. Never bridge a cut."""
    groups=defaultdict(list)
    explicit={(t["match_id"],t["manual_frame"]):j for j,t in enumerate(turns) if t.get("manual_frame") is not None}
    for i,event in enumerate(events):
        release=round(event["time_s"]*fps)
        key=(event["match"]["match_id"],release)
        if key in explicit:
            groups[explicit[key]].append(i)
            continue
        for j,t in enumerate(turns):
            if t["match_id"]==event["match"]["match_id"] and t["start_frame"]<=release<t["end_frame"]:
                groups[j].append(i)
                break
    return groups


def reconcile_clock(turns, panels, fps, windows, hud=None):
    """Reconnect a verified face through a cut. A measured manual input owns its ready frames."""
    by_match=defaultdict(list)
    for event in panels:
        by_match[event["match"]["match_id"]].append(round(event["time_s"]*fps))
    def same_portrait(a,b):
        if a["match_id"]!=b["match_id"]:return False
        if a.get("action_class") or b.get("action_class"):
            return a.get("action_class")==b.get("action_class")
        left=set(a["names"]); right=set(b["names"])
        if left and right and left.isdisjoint(right):return False
        ca=Counter(a["colours"]).most_common(1); cb=Counter(b["colours"]).most_common(1)
        if ca and cb and ca[0][0]!=cb[0][0]:return False
        va,vb=a.get("descriptor"),b.get("descriptor")
        return bool(left & right or va is not None and vb is not None and float(np.dot(va,vb))>=.83)
    from cast_lifecycle import manual_edges
    observed=list(manual_edges(hud or [],fps))
    edges=[n for n,_,_ in observed]
    def in_window(a,b):
        return any(lo<=a<=b<hi for lo,hi in windows)
    merged=[]
    for row in turns:
        prev=merged[-1] if merged else None
        same=prev and same_portrait(prev,row) and row.get("boundary")!="rail_advance"
        if same and in_window(prev["start_frame"],row["start_frame"]):
            left=prev["end_frame"];right=row["start_frame"]
            # A second independently witnessed manual input across a rail blackout can indicate an extra turn.
            times=edges if hud is not None else by_match[row["match_id"]]
            two_edges=left<right and any(prev["start_frame"]<=f<left for f in times) and any(right<=f<row["end_frame"] for f in times)
            gap=right-left
            if not two_edges and (gap<=round(2.5*fps) or row.get("boundary")=="reacquired_same_face" and gap<=round(.85*fps)):
                if gap>0:prev["unseen_intervals"].append([left,right])
                prev["unseen_intervals"].extend(row["unseen_intervals"])
                prev["end_frame"]=row["end_frame"]
                prev["last_frame"]=row["last_frame"]
                for field in ("names","colours"):prev[field]=Counter(prev[field])+Counter(row[field])
                prev["reconnections"]=prev.get("reconnections",0)+1
                continue
        merged.append({**row,"unseen_intervals":list(row["unseen_intervals"])})
    # Positive panel cues can survive a completely obscured rail. Reserve a
    # disjoint interval for each verified click instead of double-counting it.
    manual=[]
    used_holders=set()
    def preference(event):
        f=round(event["time_s"]*fps)
        return (not any(abs(n-f)<=.52*fps for n in edges),f)
    for e in sorted(panels,key=preference):
        d=e.get("decision_evidence",{})
        closure=d.get("panel_closure") or {}
        support=closure.get("verification") or d.get("button_geometry")
        if not support:continue
        mid=e["match"]["match_id"]
        f=round(e["time_s"]*fps)
        interval=next(((lo,hi) for lo,hi in windows if lo<=f<hi),None)
        if not interval:continue
        lo,hi=interval
        times=(closure.get("row_evidence") or {}).get("open_evidence_s") or []
        start=max(lo,min([f-round(.30*fps)]+[round(t*fps) for t in times if 0<e["time_s"]-t<=1]))
        edge=min((n for n in edges if abs(f-n)<=.52*fps),key=lambda n:abs(f-n),default=f)
        own=next((r for r in merged if r["match_id"]==mid and r["start_frame"]<=edge<r["end_frame"]),None)
        if own is None:own=next((r for r in merged if r["match_id"]==mid and r["start_frame"]<=f<r["end_frame"]),None)
        if own and (own.get("action_class")=="duel_referee" or id(own) in used_holders):continue
        stop=min(hi,f+round(2.5*fps)+1)
        # A new stable holder ends the response window. A portrait transition
        # during the last few ready frames is superseded by the observed panel.
        next_holder=next((r["start_frame"] for r in merged if r["match_id"]==mid and r["start_frame"]>f),None)
        if next_holder is not None:stop=min(stop,next_holder)
        row=dict(own) if own else {"match_id":mid,"names":{},"colours":{},"unseen_intervals":[]}
        if own:
            used_holders.add(id(own))
            start=min(own["start_frame"],max(lo,edge))
            stop=min(hi,max(own["end_frame"],edge+1))
        start=max(start,max((r["end_frame"] for r in merged if r.get("action_class")=="duel_referee"
                             and r["match_id"]==mid and r["end_frame"]<=f),default=lo))
        row.update(start_frame=start,end_frame=stop,manual_frame=f,boundary="verified_manual_panel",
                   rail_boundary=(own or {}).get("boundary"),source="manual_panel_and_rail" if own else "manual_panel",
                   unseen_intervals=[gap for gap in row["unseen_intervals"] if gap[1]>start and gap[0]<stop])
        manual.append(row)
    manual.sort(key=lambda r:r["manual_frame"])
    for prev,nxt in zip(manual,manual[1:]):
        if prev["match_id"]==nxt["match_id"] and prev["end_frame"]>nxt["start_frame"]:
            cut=max(prev["manual_frame"]+1,nxt["start_frame"])
            prev["end_frame"]=nxt["start_frame"]=cut
    result=list(manual)
    for row in merged:
        pieces=[(row["start_frame"],row["end_frame"])]
        for m in manual:
            if m["match_id"]!=row["match_id"]:continue
            kept=[]
            for a,b in pieces:
                if b<=m["start_frame"] or m["end_frame"]<=a:kept.append((a,b))
                else:
                    if a<m["start_frame"]:kept.append((a,m["start_frame"]))
                    if m["end_frame"]<b:kept.append((m["end_frame"],b))
            pieces=kept
        minimum=1 if row.get("action_class")=="duel_referee" else max(2,round(.4*fps))
        result.extend({**row,"start_frame":a,"end_frame":b} for a,b in pieces if b-a>=minimum)
    return sorted(result,key=lambda t:(t["start_frame"],t["end_frame"]))
