"""Local, time-stamped seat observations. All inputs are normalized game pixels."""
from collections import defaultdict
from contextlib import closing
from math import dist
from pathlib import Path
import re
import sqlite3

import cv2 as cv
import numpy as np

from arena_seats import enemy_avatar_boxes, fit_formation, in_player_avatar, near_view, projection
from decision_state import _shield, _track_length, _length_reference
from match_tracker import signature
from replay_titles import action_dictionary, plaques
from replay_vision import captions, cjk, upscale


from equipment_icons import EquipmentArt, popup_rim, status_tile_at
from match_tracker import PICK_SEAT

def visible_enemy_avatars(seats):
    return enemy_avatar_boxes((s["xy"][0]-33,s["xy"][1]-2) for s in seats
                              if s.get("side")=="enemy" and s.get("xy") and not s.get("projected"))


class Seats:
    def __init__(self):
        self.models={}
        self.view=None
        self.last_vote=-float("inf")
        self.previous_bands=None
        self.model_time={}

    def read(self, image, bands, snap, stamp):
        from cast_lifecycle import rigid_bar_shift
        pan=rigid_bar_shift(self.previous_bands,bands) if self.previous_bands else None
        self.previous_bands=bands
        if pan:
            dx,dy=pan["delta_xy"]
            self.models={k:(p[0]+dx,p[1],p[2]+dy) for k,p in self.models.items()}
        view=near_view(bands)
        if view:
            self.view,self.last_vote=view,stamp
        old=snap.get("slots",())
        use_view=view or (self.view if stamp-self.last_vote<1.0 else None)
        by_id={s["slot_id"]:s for s in old}
        lengths=_length_reference([(x,y,w) for rows in bands.values() for x,y,w in rows])
        output=[]
        avatars=enemy_avatar_boxes(bands.get("enemy",()))
        for side,rows in bands.items():
            matched={}
            other="ally" if side=="enemy" else "enemy"
            if use_view and rows:
                key=(use_view,side)
                near=use_view==side+"_near"
                ys=[y for _,y,w in bands[other] if w>=26]
                model,pairs,quality=fit_formation(rows,near,float(np.median(ys)) if len(ys)>1 else None,
                                                  self.models.get(key))
                if len(pairs)>=3:
                    self.models[key]=model
                    self.model_time[key]=stamp
                    matched={j:(f"{side}-{i+1}",False) for i,j in pairs.items()}
                    if len(pairs)>=4 and view and model:
                        # Distributed, unambiguous floor correspondences can register
                        # an occupant after a perspective change without a screen-space anchor.
                        projected=projection(model,near)
                        residuals={i:np.linalg.norm(projected-[rows[j][0],rows[j][1]],axis=1) for i,j in pairs.items()}
                        fit=[i for i,d in residuals.items() if d.argmin()==i and d[i]<.23*model[1]
                             and np.partition(d,1)[1]-d[i]>.20*model[1]]
                        if len(fit)>=4 and np.ptp(projected[fit,0])>=2.7*model[1]:
                            for i in fit:matched[pairs[i]]=(f"{side}-{i+1}",True)
                # Prefer direct, same-view multi-anchor registration to a generic
                # projection. Ambiguous nearest neighbours cannot name a seat.
                candidates=[]
                for seat in old:
                    xy=seat.get("bar_xy")
                    if (not xy or seat["side"]!=side or seat.get("camera_view")!=use_view
                            or not seat.get("hp_anchor_observed")):
                        continue
                    ds=sorted((dist(xy,(x,y)),j) for j,(x,y,w) in enumerate(rows))
                    if ds and ds[0][0]<16 and (len(ds)==1 or ds[1][0]>ds[0][0]+10):
                        candidates.append((ds[0][1],seat["slot_id"]))
                if len({j for j,_ in candidates})>=2:
                    for j,k in candidates:
                        if sum(n==j for n,_ in candidates)==1:
                            for n in [n for n,(label,_) in matched.items() if label==k and n!=j]:
                                del matched[n]
                            matched[j]=(k,True)
            for j,(x,y,w) in enumerate(rows):
                key,registered=matched.get(j,(None,False))
                seat=by_id.get(key,{})
                if not 12<=y<425: continue
                shield,offset=_shield(image,x,y,4,68)
                length=_track_length(image,x,y,w,4) or lengths
                # Keep coloured HP fill in pixels on a shared scale; never turn
                # a missing shield scan into a zero shield.
                icons=icon_cells(image,x,y,avatars)
                output.append({"slot_id":key,"side":side,"unit":seat.get("unit"),"generation":seat.get("generation"),
                    "name_source":seat.get("name_source"),"registered":registered,
                    "xy":[x+33,y+2],"view":use_view,"hp_px":w,"shield_px":shield,"shield_row":offset,
                    "track_px":length,"hp_ratio":round(min(1,w/length),4) if length else None,
                    "shield_ratio":round(shield/length,4) if length and shield is not None else None,
                    "status_cells":len(icons),"_icons":icons})
        if use_view:
            present={s["slot_id"] for s in output}
            conflicts={s.get("slot_id") for s in snap.get("identity_conflicts",())}
            for side in ("ally","enemy"):
                model=self.models.get((use_view,side))
                if not model or stamp-self.model_time.get((use_view,side),-1e9)>1.:continue
                xy=projection(model,use_view==side+"_near")
                locked={PICK_SEAT[int(idx)]:name for idx,name in snap.get("locked_picks",{}).get(side,{}).items()
                        if str(idx) in ("1","2","3","4","5")}
                master=by_id.get(f"{side}-4",{})
                if master.get("name_source") and master.get("unit"):locked[4]=master["unit"]
                for ordinal,name in locked.items():
                    key=f"{side}-{ordinal}";old=by_id.get(key,{})
                    if key in present or key in conflicts or old.get("life_state")=="dead" or old.get("unit") not in (None,name):continue
                    point=np.rint(xy[ordinal-1]+[33,2]).astype(int).tolist()
                    if not (40<=point[0]<=809 and 20<=point[1]<=430):continue
                    output.append(dict(slot_id=key,side=side,unit=name,generation=old.get("generation"),
                        name_source="locked_draft_floor",registered=False,projected=True,xy=point,view=use_view,
                        hp_px=None,shield_px=None,shield_row=None,track_px=None,hp_ratio=None,shield_ratio=None,
                        status_cells=None,_icons=[]))
        return output


def icon_cells(frame,x,y,avatars=()):
    # Repeated square status tiles immediately above the capsule. Equality
    # of counts is never read as a specific buff, debuff or soul.
    top=max(0,y-24)
    roi=frame[top:y,max(0,x-12):min(frame.shape[1],x+76)]
    if roi.size==0: return []
    edge=cv.Canny(roi,65,145)
    contours=cv.findContours(edge,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]
    cells=[]
    for c in contours:
        a,b,w,h=cv.boundingRect(c)
        if 7<=w<=18 and .83*w<=h<=1.18*w and cv.contourArea(c)>.55*w*h:
            box=(max(0,x-12)+a,top+b,w,h)
            left,top_px=box[:2]
            if in_player_avatar((left,top_px,left+w,top_px+h),avatars):continue
            if all(dist(box[:2],other[:2])>5 for other in cells): cells.append(box)
    return cells


class SoulArt:
    """Catalog inventory for callers inspecting available names; image matching uses public card art."""
    def __init__(self,db):
        self.art=EquipmentArt()
        with closing(sqlite3.connect(Path(db).resolve().as_uri()+"?mode=ro",uri=True)) as cx:
            self.names=[r[0] for r in cx.execute("SELECT name FROM soul")] if cx.execute(
                "SELECT 1 FROM sqlite_schema WHERE name='soul'").fetchone() else []

    def read(self,patch):
        found=self.art.read(patch)
        return found if found and found[0] in self.names else None


def owner_at(box,seats):
    x,y,r,b=box
    point=((x+r)/2,(y+b)/2)
    distances=sorted(((np.hypot((point[0]-a["xy"][0])/1.05,(point[1]-a["xy"][1]-15)/.85),i)
                      for i,a in enumerate(seats)),key=lambda p:p[0])
    if not distances or distances[0][0]>65: return None
    if len(distances)>1 and distances[1][0]-distances[0][0]<13: return None
    return seats[distances[0][1]]


def float_boxes(frame,seats):
    """Propose compact white, green or orange text runs near an observed track."""
    out=[]
    for s in seats:
        cx,cy=s["xy"]
        x,y=max(0,cx-52),max(0,cy-48)
        roi=frame[y:min(465,cy+40),x:cx+54]
        hsv=cv.cvtColor(roi,cv.COLOR_BGR2HSV)
        hue,sat,val=cv.split(hsv)
        ink=(val>168)&((sat<62)|((sat>110)&((hue<30)|((hue>35)&(hue<83)))))
        edges=cv.morphologyEx(ink.astype("uint8"),cv.MORPH_CLOSE,np.ones((2,4),np.uint8))
        for a,b,w,h,area in cv.connectedComponentsWithStats(edges)[2][1:]:
            if 11<=h<=23 and 1.3*h<=w<=min(80,5.6*h) and .20*w*h<area<.76*w*h:
                out.append((int(x+max(0,a-1)),int(y+max(0,b-1)),int(x+a+w+1),int(y+b+h+1)))
    return out


class LocalReads:
    def __init__(self,db,rec,*,read_only=False):
        self.coach_souls=read_only
        self.words=action_dictionary(db,read_only=read_only)
        self.souls={k for k,items in self.words.items() if any(i[2]=="御魂" for i in items)}
        self.art=EquipmentArt()
        self.rec=rec
        self.pending=[]
        self.seen={}
        self.observations=[]
        self.banner_text=[]
        self.scans=[]
        self.previous_icons={}

    def classify(self,raw,score,source):
        from soul_review import SYSTEM_WORDS, literal, rank_souls
        text=cjk(raw)
        token=literal(raw)
        if score<.68: return []
        found=[]
        if (getattr(self,"coach_souls",False) and source=="banner" and score>=.96 and
                text==token and text in {"地藏像","返魂香","木魅","薙魂","蚌精"} and text in self.souls):
            return [("soul_proc",text,score)]
        if token=="时之隙" and source in {"banner","localized_text_detector"}:return [("system",token,score)]
        if token in SYSTEM_WORDS and token not in {"抵抗","免疫","效果抵抗","效果免疫"}:
            return []
        if text in self.words and len(text)>=2 and token==text:
            if any(i[2]!="御魂" for i in self.words[text]):found.append(("skill",text,score))
        elif text in {"抵抗","免疫","效果抵抗","效果免疫"}:
            found.append(("resist",text,score))
        elif source in {"floating","localized_text_detector"} and re.fullmatch(r"[+＋−-]?\d{2,7}",raw.strip()):
            found.append(("number",raw,score))
        return found

    def queue(self, crop, meta, frame):
        self.pending.append((crop,meta))

    def flush(self):
        if not self.pending:return
        crops,meta=zip(*self.pending)
        reads,_=self.rec(list(crops))
        for (raw,score),m in zip(reads,meta):
            if self.coach_souls and m["channel"]=="banner":
                self.banner_text.append((raw,float(score),m["box"]))
            for kind,name,certainty in self.classify(raw,float(score),m["channel"]):
                self.observations.append({**m,"kind":kind,"name":name,"raw":raw,"score":round(certainty,4)})
        self.pending.clear()

    def sample(self,frame_no,image,seats,opening,fps):
        self.banner_text=[]
        self.scans.append(frame_no)
        boxes=[(b,"banner") for b in plaques(image)+captions(image)]
        boxes.extend((b,"floating") for b in float_boxes(image,seats))
        avatars=visible_enemy_avatars(seats)
        bars=[(s["xy"][0]-33,s["xy"][1]-2) for s in seats if s.get("xy") and not s.get("projected")]
        accepted=[]
        for box,channel in boxes:
            x,y,r,b=map(int,box)
            if in_player_avatar(box,avatars) or status_tile_at(image,box,bars):continue
            seat=owner_at(box,seats)
            if seat is None and (not opening or channel=="floating"): continue
            if any(abs(x-a)+abs(y-c)+abs(r-d)+abs(b-e)<16 for a,c,d,e in accepted): continue
            crop=image[y:b,x:r]
            if crop.size==0:continue
            accepted.append((x,y,r,b))
            key=(x//9,y//8,channel)
            thumb=cv.resize(cv.cvtColor(crop,cv.COLOR_BGR2GRAY),(20,8))
            old=self.seen.get(key)
            if old and frame_no-old[0]<fps*.23 and cv.norm(thumb,old[1],cv.NORM_L1)/thumb.size<13:
                continue
            self.seen[key]=(frame_no,thumb)
            meta=location(frame_no,seat,(x,y,r,b),channel,opening)
            self.queue(upscale(crop),meta,image)
            if len(self.pending)>=32:self.flush()
        if len(self.seen)>4000:self.seen={k:v for k,v in self.seen.items() if frame_no-v[0]<fps}


def location(f,seat,box,channel,opening):
    s=seat or {}
    return {"frame":f,"slot_id":s.get("slot_id"),"unit":s.get("unit"),"side":s.get("side"),
            "box":list(map(int,box)),"registered":s.get("registered",False),"channel":channel,"opening":opening,
            "seat_xy":s.get("xy"),"localized_to_bar":bool(s.get("side") and s.get("xy"))}
