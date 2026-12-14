"""Causal opening observations in game coordinates. No access to suggested moves."""
from collections import deque
from functools import lru_cache

import cv2 as cv
import numpy as np

from match_actions import confirmed_action


def native_view(image, rect):
    """Invert the letterbox and game rect. Return a view, never copy the desktop."""
    from replay_viewport import source_canvas_rect
    h,w=image.shape[:2]
    x,y,bw,bh=source_canvas_rect((w,h))
    u,v,r,b=rect
    if not (x<=u<u+r<=x+bw and y<=v<v+b<=y+bh):
        return None
    tile=image[round((v-y)*h/bh):round((v+b-y)*h/bh),
               round((u-x)*w/bw):round((u+r-x)*w/bw),:3]
    return tile if tile.shape[0]>=650 and abs(tile.shape[1]/tile.shape[0]-852/480)<.035 else None


def native_lane(image, position):
    """Tri-state shield evidence and independent coloured HP fill. Never convert
    a failed registration, a white trail or an unreadable edge to a health loss.
    """
    if image is None or not position:
        return None,None
    h,w=image.shape[:2]
    x,y=position
    l,r=round((x-32)*w/852),round((x+32)*w/852)
    a,b=round((y-5)*h/480),round((y+12)*h/480)
    if l<0 or a<0 or r>w or b>h or b-a<20 or r-l<80:
        return None,None
    p=image[a:b,l:r].astype(np.int16)
    blue,green,red=p.transpose(2,0,1)
    ratio=len(p)/17
    mid=round(5*ratio)
    span=max(1,round(ratio))
    bright=(red>116)&(red-blue>54)&(red-green>16)
    dark=(red<102)&(green<85)&(blue<80)&(red>green+3)
    lane=bright[mid-span:mid+span+1].mean(0)>=.55
    base=dark[mid-span:mid+span+1].mean(0)>=.55
    if ((lane|base).mean()<.8 or lane[:14].sum()<6 or
            (red[mid-span:mid+span+1].max(0)-red[mid+span:mid+3*span+1].min(0)>43).sum()<16):
        return None,None
    # An isolated bright endpoint, text or an unrelated bar is not a run.
    holes=np.flatnonzero(np.convolve((~lane).astype(int),np.ones(5),mode="valid")[4:]>=4)
    end=int(holes[0]+4) if len(holes) else len(lane)
    fill=round(min(1.,end/len(lane)),3) if not lane[end+6:].any() else None
    mint=(green>135)&(blue>103)&(green>=red-6)&(green-blue>=-14)&(green-blue<=56)
    lo,hi=round(8*ratio),round(14*ratio)
    lines=mint[lo:hi]
    # Under a valid rim even a short white/mint line is a veto. Never infer
    # shield quantity or owner from its colour.
    if np.any(lines[:,:12].sum(1)>=4) or np.any(lines.sum(1)>=12):
        return True,fill
    light=(green[lo:hi]>148)&(blue[lo:hi]>120)&(green[lo:hi]>=red[lo:hi]-21)
    if light[:,:14].sum(1).max()>2 or light.sum(1).max()>7:
        return None,fill
    return False,fill


def isolated_number(image, box):
    """Reject a high-scoring fragment of a longer number or adjacent floating text."""
    l,t,r,b=box
    margin=max(8,round(.65*(b-t)))
    if l<margin or r+margin>image.shape[1]:
        return False
    for edge in (image[t:b,l-margin:l],image[t:b,r:r+margin]):
        hue,s,v=cv.cvtColor(edge,cv.COLOR_BGR2HSV).transpose(2,0,1)
        gold=(hue>=12)&(hue<=34)&(s>=62)&(v>188)
        # Two strokes of a neighbouring digit can be disconnected from
        # the candidate after compression. Look outside the segmentation.
        if (gold.sum(axis=0)>=max(3,.14*(b-t))).sum()>=max(3,.1*(b-t)):
            return False
    return True


def native_numbers(image, seats, candidates, recognize):
    """OCR at most two compact gold-on-red blobs per opening tick, in source pixels."""
    if recognize is None or image is None or not candidates:
        return []
    h,w=image.shape[:2]
    sx,sy=w/852,h/480
    crops=[]
    boxes=[]
    for key in candidates:
        pos=seats.get(key,{}).get("position")
        if not pos:
            continue
        x,y=pos
        l,t=max(0,round((x-78)*sx)),max(0,round((y-60)*sy))
        area=image[t:round((y+56)*sy),l:round((x+78)*sx)]
        if not area.size:
            continue
        hue,s,v=cv.cvtColor(area,cv.COLOR_BGR2HSV).transpose(2,0,1)
        gold=(hue>=12)&(hue<=34)&(s>=62)&(v>188)
        red=((hue<9)|(hue>172))&(s>104)&(v>92)
        if red.sum()<80:
            continue
        mask=cv.morphologyEx(gold.astype(np.uint8),cv.MORPH_CLOSE,
                             np.ones((max(2,round(2*sy)),max(3,round(4*sx))),np.uint8))
        for a,b,r,d,count in cv.connectedComponentsWithStats(mask)[2][1:]:
            if not (10*sy<=d<=36*sy and 1.35*d<r<5.7*d and count>=.17*r*d):
                continue
            if min(a,b)<3 or a+r+3>=area.shape[1] or b+d+3>=area.shape[0]:
                continue
            region=np.s_[b-3:b+d+3,a-3:a+r+3]
            if red[region].mean()<.13:
                continue
            cx,cy=(l+a+r/2)/sx,(t+b+d/2)/sy
            if abs(cx-x)>46 or abs(cy-y)>45:
                continue
            others=[z["position"] for k,z in seats.items() if k!=key and z.get("position")]
            if any(abs(cx-u)<=46 and abs(cy-v)<=45 for u,v in others):
                continue
            boxes.append((key,(int(l+a-3),int(t+b-3),int(l+a+r+3),int(t+b+d+3))))
            crops.append(area[region].copy())
    if not crops or len(crops)>2:
        return []
    values,_=recognize(crops)
    out=[]
    for (key,box),(value,score) in zip(boxes,values):
        value=value.strip()
        if not value.lstrip("-−").isdecimal() or not 2<=len(value)<=7:
            continue
        rec=dict(slot_id=key,name=value,score=round(float(score),4),box=box,localized_to_bar=True)
        rec["whole_number"]=isolated_number(image,box)
        rec["crit"]=rec["whole_number"] and crit_digits(image,rec)
        out.append(rec)
    return out


def flower_bar(frame):
    """Small red foreground bar. Its last few pixels survive a covering rear bar."""
    b,g,r=frame[124:169,468:547].astype(np.int16).transpose(2,0,1)
    red=(r>117)&(r-g>=56)&(r-b>=61)
    dark=(r<104)&(g<79)&(b<71)&(r>g+5)
    def run(m):
        return np.flatnonzero(m[:-1]&m[1:])
    upper=run((red[:,12:66].sum(1)>=35)&(red[:,:9].sum(1)<=3))
    lower=run(((red[:,:66]|dark[:,:66]).sum(1)>=48)&(red[:,2:15].sum(1)>=2))
    for y in lower:
        if 33<=y<=39 and np.any((upper<y-2)&(upper>=y-34)):
            # A tiny obscured tail still proves occupancy. Avoid invented
            # mid-bar readings from the space between two overlapping bars.
            width=int(red[y:y+2,:66].sum(1).max())
            if width>42 or dark[y,18:61].sum()>=31:
                return min(1.,round(width/62,3))
    return None


def clear_lane(frame,seat):
    if not seat.get("position") or seat.get("life_proof")!="lane":
        return False
    x,y=map(round,seat["position"])
    if not (34<x<817 and 10<y<458):
        return False
    p=frame[y-1:y+12,x-27:x+28].astype(np.int16)
    b,g,r=p.transpose(2,0,1)
    rim=(r[:3].max(0)-r[3:6].min(0)>40).sum()
    pale=(g[5:]>115)&(b[5:]>92)&(g[5:]>=r[5:]-24)
    return bool(rim>=40 and pale.sum(1).max()<=3)


def crit_digits(frame,number):
    """A number alone or white non-critical glyphs are insufficient."""
    box=number.get("box")
    if (not box or len(box)!=4 or number.get("score",0)<.94 or not number.get("localized_to_bar")
            or not str(number.get("name","")).lstrip("-−").isdecimal()):
        return False
    x,y,a,b=box
    if not (0<=x<a<=frame.shape[1] and 0<=y<b<=frame.shape[0] and a-x>=22 and b-y>=10):
        return False
    h,s,v=cv.cvtColor(frame[y:b,x:a],cv.COLOR_BGR2HSV).transpose(2,0,1)
    ink=(h>=12)&(h<=34)&(s>78)&(v>191)
    red=((h<9)|(h>172))&(s>106)&(v>92)
    return bool(.06<ink.mean()<.53 and red.mean()>.13 and (ink.sum(0)>=3).sum()>=13)


@lru_cache(maxsize=256)
def simple_multiplier(name,skill):
    from shikigami_registry import registry
    if name not in registry.names:
        return None
    for s in registry.skills_of(name,skill_level="max"):
        if s["name"]!=skill or s["scope"]!="enemy" or len(s["effects"])!=1:
            continue
        e=s["effects"][0]
        if (e["type"] in ("basic","damage") and len(e.get("multipliers",()))==1
                and set(e)<= {"type","multipliers","level_source"} and not s.get("mechanic")):
            return float(e["multipliers"][0])
    return None


# Do not explain a special life-bar change as ordinary damage.
SPECIAL={"龙珏","石长姬","入内雀","云外镜","蝉冰雪女","平将门","雪御前","天照"}
SHARING={"白藏主","椒图","笼梦祸津神","入内雀","晨晖惠比寿","一目连"}


def classify(window, key, before, after):
    t,pre=window[1]
    post=window[-1][1]
    dst=post["seats"][key]
    if any(r["laps"]!=0 or r["blocked"] for _,r in window):
        return "镜头或裁判阶段不明",None
    for i,(_,r) in enumerate(window):
        s=r["seats"].get(key,{})
        if s.get("native_shield") or s.get("shield") not in (0,None):
            return "有盾或不能证实无盾",None
        if s.get("shield") is None:
            # An effect may cover the middle sample. Only a localized,
            # confirmed native critical hit can bridge that single gap.
            if not (i==2 and key in r.get("native_crit",())):
                return "有盾或不能证实无盾",None
        if i!=2 and "native_fill" in s:
            if s["native_fill"] is None or abs(s["native_fill"]-s["hp"])>.065:
                return "原画血条和归一化读数不符",None
    if "native_fill" in dst:
        fill=[window[i][1]["seats"][key].get("native_fill") for i in (0,1,3,4)]
        if (None in fill or abs(fill[0]-fill[1])>.035 or abs(fill[2]-fill[3])>.035
                or min(fill[:2])-max(fill[2:])<.04):
            return "原画未确认稳定实损",None
    if any((r["seats"].get(key,{}).get("unit")!=dst["unit"] or
            r["seats"][key].get("observed_states")) for _,r in window):
        return "身份或状态变化",None
    if any(abs(pre["seats"][k]["hp"]-post["seats"][k]["hp"])>.035
           for k in pre["seats"].keys() & post["seats"].keys() if k!=key):
        return "多人变化",None
    events={a for _,r in window for a in r["casts"]}
    if len(events)!=1:
        return "缺唯一施法",None
    turn,side,unit,skill=events.pop()
    actors=[k for k,s in pre["seats"].items() if s["unit"]==unit and k.startswith(side+"-")]
    if len(actors)!=1 or key.startswith(side+"-") or key.endswith("-4") or actors[0].endswith("-4"):
        return "行动者或目标不明",None
    actor=actors[0]
    if (unit in SPECIAL or dst["unit"] in SPECIAL or pre["roster"]&SHARING or
            pre["seats"][actor].get("observed_states") or pre["extra"]):
        return "特殊结算或分摊风险",None
    mult=simple_multiplier(unit,skill)
    if not mult:
        return "非标准单段",None
    digits=[d for _,r in window for d in r["numbers"]]
    if len(digits)!=1 or digits[0][:2]!=(key,True):
        return "无唯一暴击数字",None
    outgoing=side=="enemy"
    enemy,own=(actor,key) if outgoing else (key,actor)
    paid=post["orbs"].get("enemy") if outgoing else 0
    if paid is not None and (type(paid) is not int or not 0<=paid<=8):
        return "敌方余火未确认",None
    return "待面板复核",(turn,enemy,pre["seats"][enemy]["unit"],own,pre["seats"][own]["unit"],
                        outgoing,before,after,mult,paid,digits[0][2])


class Opening:
    """Keep evidence, never inferred stats. Stop on lap change or after eight turns."""
    def __init__(self):
        self.last_flower=None
        self.samples=deque(maxlen=5)
        self.events=set()
        self.enemy_titles={}
        self.recent={}
        self.hits={}
        self.closed=False

    def observe(self,frame,row,native=None,recognize=None):
        t=row["timestamp"]
        if row.get("scene")!="battle" or row.get("detail"):
            self.samples.clear()
            self.last_flower=None
            return
        slots=row.get("slots",())
        owners=[s for s in slots if s["slot"].startswith("enemy-") and s.get("identity") and
                not s.get("conflict") and s.get("life")!="dead" and s.get("unit") in ("千姬","雪御前")]
        if len(owners)==1 and owners[0]["unit"]=="雪御前" and row.get("camera")=="ally_near":
            key=owners[0]["slot"]
            hp=flower_bar(frame)
            old=self.last_flower
            if hp and old and old[0]==key and 0<t-old[1]<=.6 and abs(old[2]-hp)<.13:
                row["summons"]=[dict(owner=key,unit="雪御前",name="龙胆蓝璃",hp=hp,position=[503,159])]
            self.last_flower=(key,t,hp) if hp else None
        else:
            self.last_flower=None
        if (row.get("turn") or 0)>8 or (row.get("referee_laps") or 0)>0:
            self.closed=True
        if not self.closed:
            self._measure(frame,row,t,slots,native,recognize)
        if self.hits:
            row["opening_hits"]=tuple(self.hits.values())

    def _measure(self,frame,row,t,slots,native=None,recognize=None):
        if self.samples and not 0<t-self.samples[-1][0]<=.55:
            self.samples.clear()
        seats={s["slot"]:s.copy() for s in slots if s.get("registered") and s.get("identity")
               and s.get("unit") and not s.get("conflict") and s.get("life")!="dead" and s.get("hp")}
        events=[]
        # The portrait clock may still belong to the previous actor on a
        # reaction. Keep the observed cast separate from the manual log.
        # Count the same plaque only once when both readers confirm it.
        for a in (*row.get("actions",()), row.get("enemy_cast")):
            if not confirmed_action(a):
                continue
            event=a["turn"],a["side"],a["actor"],a["skill"]
            if event in self.events:
                continue
            self.events.add(event)
            if a["side"]=="enemy":
                last=self.enemy_titles.get(event[2:])
                if last is not None and 0<=t-last<=1.:
                    continue
                self.enemy_titles[event[2:]]=t
            events.append(event)
        # Measure only registered seats, retain scalars rather than full-resolution frames.
        for key,s in seats.items():
            if native is not None:
                guard,fill=native_lane(native,s.get("position"))
                s.update(native_shield=guard,native_fill=fill)
                if guard is False and s.get("shield") is None and s.get("life_proof")=="lane":
                    s["shield"]=0.
                if self.samples:
                    old=self.samples[-1][1]["seats"].get(key,{})
                    if old.get("unit")==s["unit"] and old["hp"]-s["hp"]>=.045:
                        self.recent[key]=t
            elif s.get("shield") is None and clear_lane(frame,s):
                s["shield"]=0.
        fresh=[k for k in seats if 0<=t-self.recent.get(k,-10)<=.51]
        digits=native_numbers(native,seats,fresh,recognize)
        if digits:
            row["native_digits"]=digits
        numbers=[(d.get("slot_id"),crit_digits(frame,d),d.get("name")) for d in row.get("floating_hits",())]
        for d in digits:
            z=(d["slot_id"],d["crit"],d["name"])
            if z not in numbers:
                numbers.append(z)
        self.samples.append((t,dict(seats=seats,casts=events,numbers=numbers,orbs=row.get("orbs",{}),
            native_crit={d["slot_id"] for d in digits if d["crit"]},
            laps=row.get("referee_laps"),roster={s.get("unit") for s in slots},
            blocked=(row.get("scene_motion") or {}).get("kind") in ("camera_pan","field_motion"),
            extra=bool(row.get("gear_events") or row.get("summons")))))
        if len(self.samples)<5:
            return
        for key in seats:
            values=[r["seats"].get(key,{}).get("hp") for _,r in self.samples]
            if None in values or abs(values[0]-values[1])>.019 or abs(values[-2]-values[-1])>.019:
                continue
            before,after=sum(values[:2])/2,sum(values[-2:])/2
            if before-after<.055 or not after-.02<=values[2]<=before+.02:
                continue
            reason,hit=classify(self.samples,key,before,after)
            row.setdefault("opening_audit",[]).append((key,round(before-after,3),reason))
            if native is not None:
                samples=[r["seats"][key] for _,r in self.samples]
                row.setdefault("native_audit",[]).append(dict(slot=key,
                    guards=[s.get("native_shield") for s in samples],
                    fills=[s.get("native_fill") for s in samples],
                    digits=[d for _,r in self.samples for d in r["numbers"] if d[0]==key]))
            if hit:
                self.hits.setdefault(hit[0],hit)
