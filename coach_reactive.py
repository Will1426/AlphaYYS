from collections import Counter
import cv2 as cv
import numpy as np
from equipment_icons import inner_vector
TWO_PIECE = frozenset("土蜘蛛 胧车 荒骷髅 地震鲶 蜃气楼 鬼灵歌伎 夜荒魂 八咫镜 天羽羽斩 预言星盘 月之石 纺缘锤 稻荷穗箭".split())



def diamond(frame, x, y):
    """A blue cap alone is common in particles. Require the rising tip
    and coherent edges along three sides of the tilted square below it.
    """
    tile = frame[y-28:y+23,x-22:x+23]
    if tile.shape[:2] != (51,45):
        return False
    cap = cv.cvtColor(tile[:12,13:32],cv.COLOR_BGR2HSV)
    if cv.countNonZero(cv.inRange(cap,(76,52,96),(113,255,255))) < 16:
        return False
    gray = cv.cvtColor(tile,cv.COLOR_BGR2GRAY)
    gx=cv.Sobel(gray,cv.CV_32F,1,0,ksize=3)
    gy=cv.Sobel(gray,cv.CV_32F,0,1,ksize=3)
    u=np.arange(3,15)
    good=0
    for a,b in ((1,1),(-1,1),(1,-1),(-1,-1)):
        xx=22+a*u
        yy=28+b*(np.arange(15,22)[:,None]-u)
        dx,dy=gx[yy,xx],gy[yy,xx]
        # Count a line at one radius, not unrelated edges anywhere on the disk.
        aligned=(np.abs(dx+dy*a*b)>82) & (np.abs(dx-dy*a*b)<.7*np.abs(dx+dy*a*b))
        if np.max((aligned[1:]|aligned[:-1]).sum(axis=1))>=6:
            good+=1
    return good>=3



class ReactiveGear:
    def __init__(self):
        self.last = {}
        self.votes = {}
        self.known = {}
        self.titles = {}

    @staticmethod
    def match(frame, x, y, art):
        # The blue flame rises above the 36px emblem. Do not search the
        # full screen or treat a status tile / shield colour as a set.
        if not (24 <= x <= 826 and 52 <= y <= 398):
            return None
        cap = cv.cvtColor(frame[y-44:y-25,x-13:x+13],cv.COLOR_BGR2HSV)
        if cv.countNonZero(cv.inRange(cap, (76,52,96),(113,255,255))) < 48:
            return None
        samples = []
        centres = []
        for dy in (-19,-16,-13):
            for dx in (-4,-2,0,2,4):
                v=inner_vector(frame[y+dy-18:y+dy+18,x+dx-18:x+dx+18])
                if v is not None:
                    samples.append(v)
                    centres.append((x+dx,y+dy))
        if not samples or len(art.classes)<2:
            return None
        vectors = np.stack(samples)
        # Reject very weak patches cheaply. All close calls and positive
        # matches still go through the full descriptor and margin checks.
        if (art.vectors @ vectors.T).max() < .68:
            return None
        matches=cv.gemm(art.vectors,vectors,1,None,0,flags=cv.GEMM_2_T)
        scores=matches.max(axis=1)
        i=int(scores.argmax())
        best=float(scores[i])
        if best < .705:
            return None
        name=str(art.names[i])
        if name in TWO_PIECE:
            return None
        if best-float(scores[art.names!=name].max()) < .14:
            return None
        # Search only the immediate neighbourhood of the winning descriptor.
        u,v=centres[int(matches[i].argmax())]
        if any(diamond(frame,u+a,v+b) for a in (0,-2,2) for b in (0,-2,2)):
            return name, best

    def observe(self, frame, row, art):
        stamp=row["timestamp"]
        slots=row.get("slots",())
        hits=[]
        counts=Counter(s.get("unit") for s in slots if s["slot"].startswith("enemy-"))
        if row.get("camera")=="enemy_near" or (row.get("scene_motion") or {}).get("kind")=="camera_pan":
            self.votes.clear()
            self.last.clear()
            return
        for s in slots:
            key,unit=s["slot"],s.get("unit")
            if (key,unit) in self.known:
                continue
            if (not key.startswith("enemy-") or key=="enemy-4" or not unit or counts[unit]!=1
                    or not s.get("identity") or s.get("conflict") or s.get("life")=="dead"):
                continue
            if s.get("registered") and s.get("position"):
                self.last[key]=(stamp,unit,*map(round,s["position"]))
            # A proc itself covers the HP capsule. Use only a fresh, anchored
            # observation and require two distinct timestamps for this owner.
            anchor=self.last.get(key)
            if not anchor or anchor[1]!=unit or not 0<=stamp-anchor[0]<=2.5:
                continue
            x,y=anchor[2:]
            if s.get("position") and abs(s["position"][0]-x)<=5 and abs(s["position"][1]-y)<=5:
                x,y=map(round,s["position"])
            if any(o["slot"]!=key and o.get("position") and abs(o["position"][0]-x)<25
                   and abs(o["position"][1]-y)<22 for o in slots):
                continue
            banners=[p for p in row.get("proc_titles",()) if p.get("registered") and
                     p.get("slot_id")==key and p.get("unit")==unit and p.get("score",0)>=.96
                     and p.get("name") in {"地藏像","返魂香","木魅","薙魂","蚌精"}]
            if len(banners)==1:
                p=banners[0]
                a,b,c,d=p["box"]
                name=p["name"]
                if abs((a+c)/2-x)<=20 and abs((b+d)/2-y)<=40:
                    old=self.titles.get(key)
                    self.titles[key]=(stamp,unit,name)
                    if (old and old[1:]==(unit,name) and 0<stamp-old[0]<=.65
                            and (key,unit) not in self.known and s.get("equipment") in (None,name)):
                        self.known[key,unit]=name
                        hits.append(dict(slot=key,name=name,unit=unit,origin="reactive_banner",
                                         confidence=p["score"]))
                        continue
            hit=self.match(frame,x,y,art)
            if not hit:
                continue
            name,score=hit
            old=self.votes.get(key)
            self.votes[key]=(stamp,unit,name,score,x,y)
            if (not old or old[1:3]!=(unit,name) or not 0<stamp-old[0]<=.65
                    or abs(old[4]-x)>5 or abs(old[5]-y)>6 or max(old[3],score)<.75):
                continue
            if (key,unit) in self.known or s.get("equipment") not in (None,name):
                continue
            self.known[key,unit]=name
            hits.append(dict(slot=key,name=name,unit=unit,origin="reactive_emblem",
                             confidence=round(min(score,old[3]),3),anchor=(x,y),
                             previous=(old[0],old[4],old[5])))
        for s in slots:
            name=self.known.get((s["slot"],s.get("unit")))
            if name and s.get("identity") and not s.get("conflict") and not s.get("equipment"):
                s["equipment"]=name
        if hits:
            row["gear_events"]=hits
