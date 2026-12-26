from collections import Counter, defaultdict
from contextlib import closing
import re
import sqlite3
from functools import lru_cache
from pathlib import Path
import cv2 as cv
import numpy as np
from catalog import ROOT, DEFAULT_DB
from decision_catalog import ensure_catalog
from replay_vision import cjk, upscale



def plaques(frame):
    ox,oy=45,46
    src=frame[oy:448,ox:801]
    hsv=cv.cvtColor(src,cv.COLOR_BGR2HSV)
    h,s,v=cv.split(hsv)
    ink=cv.inRange(hsv,(16,66,108),(43,255,255))
    ink &= cv.compare(cv.subtract(v,cv.blur(v,(9,7))),13,cv.CMP_GT)
    # Bound the lettering rather than the ornament; the plaque width varies with the name.
    linked=cv.morphologyEx(ink,cv.MORPH_CLOSE,np.ones((3,7),np.uint8))
    warm=cv.inRange(hsv,(1,32,22),(37,255,172))
    choices=[]
    for x,y,w,d,area in cv.connectedComponentsWithStats(linked)[2][1:]:
        if not (18<=w<=165 and 8<=d<=20 and w>d*1.35 and area>=.37*w*d):
            continue
        a,b=max(0,x-3),max(0,y-3)
        c,e=min(src.shape[1],x+w+3),min(src.shape[0],y+d+3)
        base=warm[b:e,a:c]
        if base.size==0:
            continue
        brown=float((base>0).mean())
        gold=float((ink[y:y+d,x:x+w]>0).mean())
        if brown>=.49 and gold>=.16:
            choices.append((brown+.35*gold,(int(ox+a),int(oy+b),int(ox+c),int(oy+e))))
    projected=ornament_pairs(src,warm,ink,ox,oy)
    return list(dict.fromkeys([box for _,box in projected[:4]]+
                              [box for _,box in sorted(choices,reverse=True)[:6]]))



@lru_cache(maxsize=1)
def ends():
    path=ROOT/"data"/"title-caps.npz"
    if not path.is_file():
        return ()
    with np.load(path) as refs:
        return refs["left"],refs["right"]



def ornament_pairs(src,warm,ink,ox,oy):
    refs=ends()
    if not refs:
        return []
    gray=cv.cvtColor(src,cv.COLOR_BGR2GRAY)
    left,right=(cv.matchTemplate(gray,e,cv.TM_CCOEFF_NORMED) for e in refs)
    ys,xs=np.where((left>=.45)&(left==cv.dilate(left,np.ones((5,7),np.uint8))))
    results=[]
    for y,x in zip(ys,xs):
        lower=x+49;upper=min(right.shape[1],x+164)
        if lower>=upper:
            continue
        strip=right[max(0,y-1):y+2,lower:upper]
        _,score,_,(dx,dy)=cv.minMaxLoc(strip)
        if score<.44 or score+left[y,x]<1.03:
            continue
        end=lower+dx
        b,e=y+1,y+22
        a,c=x+11,end+2
        brown=float((warm[b:e,a:c]>0).mean())
        yellow=float((ink[b:e,a:c]>0).mean())
        if brown>=.43 and .055<=yellow<=.49:
            results.append((float(left[y,x])+score+brown+.5*yellow,
                            (int(ox+a),int(oy+b-1),int(ox+c),int(oy+e+1))))
    return sorted(results,reverse=True)



def action_dictionary(db, *, read_only=False):
    if not read_only:
        ensure_catalog(db)
    entries=defaultdict(list)
    with closing(sqlite3.connect(Path(db).resolve().as_uri()+"?mode=ro",uri=True)) as cx:
        rows=cx.execute("SELECT s.name,c.name,s.kind,s.effect FROM skill s JOIN shikigami c ON c.id=s.character_id")
        for title,owner,kind,effect in rows:
            entries[cjk(title)].append((title,owner,kind,None))
            for name in re.findall(r"替换为[『「]([^』」]{2,12})[』」]",effect):
                entries[cjk(name)].append((name,owner,kind,title))
            for name in re.findall(r"开启[『「]([^』」]{2,12})[』」]幻境",effect):
                entries[cjk(name)].append((name,owner,"幻境触发",title))
        # The bound decision table already includes applicable sourced overrides.
        # Reading a global title supplement here could resurrect a later patch.
        own=cx.execute("""SELECT s.name,s.owner,s.kind,s.base_name FROM decision_skill s
            JOIN decision_unit u ON u.name=s.owner WHERE s.availability NOT IN ('granted','summon')""")
        for title,owner,kind,base in own:
            item=(title,owner,kind,base)
            if item not in entries[cjk(title)]:entries[cjk(title)].append(item)
        for (name,) in cx.execute("SELECT DISTINCT name FROM soul WHERE name IS NOT NULL"):
            entries[cjk(name)].append((name,None,"御魂",None))
    return entries
