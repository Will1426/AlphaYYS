"""Screen-space measurements for the 16:9 Chinese replay UI profile."""
import re
from difflib import SequenceMatcher

import cv2 as cv
import numpy as np
from battle_hud import evidence as battle_evidence


ANCHORS = {"gear": (3, 2), "detail": (502, 69), "draft": (402, 14)}
SCENE_THRESH = {"gear": .78, "detail": .80, "draft": .73}
STATS = ("attack", "hp", "defense", "speed", "crit", "crit_damage", "effect_hit", "effect_resist")


def similarity(image, template):
    return float(cv.matchTemplate(image, template, cv.TM_CCOEFF_NORMED)[0, 0])


def legacy_scene(frame, templates):
    for key, (x, y) in ANCHORS.items():
        t = templates[key]
        h,w = t.shape[:2]
        if similarity(frame[y:y+h, x:x+w], t) >= SCENE_THRESH[key]:
            return key
    if "draft_back" in templates:
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        # Older draft screens still have both the central battle seal and the return arrow.
        def near(patch, x, y, radius):
            height, width = patch.shape[:2]
            image = gray if patch.ndim == 2 else frame
            area = image[max(0,y-radius):y+height+radius, max(0,x-radius):x+width+radius]
            return cv.matchTemplate(area, patch, cv.TM_CCOEFF_NORMED).max()
        if near(templates["draft"], 402, 14, 6) >= .63 and near(templates["draft_back"], 9, 7, 6) >= .83:
            return "draft"
        if near(templates["gear_button"], 675, 448, 6) >= .84:
            return "gear"
        if ("battle_bubble_alt" in templates and near(templates["battle_bubble_alt"], 107, 8, 9) >= .79
                and near(templates["battle_orbs_alt"], 373, 458, 9) >= .80):
            return "battle"
        for style in ("petal", "gold"):
            chat = templates.get("battle_bubble_"+style)
            if chat is not None and near(chat,104,4,10) >= .77 and near(templates["battle_orbs_"+style],371,458,8) >= .78:
                return "battle"
    for key,(x,y) in (("battle_chat",(114,13)),("battle_orbs",(378,460))):
        ref=templates[key]
        h,w=ref.shape
        radius = 11 if "draft_back" in templates else 3
        area=cv.cvtColor(frame[max(0,y-radius):y+h+radius, x-radius:x+w+radius],cv.COLOR_BGR2GRAY)
        if cv.matchTemplate(area,ref,cv.TM_CCOEFF_NORMED).max()<.76:
            return "other"
    return "battle"


def screen_state(frame, templates):
    kind = legacy_scene(frame, templates)
    if kind not in ("other", "battle"):
        return kind, None
    hud = battle_evidence(frame,templates)
    if kind == "battle" or sum(hud["visible"].values()) >= 2:
        return "battle", hud
    return kind, None


def scene(frame, templates):
    return screen_state(frame, templates)[0]


def search(frame, template, rect, cutoff):
    x,y,x2,y2 = rect
    scores = cv.matchTemplate(frame[y:y2,x:x2], template, cv.TM_CCOEFF_NORMED)
    _,best,_,loc = cv.minMaxLoc(scores)
    if best >= cutoff:
        return [int(x+loc[0]), int(y+loc[1]), round(best, 3)]


def upscale(img):
    return cv.resize(img,None,fx=3,fy=3,interpolation=cv.INTER_CUBIC)


def cjk(text):
    return "".join(re.findall(r"[\u3400-\u9fff]",text))


def name_strips(frame, x, mode):
    if mode == "draft":
        from draft_plate_geometry import locate
        side=x if isinstance(x,str) else ("left" if x<frame.shape[1]/2 else "right")
        return [crop for plate in locate(frame).get(side,[]) for crop in plate.crops(frame)]
    elif mode=="gear":
        strips=[]
        for step in (24,25):
            for count in range(2,8):
                start=round(127-count*step/2)
                cell=[frame[start+j*step:start+(j+1)*step,x-13:x+14] for j in range(count)]
                strips.append(upscale(cv.hconcat(cell)))
        return strips
    else:
        specs=[(140,18),(141,18),(140,17)]
        half_width=10
    strips=[]
    for start, step in specs:
        cell=[frame[start+j*step:start+(j+1)*step, x-half_width:x+half_width+1] for j in range(7)]
        lengths=range(2,8)
        for count in sorted(lengths):
            strips.append(upscale(cv.hconcat(cell[:count])))
    return strips


def read_name(engine, crops, known):
    if not crops:
        return None
    texts=engine(crops)
    votes={}
    for raw,score in texts:
        word=cjk(raw)
        if word in known and score>=.86:
            votes.setdefault(word,[]).append(float(score))
    if not votes:
        return None
    winner=max(votes,key=lambda n:(len(votes[n]),len(n),max(votes[n])))
    return {"name":winner,"score":round(max(votes[winner]),3),"reads":len(votes[winner])}


def read_gear(frame, kind, engine, souls):
    if kind=="gear":
        boxes=[(478,y-8,600,y+9) for y in (297,322,348,373)]
        boxes += [(604,y-8,744,y+9) for y in (297,322,348,373)]
        boxes += [(491,384,740,406),(465,261,556,288)]
        values=engine([upscale(frame[y:y2,x:x2]) for x,y,x2,y2 in boxes])
        heading,heading_conf=values[-1]
        panel = {"属性加成": "bonus", "总属性": "total"}.get(cjk(heading))
        if panel is None or heading_conf<.80:
            return {"panel":"bonus","attributes":{},"four_piece_set":None}
        stats={}
        for field,(raw,score) in zip(STATS,values):
            if panel == "total":
                number = re.fullmatch(r"[^\d+＋.]*?(\d+(?:\.\d+)?)\s*([%％]?)\s*", raw.strip())
                expected_percent = field in STATS[4:]
                if number and score >= .88 and bool(number[2]) == expected_percent:
                    stats[field] = float(number[1])
                continue
            num=re.search(r"[+＋]\s*(\d+(?:\.\d+)?)",raw)
            if num and score>=.85:
                stats[field]=float(num.group(1))
            elif re.search(r"(?<![\d.])0(?:\.0+)?[%％]\s*$",raw) and score>=.89:
                stats[field]=0.0
        effect,conf=values[-2]
        text=cjk(effect)
        scored=[]
        if conf>.80 and len(text)>=6:
            for name,desc in souls:
                match=SequenceMatcher(None,text,cjk(desc),autojunk=False).find_longest_match()
                scored.append((match.size/len(text),name))
        scored.sort(reverse=True)
        soul=scored[0][1] if scored and scored[0][0]>=.72 and (len(scored)<2 or scored[0][0]-scored[1][0]>=.13) else None
        return {"panel":panel,"attributes":stats,"four_piece_set":soul,"effect_ocr":effect}
    boxes=[(627,y-11,769,y+11) for y in (86,121,155,187)]
    stats={}
    for field,(raw,conf) in zip(STATS,engine([upscale(frame[y:y2,x:x2]) for x,y,x2,y2 in boxes])):
        num=re.fullmatch(r"\s*(\d+)\s*[+＋]\s*(\d+)\s*",raw)
        if num and conf>=.84:
            stats[field]={"base":int(num[1]),"bonus":int(num[2])}
    return {"panel":"base_plus_bonus","attributes":stats,"four_piece_set":None}


def captions(frame, bars=()):
    hsv=cv.cvtColor(frame[75:412,95:747],cv.COLOR_BGR2HSV)
    gold=cv.inRange(hsv,(7,28,95),(46,255,255))
    blue=cv.inRange(hsv,(87,26,55),(125,240,250))
    merged=cv.morphologyEx(gold,cv.MORPH_CLOSE,np.ones((2,8),np.uint8))
    stats=cv.connectedComponentsWithStats(merged)[2][1:]
    boxes=[]
    for x,y,w,h,size in stats:
        if not (18<=w<=155 and 7<=h<=21 and w>1.3*h and size>=40):
            continue
        bx=max(0,x-5);by=max(0,y-3)
        surrounding=blue[by:y+h+7,bx:x+w+5]
        blue_fraction=float(np.mean(surrounding>0))
        cx,cy=x+w/2+95,y+h/2+75
        near_bar=any(abs(cx-(left+min(34,width/2+7)))<42 and 8<cy-top<38
                     for left,top,width,_,_ in bars)
        if blue_fraction>=.23 or (near_bar and blue_fraction>=.10 and w>=23):
            boxes.append((blue_fraction+.12*near_bar, (int(bx+95),int(by+75),int(x+w+100),int(y+h+79))))
    return [box for _,box in sorted(boxes,reverse=True)[:8]]


def pointer_candidate(frames, index, templates):
    # Hover alone never fixes the target. Require both a matching available-target
    # ring under the pointer tip and the later disappearance of that same ring.
    for i in range(index-1,max(-1,index-5),-1):
        f=frames(i)
        if f is None:
            continue
        cursor=search(f,templates["cursor"],(115,85,747,442),.84)
        if not cursor:
            continue
        x,y=cursor[:2]
        box=(max(0,x-45),max(0,y-45),min(852,x+50),min(480,y+50))
        ring=search(f,templates["ring"],box,.78)
        if not ring:
            continue
        rx,ry=ring[:2]
        center=(rx+templates["ring"].shape[1]//2,ry+templates["ring"].shape[0]//2)
        if np.hypot(center[0]-x,center[1]-y)>22:
            continue
        after=frames(index)
        if after is not None and not search(after,templates["ring"],box,.72):
            return {"state":"candidate","xy":list(center),"pre_frame":i,
                    "cursor_score":cursor[2],"ring_score":ring[2],"target_name":None}
    return None
