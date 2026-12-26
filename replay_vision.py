import re
import cv2 as cv
import numpy as np
ANCHORS = {"gear": (3, 2), "detail": (502, 69), "draft": (402, 14)}
SCENE_THRESH = {"gear": .78, "detail": .80, "draft": .73}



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



def upscale(img):
    return cv.resize(img,None,fx=3,fy=3,interpolation=cv.INTER_CUBIC)



def cjk(text):
    return "".join(re.findall(r"[\u3400-\u9fff]",text))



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
