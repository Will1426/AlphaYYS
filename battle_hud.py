from functools import lru_cache
import cv2 as cv
import numpy as np
_REFEREE_HEX = np.array([[.5,0],[1,.25],[1,.75],[.5,1],[0,.75],[0,.25]])



def current_referee(frame, ranks):
    """Locate the enlarged hexagonal referee below the queued rail portraits."""
    if len(ranks)<2:
        return None
    height,width=frame.shape[:2]
    scale=height/480
    column=int(np.median([x for x,_ in ranks]))
    left=max(0,column-round(36*scale))
    right=min(width,column+round(36*scale)+1)
    top=int(.36*height)
    strip=frame[top:int(.88*height),left:right]
    hue,sat,val=cv.split(cv.cvtColor(strip,cv.COLOR_BGR2HSV))
    red=((hue<=10)|(hue>=165))&(sat>=90)&(val>=30)
    # The darker outline stays separate even when the holder has a red glow.
    for mask in (red&(val<=170),red):
        for contour in cv.findContours(mask.astype(np.uint8),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=cv.boundingRect(contour)
            if not (34*scale<=h<=62*scale and .76*h<=w<=1.03*h):
                continue
            cx,cy=left+x+(w-1)//2,top+y+(h-1)//2
            if (abs(cx-column)>10*scale or sum(ry<top+y for _,ry in ranks)<2 or
                    max(ry for _,ry in ranks)>cy+.60*h):
                continue
            hull=cv.convexHull(contour)
            if cv.contourArea(contour)<.84*cv.contourArea(hull):
                continue
            corners=cv.approxPolyDP(hull,.022*cv.arcLength(hull,True),True)
            if len(corners)!=6:
                continue
            points=(corners[:,0,:]-[x,y])/[w-1,h-1]
            errors=np.abs(_REFEREE_HEX[:,None,:]-points).max(axis=2).min(axis=1)
            if errors.max()<=.085 and cv.contourArea(hull)-cv.contourArea(corners)<.035*w*h:
                return cx,cy,round(h/2)
    return None



@lru_cache(maxsize=4)
def circle_edge(radius):
    ring = np.zeros((2*radius+3,2*radius+3),np.float32)
    cv.circle(ring,(radius+1,radius+1),radius,1,1,cv.LINE_8)
    return ring / ring.sum()



def turn_order(gray):
    edges = cv.Canny(gray[32:385,795:851],60,135)
    edges = (cv.dilate(edges,np.ones((2,2),np.uint8))>0).astype(np.float32)
    heights = np.zeros((353,23),np.float32)
    for radius in (12,13,14):
        scores = cv.matchTemplate(edges,circle_edge(radius),cv.TM_CCORR)
        ys = radius+1
        xs = 17-ys
        np.maximum(heights[ys:ys+len(scores)],scores[:,xs:xs+23],
                   out=heights[ys:ys+len(scores)])
    # The portraits share an x position. Repeated circular scenery is otherwise common.
    best = []
    for col in range(2,21,3):
        stripe = heights[:,col-2:col+3]
        scores = stripe.max(axis=1)
        peaks = []
        for y in np.argsort(scores)[::-1]:
            if scores[y]<.86:
                break
            if all(abs(y-p[1])>=21 for p in peaks):
                peaks.append((int(812+col-2+stripe[y].argmax()),int(y)))
        if len(peaks)>len(best):
            best=peaks
    return [[x,y+32] for x,y in sorted(best,key=lambda p:p[1])]



def orb_counter(gray, templates):
    scores=[]
    for key,x,y in (("battle_orbs",378,460),("battle_orbs_alt",373,458),
                    ("battle_orbs_petal",371,458),("battle_orbs_gold",371,458)):
        patch=templates.get(key)
        if patch is None:
            continue
        h,w=patch.shape
        for anchor in (x,x-66):
            roi=gray[y-9:min(480,y+h+9),anchor-11:anchor+w+11]
            scores.append(float(cv.matchTemplate(roi,patch,cv.TM_CCOEFF_NORMED).max()))
    return round(max(scores,default=0),3)
