from math import dist
import cv2 as cv
import numpy as np



def _arrow_masks():
    masks = []
    for height in (10, 13, 16, 19, 23, 28):
        n = height+5
        fill = np.zeros((n,n),np.uint8)
        pts=np.rint(np.array([[.07,.02],[.07,.93],[.27,.68],[.70,.68]])*height+2).astype(np.int32)
        cv.fillPoly(fill,[pts],1)
        inside = cv.erode(fill,np.ones((3,3),np.uint8)).astype(bool)
        # Left and diagonal stroke provide independent negative controls. Ignore
        # the bottom where a coloured badge or the stem can replace the outline.
        yy,xx=np.indices(fill.shape)
        outside=(cv.dilate(fill,np.ones((3,3),np.uint8)).astype(bool)&~fill.astype(bool))
        left=outside&(xx<=pts[0,0])&(yy>2+height*.22)&(yy<2+height*.73)
        diagonal=outside&(xx>3+height*.14)&(yy<2+height*.63)
        if not min(left.sum(),diagonal.sum(),inside.sum()):continue
        kernel=inside.astype(np.float32)/inside.sum()-.5*(left/left.sum()+diagonal/diagonal.sum())
        masks.append((height,np.asarray(kernel,np.float32),inside,left,diagonal))
    return masks
_ARROW_MASKS=_arrow_masks()



def outline_candidates(frame):
    """Variable-size, light filled arrow with two dark edges; outputs screen-space hotspots."""
    ox,oy=20,27
    gray=cv.cvtColor(frame[oy:460,ox:839],cv.COLOR_BGR2GRAY)
    found=[]
    for size,kernel,inside,left,diagonal in _ARROW_MASKS:
        response=cv.matchTemplate(gray.astype(np.float32),kernel,cv.TM_CCORR)
        ys,xs=np.nonzero((response >= 92.) & (response==cv.dilate(response,np.ones((9,9),np.uint8))))
        ranked=sorted(zip(ys,xs),key=lambda p:-response[p])[:55]
        for y,x in ranked:
            tile=gray[y:y+len(kernel),x:x+len(kernel)]
            bright=tile[inside]
            if np.mean(bright>=177)<.79 or min(np.mean(tile[m]<142) for m in (left,diagonal))<.52:
                continue
            clearance=min(float(bright.mean())-float(tile[m].mean()) for m in (left,diagonal))
            if clearance<82:continue
            quality=min(1.,.24+float(response[y,x])/307.+.08*float(np.mean(bright>=200)))
            found.append((quality,(int(ox+x+2+round(.07*size)),int(oy+y+2)),size))
    kept=[]
    for entry in sorted(found,reverse=True):
        if all(dist(entry[1],p[1])>7 for p in kept): kept.append(entry)
        if len(kept)>=22:break
    return kept
Y, X = np.mgrid[-12:13, -12:13]
RING = ((X*X+Y*Y < 120) & (X*X+Y*Y > 4)).astype(np.float32)
RING /= RING.sum()



def tint(frame):
    b,g,r = cv.split(frame.astype(np.float32))
    return (.78*np.minimum(b-r,g-.89*r)+.22*(b-r),
            .82*np.minimum(r-b,(r+g)*.5-b)+.18*(g-b))



def disappearing_rings(before, after):
    found = []
    for side, old, new in zip(("ally","enemy"), tint(before), tint(after)):
        change = np.minimum(np.maximum(old-4,0), np.maximum(old-new-3,0))
        strength = cv.filter2D(change,-1,RING)
        arena = np.zeros(strength.shape, bool)
        # Far-side rings can sit just below the top HUD in an elevated camera.
        arena[53:428,96:736] = True
        arena[400:,580:] = False
        maxima = (strength == cv.dilate(strength,np.ones((25,25),np.uint8)))
        ys,xs = np.where(arena & maxima & (strength >= 15))
        candidates = sorted(zip(xs,ys), key=lambda p: -strength[p[1],p[0]])
        for x,y in candidates:
            point = [int(x),int(y)]
            if all(e["side"] != side or dist(e["xy"],point)>23 for e in found):
                found.append({"xy":point, "side":side, "colour_change":round(float(strength[y,x]),2)})
    return found
