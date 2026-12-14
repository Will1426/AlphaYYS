"""Find the outlined white emulator pointer with a small blue badge at its base."""
from math import dist

import cv2 as cv
import numpy as np


def pointer_candidates(frame):
    # Search for the coloured badge first. The white triangular tip and dark
    # stroke immediately above it distinguish the cursor from a combat icon.
    ox,oy=66,49
    roi=frame[oy:443,ox:764]
    hsv=cv.cvtColor(roi,cv.COLOR_BGR2HSV)
    h,s,v=cv.split(hsv)
    blue=((h>=79)&(h<=116)&(s>89)&(v>86)).astype(np.uint8)
    _,_,stats,centres=cv.connectedComponentsWithStats(blue)
    gray=cv.cvtColor(roi,cv.COLOR_BGR2GRAY)
    found=[]
    for (left,top,w,d,n),(cx,cy) in zip(stats[1:],centres[1:]):
        if not (2<=w<=14 and 2<=d<=10 and 3<=n<=71 and .32<d/w<2.5 and int(cx)>20 and int(cy)>22):
            continue
        fits=[]
        for size in (9,11,13,15,17,19):
            x=round(cx-size*.43); y=round(cy-size*.82)
            if x<2 or y<2 or x+size+2>=roi.shape[1] or y+size+2>=roi.shape[0]:
                continue
            for dx,dy in ((0,0),(0,1),(1,0),(-1,0),(0,-1)):
                tx,ty=x+dx,y+dy
                # An arrow has a vertical left edge and a descending 45° diagonal.
                interior=[(.16,.38),(.19,.52),(.23,.63),(.28,.54),(.36,.59),(.47,.62)]
                outline=[(-.055,.32),(-.055,.55),(-.055,.72),(.25,.21),(.44,.39),(.54,.49)]
                inner=np.array([gray[ty+round(b*size),tx+round(a*size)] for a,b in interior],float)
                rim=np.array([gray[ty+round(b*size),tx+round(a*size)] for a,b in outline],float)
                if inner.mean()<194 or (inner>174).sum()<5 or np.quantile(rim,.35)>104:
                    continue
                contrast=(inner.mean()-np.mean(np.sort(rim)[:4]))/255.
                score=contrast + .08*(np.mean(inner>205))-.06*abs(w/size-.32)
                if score>=.595:fits.append((score,tx+ox,ty+oy))
        if fits:
            found.append(max(fits))
    return sorted(found,reverse=True)[:12]


def stable_pointer(frames):
    sets=[pointer_candidates(f) for f in frames]
    groups=[]
    for i,rows in enumerate(sets):
        for score,x,y in rows:
            hits=[(score,x,y)]
            for j in range(len(sets)):
                if j!=i:
                    match=next((p for p in sets[j] if dist((x,y),p[1:])<8),None)
                    if match:hits.append(match)
            if len(hits)<max(2,(len(sets)+1)//2):
                continue
            rank=np.mean([p[0] for p in hits])+.075*len(hits)
            pos=np.median([p[1:] for p in hits],axis=0).round().astype(int).tolist()
            if not any(dist(pos,q[1])<8 for q in groups):groups.append((float(rank),pos))
    groups.sort(reverse=True)
    return groups[:4]


# The graphic is drawn from the geometry of an ordinary NW-pointing cursor.
# None of the masks contain samples from a recording.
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
