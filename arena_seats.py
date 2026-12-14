"""Screen-space colored HP tracks and registration of the two arena perspectives."""
from itertools import combinations

import cv2 as cv
import numpy as np


def enemy_avatar_boxes(enemy_bars):
    """The account portrait sits just left of each red HP track in the 852×480 game viewport."""
    return [(x-34,y-15,x+1,y+18) for x,y,*_ in enemy_bars]


def in_player_avatar(box, regions):
    """Reject compact readings inside an avatar, leaving adjacent status tiles and banners usable."""
    x,y,r,b=box
    area=(r-x)*(b-y)
    if r<=x or b<=y:
        return False
    return any(max(0,min(r,right)-max(x,left))*max(0,min(b,bottom)-max(y,top))>=.65*area
               for left,top,right,bottom in regions)


def _capsules(region):
    """Thin HP cores survive a tinted arena and backgrounds of the same hue."""
    b,g,r = cv.split(region)
    warm = ((cv.subtract(r,b)>65) & (g>=90) & (r>=145) & (g.astype('int16')*2>r)).astype('uint8')
    cool = ((cv.subtract(b, r) > 92) & (b > 148)).astype('uint8')
    bands = {"ally": [], "enemy": []}
    for blue, mask, channel in ((False, warm, r), (True, cool, b)):
        # At least one dark edge on both sides of the bright core. Compare to
        # the two nearest possible border positions, not the arena background.
        valley = cv.erode(channel, np.ones((3,1), np.uint8))
        peak = cv.subtract(channel[3:-3], cv.max(valley[:-6], valley[6:])) > 38
        strip = mask[3:-3] & peak.astype('uint8')
        strip = cv.morphologyEx(strip, cv.MORPH_CLOSE, np.ones((1,5), np.uint8))
        strip = cv.morphologyEx(strip, cv.MORPH_OPEN, np.ones((1,16), np.uint8))
        for x,y,w,h,area in cv.connectedComponentsWithStats(strip)[2][1:]:
            if not (16<=w<=71 and 2<=h<=5 and area>=w*h*.64 and 57<y<392):
                continue
            cy = int(y+3+h//2)
            core = region[cy,x+1:x+w-2]
            if np.std(core[:,0 if blue else 2]) > 38:
                continue
            # A partial fill has a dark unfilled track, never a free-floating line.
            if w < 55 and (x+63>region.shape[1] or np.median(region[cy,x+w+2:x+63].max(1))>126):
                continue
            side = "enemy" if blue and np.median(core[:,1])<106 else "ally"
            bands[side].append((int(x),int(cy-2),int(w)))
    # The blue overlay changes both teams together. Ignore blue decorations.
    if len(bands["enemy"])<2 or not any(b[y+2,x+4]>r[y+2,x+4] for x,y,_ in bands["ally"]):
        return {"ally":[p for p in bands["ally"] if r[p[1]+2,p[0]+4]>b[p[1]+2,p[0]+4]], "enemy":[]}
    return bands


def track_bands(frame,*,include_edges=False):
    # The colored core can be just a few pixels long after damage. In that case
    # use the remaining dark horizontal HP capsule to distinguish bars from text.
    left,right=(0,frame.shape[1]) if include_edges else (70,776)
    region=frame[4:444,left:right]
    hsv=cv.cvtColor(region,cv.COLOR_BGR2HSV)
    hue,sat,val=cv.split(hsv)
    masks={
        "enemy":((hue<=12)|(hue>=169))&(sat>72)&(val>58),
        "ally":(hue>=13)&(hue<91)&(sat>59)&(val>69),
    }
    dark=(val<109)&(sat<120)
    gray=cv.cvtColor(region,cv.COLOR_BGR2GRAY).astype(np.int16)
    output={}
    for side,mask in masks.items():
        bands=[]
        lines=cv.morphologyEx(mask.astype(np.uint8),cv.MORPH_OPEN,np.ones((1,10),np.uint8))
        for x,y,w,h,area in cv.connectedComponentsWithStats(lines)[2][1:]:
            if not (9<=w<=74 and 2<=h<=8 and area>=.59*w*h and 4<=y<region.shape[0]-10
                    and (x+68<region.shape[1] or include_edges and x+18<region.shape[1])):
                continue
            cy=y+h//2
            sx=slice(x+2,x+66)
            colored=mask[cy,sx]
            uniform=(colored|dark[cy,sx]).mean()
            top=np.abs(gray[max(0,y-2),sx]-gray[cy,sx])
            bottom=np.abs(gray[y+h+1,sx]-gray[cy,sx])
            edges=np.mean((top>16)|(bottom>16))
            if uniform < (.66 if w>=32 else .79) or edges<.46:
                continue
            quality=min(w,65)/65*.27+uniform*.5+edges*.23
            bands.append((quality,(int(x+left),int(y+4),int(w))))
        kept=[]
        for _,(x,y,w) in sorted(bands,reverse=True):
            if not any(abs(x-xx)<15 and abs(y-yy)<9 for xx,yy,_ in kept):
                kept.append((x,y,w))
        output[side]=kept
    extra = _capsules(region)
    for side,rows in extra.items():
        for x,y,w in rows:
            if x<0 or x+68>=region.shape[1]:
                continue
            x,y=x+left,y+4
            if not any(abs(x-u)<16 and abs(y-v)<8 for points in output.values() for u,v,_ in points):
                output[side].append((x,y,w))
    return output


def visible_bands(frame):
    """Combine the capsule and short-track detectors on the same native observation."""
    from decision_state import detect_health_bars
    bands=track_bands(frame)
    for x,y,w,h,color in detect_health_bars(frame):
        side="enemy" if color=="red" else "ally"
        if not any(abs(x-u)<9 and abs(y-v)<6 for u,v,_ in bands[side]):
            bands[side].append((x,y,w))
    return bands


def near_view(bars):
    def centre(points):
        substantial=[(x,y) for x,y,w in points if w>=24]
        if len(substantial)<2 or np.ptp([x for x,y in substantial])<40:
            return None
        return float(np.median([y for x,y in substantial]))
    ay,ey=centre(bars["ally"]),centre(bars["enemy"])
    if ay is None or ey is None or abs(ay-ey)<30:
        return None
    return "ally_near" if ay>ey else "enemy_near"


# Five shikigami occupy two staggered rows and the master stands behind
# the central unit. Indexed in one camera-independent floor coordinate system.
# Layout describes role-free spacing, never a lineup or a named character.
FLOOR = np.array([[-2.,.27],[-1.,-.04],[0.,-.27],[-.15,.75],[1.,.10],[2.,.31]],float)


def fit_formation(records, near, other_y=None, previous=None):
    """Fit a projected five-lane, six-place formation to the current colored tracks."""
    if not records:
        return previous,{},0.
    points=np.asarray([[x,y] for x,y,w in records],float)
    widths=np.asarray([w for x,y,w in records],float)
    # Far camera reverses both horizontal handedness and row depth.
    floor=FLOOR if near else -FLOOR
    # Perspective reduces depth separation more than lateral separation.
    lo,hi=(74.,147.) if near else (36.,89.)
    base_y=floor[:,1]*(1. if near else .75)
    models=[]
    if previous is not None:
        models.append(previous)
    xlane=floor[:,0]
    if len(points)>=2:
        xmodels={}
        for (i,j) in combinations(range(len(points)),2):
            delta=points[j,0]-points[i,0]
            if abs(delta)<lo*1.35:continue
            for a in (0,1,2,4,5):
                for b in (0,1,2,4,5):
                    gap=xlane[b]-xlane[a]
                    if abs(gap)<1.9:continue
                    scale=delta/gap
                    if not lo<=scale<=hi:continue
                    cx=points[i,0]-scale*xlane[a]
                    if cx-2*scale<45 or cx+2*scale>815:continue
                    key=round(cx/6),round(scale/4)
                    xmodels[key]=(cx,scale)
        ranked=[]
        for cx,scale in xmodels.values():
            d=np.abs(points[:,0,None]-(cx+scale*xlane))
            ranks=np.min(d,axis=0)/scale
            votes=float(np.maximum(0,1-ranks/.36).sum())
            if previous is not None:
                votes+=max(0,.48-abs(cx-previous[0])/120-abs(scale-previous[1])/40)
            ranked.append((votes,cx,scale))
        for _,cx,scale in sorted(ranked,reverse=True)[:8]:
            for j,(x,y) in enumerate(points):
                for a in np.flatnonzero(np.abs(x-cx-scale*xlane)<.32*scale):
                    baseline=y-base_y[a]*scale
                    if other_y is not None and ((near and baseline<other_y+22) or
                                                (not near and baseline>other_y-22)):continue
                    models.append((cx,scale,baseline))
    if not models:return previous,{},0.
    models=np.unique(np.round(models,1),axis=0)
    estimated=np.stack((models[:,0,None]+models[:,1,None]*xlane,
                        models[:,2,None]+models[:,1,None]*base_y),axis=2)
    distance=points[None,:,None,:]-estimated[:,None,:,:]
    distance[:,:,:,0]/=24 if near else 19
    distance[:,:,:,1]/=36 if near else 28
    err=(distance**2).sum(axis=3)
    cost=err + (1-np.minimum(widths,65)/65)[None,:,None]*.33
    choices=cost.argmin(axis=1)
    best_cost=cost.min(axis=1)
    fit=np.maximum(0,1-best_cost/1.70).sum(axis=1)
    if previous is not None:
        fit+=.68*np.exp(-abs(models[:,0]-previous[0])/36-abs(models[:,1]-previous[1])/12
                        -abs(models[:,2]-previous[2])/45)
    for row in np.argsort(fit)[::-1][:3]:
        cx,scale,cy=map(float,models[row])
        pairs={}
        used=set()
        for a in np.argsort(best_cost[row]):
            j=choices[row,a]
            if j not in used and best_cost[row,a]<=1.65:
                pairs[int(a)]=int(j);used.add(j)
        if len(pairs)>=3 or previous is not None and tuple(models[row])==tuple(np.round(previous,1)):
            return (cx,scale,cy),pairs,float(fit[row])
    return previous,{},0.


def projection(model,near):
    cx,scale,cy=model
    f=FLOOR if near else -FLOOR
    return np.array([cx,cy])+f*np.array([scale,scale*(1. if near else .75)])
