"""Recover a bordered 16:9 battle view using button spacing and the turn-order rail."""
from itertools import combinations
from math import hypot

import cv2 as cv
import numpy as np

from battle_hud import turn_order
from decision_state import _counter_eight
from panel_profile import BUTTON_PITCH, BUTTON_RADII, BUTTON_RADIUS, BUTTON_TOP, BUTTON_X, BUTTON_Y, OPEN_RIM
from replay_actions import SelectionReader
from replay_viewport import FULL, SIZE, normalized


def panel_strength(frame):
    initial=SelectionReader.panel_score(frame)
    if initial>=OPEN_RIM:
        return initial
    # With only two active skills, both buttons sit at the right edge.
    left=BUTTON_X[-2]-round(1.45*BUTTON_RADIUS)
    top=BUTTON_TOP-1
    gray=cv.cvtColor(frame[top:SIZE[1]-1,left:],cv.COLOR_BGR2GRAY)
    edge=cv.dilate(cv.Canny(gray,50,115),np.ones((3,3),np.uint8))
    a=np.arange(0,np.pi*2,np.pi/48)
    rr=BUTTON_RADII[:-1,None]
    yy=np.rint(BUTTON_Y-top+rr*np.sin(a)).astype(int)
    xx=np.rint(rr*np.cos(a)).astype(int)
    strength=min(float(edge[yy,xx+cx-left].mean(axis=1).max()/255) for cx in (BUTTON_X[-2]+1,BUTTON_X[-1]))
    return max(initial,strength) if strength>=.9 else initial


def rim_view(frame):
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    ox,oy=390,300
    roi=cv.GaussianBlur(gray[oy:,ox:],(5,5),1.1)
    circles=cv.HoughCircles(roi,cv.HOUGH_GRADIENT,1.2,23,param1=95,param2=25,minRadius=14,maxRadius=34)
    if circles is None:
        return None
    points=sorted((float(x+ox),float(y+oy),float(r)) for x,y,r in circles[0])
    proposals=[]
    search=gray[334:,180:560]
    # Public builds may have no counter art. Keep the button-geometry
    # fallback below, including for windows without a named render child.
    try:
        counter = _counter_eight()
    except (FileNotFoundError, KeyError):
        counter = None
    for approx in (np.arange(.64,1.025,.04) if counter is not None else ()):
        mark=cv.resize(counter,None,fx=approx,fy=approx,interpolation=cv.INTER_AREA)
        score,(ax,ay)=cv.minMaxLoc(cv.matchTemplate(search,mark,cv.TM_CCOEFF_NORMED))[1::2]
        if score<.70:
            continue
        ax+=180
        ay+=334
        for cx,cy,rad in points:
            for anchor in (313,378):
                scale=(cx-ax)/(BUTTON_X[-1]-anchor)
                if not .61<scale<=1.02 or abs(scale-approx)>.08 or abs(cy-ay+15*scale)>6:
                    continue
                x,y=round(ax-anchor*scale),round(ay-460*scale)
                w,h=(round(dim*scale) for dim in SIZE)
                if x < -5 or y < -5 or x+w>SIZE[0]+6 or y+h>SIZE[1]+6:
                    continue
                x,y=max(0,x),max(0,y)
                rect=(x,y,min(w,SIZE[0]-x),min(h,SIZE[1]-y))
                view=normalized(frame,rect)
                panel=SelectionReader.panel_score(view)
                if panel>.81 and len(turn_order(cv.cvtColor(view,cv.COLOR_BGR2GRAY)))>=3:
                    proposals.append((panel+.25*score,rect))
    if proposals:
        return max(proposals)[1]
    for (x1,y1,r1),(x2,y2,r2) in combinations(points,2):
        for steps in (3,2,1):
            gap=(x2-x1)/steps
            if not (40<=gap<=70 and abs(y2-y1)<8 and abs(r1-r2)<9):
                continue
            scale=gap/BUTTON_PITCH
            if not 20<=r2/scale<=36:
                continue
            aligned=[(BUTTON_X[-1]-BUTTON_PITCH*k,min(points,key=lambda p:hypot(p[0]-(x2-k*gap),p[1]-y2)))
                     for k in range(4)]
            aligned=[(u,p) for u,p in aligned if abs(p[0]-(x2+(u-BUTTON_X[-1])*scale))<8 and abs(p[1]-y2)<8]
            if len(aligned)<3:
                continue
            scale,origin=np.polyfit([u for u,_ in aligned],[p[0] for _,p in aligned],1)
            support=len(aligned)-2
            width,height=(round(dim*scale) for dim in SIZE)
            left,top=round(origin),round(np.median([p[1] for _,p in aligned])-BUTTON_Y*scale)
            if left < -9 or top < -9 or left+width>SIZE[0]+10 or top+height>SIZE[1]+10:
                continue
            left,top=max(0,left),max(0,top)
            rect=(left,top,min(width,SIZE[0]-left),min(height,SIZE[1]-top))
            view=normalized(frame,rect)
            panel=SelectionReader.panel_score(view)
            if panel>.84 and len(turn_order(cv.cvtColor(view,cv.COLOR_BGR2GRAY)))>=3:
                proposals.append((panel+.025*support,rect))
    return max(proposals,default=(0,None))[1]


def recover_viewport(frames,viewport):
    """Use multi-frame agreement only when draft-anchor calibration produced no fit."""
    if isinstance(viewport,dict) and viewport.get("support",0):
        return viewport
    if not isinstance(viewport,dict) and tuple(viewport)!=tuple(FULL):
        return viewport
    rects=[]
    for frame in frames:
        r=rim_view(frame)
        if r:
            rects.append(np.array(r))
    if len(rects)<3:
        return viewport
    groups=[np.array([a for a in rects if np.all(np.abs(a-r)<[11,9,14,12])]) for r in rects]
    best=max(groups,key=len)
    if len(best)<3 or len(best)<.55*len(rects):
        return viewport
    rect=np.rint(np.median(best,axis=0)).astype(int)
    if np.max(abs(rect-np.array(FULL)))<12:
        return viewport
    return {"xywh":rect.tolist(),"support":len(best),"method":"skill_rims_and_rail"}
