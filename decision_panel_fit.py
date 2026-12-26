import cv2 as cv
import numpy as np
from panel_profile import BUTTON_X, BUTTON_Y, BUTTON_PITCH, BUTTON_RADIUS, BUTTON_RADII, BUTTON_HALF_WIDTH, BUTTON_TOP
from replay_viewport import SIZE, normalized,rect_for
CANONICAL=(float(BUTTON_X[-1]),BUTTON_PITCH,BUTTON_Y,BUTTON_RADIUS)
_ANGLES=np.linspace(0,2*np.pi,64,endpoint=False)
_RINGS=np.linspace(.78,1.17,9)[:,None]
_DX=_RINGS*np.cos(_ANGLES)
_DY=_RINGS*np.sin(_ANGLES)
_LEFT=round((BUTTON_X[0]-BUTTON_RADIUS)*.78)
_TOP=round((BUTTON_Y-BUTTON_RADIUS)*.73)
_KERNEL=np.ones((3,3),np.uint8)



def agrees(a,b):
    radius=min(a[3],b[3])
    return bool(np.all(np.abs(np.asarray(a)-b) <= radius*np.array([.32,.26,.32,.30])))



def near_canonical(row):
    # Small offsets are covered by the original native rim sampler. Preserve
    # its drop-in pixel registration when the measured centers agree with it.
    return bool(np.all(np.abs(np.asarray(row)-CANONICAL) <= [3.,2.,2.,3.]))



def edges_for(frame):
    gray=cv.cvtColor(frame[_TOP:,_LEFT:],cv.COLOR_BGR2GRAY)
    return gray,cv.dilate(cv.Canny(gray,48,114),_KERNEL)



def coverage(edge,row):
    x,pitch,y,radius=row
    centers=x-pitch*np.arange(len(BUTTON_X)-1,-1,-1)
    xx=np.rint(centers[:,None,None]-_LEFT+radius*_DX).astype(np.intp)
    yy=np.rint(y-_TOP+radius*_DY).astype(np.intp)
    legal=(xx>=0)&(xx<edge.shape[1])&(yy>=0)&(yy<edge.shape[0])
    on=(edge[np.clip(yy,0,edge.shape[0]-1),np.clip(xx,0,edge.shape[1]-1)]>0)&legal
    sector=on.reshape(len(centers),len(_RINGS),4,-1).mean(axis=-1)
    return (.72*sector.mean(axis=-1)+.28*sector.min(axis=-1)).max(axis=-1)



def row_score(frame,row):
    _,edge=edges_for(frame)
    fit=coverage(edge,row)[-3:]
    return supported_score(fit)



def supported_score(fit):
    # A disabled dark button may carry only a partial rim. Two independent
    # well-supported buttons carry the appearance score for a triplet fit.
    return float(np.mean(np.sort(fit)[-2:]))



def measure(frame,prior=None):
    gray,edge=edges_for(frame)
    circles=cv.HoughCircles(cv.GaussianBlur(gray,(5,5),1.1),cv.HOUGH_GRADIENT,1.1,
                            minDist=round(BUTTON_RADIUS*.78),param1=95,param2=23,
                            minRadius=round(BUTTON_RADIUS*.55),maxRadius=round(BUTTON_RADIUS*1.5))
    if circles is None:
        return None
    points=np.asarray(circles[0],float)+[_LEFT,_TOP,0]
    order=np.argsort(points[:,0])
    points=points[order]
    best=None
    for i,last in enumerate(points):
        if last[0]<SIZE[0]*.69 or last[1]<SIZE[1]*.69:
            continue
        for prev in points[:i]:
            gap=last[0]-prev[0]
            if not .58*BUTTON_PITCH<=gap<=1.26*BUTTON_PITCH or abs(last[1]-prev[1])>gap*.11:
                continue
            if not all(.24*gap<=r<=.58*gap for r in (last[2],prev[2])):
                continue
            third=points[(np.abs(points[:,0]-(prev[0]-gap))<=gap*.20)
                         &(np.abs(points[:,1]-last[1])<=gap*.13)
                         &(points[:,2]>=gap*.24)&(points[:,2]<=gap*.58)]
            if len(third)==0:
                continue
            first=min(third,key=lambda p:abs(p[0]-(prev[0]-gap))+abs(p[1]-last[1]))
            dx=(last[0]-first[0])/2
            r=float(np.median([last[2],prev[2],first[2]]))
            y=float(np.median([last[1],prev[1],first[1]]))
            right=float(np.mean([last[0],prev[0]+dx,first[0]+2*dx]))
            row=(right,float(dx),y,r)
            if not .28<=r/dx<=.52:
                continue
            fit=coverage(edge,row)[-3:]
            if min(fit)<.43 or np.mean(np.sort(fit)[-2:])<.78:
                continue
            regular=abs(2*prev[0]-first[0]-last[0])/dx + np.ptp([first[1],prev[1],last[1]])/dx
            merit=float(np.mean(fit)-.28*regular+.024*(right/SIZE[0]))
            if prior is not None and agrees(row,prior):
                merit+=.045
            if best is None or merit>best[0]:
                best=(merit,row)
    return best[1] if best else None



def parameters(details):
    return tuple(details[key] for key in ("x_rightmost","dx","y","radius"))



def normalize_buttons(frame,row):
    """Rectify each button separately; its measured radius is independent of pitch."""
    if near_canonical(row):
        return frame
    right,pitch,y,radius=row
    out=frame.copy()
    scale=radius/BUTTON_RADIUS
    for i,x in enumerate(BUTTON_X):
        cx=right-(len(BUTTON_X)-1-i)*pitch
        w=2*BUTTON_HALF_WIDTH+1
        h=SIZE[1]-BUTTON_TOP
        transform=np.float32([[scale,0,cx-scale*BUTTON_HALF_WIDTH],[0,scale,y-scale*(BUTTON_Y-BUTTON_TOP)]])
        patch=cv.warpAffine(frame,transform,(w,h),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
        left=x-BUTTON_HALF_WIDTH
        out[BUTTON_TOP:,left:left+w]=patch
    return out
