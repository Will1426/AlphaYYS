"""Locate vertical paper nameplates in either team's half, then read their glyphs."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass
class Plate:
    side: str
    box: tuple
    score: float
    pitch: float
    start: float
    count: int

    def crops(self, frame):
        x,y,r,b=self.box
        centre=(x+r)/2
        half=max(4, round(self.pitch*.55))
        variants=[]
        for pitch_shift,start_shift in ((0,0),(0,-.075),(0,.075),(-.04,0),(.04,0)):
            pitch=self.pitch*(1+pitch_shift)
            top=self.start+start_shift*pitch
            cells=[]
            for j in range(self.count):
                left=max(0,round(centre-half))
                right=min(frame.shape[1],round(centre+half+1))
                gy=max(0,round(top+j*pitch)); end=min(frame.shape[0],round(top+(j+1)*pitch))
                if end<=gy or right<=left:break
                cell=frame[gy:end,left:right]
                cells.append(cv.resize(cell,(48,48),interpolation=cv.INTER_CUBIC))
            if cells:
                variants.append(cv.hconcat(cells))
        return variants


def _text_line(gray, box, side):
    x,y,r,b=box
    width=r-x
    inset=max(2,round(width*.15))
    interior=gray[y:b,x+inset:r-inset]
    if interior.shape[1]<5:return None
    # Ink is dark relative to its own paper, even while the stage dims.
    paper=np.percentile(interior,84)
    ink=np.percentile(interior,8)
    if paper-ink<12:return None
    dark=interior < (paper*.56+ink*.44)
    rows=dark.mean(axis=1)
    # Localize square CJK glyphs by their horizontal white gaps and regular baseline.
    pitches=np.arange(max(7.,width*.58),width*.98,.5)
    starts=np.arange(0,min(len(rows),1.8*width))
    pitch,first=np.broadcast_arrays(pitches[:,None],starts[None,:]);pitch=pitch.ravel();first=first.ravel()
    centres=first[:,None]+(np.arange(8)+.5)*pitch[:,None]
    prefix=np.r_[0.,np.cumsum(rows)]; limit=len(rows)
    def means(lo,hi):
        start=np.clip(np.rint(centres+lo*pitch[:,None]).astype(int),0,limit)
        end=np.clip(np.rint(centres+hi*pitch[:,None]).astype(int)+int(lo<-.4),0,limit)
        return (prefix[end]-prefix[start])/np.maximum(1,end-start)
    inner,edge=means(-.39,.39),means(-.50,-.41)
    valid=(inner>.14)&(centres+.32*pitch[:,None]<=limit)
    count=valid.cumprod(axis=1).sum(axis=1)
    mask=np.arange(8)<count[:,None]
    excess=np.r_[0.,np.cumsum(np.maximum(rows-.24,0))]
    end=np.clip(np.rint(first+count*pitch).astype(int),0,limit)
    scores=(((inner-.8*edge)*mask).sum(axis=1)/np.maximum(count,1)+.035*count
            -.45*(excess[-1]-excess[end])/pitch-.1*first/width)
    scores[count<2]=-np.inf
    best=int(np.argmax(scores))
    if not np.isfinite(scores[best]):return None
    score,pitch,start,count=float(scores[best]),float(pitch[best]),float(y+first[best]),int(count[best])
    return Plate(side,box,score,pitch,start,count)


def locate(frame):
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY) if frame.ndim==3 else frame
    h,w=gray.shape
    y0,y1=round(h*.13),round(h*.72)
    image=gray[y0:y1]
    # Paper boundaries generate parallel vertical edges regardless of their x,
    # shade, side, and overlay position. Use the local horizontal contrast.
    grad=cv.convertScaleAbs(cv.Sobel(cv.GaussianBlur(image,(3,3),0),cv.CV_16S,1,0))
    _,edges=cv.threshold(grad,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)
    height=max(5,round(h*.038))
    edges=cv.morphologyEx(edges,cv.MORPH_CLOSE,np.ones((max(3,height//4),1),np.uint8))
    strokes=cv.morphologyEx(edges,cv.MORPH_OPEN,np.ones((height,1),np.uint8))
    bars=[]
    for x,y,breadth,length,area in cv.connectedComponentsWithStats(strokes)[2][1:]:
        if breadth>w*.025 or length<h*.056:continue
        bars.append((x+breadth//2,y+y0,y+y0+length))
    boxes=[]
    for a,y,b in bars:
        for z,yy,bb in bars:
            width=z-a
            if not w*.014<=width<=w*.046:continue
            top=max(y,yy);bottom=min(b,bb)
            if bottom-top<1.8*width or bottom-top>10*width:continue
            inner=gray[top:bottom,a+2:z-1]
            if inner.size==0:continue
            surround=np.maximum(gray[top:bottom,max(0,a-3)],gray[top:bottom,min(w-1,z+3)])
            contrast=float(np.median(np.percentile(inner,75,axis=1)-surround))
            if contrast<=8:continue
            # Only narrow, comparatively pale plaques with a fairly even background.
            med=np.percentile(inner,75,axis=1)
            even=np.mean(abs(med-np.median(med))<max(8,.15*np.median(med)))
            if even<.58:continue
            side="left" if (a+z)/2<w*.5 else "right"
            boxes.append((contrast*even,side,(int(a),int(top),int(z),int(bottom))))
    result={}
    for side in ("left","right"):
        choices=[]
        for rank,s,box in sorted(boxes,reverse=True):
            if s!=side:continue
            if any(abs((box[0]+box[2]-old.box[0]-old.box[2])/2)<5 for old in choices):continue
            plate=_text_line(gray,box,side)
            if plate:
                plate.score+=min(rank/255,1)*.15
                choices.append(plate)
            if len(choices)>=3:break
        result[side]=sorted(choices,key=lambda item:item.score,reverse=True)
    return result
