from functools import lru_cache
from pathlib import Path
import cv2 as cv
import numpy as np
LAYOUTS = (
    {"ally": ((107,266),(262,236),(396,217),(392,324),(530,238),(682,265)),
     "enemy": ((552,157),(478,158),(397,177),(397,145),(318,146),(244,162))},
    {"ally": ((176,203),(302,190),(411,170),(414,244),(523,206),(656,217)),
     "enemy": ((553,96),(484,108),(410,121),(410,97),(339,126),(267,106))},
)



@lru_cache(maxsize=1)
def four_ko_ref():
    path=Path(__file__).with_name("coach_four_ko.npy")
    from vision_reference import levels
    return np.load(path,allow_pickle=False) if path.is_file() else levels("four_ko")



def four_ko(frame):
    """The text of the four-KO banner, cropped without either player's icon."""
    ref=four_ko_ref()
    if ref is None:
        return False
    roi=cv.cvtColor(frame[82:146,337:515],cv.COLOR_BGR2GRAY)
    return cv.minMaxLoc(cv.matchTemplate(roi,ref,cv.TM_CCOEFF_NORMED))[1]>.86



def amber_core(b,g,r):
    # The painted gold lines of the arena also have a horizontal dark rim.
    # The HP core has a deeper, saturated orange. Test just its leading run,
    # not the white damage flash, bright cap or unfilled portion.
    return (r>152)&(g>86)&(r-g>36)&(g-b>57)&(b<62)&(r-b>135)



def capsules(frame, side):
    """Return x, y, fill, quality. Require the coloured head and both edges.

    Dark unfilled portions and the white damage flash are part of the same
    capsule. A coloured streak elsewhere or a detached buff tile is not.
    """
    top, bottom = (144,402) if side=="ally" else (60,224)
    b,g,r=cv.split(frame[top-3:bottom+3,75:776].astype(np.int16))
    mid=r[3:-3]
    green,blue=g[3:-3],b[3:-3]
    if side=="ally":
        fill=(mid>150)&(mid-green>12)&(mid-green<115)&(green>92)&(green-blue>50)
    else:
        # The whole red fill turns salmon after a hit, even on a long input.
        fill=(mid>126)&(green<154)&(mid-green>80)&(mid-blue>87)&(green>=blue-8)
    dark=(mid>31)&(mid<98)&(green<68)&(blue<58)&(mid>green+5)&(green>=blue-4)
    flash=(green>126)&(mid>167)&(blue>74)
    # Dark outline above and below the fill. At subpixel scales just one
    # neighbour may hit the outline on either side.
    edge=((mid-np.minimum(r[:-6],r[1:-5])>33)&(mid-np.minimum(r[6:],r[5:-1])>33))
    def span(mask,w):
        return cv.boxFilter(mask.astype(np.uint8),cv.CV_16U,(w,1),anchor=(0,0),
                            normalize=False,borderType=cv.BORDER_CONSTANT)
    body=span(fill|dark|flash,61)
    color=span(fill,61)
    outline=span(edge&fill,61)
    head=span(edge&fill,12)
    valid=(body>=53)&(head>=6)&(outline>=np.maximum(6,(color*55)//100))&((color>=44)|(span(dark,61)>=7))
    if side=="ally":
        # The highlight bleaches the entire tip below ~10% HP. Retain
        # these only with an uninterrupted flat brown empty tube behind it.
        core=span(amber_core(blue,green,mid)&fill,12)
        tail=span((blue<45)&(green<57)&(mid>=40)&(mid<=82)&(mid-blue>21)&dark,61)
        valid &= (core>=4)|((tail>=38)&(span(flash,18)>=4))
    quality=np.where(valid,body*2+outline+head,0).astype(np.uint8)
    peaks=cv.dilate(quality,np.ones((7,41),np.uint8))
    ys,xs=np.where((quality>0)&(quality==peaks))
    found=[]
    for y,x in zip(ys,xs):
        xx,yy=int(x)+72,int(y)+top
        if any(abs(xx-u)<18 and abs(yy-v)<6 for u,v,_,_ in found):
            continue
        # The solid colour ends at the highlight, before the brown tail.
        empty=int(dark[y,x:x+61].sum())
        hp=max(.01,float(fill[y,x:x+61].sum())/61) if empty>=4 else 1.
        found.append((xx,yy,hp,int(quality[y,x])))
    return found



def shield_strip(frame,x,y):
    """Measure the thin mint lane under a *calibrated* HP bar. Missing is unknown."""
    if x<0 or y<0 or y+11>frame.shape[0] or x+67>frame.shape[1]:
        return None
    b,g,r=frame[y+2:y+11,x:x+67].astype(np.int16).transpose(2,0,1)
    # The second line is usually just two pixels high at 852 x 480.
    # Require an anchored run, separated from the white flash in the HP row.
    green=g[2:6]
    mask=((green>=148)&(b[2:6]>=120)&(green-r[2:6]>=6)&
          (green-b[2:6]>=-8)&(green-b[2:6]<=50)&
          (green>g[:4]+12)&(green>g[5:9]+9))
    lengths=[]
    for line in mask:
        start=np.flatnonzero(line[:8])
        if not start.size:
            continue
        left=int(start[0])
        gaps=np.flatnonzero(~line[left:])
        length=int(gaps[0]) if gaps.size else 67-left
        if length>=7:
            lengths.append(length)
    if not lengths:
        from decision_state import _shield
        span,_ = _shield(frame,x,y-2,4,67)
        if span:
            lengths.append(span)
    return round(min(1.,max(lengths)/64),3) if lengths else None



def partial(frame,side,xy):
    """An interrupted strip can veto absence, but cannot certify current HP."""
    x,y=xy
    b,g,r=cv.split(frame[y-6:y+7,x:x+62].astype(np.int16))
    if side=="ally":
        colored=amber_core(b,g,r)
        # A wounded unit can have only 1–3 orange pixels before the
        # white cap. Protect it from absence without assigning fake HP.
        tip=(r>164)&(r-g>22)&(g>90)&(g-b>44)
        brown=(r>=35)&(r<86)&(g<60)&(b<48)&(r-b>19)&(r>g+8)
        if np.any((tip[:,:13].sum(axis=1)>=2)&(brown[:,18:].sum(axis=1)>=37)):
            return True
    else:
        colored=(r>122)&(g<158)&(r-g>70)&(r-b>80)
    # Match a fragment at the recorded height, with a darker border on
    # both sides. Require a short run rather than scattered red pixels.
    mid=r[3:-3]
    head=(colored[3:-3] & (mid>np.minimum(r[:-6],r[1:-5])+16)
          & (mid>np.minimum(r[6:],r[5:-1])+16))
    if cv.erode(head.astype(np.uint8),np.ones((1,7),np.uint8)).any():
        return True
    # A critical sliver at the start of a long empty capsule is also evidence.
    dark=(mid<103)&(g[3:-3]<74)&(b[3:-3]<68)&(mid>g[3:-3]+5)
    return bool(np.any((head[:,:14].sum(axis=1)>=2)&(dark.sum(axis=1)>=44)))



def associate(points, layout, side, previous=None):
    """Unique assignment within a lane. Include depth for the centre pair."""
    pairs=[]
    # In the close view both central bars can be higher by an entire
    # row. Resolve depth as a pair before allowing either lane to anchor.
    # After a KO the surviving bar must keep its original identity.
    centres={}
    if side=="enemy" and not (previous and 3 in previous and 4 in previous):
        x,front=layout[side][2]
        back=layout[side][3][1]
        middle=sorted((b,a) for a,b,_,_ in points if abs(a-x)<=20 and back-40<=b<=front+25)
        if len(middle)==2:
            (by,bx),(fy,fx)=middle
            # The close view compresses depth when the foreground moves.
            # Keep two distinct rows, never promote a lone central bar.
            separation=fy-by
            if abs(bx-fx)<=12 and max(16, (front-back)//2)<=separation<=front-back+11:
                centres={3:(fx,fy),4:(bx,by)}
    for i,(x,y) in enumerate(layout[side],1):
        known=previous and previous.get(i)
        if side=="enemy" and i in (3,4) and not known:
            if i not in centres:
                continue
            x,y=centres[i]
        elif known:
            x,y=known
        for j,(a,b,_,quality) in enumerate(points):
            dx,dy=abs(a-x),abs(b-y)
            if side=="enemy" and i in (3,4) and known and 7-i in previous:
                # A single bar between the two rows does not resolve depth.
                if abs(abs(b-previous[7-i][1])-dy)<5:
                    continue
            if side=="ally":
                # A vertically shifted wide camera puts the commander as
                # much as 70 pixels below its default row. Keep the previous
                # depth gate once calibrated.
                limit=18 if known else 46 if i==3 else 82 if i in (1,4,6) else 62
            else:
                limit=10 if i in (3,4) else 38 if not known else 17
            if dx<=(15 if known else 24) and dy<=limit:
                pairs.append((dx+dy-.06*quality,i,j))
    taken=set()
    result={}
    for _,i,j in sorted(pairs):
        if i not in result and j not in taken:
            result[i]=points[j]
            taken.add(j)
    return result



class Formation:
    def __init__(self):
        self.layout=None
        self.pending=None
        self.reprojection=None
        self.relocated=False
        self.tinted=False
        self.hits=0
        self.depth={}
        self.anchors={"ally":{}, "enemy":{}}

    def _recover_depth(self, points, visible):
        """Recover a known central pair only on returning to the same camera."""
        anchors = self.anchors["enemy"]
        if 3 in anchors and 4 in anchors:
            if len(anchors)>=5 and 3 in visible and 4 in visible:
                self.depth[self.layout] = anchors.copy()
            return visible
        saved = self.depth.get(self.layout)
        if not saved or 3 in visible or 4 in visible:
            return visible
        matches = [i for i in (1,2,5,6) if i in visible and i in saved
                   and abs(visible[i][0]-saved[i][0])<=14 and abs(visible[i][1]-saved[i][1])<=5]
        if len(matches)<3:
            return visible
        pair = {i:saved[i] for i in (3,4)}
        result = associate(points, LAYOUTS[self.layout], "enemy", {**anchors,**pair})
        if not any(i in result and abs(result[i][1]-saved[i][1])<=5 for i in pair):
            return visible
        anchors.update(pair)
        return result

    def observe(self,frame):
        self.relocated=self.tinted=False
        points={s:capsules(frame,s) for s in self.anchors}
        if sum(map(len,points.values()))<4:
            from arena_seats import _capsules
            tinted = _capsules(frame)
            if len(tinted["enemy"])>=2 and len(tinted["ally"])>=2:
                self.tinted=True
                points = {side:[(x-2,y+2,min(1.,w/64),165) for x,y,w in rows
                                if w>=26 and (y>=140 if side=="ally" else y<218)]
                          for side,rows in tinted.items()}
        self.points=points
        scores=[]
        for index,layout in enumerate(LAYOUTS):
            groups={s:associate(points[s],layout,s) for s in points}
            # At least one independent flank must agree with the centre.
            votes=sum(len(g) for g in groups.values())
            flanks=sum(i in (1,2,6) for g in groups.values() for i in g)
            scores.append((votes if flanks else 0,index,groups))
        votes,index,groups=max(scores)
        if index!=self.layout and votes>=4 and votes>min(s[0] for s in scores)+1:
            self.hits=self.hits+1 if index==self.pending else 1
            self.pending=index
            if self.hits<2:
                return groups,False
            self.layout=index
            self.anchors={"ally":{}, "enemy":{}}
        self.hits=0
        if self.layout is None:
            return groups,False
        layout=LAYOUTS[self.layout]
        result={s:associate(points[s],layout,s,self.anchors[s]) for s in points}
        # A vertical camera move can leave the same layout selected while
        # invalidating most of its old anchors. Require multiple displaced
        # flanks and a second concordant frame. A single missing bar never
        # moves a neighbour (especially either member of the central pair).
        fresh = {s:associate(points[s],layout,s) for s in points}
        shifted = {(s,i):(x,y) for s,g in fresh.items() for i,(x,y,_,_) in g.items()
                   if i in self.anchors[s] and i not in result[s] and i not in (3,4)
                   and abs(x-self.anchors[s][i][0])<=15 and abs(y-self.anchors[s][i][1])>15}
        if len(shifted)>=3 and sum(map(len,fresh.values()))>=6:
            prev = self.reprojection or {}
            self.reprojection = shifted
            if sum(k in prev and abs(prev[k][1]-p[1])<=6 for k,p in shifted.items())<3:
                return result,False
            self.relocated=True
            self.anchors={"ally":{},"enemy":{}}
            result=fresh
        self.reprojection=None
        result["enemy"]=self._recover_depth(points["enemy"], result["enemy"])
        for side,group in result.items():
            if len(group)>=3:
                for i,(x,y,hp,q) in group.items():
                    self.anchors[side].setdefault(i,(x,y))
        return result,True



@lru_cache(maxsize=1)
def first_ko_ref():
    path=Path(__file__).with_name("coach_first_ko.npy")
    from vision_reference import levels
    return np.load(path,allow_pickle=False) if path.is_file() else levels("first_ko")



def ko_pair(frame,cards):
    """Only a two-portrait announcement can name the victim. Mask the slash."""
    from coach_queue import disk, _MASK
    ref=first_ko_ref()
    if ref is None or len(cards)<2:
        return None
    tile=cv.cvtColor(frame[72:98,358:461],cv.COLOR_BGR2GRAY)
    _,score,_,(u,v)=cv.minMaxLoc(cv.matchTemplate(tile,ref,cv.TM_CCOEFF_NORMED))
    if score<.80:
        return None
    y,x=np.ogrid[-10.5:11,-10.5:11]
    valid=(np.abs(x+y)>4)[_MASK]
    def norm(a):
        v=a.reshape(len(a),-1,3)[:,valid]
        v-=v.mean(1,keepdims=True)
        v=v.reshape(len(v),-1)
        return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-7)
    refs={k:norm(a) for k,a in cards.items()}
    pair=[]
    for cx,threshold in ((328,.81),(492,.57)):
        patches=norm(np.stack([disk(frame,cx+u-8+dx,83+v+dy,r) for r in (15,17,19,21)
                               for dx in (-2,0,2) for dy in (-2,0,2)]))
        ranks=sorted([(float(cv.gemm(a,patches.T,1,None,0).max()),k)
                      for k,a in refs.items()],reverse=True)
        if ranks[0][0]<threshold or ranks[0][0]-ranks[1][0]<.06:
            return None
        pair.append(ranks[0][1])
    return tuple(pair) if pair[0].split("-")[0]!=pair[1].split("-")[0] else None



@lru_cache(maxsize=1)
def ko_badge_ref():
    path=Path(__file__).with_name("coach_ko_badge.npy")
    from vision_reference import levels
    return np.load(path,allow_pickle=False) if path.is_file() else levels("ko_badge")



def ko_badges(frame):
    """The auto-cast row has five draft portraits then the commander."""
    ref=ko_badge_ref()
    if ref is None:
        return ()
    bar=cv.cvtColor(frame[423:459,454:846],cv.COLOR_BGR2GRAY)
    return tuple(f"ally-{seat}" for i,seat in enumerate((2,3,5,1,6,4))
                 if cv.minMaxLoc(cv.matchTemplate(bar[:,i*66:i*66+60],
                                 ref,cv.TM_CCOEFF_NORMED))[1]>.89)
