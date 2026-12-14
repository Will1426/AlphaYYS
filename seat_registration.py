"""Within-match registration from independent HP caps spanning the five floor lanes."""
from collections import deque
from itertools import combinations

import numpy as np

from arena_seats import FLOOR, projection

SIDES = ("ally","enemy")

def lane_fit(bands, near, prior=None):
    # Health ticks and effect streaks often coincide with narrow fractions of a
    # real row. Fit pitch only when independent, substantial bars span both flanks.
    points=np.asarray([(x,y,w) for x,y,w in bands if w>=32],dtype=float)
    if len(points)<4:
        return None
    axis=FLOOR[:,0] if near else -FLOOR[:,0]
    lanes=np.array([-2.,-1.,0.,1.,2.])
    limits=(72.,158.) if near else (35.,100.)
    hypotheses={}
    for a,b in combinations(points,2):
        gap=abs(a[0]-b[0])
        if abs(a[1]-b[1])>limits[1]*1.25:
            continue
        for steps in (2,3,4):
            scale=gap/steps
            if not limits[0]<=scale<=limits[1]:
                continue
            for offset in range(5-steps):
                cx=min(a[0],b[0])-lanes[offset]*scale
                if cx-2*scale<28 or cx+2*scale>810:
                    continue
                hypotheses[round(cx/3),round(scale/2)]=(cx,scale)
    if not hypotheses:
        return None
    fits=[]
    for cx,scale in hypotheses.values():
        xdistance=abs(points[:,0,None]-(cx+lanes[None,:]*scale))
        nearest=xdistance.argmin(axis=1)
        costs=xdistance.min(axis=1)
        aligned=costs<=.20*scale
        if not aligned.any():
            continue
        for y in np.unique(np.round(points[aligned,1]/15)*15):
            group=aligned&(abs(points[:,1]-y)<=max(31.,scale*.70))
            lane_set=set(nearest[group]);count=len(lane_set)
            if count<4 or not {0,4}.issubset(lane_set):
                continue
            used=[]
            for i in lane_set:
                options=np.flatnonzero(group&(nearest==i))
                rank=costs[options]/scale+.21*(1-np.minimum(points[options,2]/65,1))
                used.append(options[np.argmin(rank)])
            cx1,step=np.linalg.lstsq(np.c_[np.ones(count),lanes[nearest[used]]],points[used,0],rcond=None)[0]
            residual=np.abs(points[used,0]-cx1-step*lanes[nearest[used]])
            if residual.max()>.20*step or not limits[0]<=step<=limits[1]:
                continue
            # Central front and rear bars share a lane. Infer depth only from
            # the flank bars, then test both central tracks independently.
            ys=[]
            for j in used:
                lane=lanes[nearest[j]]
                if lane==0:continue
                i=int(np.argmin(abs(axis-lane)))
                fy=(1 if near else -.75)*FLOOR[i,1]
                ys.append(points[j,1]-step*fy)
            cy=float(np.median(ys));model=(float(cx1),float(step),cy)
            if np.ptp(ys)>max(48.,step*.90):continue
            score=count+.28*float(np.mean(np.minimum(points[used,2]/63,1)))-float(residual.mean()/step)
            if prior is not None:
                score+=.38*np.exp(-abs(cx1-prior[0])/step-abs(step/prior[1]-1)*3-abs(cy-prior[2])/step)
            else:
                # The initialized canvas is a normalized arena. This is a weak
                # tie break only; both outside lanes must have observed bars.
                score-=.12*abs((cx1+34)-426)/max(step,1)
            fits.append((score,model))
    return max(fits,key=lambda f:f[0])[1] if fits else None


class ArenaRegistration:
    def __init__(self):
        self.samples={near:deque(maxlen=40) for near in (True,False)}
        self.stable={near:None for near in self.samples}
        self.recent={}

    def calibrated(self,side,view,bands,time_s):
        near=view==side+"_near"
        key=(view,side)
        base=self.stable[near]
        local=self.recent.get(key)
        prior=local[1] if local is not None else base
        measured=lane_fit(bands,near,prior)
        if measured:
            samples=self.samples[near]
            # Views fluctuate during a camera cut; a single isolated estimate
            # cannot initialize a new scale, or move it to half/double pitch.
            if not samples or samples[-1][0]!=time_s:
                samples.append((time_s,measured))
            cluster=[m for t,m in samples if abs(t-time_s)<=60 and abs(m[0]-measured[0])<measured[1]*.47
                     and .79<m[1]/measured[1]<1.26 and abs(m[2]-measured[2])<measured[1]*.78]
            if len(cluster)>=2 and (base is None or abs(measured[1]/base[1]-1)<.28 or len(cluster)>=5):
                self.stable[near]=tuple(np.median(cluster,axis=0))
                self.recent[key]=(time_s,measured)
                base=self.stable[near];prior=measured
        if base is None:
            return None
        if prior is None or abs(prior[0]-base[0])>base[1]*.6 or abs(prior[1]/base[1]-1)>.28:
            prior=base
        seats=projection(prior,near)
        # Track an ordinary pan from consistently displaced matched bars. A
        # single survivor cannot move the rest of a previously fitted layout.
        pairs=self.pair_bars(seats,bands,prior[1])
        if len(pairs)>=3:
            observations=np.array([bands[j][:2] for i,j in pairs.items()])
            offsets=observations-np.array([seats[i] for i in pairs])
            dx,dy=np.median(offsets,axis=0)
            if abs(dx)<prior[1]*.27 and abs(dy)<max(30.,.40*prior[1]):
                proposed=(prior[0]+dx,prior[1],prior[2]+dy)
                if abs(proposed[0]-base[0])<=base[1]*.60 and abs(proposed[2]-base[2])<max(37.,.72*base[1]):
                    prior=proposed
                    self.recent[key]=(time_s,prior)
                    pairs=self.pair_bars(projection(prior,near),bands,prior[1])
        return tuple(prior),pairs,float(len(pairs))

    @staticmethod
    def pair_bars(seats,bands,pitch):
        costs=[]
        for i,(x,y) in enumerate(seats):
            for j,(a,b,w) in enumerate(bands):
                dx,dy=abs(x-a),abs(y-b)
                if dx<=.29*pitch and dy<=max(26.,.38*pitch):
                    costs.append((dx/pitch+dy/max(38.,.48*pitch)+.25*(1-min(w/60.,1)),i,j))
        pairs={};used=set()
        for _,i,j in sorted(costs):
            if i not in pairs and j not in used:
                pairs[i]=j;used.add(j)
        return pairs

    def corroborates_reverse(self,bands):
        if any(m is None for m in self.stable.values()):
            return False
        # The game's explicit controlled-opponent caption can resolve a lone
        # surviving HP cap, provided its depth fits only the reverse view.
        for side in SIDES:
            near=side=="enemy"
            direct=self.recent.get(("enemy_near",side),(0,self.stable[near]))[1]
            opposite=self.recent.get(("ally_near",side),(0,self.stable[not near]))[1]
            if self.pair_bars(projection(direct,near),[b for b in bands[side] if b[2]>=36],direct[1]):
                if not self.pair_bars(projection(opposite,not near),[b for b in bands[side] if b[2]>=36],opposite[1]):
                    return True
        return False

    def camera_from_caps(self,bands):
        # A vote requires familiar geometry. Closeness in x alone accepts buff
        # strips and miscoloured low-HP bars on the opposite team.
        if any(s is None for s in self.stable.values()):
            return None
        scored={}
        for view in ("ally_near","enemy_near"):
            strengths=[]
            for side in SIDES:
                near=view==side+"_near"
                model=self.recent.get((view,side),(0,self.stable[near]))[1]
                p=projection(model,near);pair=self.pair_bars(p,bands[side],model[1])
                weights=[]
                for i,j in pair.items():
                    x,y,w=bands[side][j]
                    dx,dy=np.abs(p[i]-[x,y])
                    weight=np.clip((w-15)/43.,0.,1.)*(1-.48*dx/model[1])*(1-.35*dy/max(37.,.48*model[1]))
                    weights.append(float(weight))
                strengths.append(sum(weights))
            scored[view]=sum(strengths)+.45*min(strengths)
        best=max(scored,key=scored.get);gap=2*scored[best]-sum(scored.values())
        return best if scored[best]>=1.15 and gap>=.58 else None

class CameraLandmarks:
    """Match only arena landmarks from previously corroborated views in this match."""
    def __init__(self):
        import cv2 as cv
        self.extractor=cv.SIFT_create(nfeatures=300)
        self.matcher=cv.BFMatcher(cv.NORM_L2)
        self.views={s+"_near":[] for s in SIDES}
        self.mask=None
        self.last_saved={}
        self.last_frame=None
        self.last_features=None
        self.ocr=None
        self.decision={}

    def features(self,frame):
        import cv2 as cv
        if self.last_frame is frame:
            return self.last_features
        gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        if self.mask is None:
            self.mask=np.zeros_like(gray)
            self.mask[23:384,78:721]=255
            # Exclude fixed interface controls and both presenter edges. Matches
            # must also span the arena; patches confined to one actor cannot vote.
            self.mask[23:78,234:624]=0
            self.mask[263:,620:]=0
            self.mask[310:,:223]=0
        points,desc=self.extractor.detectAndCompute(gray,self.mask)
        positions=np.asarray([k.pt for k in points],dtype=np.float32)
        self.last_frame=frame;self.last_features=(positions,desc)
        return self.last_features

    def score(self,first,second):
        import cv2 as cv
        a,da=first;b,db=second
        if da is None or db is None or len(db)<2:return 0
        pairs=[m for pair in self.matcher.knnMatch(da,db,k=2) if len(pair)==2 for m,n in [pair]
               if m.distance<.70*n.distance]
        pairs=sorted(pairs,key=lambda m:m.distance)
        ids=set();unique=[]
        for m in pairs:
            if m.trainIdx not in ids:ids.add(m.trainIdx);unique.append(m)
        if len(unique)<10:return 0
        pa=np.array([a[m.queryIdx] for m in unique]);pb=np.array([b[m.trainIdx] for m in unique])
        h,valid=cv.estimateAffinePartial2D(pa,pb,method=cv.RANSAC,ransacReprojThreshold=3.8,maxIters=180)
        if h is None or valid.sum()<10:return 0
        center=np.array([426.,240.]);shift=np.linalg.norm(h[:,:2]@center+h[:,2]-center)
        scale=np.linalg.norm(h[:,:2],axis=0).mean()
        if not .78<scale<1.24 or shift>110:return 0
        inliers=pa[valid.ravel().astype(bool)]
        if np.ptp(inliers[:,0])<155 or np.ptp(inliers[:,1])<66:return 0
        cells=len(set((int(x//84),int(y//65)) for x,y in inliers))
        if cells<5:return 0
        return cells*np.sqrt(len(inliers))

    def foreign_turn(self,frame):
        import cv2 as cv
        height,width=frame.shape[:2]
        roi=frame[int(height*.54):int(height*.94),int(width*.52):]
        h,s,v=cv.split(cv.cvtColor(roi,cv.COLOR_BGR2HSV))
        orange=((h>=5)&(h<=27)&(s>100)&(v>=120)).astype("uint8")
        closed=cv.morphologyEx(orange,cv.MORPH_CLOSE,np.ones((3,5),np.uint8))
        for x,y,w,h,n in cv.connectedComponentsWithStats(closed)[2][1:]:
            if not (45<=w<=190 and 11<=h<=35 and 3.1<=w/h<=8.3 and n>=.58*w*h):
                continue
            if self.ocr is None:
                from rapidocr_onnxruntime import RapidOCR
                self.ocr=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1)
            image=cv.resize(roi[y:y+h,x:x+w],None,fx=2,fy=2,interpolation=cv.INTER_CUBIC)
            for text,score in self.ocr.text_rec([image])[0]:
                if text in ("控制敌方回合","控制敵方回合") and score>=.86:
                    return {"text":text,"confidence":round(float(score),3)}
        return None

    def assess(self,frame,base_vote,bands,time_s,*,remember=False,reverse_cap=False):
        if frame is None:return base_vote
        from arena_seats import near_view
        direct=near_view(bands)
        substantial=[sum(w>=35 for x,y,w in bands[side]) for side in SIDES]
        anchored=(direct and direct==base_vote and min(substantial)>=2)
        feat=self.features(frame)
        scores={view:max((self.score(feat,ref) for ref in refs),default=0.) for view,refs in self.views.items()}
        best=max(scores,key=scores.get);margin=2*scores[best]-sum(scores.values())
        trusted=scores[best]>=33 and margin>=max(10,.22*scores[best])
        if anchored and direct!=best and scores[best]<62:
            trusted=False
        view=best if trusted else base_vote
        caption=None
        if view!="enemy_near" and (base_vote=="enemy_near" or reverse_cap):
            caption=self.foreign_turn(frame)
            if caption:
                view="enemy_near"
                trusted=False
        if remember:
            self.decision={"geometry_vote":base_vote,"landmark_vote":best if trusted else None,
                           "landmark_scores":{v:round(float(score),1) for v,score in scores.items()},
                           "observed_control_title":caption}
        if remember and view and (anchored or trusted) and time_s-self.last_saved.get(view,-100.)>=2.:
            if scores[view]<115 and feat[1] is not None:
                refs=self.views[view]
                if len(refs)>=8:
                    refs.pop(1)
                refs.append(feat);self.last_saved[view]=time_s
        return view
