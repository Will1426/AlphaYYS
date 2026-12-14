"""Read a target-selection sequence from recorded pixels at the original frame rate."""
from math import dist

import cv2 as cv
import numpy as np

from action_semantics import SCOPED
from replay_viewport import normalized


def red_glove(frame):
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    return cv.inRange(hsv, (0,78,30), (12,255,235)) | cv.inRange(hsv, (162,78,30), (179,255,235))


class SelectionReader:
    def __init__(self, ui, rings):
        self.hand = ui["cursor"]
        self.pointer = red_glove(self.hand)
        self.small_pointer = cv.pyrDown(self.pointer)
        self.hand_core=cv.dilate(self.pointer,np.ones((3,3),np.uint8))
        self.small_core=(cv.pyrDown(self.hand_core)>140).astype(np.uint8)
        self.small_hand=cv.pyrDown(self.hand)
        yy, xx = np.ogrid[-14:15,-14:15]
        self.disc = (xx*xx + yy*yy <= 12**2).astype(np.uint8)
        self.top_disc = (self.disc & (yy<=-2)).astype(np.uint8)
        self.inner = xx*xx + yy*yy < 7**2
        self.rings = [(key.split("_")[0], cv.cvtColor(tile, cv.COLOR_BGR2GRAY))
                      for key,tile in rings.items()]

    def cursor_at(self, frame, previous=None):
        # First locate the silhouette, then refine the hotspot on the full frame.
        x0,y0,x1,y1 = 76,53,846,477
        mask = red_glove(frame[y0:y1,x0:x1])
        small = cv.pyrDown(mask)
        _,_,_,(x,y) = cv.minMaxLoc(cv.matchTemplate(small,self.small_pointer,cv.TM_CCOEFF_NORMED))
        regions = [(2*x,2*y,5)]
        color=cv.pyrDown(frame[y0:y1,x0:x1])
        error=cv.matchTemplate(color,self.small_hand,cv.TM_SQDIFF,mask=self.small_core)
        _,_,(x,y),_=cv.minMaxLoc(error)
        regions.append((2*x,2*y,6))
        if previous:
            regions.append((previous[0]-x0,previous[1]-y0,30))
        best = None
        h,w = self.pointer.shape
        for x,y,r in regions:
            a,b=max(0,x-r),max(0,y-r)
            window=mask[b:y+r+h+1,a:x+r+w+1]
            if min(window.shape[0]-h,window.shape[1]-w)<0:
                continue
            _,score,_,(dx,dy)=cv.minMaxLoc(cv.matchTemplate(window,self.pointer,cv.TM_CCOEFF_NORMED))
            point=(a+dx+x0,b+dy+y0)
            tx,ty=point
            patch=frame[ty:ty+h,tx:tx+w]
            error=float(cv.absdiff(patch,self.hand)[self.hand_core>0].mean())
            quality=.48*score+.52*max(0,1-error/91)
            if error<=44 and (not best or quality>best[1]):
                best=point,float(quality)
        return best if best and best[1]>=.53 else None

    def ring_at(self, frame, point, radius=24, tracking=None):
        x,y=point
        left,top=max(0,x-radius-14),max(0,y-radius-14)
        right,bottom=min(852,x+radius+15),min(480,y+radius+15)
        region=frame[top:bottom,left:right]
        if region.shape[0]<29 or region.shape[1]<29:
            return None
        gray=cv.cvtColor(region,cv.COLOR_BGR2GRAY)
        hsv=cv.cvtColor(region,cv.COLOR_BGR2HSV)
        best=None
        for side,ref in self.rings:
            if tracking is not None and side!=tracking:
                continue
            mask=self.top_disc if tracking else self.disc
            scores=cv.matchTemplate(gray,ref,cv.TM_CCOEFF_NORMED,mask=mask)
            scores[~np.isfinite(scores)]=-1
            for _ in range(2):
                _,score,_,(a,b)=cv.minMaxLoc(scores)
                if score<.49:
                    break
                sample=hsv[b:b+29,a:a+29][(mask>0) if tracking else self.inner]
                hue,sat,val=sample.T
                tint=((hue>=84)&(hue<=106)) if side=="ally" else ((hue>=3)&(hue<=24))
                agreement=float((tint & (sat>49) & (val>95)).mean())
                centre=(left+a+14,top+b+14)
                if agreement>=(.29 if tracking else .43) and dist(centre,point)<=radius+1:
                    quality=float(score)*(.79+.21*agreement)
                    if best is None or quality>best[2]:
                        best=(centre,side,quality)
                scores[max(0,b-4):b+5,max(0,a-4):a+5]=-1
        return best

    def observations(self, cap, onset, rect):
        fps=cap.get(cv.CAP_PROP_FPS)
        first=max(0,round((onset-3.4)*fps))
        last=round((onset+.35)*fps)
        step=max(1,round(fps*.075))
        cap.set(cv.CAP_PROP_POS_FRAMES,first)
        previous=None
        previous_panel=0
        for i in range(first,last+1):
            if not cap.grab():
                break
            if (i-first)%step:
                continue
            ok,src=cap.retrieve()
            if not ok:
                break
            frame=normalized(src,rect)
            panel=self.panel_score(frame)
            cursor=self.cursor_at(frame,previous) if max(panel,previous_panel)>=.80 else None
            previous_panel=panel
            previous=cursor[0] if cursor else None
            ring=None
            if previous and 115<=previous[0]<730 and 92<=previous[1]<422:
                ring=self.ring_at(frame,previous)
            yield i/fps,frame,cursor,ring,panel

    @staticmethod
    def panel_score(frame,layout=None):
        if layout is not None:
            from decision_panel_fit import parameters,row_score
            if isinstance(layout,dict):
                layout=layout.get("sampling_row",layout.get("measured_row",layout))
            row=parameters(layout) if isinstance(layout,dict) else layout
            return row_score(frame,row)
        # The two leftmost skill buttons have concentric rims regardless of artwork.
        gray=cv.cvtColor(frame[405:480,640:852],cv.COLOR_BGR2GRAY)
        edges=cv.dilate(cv.Canny(gray,50,115),np.ones((3,3),np.uint8))
        return float(np.mean([edges[y,x].mean(axis=1).max()/255 for x,y in BUTTON_RIMS]))

    def select(self, cap, onset, rect, selection_scope=None):
        if selection_scope in SCOPED or selection_scope == "passive":
            return None
        sample_closures=[]
        samples=[]
        hits=[]
        for t,frame,cursor,ring,panel in self.observations(cap,onset,rect):
            last=samples[-1] if samples else None
            samples.append((t,panel,cursor))
            # A target circle under the hand is often half hidden. Recheck its
            # uncovered upper arc at the same location, only after a full-disc match.
            if cursor and hits and t-hits[-1][0]<.48 and dist(cursor[0],hits[-1][1])<=29:
                _,xy,side,_,_=hits[-1]
                tracked=self.ring_at(frame,xy,4,side)
                if tracked and tracked[2]>=.56:
                    ring=tracked
            if ring and cursor and ring[2]>=.55 and panel>=.82:
                hits.append((t,*ring,cursor[1]))
            if not (last and last[1]>=.84 and panel<=.74 and last[1]-panel>=.15 and
                    onset-.95<=t<=onset+.16):
                continue
            sample_closures.append(t)
            recent=[s for s in samples[-3:] if s[2] and s[2][1]>=.57]
            if not recent:
                continue
            tip=recent[-1][2][0]
            close=[h for h in hits if t-.27<=h[0]<t and dist(h[1],tip)<=30]
            if not close:
                continue
            _,centre,side,_,_=close[-1]
            chain=[]
            for h in reversed(hits):
                if chain and chain[-1][0]-h[0]>.5:
                    break
                if h[2]==side and dist(h[1],centre)<=8:
                    chain.append(h)
            if len(chain)<2 or max(h[3] for h in chain)<.66 or max(h[4] for h in chain)<.62:
                continue
            remaining=self.ring_at(frame,centre,4,side)
            if remaining and remaining[2]>=.55:
                continue
            approach=any(.12<t-pt<3.38 and obs and obs[1]>=.65 and dist(obs[0],centre)>43
                         for pt,_,obs in samples)
            return {"state":"position" if approach else "candidate","xy":list(centre),"side":side,
                    "target_name":None,"time_s":round(t,3),"method":"cursor_ring_and_skill_panel_close",
                    "ring_start_s":round(chain[-1][0],3),"last_ring_s":round(chain[0][0],3),
                    "overlap_samples":len(chain),"approach":approach,"panel_before":round(last[1],3),
                    "panel_after":round(panel,3),"cursor_score":round(max(h[4] for h in chain),3),
                    "ring_score":round(max(h[3] for h in chain),3)}
        # The legacy pass measures glove overlap. Review any remaining real panel
        # closure at native rate so a white desktop arrow can use the same decoder.
        from decision_pointer import disappearing_rings
        from decision_pointer_motion import native_selection

        fps = cap.get(cv.CAP_PROP_FPS)
        if not fps or fps <= 0:
            return None
        total = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        for closure in sample_closures:
            first = max(0, int(np.ceil((closure-.7)*fps)))
            last = min(total-1, int(np.ceil((closure+.17)*fps)))
            cap.set(cv.CAP_PROP_POS_FRAMES, first)
            images = {}
            close_frame = None
            previous_score = None
            for index in range(first, last+1):
                ok, image = cap.read()
                if not ok:
                    break
                game = normalized(image, rect)
                images[index] = game
                if closure-.14 <= index/fps <= closure+.035:
                    score = self.panel_score(game)
                    if previous_score is not None and previous_score >= .82 and score <= .76:
                        close_frame = index
                    previous_score = score
            if close_frame is None:
                continue
            samples = {round((i-close_frame)/fps,6):image for i,image in images.items()}
            target, evidence = native_selection(samples, self, disappearing_rings)
            if target is None:
                continue
            stamp = close_frame/fps
            track = evidence["accepted"]["track"]
            supports_side = selection_scope == target["side"] or (selection_scope == "ally_multiple" and target["side"] == "ally")
            return {**target, "state":"position" if supports_side else "candidate",
                    "target_name":None, "time_s":round(stamp,3),
                    "ring_start_s":round(stamp+track["dwell_start"],3),
                    "last_ring_s":round(stamp+track["dwell_end"],3),
                    "approach":True, "cursor_score":track["shape_score"],
                    "native_selection":evidence}
        return None


def _button_rims():
    angles=np.arange(0,2*np.pi,.08)
    radius=np.arange(23,33)[:,None]
    y=np.clip(np.rint(445+radius*np.sin(angles)).astype(int)-405,0,74)
    return [(np.clip(np.rint(x+radius*np.cos(angles)).astype(int)-640,0,211),y)
            for x in (682,750)]


BUTTON_RIMS=_button_rims()


def nearby_bar(bars, point, dy, tolerance):
    # Use the left edge of the fill. Its length falls as HP is lost.
    x,y=point
    ranking=sorted((abs(x-(a+34))+.50*abs(y-b-dy),a,b) for a,b,_,_,_ in bars
                   if abs(x-a-34)<=27 and abs(y-b-dy)<=tolerance)
    if not ranking or (len(ranking)>1 and ranking[1][0]-ranking[0][0]<8):
        return None
    _,a,b=ranking[0]
    return a,b


def title_actor(event, cut_ins):
    owners=set(event.get("owner_forms",[]))
    visible={e["name"] for e in cut_ins if e["start_s"]<=event["end_s"]+.35 and
             e["end_s"]>=event["start_s"]-.35}
    if len(owners)==1:
        name=next(iter(owners))
        return {"name":name,"method":"skill_owner_and_cut_in" if name in visible else "unique_skill_owner"}
    matches=visible & owners
    if len(matches)==1:
        return {"name":next(iter(matches)),"method":"skill_owners_and_cut_in"}
    return None


def bind_target_names(events, measured, hz, load):
    """Offline identification needs a stable unit bar, appearance and two named casts."""
    casts=[]
    for e in events:
        box=e.get("title_box")
        if not e.get("actor") or not box:
            continue
        point=((box[0]+box[2])/2,(box[1]+box[3])/2)
        for i in e.get("caption_frames",[]):
            bar=nearby_bar(measured[i].get("hud",{}).get("bars",[]),point,21,17)
            if bar:
                casts.append((i,bar,e))
                break

    def portrait(i,bar):
        a,b=bar
        return load(i)[b-13:b+12,a-32:a-4]

    for e in events:
        target=e.get("selected_target")
        if not target:
            continue
        i=max(0,min(len(measured)-1,round(target["last_ring_s"]*hz)))
        bar=nearby_bar(measured[i].get("hud",{}).get("bars",[]),target["xy"],40,15)
        if not bar:
            continue
        ref=portrait(i,bar)
        if ref.std()<18:
            continue
        identities={}
        for j,anchor,other in casts:
            if abs(i-j)>24*hz or dist(bar,anchor)>7:
                continue
            if any(row["scene"]!="battle" for row in measured[min(i,j):max(i,j)+1]):
                continue
            patch=portrait(j,anchor)
            similarity=float(cv.matchTemplate(ref,patch,cv.TM_CCOEFF_NORMED)[0,0])
            if similarity>=.90:
                identities.setdefault(other["actor"]["name"],[]).append(other["start_s"])
        if len(identities)==1:
            name,times=next(iter(identities.items()))
            if max(times)-min(times)>=2.5:
                target["target_name"]=name
                target["name_method"]="two_nearby_named_casts_and_same_bar_portrait"
                target["name_evidence_s"]=sorted(set(times))
