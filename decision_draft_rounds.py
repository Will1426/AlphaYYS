"""Resolve a pick only when the opponent's confirmed-card row advances."""
from collections import defaultdict

import cv2 as cv
import numpy as np

from replay_vision import cjk
from draft_nameplates import Nameplates
from draft_species import draft_names
from draft_card_rows import card_row, retained_count
from live_match_state import DraftRollback

_UNREAD = object()


def confirmed_cards(frame):
    from draft_card_rows import card_row
    group = card_row(frame)
    if group is not None:
        return group["count"]
    """Infer both card rows' centres and pitch from square frames around the top cards."""
    h,w=frame.shape[:2]
    top=frame[:round(h*.16)]
    gray=cv.cvtColor(top,cv.COLOR_BGR2GRAY)
    edges=cv.Canny(gray,20,70)
    squares=[]
    for contour in cv.findContours(edges,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,cw,ch=cv.boundingRect(contour)
        if w*.045<cw<w*.065 and .85<cw/ch<1.12 and x+cw/2<w*.42:
            squares.append((x+cw/2,y+ch,cw))
    if len(squares)<2:return None
    # The outermost column visible in the blue, completely filled row is
    # mirrored by the last column of the red row.
    centres=np.asarray(squares);pitch=float(np.median(centres[:,2]));left=min(centres[:,0]);bottom=float(np.median(centres[:,1]))
    if not any(1.65*pitch<abs(x-left)<4.35*pitch for x in centres[:,0]) and not any(.82*pitch<abs(x-left)<1.17*pitch for x in centres[:,0]):return None
    hue,sat,val=cv.split(cv.cvtColor(top,cv.COLOR_BGR2HSV))
    y1,y2=max(0,round(bottom-pitch*.18)),round(bottom)
    x1=max(0,round(left-pitch*.4));x2=min(w,round(left+pitch*4.4))
    brightness=np.percentile(val[y1:y2,x1:x2],75)
    purple=(hue>122)&(hue<177)&(sat>58)&(val>brightness*.65)
    def strip(cx):
        return purple[max(0,round(bottom-pitch*.18)):round(bottom),max(0,round(cx-pitch*.37)):min(w,round(cx+pitch*.37))].mean()
    support=np.array([strip(left+i*pitch) for i in range(5)])
    if not np.isfinite(support).all() or np.count_nonzero(support>.09)<2:return None
    mark=max(.09,float(np.median(support[support>.09]))*.48)
    red=[strip(w-left-j*pitch)>mark for j in range(4,-1,-1)]
    count=sum(red)
    return int(count) if all(red[:count]) else None


class DraftRounds:
    def __init__(self,catalog,rec):
        names=draft_names(k for k,row in catalog.units.items() if row.get("role")=="shikigami")
        self.known={cjk(k):k for k in names}
        self.names=Nameplates(rec,self.known.values())
        self.label_by_frame={}
        self.reset(None)

    def reset(self, match_id):
        self.match_id=match_id
        self.history=defaultdict(dict)
        self.ally_preview=None
        self.confirmed={}
        self.last_count=None
        self.pending_count=None
        self.pending_reads=0
        self.row_geometry=None
        self.rollback=DraftRollback()

    def with_labels(self,labels,hz):
        self.label_by_frame={}
        for row in labels:
            stamp=row.get("time_s")
            if row.get("method")!="localized_vertical_ocr" or row.get("type")!="draft_name" or stamp is None or row.get("end_s",stamp)>stamp:
                continue
            side={"left":"ally","right":"enemy"}.get(row.get("side"))
            if side and row.get("name") in self.known.values():
                self.label_by_frame[round(stamp*hz)/hz,side]=row["name"]

    def read_frame(self,frame):
        return {("ally" if side=="left" else "enemy"):hit for side,hit in self.names.read_frame(frame).items()}

    def measure(self, frame, geometry):
        if geometry is not None:
            self.row_geometry=geometry
            return geometry["count"]
        count=retained_count(frame,self.row_geometry)
        return confirmed_cards(frame) if count is None else count

    def step(self,tracker,time,frame,scene,native_frame=None,*,count=_UNREAD):
        if self.match_id!=tracker.match_id:
            self.reset(tracker.match_id)
        if count is _UNREAD:
            count=self.measure(frame,card_row(frame))
        if self.rollback.observe(time,frame,count if scene in ("draft","other") else None):
            pending=self.rollback.opening
            tracker.reset_match("draft")
            self.reset(tracker.match_id)
            # These belong to the new game; retaining the zero-card previews
            # lets its first reveal lock in even if the reset lands on card one.
            result=[]
            for stamp,image,reading in pending:
                result=self._advance(tracker,stamp,image,"draft",reading,native_frame)
            return result
        return self._advance(tracker,time,frame,scene,count,native_frame)

    def _advance(self,tracker,time,frame,scene,count,native_frame):
        if scene!="draft" and not self.history and not self.ally_preview:
            return []
        if count is None:
            if scene!="draft" or self.last_count is None:return []
            count=self.last_count
        else:
            if self.last_count is not None and count<self.last_count:
                return []
            if count==self.pending_count:self.pending_reads+=1
            else:self.pending_count,self.pending_reads=count,1
            if count!=self.last_count and self.pending_reads<2 and not (self.last_count is None and count==0):
                return []
            self.last_count=count
        result=[]
        if count:
            prev=self.history.get(count-1,{})
            # A late friendly choice can supersede an earlier hover even if the
            # opposing plaque is unreadable. Wait for a real card-row advance.
            if self.ally_preview and (count,"ally") not in self.confirmed:
                ordinal,name,reads,last=self.ally_preview
                paired=prev.get("ally")
                if (ordinal==count-1 and reads>=2 and 0<=time-last<=1.6
                        and (not paired or last>paired[-1][0]) and tracker.lock_pick("ally",count,name)):
                    self.confirmed[count,"ally"]=name
            for side,items in prev.items():
                key=(count,side)
                # An adjacent full-card transition confirms the last visible selection.
                recent=[name for ts,name in items if time-ts<=10]
                if key in self.confirmed or not recent:
                    continue
                name=recent[-1]
                if recent.count(name)<2:
                    continue
                if tracker.lock_pick(side,count,name):
                    self.confirmed[key]=name
        if count>=5 or scene not in ("draft","other"):
            return []
        # A right nameplate is shown when the opponent's current pick is revealed.
        # Left previews can change freely until that point.
        hits=self.read_frame(frame)
        names={side:self.label_by_frame.get((time,side)) or hits.get(side,{}).get("name") for side in ("enemy","ally")}
        ally=names["ally"]
        previous=self.ally_preview
        if ally:
            consecutive=previous and previous[:2]==(count,ally) and 0<time-previous[3]<=.8
            self.ally_preview=(count,ally,previous[2]+1 if consecutive else 1,time)
        else:
            self.ally_preview=None
        if not names["enemy"]:
            return []
        if native_frame is not None and not names["ally"]:
            # JPEG compression can erase rare strokes. Read the original frame
            # at this same instant and require its revealed opposing card to
            # agree. The second independent timestamp is still required above.
            original=native_frame(time)
            if original is not None:
                native=self.read_frame(original)
                if native.get("enemy",{}).get("name")==names["enemy"] and confirmed_cards(original) in (None,count):
                    names["ally"]=native.get("ally",{}).get("name")
        for side,name in names.items():
            if name:
                items=self.history[count].setdefault(side,[])
                items.append((time,name))
                result.append((side,name))
        return result
