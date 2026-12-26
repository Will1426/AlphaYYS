import cv2 as cv
import numpy as np
from replay_viewport import map_game_point, normalized, rect_for



class OverlayMap:
    """A fixed sticker stays screen-locked across otherwise different frames of the recording."""
    def __init__(self,frames):
        self.variation=None
        if len(frames)<6:return
        stack=np.stack(frames)
        lo,hi=np.percentile(stack,[12,88],axis=0)
        self.variation=hi-lo

    def coverage(self,box):
        if self.variation is None:return "unknown"
        x,y,r,b=box
        area=self.variation[y:b,x:r]
        if not area.size:return "unknown"
        # A contiguous fixed patch across a fifth of the slot is large enough to hide the badge.
        stable=(area<9).astype(np.uint8)
        shapes=cv.connectedComponentsWithStats(stable)[2][1:]
        if any(c[4]>.17*area.size and min(c[2],c[3])>=6 for c in shapes):return "obscured"
        return "clear" if (area>18).mean()>=.73 else "unknown"

    @classmethod
    def from_video(cls,cap,report,fps):
        count=int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        if count<6:return cls([])
        windows=report.get("windows_s") or [(0,count/fps)]
        times=set()
        for a,b in windows:
            count_in_window=max(6,round(36*(b-a)*fps/count))
            times.update(round(f) for f in np.linspace(max(0,a*fps),min(count-1,b*fps),count_in_window))
        frames=[]
        for n in sorted(times):
            cap.set(cv.CAP_PROP_POS_FRAMES,n)
            ok,img=cap.read()
            if ok:
                image=normalized(img,rect_for(report["viewport"],round(2*n/fps)))
                frames.append(cv.cvtColor(image,cv.COLOR_BGR2GRAY))
        return cls(frames)



class EquipmentHistory:
    def __init__(self):
        self.confirmed = {}
        self.last_observation = {}

    def update(self, key, eq, vector):
        previous, previous_vector = self.last_observation.get(key, ({}, None))
        empty_sets = {"散件", "无生效套装"}
        previous_empty = previous.get("set") in empty_sets
        named = eq.get("status") in {"confirmed", "high-confidence"}
        similar = (vector is not None and previous_vector is not None
                   and float(vector @ previous_vector) >= .89)
        if eq.get("set") == "散件" and previous and previous.get("set") != "散件":
            eq.update(set="无生效套装", basis="previous_circle_now_clear", possible_cause="seal_or_set_removed")
        if not previous:
            origin = "first_observation" if named else "unidentified_circle"
        elif named and eq["set"] == previous.get("set"):
            origin = "unchanged"
        elif not named and similar:
            if previous.get("set") and not previous_empty:
                eq.update(set=previous["set"], status=previous["status"])
                origin = "unchanged"
            else:
                origin = "unchanged_appearance"
        elif named and similar and previous.get("set") is None:
            origin = "resolved_appearance"
        elif previous_empty or eq.get("set") in empty_sets or (named and previous.get("set")):
            origin = "soul_state_change"
        elif previous_vector is not None and vector is not None and float(vector @ previous_vector) < .70:
            origin = "soul_state_change"
        else:
            origin = "unidentified_circle"

        eq["state_origin"] = origin
        if origin == "soul_state_change":
            eq["previous_set"] = previous.get("set")
        self.last_observation[key] = (dict(eq), vector)
        if eq.get("set") and eq.get("status") in {"confirmed", "high-confidence"}:
            self.confirmed[key] = dict(eq)
        else:
            self.confirmed.pop(key, None)
        return origin not in {"unchanged", "unchanged_appearance"}
