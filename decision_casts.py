"""Read uniquely owned overhead titles between manual turns, in presentation order."""
from math import dist

import cv2 as cv
import numpy as np

from decision_evidence import title_owners
from replay_titles import plaques
from replay_vision import captions, cjk, upscale


class FieldTitles:
    def __init__(self, catalog, recognizer):
        owners = title_owners(catalog)
        self.unique = {
            cjk(skill["name"]): (unit, skill["kind"])
            for unit, skills in catalog.skills.items()
            for skill in skills if owners[cjk(skill["name"])] == {unit}
        }
        self.recognizer = recognizer
        self.roles={unit:row.get("role") for unit,row in catalog.units.items()}
        self.cache = {}
        self.match_id = None

    def observe(self, tracker, t, frame, previous_frame=None):
        if self.match_id != tracker.match_id:
            self.cache.clear()
            self.match_id = tracker.match_id
        boxes = []
        for x, y, right, bottom in plaques(frame) + captions(frame):
            if not (15 <= right-x <= 165 and 6 <= bottom-y <= 32):
                continue
            center = (round((x+right)/2), round((y+bottom)/2))
            boxes.append((center, frame[y:bottom, x:right]))
        pending = []
        visible = []
        for center, crop in boxes:
            if not crop.size:
                continue
            thumb = cv.resize(crop, (24, 8), interpolation=cv.INTER_AREA)
            key = (round(center[0]/5), round(center[1]/5), crop.shape[1]//5)
            last = self.cache.get(key)
            if last and t-last[0] < 1.1 and cv.absdiff(thumb,last[1]).mean()<5:
                if last[2]:
                    visible.append((center, last[2]))
                continue
            pending.append((key, center, thumb, upscale(crop)))
        if pending:
            texts, _ = self.recognizer([p[3] for p in pending])
            for (key, center, thumb, _), (raw, score) in zip(pending, texts):
                text = cjk(raw)
                hit = None
                threshold=.96 if len(text)==2 else .86
                if len(text)>=3 and text in self.unique and self.roles.get(self.unique[text][0])=="onmyoji":
                    threshold=.78
                if text in self.unique and score >= threshold:
                    owner, kind = self.unique[text]
                    hit = (owner, kind, float(score),text)
                    visible.append((center, hit))
                self.cache[key] = (t, thumb, hit)
        # Several overlapping plaque proposals may contain the same letters.
        sent = []
        for center, hit in sorted(visible, key=lambda item: -item[1][2]):
            owner, kind, score, text = hit
            if any(o == owner and dist(center, xy)<20 for o, xy in sent):
                continue
            sent.append((owner, center))
            if previous_frame and self.roles.get(owner)=="onmyoji" and kind not in ("被动","passive"):
                # Read an independent native frame from *before* this sample.
                # This does not move the time at which the tracker learns the name.
                for gap in (.30,.15):
                    earlier=previous_frame(t-gap)
                    if earlier is None:
                        continue
                    near=[]
                    for x,y,right,bottom in plaques(earlier)+captions(earlier):
                        mid=(round((x+right)/2),round((y+bottom)/2))
                        if dist(mid,center)<=24 and right>x and bottom>y:
                            near.append((mid,upscale(earlier[y:bottom,x:right])))
                    if near:
                        words,_=self.recognizer([patch for _,patch in near])
                        hits=[(float(p),mid) for (raw,p),(mid,_) in zip(words,near) if cjk(raw)==text and p>=.78]
                        if hits:
                            confidence,mid=max(hits)
                            tracker.observe_caption(owner,mid,t-gap,earlier,kind=kind,score=confidence)
                            break
            tracker.observe_caption(owner, center, t, frame, kind=kind, score=score)
        if len(self.cache) > 350:
            self.cache = {k:v for k,v in self.cache.items() if t-v[0] < 2}

