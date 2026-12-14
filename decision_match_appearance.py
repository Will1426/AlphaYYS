"""Compare visible bodies to named draft models from the current match only."""
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort


WEIGHTS=Path(__file__).resolve().parent/"data"/"models"/"dinov2-small-quantized.onnx"
MEAN=np.array([.485,.456,.406],np.float32)
STD=np.array([.229,.224,.225],np.float32)


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-8)


class MatchAppearance:
    def __init__(self,weights=WEIGHTS):
        self.model=None
        if weights.is_file():
            opts=ort.SessionOptions()
            opts.inter_op_num_threads=1
            opts.intra_op_num_threads=2
            self.model=ort.InferenceSession(str(weights),opts,providers=["CPUExecutionProvider"])
        self.match=None
        self.refs=defaultdict(list)
        self.last_read=-100.
        self.history=defaultdict(list)

    def reset(self,match):
        if self.match!=match:
            self.match=match
            self.refs.clear()
            self.history.clear()
            self.last_read=-100.

    def encode(self,images):
        rgb=np.float32([cv.resize(c,(224,224))[:,:,::-1] for c in images])/255
        inp=((rgb-MEAN)/STD).transpose(0,3,1,2)
        tokens=self.model.run(None,{"pixel_values":inp})[0]
        pooled=normalize(tokens[:,0])
        grid=tokens[:,1:].reshape(-1,16,16,tokens.shape[-1])
        # Keep object-centred patch tokens. Border tokens mostly encode the stage or HUD.
        patches=normalize(grid[:,3:14:2,4:13:2,:].reshape(len(images),-1,tokens.shape[-1]))
        return list(zip(pooled,patches))

    def draft(self,match,time,frame,side,name):
        self.reset(match)
        if self.model is None:
            return
        refs=self.refs[side,name]
        if len(refs)>=3 or (refs and time-refs[-1][0]<1.4):
            return
        x=255 if side=="ally" else 592
        crop=frame[82:316,x-89:x+90]
        refs.append((time,self.encode([crop])[0]))

    @staticmethod
    def fit(query,ref):
        q,patchq=query
        r,patchr=ref
        paired=patchq@patchr.T
        patch_score=np.mean(np.sort(paired.max(axis=1))[6:])
        return .54*float(q@r)+.46*float(patch_score)

    def field(self,tracker,time,frame):
        self.reset(tracker.match_id)
        if self.model is None or time-self.last_read<2.4 or not self.refs:
            return
        self.last_read=time
        snap=tracker.snapshot()
        ids,images=[],[]
        for s in snap["slots"]:
            if not s.get("xy") or not s.get("hp_anchor_observed") or s.get("status") in {"absent","dead"}:
                continue
            x,y=map(int,s["xy"])
            rect=frame[max(0,y-52):min(480,y+31),max(0,x-35):min(852,x+36)]
            if rect.shape[:2]!=(83,71):
                continue
            ids.append(s)
            images.append(rect)
        if not images:
            return
        vecs=self.encode(images)
        for side,roster in snap["roster"].items():
            candidates=[n for n in roster if self.refs.get((side,n))]
            side_rows=[(s,vec) for s,vec in zip(ids,vecs) if s["side"]==side]
            if len(candidates)<2 or len(side_rows)<2:
                continue
            scores=np.array([[max(self.fit(vec,r) for _,r in self.refs[side,n]) for n in candidates] for _,vec in side_rows])
            for i,(seat,vec) in enumerate(side_rows):
                if seat.get("unit") or seat.get("declared_life")=="defeated":
                    continue
                ranked=np.argsort(scores[i])
                j=int(ranked[-1])
                score=float(scores[i,j])
                advantage=min(score-float(scores[i,ranked[-2]]),score-float(np.delete(scores[:,j],i).max()))
                if score<.57 or advantage<.036:
                    continue
                name=candidates[j]
                candidates_at_seat=self.history[side,seat["slot_id"],seat["generation"]]
                candidates_at_seat.append((time,name,score,advantage))
                candidates_at_seat[:]=[v for v in candidates_at_seat if time-v[0]<30]
                # Status overlays can recolour a model for several consecutive frames.
                # Keep a conflicting appearance vote out of the identity chain. The
                # tracker can still identify this seat from draft geometry or a local cast.
                if len(candidates_at_seat)>=2 and all(v[1]==name for v in candidates_at_seat):
                    tracker.bind_appearance(side,seat["slot_id"],name,score,advantage)

