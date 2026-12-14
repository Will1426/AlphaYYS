"""Read upright CJK glyphs from dynamically localized vertical draft plaques."""
from collections import defaultdict, OrderedDict
from pathlib import Path
import cv2 as cv
import numpy as np
from draft_plate_geometry import locate
from replay_viewport import read_frame
from decision_catalog import DecisionCatalog, DEFAULT_DB
from replay_vision import cjk
from draft_species import draft_names


def short_read(frame, plate, names):
    """Read a short centered inscription, excluding the rarity at the top and paper tip."""
    x,y,r,b = plate.box
    width, height = r-x,b-y
    if not 3.2 < height/width < 6.5:
        return None
    inset = max(2, round(width*.16))
    top, bottom = y+round(height*.25), y+round(height*.77)
    gray = cv.cvtColor(frame[top:bottom,x+inset:r-inset], cv.COLOR_BGR2GRAY)
    paper, ink = np.percentile(gray, (85,5))
    if paper-ink < 20:
        return None
    occupied = np.flatnonzero((gray < (paper+ink)/2).mean(axis=1)>.13)
    if len(occupied)<4 or occupied[0]==0 or occupied[-1]==len(gray)-1:
        return None
    span = occupied[-1]-occupied[0]+1
    count = round(span / (width*.70))
    if count not in (1,2) or not .48 < span/(width*count) < .90:
        return None
    pitch = width*.69
    center = top+(occupied[0]+occupied[-1]+1)/2
    cropper=type(plate)(plate.side,plate.box,plate.score,pitch,center-pitch*count/2,count)
    variants=cropper.crops(frame)
    # Exact glyph agreement. A short name has too little redundancy for an edit-distance fallback.
    expanded=[]
    for im in variants:
        expanded.extend([im, cv.copyMakeBorder(im, 4,4,8,8,cv.BORDER_REPLICATE)])
    words=names.rec(expanded)[0]
    votes=defaultdict(list)
    for text, score in words:
        word=cjk(text)
        if len(word)==count and word in names.known and score>=.85:
            votes[word].append(float(score))
    if len(votes)!=1:
        return None
    word,scores=next(iter(votes.items()))
    if len(scores)<3:
        return None
    return {"name":names.known[word],"score":round(max(scores),3),"reads":len(scores),
            "method":"localized_vertical_ocr","decoder":"centered_short_inscription"}


class Nameplates:
    def __init__(self, rec=None, known=None, db=DEFAULT_DB):
        self.db=db
        self.rec=rec
        self.known={cjk(n):n for n in known} if known is not None else None
        self.cache=OrderedDict()
        self.last_frame=None
        self.last={}
        self.present=set()

    def _read(self,frame,plate):
        x,y,r,b=plate.box
        patch=frame[y:b,x:r]
        key=(cv.resize(patch,(12,48),interpolation=cv.INTER_AREA)//8).tobytes()
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if self.rec is None:
            from rapidocr_onnxruntime import RapidOCR
            self.engine=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1,rec_batch_num=24)
            self.rec=self.engine.text_rec
        if self.known is None:
            units=DecisionCatalog(self.db,read_only=True).units if Path(self.db).is_file() else {}
            names=draft_names(n for n,unit in units.items() if unit['role']=='shikigami')
            self.known={cjk(n):n for n in names}
        crops=plate.crops(frame)
        probabilities=None
        if hasattr(self.rec,"session") and hasattr(self.rec,"postprocess_op"):
            _,height,width=self.rec.rec_image_shape
            ratio=max(width/height,crops[0].shape[1]/crops[0].shape[0])
            batch=np.stack([self.rec.resize_norm_img(im,ratio) for im in crops])
            probabilities=self.rec.session(batch)[0]
            readings=self.rec.postprocess_op(probabilities)
        else:
            readings=self.rec(crops)
        if isinstance(readings,tuple):readings=readings[0]
        votes=defaultdict(list)
        for raw,confidence in readings:
            name=self.known.get(cjk(raw))
            if name and confidence>=.78 and (len(cjk(raw))>=2 or plate.count<=2):
                votes[name].append(float(confidence))
        ranking=sorted(votes,key=lambda n:sum(votes[n]),reverse=True)
        winner=ranking[0] if ranking else None
        hit=None
        if winner and (len(votes[winner])>=2 or max(votes[winner])>=.94) and (len(ranking)==1 or sum(votes[winner])>1.4*sum(votes[ranking[1]])):
            hit={"name":winner,"score":round(max(votes[winner]),3),"reads":len(votes[winner]),
                 "method":"localized_vertical_ocr"}
        if hit is None and probabilities is not None:
            hit=self._closed_read(probabilities,plate.count,batch.shape[-1],height)
        if hit is None:
            hit=short_read(frame,plate,self)
        self.cache[key]=hit
        if len(self.cache)>256:self.cache.popitem(last=False)
        return hit

    def _closed_read(self,probabilities,count,padded_width,height):
        """Score dictionary names from the actual OCR distribution in each square glyph cell."""
        vocab=self.rec.postprocess_op.dict
        # CTC time bins are proportional to the resized image width, including padding.
        bins=probabilities.shape[1]*height/padded_width
        cell=[]
        for j in range(count):
            a=max(0,round((j+.04)*bins));b=min(probabilities.shape[1],round((j+.96)*bins)+1)
            cell.append(np.median(probabilities[:,a:b,:].max(axis=1),axis=0))
        ranked=[]
        for key,name in self.known.items():
            if len(key)<2 or len(key)>count or count-len(key)>2:continue
            score=-np.inf
            for start in range(min(1,count-len(key))+1):
                probs=[float(cell[start+i][vocab[ch]]) if ch in vocab else .01 for i,ch in enumerate(key)]
                # One low-probability glyph need not mask a distinctive reading of its neighbours.
                # An out-of-vocabulary character receives no positive corroboration.
                if max(probs)<.65 or sum(v>.4 for v in probs)<len(probs)//2:continue
                avg=float(np.mean(np.log(np.maximum(probs,1e-9))))
                score=max(score,avg-.28*(count-len(key)))
            if np.isfinite(score):ranked.append((score,name))
        if not ranked:return None
        ranked.sort(reverse=True)
        best,name=ranked[0]
        gap=best-ranked[1][0] if len(ranked)>1 else float("inf")
        if best<np.log(.075) or gap<np.log(4):return None
        return {"name":name,"score":round(float(1-np.exp(-gap)),3),"method":"localized_vertical_ocr",
                "decoder":"catalog_glyph_likelihood","glyph_geometric_mean":round(float(np.exp(best)),3),
                "reads":len(probabilities)}

    def read_frame(self,frame):
        if self.last_frame is frame:return self.last
        self.last_frame=frame
        self.last={}
        self.present=set()
        for side,choices in locate(frame).items():
            hits=[]
            for plate in choices:
                hit=self._read(frame,plate)
                if hit:hits.append({**hit,"plate_box":list(plate.box)})
            if hits and len({h['name'] for h in hits})==1:
                self.last[side]=max(hits,key=lambda h:h['score']); self.present.add(side)
        return self.last

    def read(self,frame,side):
        if not isinstance(side,str):side='left' if side<frame.shape[1]/2 else 'right'
        return self.read_frame(frame).get(side)


def fill_missing(labels, measured, frames, hz, viewport, db=DEFAULT_DB):
    existing = {(row["time_s"], row["side"]) for row in labels if row["type"]=="draft_name"}
    matcher = Nameplates(db=db)
    for row in measured:
        index = row["i"]
        if row["scene"] != "draft" or index % hz:
            continue
        sec = index/hz
        frame=read_frame(frames,index,viewport)
        for side, result in matcher.read_frame(frame).items():
            if (sec,side) not in existing:
                labels.append({"type":"draft_name", "time_s":sec,"side":side,**result})
