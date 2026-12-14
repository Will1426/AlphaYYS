"""Match documented costume appearances, using only body/portrait pixels."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from appearance_features import AppearanceFeatures
from catalog import ROOT
from decision_catalog import DecisionCatalog, DEFAULT_DB
from draft_nameplates import Nameplates
from replay_analyze import atomic_text, compact, find_events
from replay_viewport import FULL, read_frame


def fit(profile, frames, destination):
    meta=json.loads((frames/"frames.json").read_text("utf-8"))
    if meta["input_name"]!=profile["calibration_video"]+".mp4":
        raise ValueError("Use the calibration source named in the profile")
    gallery={}
    for sample in profile["examples"]:
        src=frames/f"{round(sample['time_s']*meta['sample_hz']):06d}.jpg"
        f=cv.imread(str(src))
        x,y,x2,y2=sample["crop_xyxy"]
        gallery[sample["key"]]=f[y:y2,x:x2].copy()
    np.savez_compressed(destination,**gallery)


def fit_showcases(media, kid_gif, destination):
    profile = json.loads((ROOT / "data/appearance-references.json").read_text("utf-8"))
    gallery = {}
    for e in profile["examples"]:
        source = profile["appearance_sources"][e["source"]]
        if "gif_frame" in e:
            with Image.open(kid_gif) as gif:
                gif.seek(e["gif_frame"])
                frame = cv.cvtColor(np.array(gif.convert("RGB")), cv.COLOR_RGB2BGR)
        else:
            video = cv.VideoCapture(str(media / source["cache"]))
            try:
                video.set(cv.CAP_PROP_POS_MSEC, e["time_s"]*1000)
                ok, frame = video.read()
            finally:
                video.release()
            if not ok:
                raise ValueError(f"Missing showcase frame for {e['key']}")
            frame = cv.resize(frame, (852, 480), interpolation=cv.INTER_AREA)
        x, y, right, bottom = e["crop_xyxy"]
        gallery[e["key"]] = frame[y:bottom, x:right].copy()
    np.savez_compressed(destination, **gallery)


ZONES = {"battle": [("cut_in", (620,85,817,340))],
         "draft": [("left", (145,85,367,324)), ("right", (485,85,720,324))]}


class CostumeMatcher:
    def __init__(self, enhanced=True):
        self.base = defaultdict(list)
        self.extra = defaultdict(list)
        self.enhanced = enhanced
        feature_crops = []
        data = ROOT / "data"
        profile = json.loads((data/"costumes.json").read_text("utf-8"))
        with np.load(data/"costumes.npz") as archive:
            for e in profile["examples"]:
                template = cv.resize(archive[e["key"]], None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
                if enhanced:
                    feature_crops.append((e, archive[e["key"]]))
                self.base[e["scene"]].append((e, template))
                if enhanced and e["scene"] == "draft":
                    # The facing direction and camera zoom can change between sides.
                    for factor, flip in ((1, True), (.84, False), (1.16, False)):
                        image = cv.flip(template, 1) if flip else template
                        patch = cv.resize(image, None, fx=factor, fy=factor, interpolation=cv.INTER_LINEAR)
                        self.extra["draft"].append(({**e, "threshold": max(.80, e["threshold"])}, patch))
        if enhanced:
            refs = json.loads((data/"appearance-references.json").read_text("utf-8"))
            with np.load(data/"showcase-crops.npz") as archive:
                for e in refs["examples"]:
                    source = refs["appearance_sources"][e["source"]]
                    item = {**e, "form": source["form"], "skin": source["skin"]}
                    feature_crops.append((item, archive[e["key"]]))
                    for scale in (.38, .50, .62):
                        patch = cv.resize(archive[e["key"]], None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
                        self.extra[e["scene"]].append((item, patch))
            self.features = AppearanceFeatures(feature_crops)

    @staticmethod
    def _rank(roi, templates, ranked):
        for e, patch in templates:
            score = float(cv.matchTemplate(roi, patch, cv.TM_CCOEFF_NORMED).max())
            pair = (e["form"], e["skin"])
            if pair not in ranked or score > ranked[pair][0]:
                ranked[pair] = score, e

    @staticmethod
    def _winner(ranked, min_margin):
        order = sorted(ranked.items(), key=lambda item: -item[1][0])
        if not order:
            return None
        (name, skin), (score, e) = order[0]
        margin = score - (order[1][1][0] if len(order)>1 else 0)
        if score >= e["threshold"] and margin >= min_margin:
            return {"name": name, "skin": skin, "score": round(score,3),
                    "margin": round(margin,3), "reference": e["key"]}

    def check(self, frame, kind):
        results = []
        for side, (x,y,x2,y2) in ZONES.get(kind, []):
            roi = cv.resize(frame[y:y2,x:x2], None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
            ranked = {}
            self._rank(roi, self.base[kind], ranked)
            winner = self._winner(ranked, .07)
            if not winner and self.enhanced:
                self._rank(roi, self.extra[kind], ranked)
                winner = self._winner(ranked, .085)
                if not winner and kind == "draft":
                    winner = self.features.check(frame[y:y2,x:x2])
            if winner:
                results.append({"scene": kind, "side": side, **winner})
        return results


def adjacent_costume(index, side, hz, load, kind_at, direct_at, nameplates):
    """Bridge a short draft dropout using a readable name and the same visible outfit."""
    if kind_at(index) != "draft":
        return None
    nearby = []
    for direction in (-1,1):
        for distance in range(1,hz+1):
            other = index + direction*distance
            if kind_at(other) != "draft":
                break
            found = direct_at(other, side)
            if found:
                nearby.append((other,found))
                break
    if not nearby or len({(p["name"],p["skin"]) for _,p in nearby}) != 1:
        return None
    frame = load(index)
    identity = nameplates.read(frame,side)
    if not identity or identity["name"] != nearby[0][1]["name"]:
        return None
    left = 199 if side=="left" else 540

    def histogram(img):
        hsv = cv.cvtColor(img[130:289,left:left+119],cv.COLOR_BGR2HSV)
        hist = cv.calcHist([hsv],[0,1],None,[18,8],[0,180,0,256])
        return cv.normalize(hist,None,1,0,cv.NORM_L1)

    current = histogram(frame)
    distances = [(float(cv.compareHist(current,histogram(load(t)),cv.HISTCMP_BHATTACHARYYA)),t,p)
                 for t,p in nearby]
    difference, _, evidence = min(distances, key=lambda v:v[0])
    if difference > (.26 if len(nearby)==2 else .17):
        return None
    return {"scene":"draft","side":side,"name":evidence["name"],"skin":evidence["skin"],
            "method":"adjacent_appearance_and_name","reference":evidence["reference"],
            "score":evidence["score"],"histogram_distance":round(difference,3),
            "evidence_frames":[t for t,_ in nearby]}


def run(frames,out,workers=5,db=DEFAULT_DB):
    known={n for n,v in DecisionCatalog(db).units.items() if v["role"]=="shikigami"}
    matcher = CostumeMatcher()
    measured=[json.loads(line) for line in (out/"measurements.jsonl").read_text("utf-8").splitlines()]
    hz=json.loads((frames/"frames.json").read_text("utf-8"))["sample_hz"]
    summary = json.loads((out/"summary.json").read_text("utf-8"))
    rect = summary["video"].get("viewport", FULL)
    cv.setNumThreads(1)

    def check(row):
        source=read_frame(frames, row["i"], rect)
        return [{"i": row["i"], **item} for item in matcher.check(source, row["scene"]) if item["name"] in known]

    todo=[r for r in measured if r["scene"] in ZONES]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        predictions=[p for batch in pool.map(check,todo) for p in batch]
    direct = {(p["i"],p["side"]):p for p in predictions if p["scene"]=="draft"}
    candidates = {(i+shift,side) for i,side in direct for shift in range(-hz,hz+1)} - direct.keys()
    from functools import lru_cache
    load = lru_cache(maxsize=12)(lambda i:read_frame(frames,i,rect))
    def kind_at(i):
        return measured[i]["scene"] if 0 <= i < len(measured) else None
    names = Nameplates(known=known,db=db)
    for i,side in sorted(candidates):
        added = adjacent_costume(i,side,hz,load,kind_at,lambda t,d:direct.get((t,d)),names)
        if added:
            predictions.append({"i":i,**added})
    predictions.sort(key=lambda p:(p["i"],p["side"]))
    atomic_text(out/"costume-frames.jsonl",compact(predictions))
    groups=defaultdict(list)
    for p in predictions:
        key=(p["scene"],p["side"],p["name"],p["skin"])
        groups[key].append((p["i"]/hz,{"score":p["score"],"reference":p["reference"],
                                       "method":p.get("method","appearance_template")}))
    events=[]
    for (scene,side,name,skin),points in groups.items():
        for span in find_events(points,1/hz+.01):
            span.update(type="costume",scene=scene,side=side,name=name,skin=skin)
            events.append(span)
    return sorted(events,key=lambda x:x["start_s"])


def merge_results(out, events):
    label_path=out/"labels.jsonl"
    labels=[json.loads(line) for line in label_path.read_text("utf-8").splitlines()]
    labels=[x for x in labels if x["type"]!="costume"]+events
    labels.sort(key=lambda x:x.get("time_s",x.get("start_s",0)))
    atomic_text(label_path,compact(labels))
    summary_file=out/"summary.json"
    summary=json.loads(summary_file.read_text("utf-8"))
    summary["labels"]=dict(Counter(x["type"] for x in labels))
    summary["costume_segments"]=dict(Counter(x["name"]+"·"+x["skin"] for x in events))
    atomic_text(summary_file,json.dumps(summary,ensure_ascii=False,indent=2))
