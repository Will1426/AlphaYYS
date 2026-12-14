"""Compare both recognition profiles on the saved, human-reviewed video samples."""
from collections import Counter
from functools import lru_cache
import json
import sqlite3

import cv2 as cv
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from catalog import DEFAULT_DB, ROOT
from draft_nameplates import Nameplates
from replay_analyze import atomic_text
from replay_viewport import detect_viewport, normalized, read_frame, rect_for
from replay_vision import name_strips, read_gear, read_name, legacy_scene as scene
from skin_scan import CostumeMatcher, adjacent_costume


def tally(rows, key):
    counts = Counter(total=len(rows), positives=0, hits=0, wrong=0, missed=0, false_positive=0)
    for row in rows:
        truth, guess = row["expected"], row[key]
        if truth is not None:
            counts["positives"] += 1
            if truth == guess:
                counts["hits"] += 1
            elif guess is None:
                counts["missed"] += 1
            else:
                counts["wrong"] += 1
        elif guess is not None:
            counts["false_positive"] += 1
    return dict(counts)


def check_icons(db):
    # Follow the upstream same-artwork comparison on six real draft slots.
    # The SQLite index already stores the RGB values after white-margin trimming.
    with sqlite3.connect(db) as cx:
        items = cx.execute("SELECT rgb16 FROM icon WHERE kind='char'").fetchall()
    def unit(array):
        values = array.astype(np.float32)
        values -= values.mean(axis=1, keepdims=True)
        return values / (np.linalg.norm(values, axis=1, keepdims=True) + 1e-6)
    gallery = unit(np.stack([np.frombuffer(x[0], dtype=np.uint8) for x in items]))
    f = read_frame(ROOT/".cache/frames-2hz", 566)
    rows = []
    for x in (65,113,160,208,256,552):
        patch = cv.cvtColor(f[8:54,x:x+44],cv.COLOR_BGR2RGB)
        query = np.asarray(Image.fromarray(patch).resize((16,16),Image.Resampling.LANCZOS))
        sims = gallery @ unit(query.reshape(1,-1))[0]
        best, second = np.sort(sims)[-2:][::-1]
        rows.append({"x":x, "score":round(float(best),3), "margin":round(float(best-second),3),
                     "accepted":bool(best >= .80 and best-second >= .12)})
    return {"source":"Free-swallow1/dsh-onmyoji-guide/yys_vision.py","bvid":"BV1jkeS64Ebk",
            "time_s":283,"index_size":len(items),"min_score":.80,"min_margin":.12,"rows":rows}


def audit():
    review = json.loads((ROOT/"samples/cross-replay-review.json").read_text("utf-8"))
    result = {"scenes":{}, "metrics":{}, "portrait_probe":check_icons(DEFAULT_DB)}
    base = dict(np.load(ROOT/"data/replay-ui.npz"))
    extended = {**base, **dict(np.load(ROOT/"data/viewport-anchors.npz"))}
    cv.setNumThreads(1)
    matcher = Nameplates()
    costumes = (CostumeMatcher(False), CostumeMatcher(True))
    ocr = RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
    with sqlite3.connect(DEFAULT_DB) as cx:
        names = {r[0] for r in cx.execute("SELECT name FROM shikigami")}
        souls = cx.execute("SELECT name,effect_text FROM soul WHERE effect_pieces=4").fetchall()
    for bvid, examples in review["scenes"].items():
        frames = ROOT/".cache"/(bvid+"-2hz")
        meta = json.loads((frames/"frames.json").read_text("utf-8"))
        hz = meta["sample_hz"]
        viewport = detect_viewport(frames,meta["frames"])

        def pair(sec):
            i = int(sec*hz)
            raw = read_frame(frames,i)
            aligned = normalized(raw,rect_for(viewport,i))
            return ((raw, scene(raw,base)),(aligned,scene(aligned,extended)))

        rows = []
        for sec, truth in examples:
            stages = pair(sec)
            old, new = [kind if kind in ("draft","battle") else "other" for _,kind in stages]
            rows.append({"s":sec,"expected":truth,"old":old,"new":new})
        result["scenes"][bvid] = {"sha256":meta["sha256"],"viewport":viewport,"rows":rows}
        result["metrics"][bvid] = {key: {"correct":sum(r[key]==r["expected"] for r in rows),"total":len(rows),
                                         "by_truth":{z:sum(r["expected"]==z and r[key]==z for r in rows) for z in ("draft","battle","other")}}
                                   for key in ("old","new")}
        if bvid != review["appearance"]["video"]:
            continue

        text_rows = []
        for sec, left, right in review["draft_nameplates"]:
            stages = pair(sec)
            for side,expected in (("left",left),("right",right)):
                row = {"s":sec,"side":side,"expected":expected}
                for key,(img,kind) in zip(("old","new"),stages):
                    name = None
                    if kind == "draft":
                        name=matcher.read(img,side)
                    row[key] = name["name"] if name else None
                text_rows.append(row)
        result["nameplates"] = text_rows
        result["metrics"]["nameplates"] = {k:tally(text_rows,k) for k in ("old","new")}

        appearance = review["appearance"]
        hidden = set(map(tuple,appearance["ungradable"]))
        truth = {(s,side):[name,skin] for s,side,name,skin in appearance["positive"]}
        cells = [(s,side,truth.get((s,side))) for kind,sides in (("draft",("left","right")),("battle",("cut_in",)))
                 for s in appearance[kind] for side in sides if (s,side) not in hidden]
        targeted = [(s,side,[name,skin] if skin else None) for s,side,name,skin in review["appearance_by_nameplate"]["regions"]]
        @lru_cache(maxsize=24)
        def aligned_at(index):
            return read_frame(frames,index,viewport)
        @lru_cache(maxsize=1024)
        def kind_at(index):
            if 0<=index<meta["frames"]:
                return scene(aligned_at(index),extended)
        @lru_cache(maxsize=1024)
        def direct_at_index(index):
            return {v["side"]:v for v in costumes[1].check(aligned_at(index),kind_at(index))}
        for group, regions in (("appearance",cells),("appearance_by_nameplate",targeted)):
            findings = []
            for sec, side, expected in regions:
                row = {"s":sec,"side":side,"expected":expected}
                for key, model, (img,kind) in zip(("old","new"),costumes,pair(sec)):
                    guess = next((v for v in model.check(img,kind) if v["side"]==side),None)
                    if key=="new" and not guess and kind=="draft" and side in ("left","right"):
                        guess = adjacent_costume(int(sec*hz),side,hz,aligned_at,kind_at,
                                                 lambda i,d:direct_at_index(i).get(d),matcher)
                    row[key] = [guess["name"],guess["skin"]] if guess else None
                    if key=="new" and guess:
                        row["reference"] = guess["reference"]
                        row["method"] = guess.get("method","appearance_template")
                findings.append(row)
            result[group] = findings
            result["metrics"][group] = {key:tally(findings,key) for key in ("old","new")}
    gear = review["gear"]
    frames = ROOT/".cache"/(gear["video"]+"-2hz")
    meta = json.loads((frames/"frames.json").read_text("utf-8"))
    viewport = detect_viewport(frames,meta["frames"])
    rows = []
    for sec, panel, speed in gear["samples"]:
        f = read_frame(frames,sec*meta["sample_hz"],viewport)
        read = read_gear(f,"gear",lambda v:ocr.text_rec(v)[0],souls)
        value = read["attributes"].get("speed")
        prediction = [read["panel"],value] if value is not None else None
        rows.append({"s":sec,"expected":[panel,speed],
                     "old":prediction if scene(f,base)=="gear" and read["panel"]=="bonus" else None,
                     "new":prediction if scene(f,extended)=="gear" else None})
    result["gear"] = rows
    result["metrics"]["gear_speed"] = {key:tally(rows,key) for key in ("old","new")}
    out = ROOT/"results/cross-replay"
    atomic_text(out/"benchmark.json",json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result["metrics"],ensure_ascii=False))


if __name__ == "__main__":
    audit()
