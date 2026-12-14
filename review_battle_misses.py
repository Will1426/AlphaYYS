"""Re-read the 19 historical misses, including four seconds of footage on either side."""
import json
import os
from pathlib import Path
import tempfile

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from catalog import ROOT
from replay_analyze import atomic_text, compact, run
from replay_export import export
from replay_finish import finish
from replay_titles import add_plaques
from replay_viewport import read_frame
from replay_vision import screen_state


def overview(frames,out,viewport,ui,times,hz):
    sheet=Image.new("RGB",(4*364,5*234),(23,24,28))
    font_path=Path("C:/Windows/Fonts/msyh.ttc")
    font=ImageFont.truetype(str(font_path),15) if font_path.exists() else ImageFont.load_default()
    pen=ImageDraw.Draw(sheet)
    for n,t in enumerate(times):
        src=read_frame(frames,t*hz,viewport);_,hud=screen_state(src,ui)
        for x,y in hud["turn_portraits"]:
            cv.circle(src,(x,y),14,(214,237,35),2)
        for x,y,w,h,_ in hud["bars"]:
            cv.rectangle(src,(x-1,y-2),(x+w,y+h+2),(45,220,105),2)
        tile=Image.fromarray(cv.cvtColor(cv.resize(src,(360,202)),cv.COLOR_BGR2RGB))
        left,top=(n%4)*364,(n//4)*234
        sheet.paste(tile,(left,top))
        labels={"turn_order":"行动条","orbs":"鬼火","health_bars":"血条"}
        visible="、".join(labels[k] for k,v in hud["visible"].items() if v)
        pen.text((left+4,top+205),f"{t//60:02d}:{t%60:02d}   {visible}",font=font,fill="white")
    sheet.save(out/"hud-review.jpg",quality=88)


def main():
    key="BV1sQ1izVETN"
    f=ROOT/".cache"/(key+"-2hz")
    out=ROOT/"results"/key/"battle-misses"
    benchmark=json.loads((ROOT/"results/cross-replay/benchmark.json").read_text("utf-8"))["scenes"][key]
    meta=json.loads((f/"frames.json").read_text("utf-8"));hz=meta["sample_hz"]
    times=[r["s"] for r in benchmark["rows"] if r["expected"]=="battle" and r["new"]!="battle"]
    ui=dict(np.load(ROOT/"data/replay-ui.npz"));ui.update(np.load(ROOT/"data/viewport-anchors.npz"))
    rows=[]
    for r in benchmark["rows"]:
        scene,hud=screen_state(read_frame(f,r["s"]*hz,benchmark["viewport"]),ui)
        rows.append({"s":r["s"],"expected":r["expected"],"before":r["new"],"now":scene,
                     "visible":hud["visible"] if hud else None})
    out.mkdir(parents=True,exist_ok=True)
    overview(f,out,benchmark["viewport"],ui,times,hz)
    # A compact frame directory avoids two hours of out-of-scope OCR. Black guards
    # isolate each window before restoring every observation to the source timeline.
    with tempfile.TemporaryDirectory(dir=ROOT/".cache") as tmp:
        tmp=Path(tmp);patches=tmp/"frames";patches.mkdir()
        index=[]
        for s in times:
            for j in range((s-4)*hz,(s+4)*hz+1):
                os.link(f/f"{j:06d}.jpg",patches/f"{len(index):06d}.jpg");index.append(j)
            for _ in range(4):
                cv.imwrite(str(patches/f"{len(index):06d}.jpg"),np.zeros((480,852,3),np.uint8));index.append(None)
        atomic_text(patches/"frames.json",json.dumps({**meta,"frames":len(index),"duration_s":len(index)/hz}))
        run(patches,tmp/"run",workers=3)
        add_plaques(patches,tmp/"run",workers=3)
        measured=[{"i":i,"scene":"unreviewed"} for i in range(meta["frames"])]
        for line in (tmp/"run/measurements.jsonl").read_text("utf-8").splitlines():
            r=json.loads(line);i=index[r["i"]]
            if i is not None:
                measured[i]={**r,"i":i}
        labels=[]
        for line in (tmp/"run/labels.jsonl").read_text("utf-8").splitlines():
            e=json.loads(line)
            if e["type"]!="skill":continue
            for k in ("start_s","end_s"):
                e[k]=index[round(e[k]*hz)]/hz
            e["caption_frames"]=[index[i] for i in e["caption_frames"]]
            e["target_candidate"]=None
            labels.append(e)
    atomic_text(out/"measurements.jsonl",compact(measured));atomic_text(out/"labels.jsonl",compact(labels))
    atomic_text(out/"summary.json",json.dumps({"video":{**meta,"viewport":benchmark["viewport"]},
                "scope":"Only the 19 timestamps and their +/-4 s windows were scanned.",
                "nameplate_templates":True,"windows_center_s":times},ensure_ascii=False))
    finish(f,ROOT/".cache/media"/(key+".mp4"),out);export(out)
    actions=[json.loads(l) for l in (out/"labels.jsonl").read_text("utf-8").splitlines()]
    for row in rows:
        s=row["s"]
        if s in times:
            row["surrounding_actions"]=[{k:e.get(k) for k in ("start_s","end_s","name","actor","selected_target")}
                                        for e in actions if s-4<=e["start_s"]<=s+4]
    atomic_text(out/"review.json",json.dumps({"sha256":meta["sha256"],"controls_and_misses":rows},
                                              ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
