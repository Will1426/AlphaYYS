"""Run one pre-registered anonymous clip with the frozen normal replay pipeline and seal its prediction."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from catalog import ROOT
from replay_scope import check_source
from replay_version import video_dates
from replay_analyze import atomic_text
from validation_freeze import digest, verify

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("freeze",type=Path)
    p.add_argument("protocol",type=Path)
    p.add_argument("case")
    p.add_argument("input_dir",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    model=verify(a.freeze)
    if digest(a.protocol)!=model["protocol_sha256"]:
        raise ValueError("Registered protocol changed")
    registry=json.loads(a.protocol.read_text("utf-8"))["anonymous_inputs"][a.case]
    if model["held_out"][a.case]!={"media_sha256":registry["media_sha256"],"reference_sha256":registry["manual_reference_sha256"]}:
        raise ValueError("Pre-registration doesn't match the frozen split")
    video=a.input_dir/"clip.mp4"
    frames=a.input_dir/"frames-2hz"
    for path,key in ((video,"media_sha256"),(video.with_suffix(".json"),"metadata_sha256"),(frames/"frames.json","frames_manifest_sha256")):
        if digest(path)!=registry[key]:
            raise ValueError("Anonymous input changed: "+str(path))
    if "admission_sha256" in registry:
        screen=a.input_dir/"admission.json"
        if digest(screen)!=registry["admission_sha256"]:
            raise ValueError("Changed formal-server/manual screening")
        record=json.loads(screen.read_text("utf8"))
        if (record.get("media_sha256")!=registry["media_sha256"] or record.get("server")!="CN-live"
                or any(record.get(k) is not True for k in ("manual","draft_to_result","roster_release_check"))):
            raise ValueError("Input failed live, manual or complete-match screening")
    dates = video_dates(video)
    if not dates["pubdate"]:
        raise ValueError("Bilibili holdouts need the verified public publication timestamp")
    check_source(dates)
    a.out.mkdir(parents=True,exist_ok=True)
    receipt=a.out/"prediction-seal.json"
    if receipt.exists():
        raise FileExistsError("Prediction already sealed")
    cmd=[sys.executable,"-X","utf8",str(ROOT/"run_replay.py"),"--video",str(video.resolve()),"--frames",str(frames.resolve()),
         "--out",str(a.out.resolve()),"--decisions","--workers","2"]
    outputs=subprocess.check_output(cmd,text=True,encoding="utf8",cwd=ROOT)
    final=json.loads(outputs.strip().splitlines()[-1])
    run=Path(final["result"])
    verify(a.freeze)
    prediction=run/"decisions.json"
    saved=json.loads(prediction.read_text("utf-8"))
    if saved["sha256"]!=registry["media_sha256"] or len(saved["windows_s"])!=1 or saved["windows_s"][0]!=[0,saved["duration_s"]]:
        raise ValueError("Incomplete or wrong-video prediction")
    result={"case":a.case,"run":str(run),"predictions_sha256":digest(prediction),"training_sha256":digest(run/"training.jsonl"),
            "media_sha256":saved["sha256"],"freeze_sha256":digest(a.freeze),"protocol_sha256":digest(a.protocol)}
    atomic_text(receipt,json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False))

