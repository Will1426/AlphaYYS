"""Freeze recognition inputs and make five serial, offline predictions without opening the annotation ledger for scoring."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

from catalog import ROOT
from replay_analyze import atomic_text
from soul_review import LEDGER,sources


CASES={
    "tykki":("results/live-manual/inputs/A/clip.mp4","results/seat-next/dev/A/decisions.json"),
    "main":(".cache/media/BV19w6eBnEMx.mp4","results/seat-next/legacy-regression/main/decisions.json"),
    "hen":(".cache/creator-eval/development/development-game.mp4","results/seat-next/legacy-regression/hen/decisions.json"),
    "kao":("results/modern-balance/inputs/A/clip.mp4","results/live-manual/verified-regression/A/decisions.json"),
    "control":("results/live-manual/inputs/B/clip.mp4","results/seat-next/dev/B/decisions.json")}
OUTPUTS=("decisions.json","attention.json","training.jsonl")


def digest(path):
    with Path(path).open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def save(path,data):
    atomic_text(path,json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True))


def freeze(scan_dir):
    policies=sources();cases={}
    for clip,(video,cache) in CASES.items():
        sha=digest(ROOT/video);usage=policies[sha]["usage"]
        if (clip=="control")!=(usage=="calibration_only"):raise ValueError("split differs from the frozen five sources")
        old=json.loads((ROOT/"results/cast-review"/clip/"decisions.json").read_bytes())
        if old["sha256"]!=sha or digest(ROOT/cache)!=old["manual_observation_cache"]["sha256"]:
            raise ValueError("video/manual sensor cache mismatch: "+clip)
        entry={"video_sha256":sha,"usage":usage,"panel_sensor_sha256":digest(ROOT/cache)}
        if scan_dir and usage=="development":
            entry["visual_scan_sha256"]=digest(scan_dir/(clip+".json.gz"))
        cases[clip]=entry
    allowed=[k for k,v in policies.items() if v["usage"]=="development"]
    marks=",".join("?" for _ in allowed)
    with closing(sqlite3.connect(LEDGER.resolve().as_uri()+"?mode=ro",uri=True)) as cx:
        crop_rows=[(q,video,kind,label,hashlib.sha256(blob).hexdigest()) for q,video,kind,label,blob in cx.execute(
            f"""SELECT c.qid,c.video_sha,c.kind,c.label,c.png FROM crops c JOIN answers a
            ON c.qid=a.qid AND c.video_sha=a.video_sha WHERE a.kind='value' AND a.usage='development'
            AND c.kind IN ('portrait','soul_icon') AND c.video_sha IN ({marks}) ORDER BY c.qid""",allowed)]
    for entry in cases.values():
        entry["prototypes"]={kind:sum(row[1]!=entry["video_sha256"] and row[2]==kind for row in crop_rows)
                             for kind in ("portrait","soul_icon")}
    code=[p for p in ROOT.glob("*.py") if not p.name.startswith(("audit","test_","run_turn_","score_turn_"))]
    assets=[ROOT/"data"/n for n in ("replay-ui.npz","viewport-anchors.npz","soul-inner-art.npz","review-sources.json","decision-catalog-patch.json")]
    return {"cases":cases,"development_crop_inventory":{k:sum(row[2]==k for row in crop_rows) for k in ("portrait","soul_icon")},
            "prototype_digest":hashlib.sha256(json.dumps(crop_rows,ensure_ascii=False).encode()).hexdigest(),
            "recognition_inputs":{p.relative_to(ROOT).as_posix():digest(p) for p in sorted(code+assets) if p.is_file()}}


def run(out,scan_dir):
    out.mkdir(parents=True,exist_ok=True);seal=freeze(scan_dir);manifest=out/"recognition-freeze.json"
    if manifest.exists() and json.loads(manifest.read_bytes())!=seal:raise ValueError("existing freeze differs; use a new output directory")
    save(manifest,seal);receipt={}
    for clip,(video,base) in CASES.items():
        path=out/clip;done=path/"prediction-seal.json"
        if done.exists():
            old=json.loads(done.read_bytes())
            if old["freeze"]!=digest(manifest) or old["outputs"]!={k:digest(path/k) for k in OUTPUTS}:
                raise ValueError("partial prediction receipt differs: "+clip)
        else:
            args=[sys.executable,"-B","-X","utf8",str(ROOT/"attention_pipeline.py"),str(ROOT/video),str(ROOT/base),str(path)]
            if "visual_scan_sha256" in seal["cases"][clip]:args+=["--development-scan",str(scan_dir/(clip+".json.gz"))]
            print("START",clip,flush=True)
            subprocess.run(args,cwd=ROOT,check=True)
            save(done,{"freeze":digest(manifest),"outputs":{k:digest(path/k) for k in OUTPUTS}})
            print("FINISHED",clip,flush=True)
        if list(path.glob("ask-me*")):raise ValueError("review queue in offline output")
        receipt[clip]=json.loads(done.read_bytes())["outputs"]
    if freeze(scan_dir)!=seal:raise ValueError("recognition inputs changed during run")
    save(out/"prediction-receipt.json",receipt)


def supplement(out):
    """A sixth blind source covers historical ledger rows outside the five official frozen benchmarks."""
    folder=out/"ledger-supplement"/"ge"
    folder.mkdir(parents=True,exist_ok=True)
    manifest=out/"recognition-freeze.json"
    frozen=json.loads(manifest.read_bytes())
    if any(digest(ROOT/key)!=value for key,value in frozen["recognition_inputs"].items()):
        raise ValueError("Frozen recognizer changed before supplemental blind replay")
    video=ROOT/"results/modern-balance/inputs/B/clip.mp4"
    base=ROOT/"results/live-manual/verified-regression/B/decisions.json"
    old=json.loads((ROOT/"results/scope-review/ge/decisions.json").read_bytes())
    sha=digest(video)
    if (sources()[sha]["usage"]!="calibration_only" or old["sha256"]!=sha or
        old["manual_observation_cache"]["sha256"]!=digest(base)):
        raise ValueError("Supplement recording or manual sensor evidence does not match frozen source")
    source={"video_sha256":sha,"panel_sensor_sha256":digest(base),"usage":"calibration_only",
            "recognition_freeze":digest(manifest),"development_scan":False}
    receipt=folder/"prediction-seal.json"
    if receipt.exists():
        if json.loads(receipt.read_bytes())!={"inputs":source,"outputs":{k:digest(folder/k) for k in OUTPUTS}}:
            raise ValueError("Supplemental receipt mismatch")
        return
    save(folder/"input-freeze.json",source)
    print("START separate ledger supplement ge",flush=True)
    subprocess.run([sys.executable,"-B","-X","utf8",str(ROOT/"attention_pipeline.py"),str(video),str(base),str(folder)],
                   cwd=ROOT,check=True)
    if list(folder.glob("ask-me*")):raise ValueError("Unexpected manual queue in supplemental results")
    save(receipt,{"inputs":source,"outputs":{k:digest(folder/k) for k in OUTPUTS}})
    print("FINISHED separate ledger supplement ge",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--development-scan-dir",type=Path)
    args=parser.parse_args()
    run(args.output.resolve(),args.development_scan_dir)
