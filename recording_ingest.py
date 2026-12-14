"""Incrementally learn from complete local MP4 recordings through the existing GPU replay reader."""
import argparse
from contextlib import closing, contextmanager
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from time import time

from match_learner import MEMORY, ROOT, MatchMemory, check_admission, read_json, replay_records
from replay_scope import check_source
from replay_version import video_dates

SETTINGS = ROOT / "private/local_settings.json"

def recording_directory(folder=None, settings=SETTINGS):
    if folder is None and Path(settings).is_file():
        folder = read_json(settings).get("recording_directory")
    if not folder:
        raise ValueError("请提供录屏目录，或在本地 local_settings.json 中设置 recording_directory")
    directory = Path(folder).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError("录屏目录不存在")
    return directory

def decodable(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or count < 1 or not cap.read()[0]:
            return False
        if count == 1:
            return True
        return cap.set(cv2.CAP_PROP_POS_FRAMES,count-1) and cap.read()[0]
    finally:
        cap.release()

def extract_recording(path, dest):
    env = os.environ.copy()
    env.update(PYTHONIOENCODING="utf-8", ONMYOJI_OCR_BACKEND="dml")
    run = subprocess.run([sys.executable,"-B",str(ROOT/"run_replay.py"),"--video",str(path),
                          "--extract-learning","--out",str(dest)],env=env,
                         stdout=subprocess.PIPE,encoding="utf-8",errors="replace",check=False)
    if run.returncode:
        raise ValueError(f"GPU 识屏进程结束码 {run.returncode}，本次未登记，可重试")
    return Path(json.loads(run.stdout.strip().splitlines()[-1])["result"])

@contextmanager
def scanner_lock(memory):
    # A process-scoped SQLite lock survives neither process death nor host restart.
    # MatchMemory remains available to concurrent live writers during GPU extraction.
    key = sha256(os.path.normcase(str(memory.path.resolve())).encode()).hexdigest()
    with closing(sqlite3.connect(Path(tempfile.gettempdir())/("duel-scanner-"+key+".sqlite"),timeout=0)) as db:
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower():raise
            yield False
            return
        try:
            yield True
        finally:
            db.rollback()

def scan_recordings(folder=None, *, memory=MEMORY, settings=SETTINGS, extract=extract_recording,
                    probe=decodable, annotations=None, quiet_seconds=6., now=time, progress=None):
    directory = recording_directory(folder,settings)
    memory = memory if isinstance(memory,MatchMemory) else MatchMemory(memory)
    if quiet_seconds < 0:raise ValueError("静置时间不能为负")
    annotations = annotations or ROOT/"private/human_annotations.sqlite"
    report = dict(added_videos=0,matches_found=0,already_ingested=0,pending=0,busy=False,errors=[])
    with scanner_lock(memory) as owned:
        if not owned:
            report["busy"]=True
            return report
        files=sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower()==".mp4")
        for index,path in enumerate(files,1):
            try:
                initial=path.stat()
                if not initial.st_size or now()-initial.st_mtime < quiet_seconds:
                    report["pending"]+=1
                    continue
                with path.open("rb") as stream:
                    digest=file_digest(stream,"sha256").hexdigest()
                if memory.processed(digest):
                    report["already_ingested"]+=1
                    continue
                dates=video_dates(path,personal_mtime=True)
                check_source(dates,video=path)
                sidecar=path.with_suffix(".json")
                meta=read_json(sidecar) if sidecar.is_file() else {}
                check_admission(digest,(meta.get("usage"),meta.get("split"),meta.get("dataset_scope")),annotations)
                sig=(initial.st_size,initial.st_mtime_ns)
                def unchanged():
                    current=path.stat()
                    return (current.st_size,current.st_mtime_ns)==sig
                if not unchanged() or not probe(path) or not unchanged():
                    report["pending"]+=1
                    continue
                if progress:
                    progress(f"识别录像 {index}/{len(files)} · {path.name}")
                with tempfile.TemporaryDirectory(prefix="duel-recording-",dir=os.environ.get("ONMYOJI_LEARNING_TEMP")) as tmp:
                    extracted=Path(extract(path,Path(tmp)))
                    decisions=extracted/"decisions.json" if extracted.is_dir() else extracted
                    raw=read_json(decisions)
                    if raw.get("sha256")!=digest or not isinstance(raw.get("matches"),list):
                        raise ValueError("录像摘要缺有效分局清单或来源指纹不匹配")
                    check_admission(digest,(raw.get("usage"),raw.get("split"),(raw.get("version") or {}).get("dataset_scope")),annotations)
                    records=list(replay_records(decisions,personal=not dates.get("source_bvid"),annotations=annotations,
                                                played=dates["effective_utc"])) if raw["matches"] else []
                if not unchanged():
                    report["pending"]+=1
                    continue
                if memory.store_video(digest,path,initial,records):
                    report["added_videos"]+=1
                    report["matches_found"]+=len(records)
                    if progress:
                        progress(f"已归档 {path.name} · {len(records)} 局")
            except (OSError,ValueError,KeyError,sqlite3.Error,RuntimeError) as exc:
                report["errors"].append({"file":path.name,"error":str(exc)})
    return report

def main():
    parser=argparse.ArgumentParser(description="增量学习已录完的本机 MP4")
    parser.add_argument("folder",nargs="?",type=Path)
    parser.add_argument("--memory",default=MEMORY,type=Path)
    args=parser.parse_args()
    report=scan_recordings(args.folder,memory=args.memory)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 1 if report["errors"] else 0

if __name__=="__main__":
    sys.exit(main())
