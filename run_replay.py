"""Analyze a Bilibili replay or a local video using a registered game viewport."""
if __name__=="__main__":
    from replay_gpu import default_entry
    default_entry()

import argparse
import hashlib
from datetime import datetime, timezone
import json
import sqlite3
from pathlib import Path
import tempfile
import uuid

from catalog import DEFAULT_DB, ROOT, update
from replay_analyze import atomic_text, compact, run
from replay_audit import REVIEW_SHA256, audit
from replay_export import export
from replay_fetch import fetch
from replay_version import replay_database, add_date_args, video_dates
from replay_scope import check_source
from replay_finish import finish
from replay_titles import add_plaques
from sample_frames import extract
import skin_scan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_date_args(parser)
    parser.add_argument("--compatibility-regression",action="store_true",help="Run the archived Xu diagnostic clip without training exports")
    source=parser.add_mutually_exclusive_group()
    source.add_argument("--video",type=Path,help="A local recording, optionally with a date sidecar")
    source.add_argument("--bvid",default="BV1jkeS64Ebk")
    parser.add_argument("--out",type=Path,help="Parent results directory")
    from replay_gpu import analysis_workers
    parser.add_argument("--workers",type=int,default=analysis_workers(5))
    parser.add_argument("--frames",type=Path,help="Reuse a verified frame cache for this video")
    parser.add_argument("--decisions",action="store_true",help="Also read player decisions and target choices at native frame rate")
    parser.add_argument("--learn",action="store_true",help="归档已确认的对局与行动条观测")
    parser.add_argument("--extract-learning",action="store_true",help="生成受隔离校验的学习摘要，交给增量导入器事务入库")
    parser.add_argument("--personal",action="store_true",help="录像为本账号实战，用于交手胜负校准")
    from match_learner import MEMORY
    parser.add_argument("--memory",type=Path,default=MEMORY)
    opt=parser.parse_args()
    if opt.extract_learning:opt.learn=True
    if opt.learn and opt.video and not opt.video.with_suffix(".json").exists():opt.personal=True
    if opt.personal and not opt.learn:parser.error("--personal 需要 --learn")
    if opt.learn and opt.compatibility_regression:parser.error("兼容回归录像禁止用于学习")
    if opt.learn:
        with tempfile.TemporaryDirectory(prefix="duel-learn-") as cache:
            return analyze(opt,parser,Path(cache))
    return analyze(opt,parser,ROOT/".cache")


def analyze(opt,parser,cache):
    required=("replay-ui.npz","viewport-anchors.npz","balance-history.json","costumes.npz","costumes.json")
    missing=[name for name in required if not (ROOT/"data"/name).is_file()]
    if missing:
        parser.exit(2,"离线评测缺少本地资源 " + "、".join(missing) +
                    "。可用 live_vision.py --simulate-video 自有录像.mp4 运行可用的识屏路径。\n")
    video=opt.video.resolve() if opt.video else fetch(opt.bvid,cache/"media")
    local_time=bool(opt.video and not opt.compatibility_regression)
    scope=check_source(video_dates(video,opt.recorded_at,opt.pubdate,personal_mtime=local_time), video=video, compatibility=opt.compatibility_regression)
    digest=None
    if opt.learn:
        from match_learner import check_admission
        with video.open("rb") as stream:digest=hashlib.file_digest(stream,"sha256").hexdigest()
        check_admission(digest,(scope,),ROOT/"private/human_annotations.sqlite")
    initialized=False
    if DEFAULT_DB.exists():
        with sqlite3.connect(DEFAULT_DB.resolve().as_uri()+"?mode=ro",uri=True) as cx:
            initialized=bool(cx.execute("SELECT 1 FROM sqlite_master WHERE name='active'").fetchone()
                             and cx.execute("SELECT 1 FROM active").fetchone())
        cx.close()
    if opt.learn and not initialized:parser.exit(2,"请先初始化公开目录。\n")
    if not initialized:update()
    parent=opt.out or ROOT/"results"/video.stem
    parent.mkdir(parents=True,exist_ok=True)
    frames=opt.frames or cache/f"{video.stem}-{video.stat().st_size}-2hz"
    meta=None
    if opt.learn and opt.frames:
        manifest=frames/"frames.json"
        if manifest.is_file():
            saved=json.loads(manifest.read_text("utf-8"))
            if saved.get("sha256")==digest and saved.get("sample_hz")==2 and saved.get("frames")==len(list(frames.glob("*.jpg"))):
                meta=saved
        if meta is None:frames=cache/"frames"
    if meta is None:meta=extract(video,frames,rate=2)
    with tempfile.TemporaryDirectory(dir=parent) as staging, replay_database(video,opt.recorded_at,opt.pubdate,personal_mtime=local_time) as bound:
        bound[1]["dataset_scope"]=scope
        if opt.learn:bound[1]["collect_bans"]=True
        work=Path(staging)/"run"
        run(frames,work,db=bound[0],workers=opt.workers)
        appearances=skin_scan.run(frames,work,workers=opt.workers,db=bound[0])
        atomic_text(work/"costume-events.jsonl",compact(appearances))
        skin_scan.merge_results(work,appearances)
        add_plaques(frames,work,db=bound[0],workers=opt.workers)
        finish(frames,video,work,db=bound[0])
        summary=json.loads((work/"summary.json").read_text("utf-8"))
        summary["video"]["version"]=bound[1]
        atomic_text(work/"summary.json",json.dumps(summary,ensure_ascii=False,indent=2))
        if opt.decisions or opt.learn:
            from replay_decisions import context_files, run_decisions
            baseline=json.loads((work/"summary.json").read_text("utf-8"))["video"]
            labels,scenes=context_files(work)
            run_decisions(video,work,baseline["viewport"],baseline["sample_hz"],
                          labels=labels,scenes=scenes,frame_cache=frames,bound=bound)
        if meta["sha256"]==REVIEW_SHA256:audit(work)
        cues=export(work)
        stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        dest=parent/(stamp+"-"+uuid.uuid4().hex[:6])
        work.rename(dest)
    if opt.learn and not opt.extract_learning:
        from match_learner import MatchMemory, replay_records
        rows=list(replay_records(dest,personal=opt.personal,annotations=ROOT/"private/human_annotations.sqlite"))
        memory=MatchMemory(opt.memory)
        added=sum(memory.store(r) for r in rows)
        print(f"对局归档 {len(rows)} 局，新增 {added} 局。")
    print(json.dumps({"result":str(dest),"frames":meta["frames"],"subtitle_cues":cues},ensure_ascii=False))


if __name__=="__main__":
    main()
