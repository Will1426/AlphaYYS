"""Post-prediction scoring on frozen references. The recognizer never imports this module."""
import hashlib
import json
import sqlite3
import tempfile
from collections import Counter,defaultdict
from contextlib import closing
from pathlib import Path

from replay_gpu import limit_cpu
if __name__=="__main__":limit_cpu()
import cv2 as cv
from ask_me_data import ReviewDesk, encode, fingerprint
from attention_audit import score
from attention_evidence import ask_queue
from attention_pipeline import accepted_casts, complete_skill_questions, write_output
from decision_catalog import DecisionCatalog
from replay_version import replay_database
from replay_analyze import atomic_text
from soul_review import ROOT, sources

OUT=ROOT/"results/cast-review"
OLD=ROOT/"results/scope-review"
CLIPS=("tykki","main","hen","kao","control")
REF={"tykki":"results/live-manual/A/reference.json","main":"results/live-manual/verified-regression/main/reference-with-scope.json",
     "kao":"results/modern-balance/A/reference.json","control":"results/live-manual/B/reference.json"}
def read(path):return json.loads(path.read_bytes())
def lines(path):return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
def save(path,obj):atomic_text(path,json.dumps(obj,ensure_ascii=False,indent=2))
def qid(q):return hashlib.sha256((q["video_sha256"]+fingerprint(q)).encode()).hexdigest()

def freeze():
    combined=[]
    hashes={}
    for clip in CLIPS:
        p=OUT/clip
        report=read(p/"decisions.json");att=read(p/"attention.json")
        att["ask_me"]=lines(p/"ask-me.jsonl")
        video=ROOT/sources()[report["sha256"]]["video"]
        version=report["version"]
        accepted_casts(report,att)
        with replay_database(video,version.get("recorded_at"),version.get("pubdate")) as (db,binding):
            if version.get("visual_catalog_sha")!=binding.get("visual_catalog_sha"):raise ValueError("Review catalog mismatch")
            complete_skill_questions(report,att,DecisionCatalog(db))
        write_output(p,report,att,video)
        for name in ("decisions.json","attention.json","ask-me.jsonl","training.jsonl"):
            hashes[clip+"/"+name]=hashlib.sha256((p/name).read_bytes()).hexdigest()
        for row in att["ask_me"]:
            combined.append(dict(row,clip=clip,video_sha256=report["sha256"],allow_unknown=True))
    save(OUT/"prediction-receipt.json",hashes)
    high=sorted((q for q in combined if q["status"]=="high-confidence"),key=qid)
    low=sorted((q for q in combined if q["status"]=="uncertainty"),key=qid)
    # Keep the per-source audit queues complete and balance only the new review batch.
    if high and low:
        n=min(len(high),max(1,round(len(low)/4)))
        high=high[:n];low=low[:4*n]
    batch=[]
    for i in range(max(len(high),(len(low)+3)//4)):
        batch.extend(dict(q,calibration_probe=False) for q in low[4*i:4*i+4])
        if i<len(high):batch.append(dict(high[i],calibration_probe=True))
    atomic_text(OUT/"ask-me-calibration.jsonl","".join(encode(q)+"\n" for q in batch))
    return len(low),len(high)

def reference(clip,supplement=False):
    if clip=="hen":
        audit=read(ROOT/"results/seat-next/legacy-regression/hen/decision-audit.json")
        return dict(video_sha256=audit["video_sha256"],windows_s=audit["windows_s"],actions=[r["reference"] for r in audit["rows"]])
    truth=read(ROOT/REF[clip])
    if supplement and clip=="main":
        for note in read(ROOT/"results/visual-fusion/supplemental-review.json")["entries"]:
            row=next(r for r in truth["actions"] if abs(r["time_s"]-note["seconds"])<.1)
            row.update(actor=note["actor"],skill=note["skill"],target_scope=note["target"]["scope"])
    return truth

def matched_turn(q,turns,previous):
    peak=q["keyframes"]["highlight"]
    old=previous.get(q.get("turn_id"))
    active=[t for t in turns if t["phase"]=="cast" and t["turn_id"].split("/")[0]==str(q["match_id"])
            and t["start_frame"]<=peak<t["end_frame"]]
    if len(active)!=1 or not old:return None
    t=active[0]
    if not old["start_frame"]<=t["release_frame"]<old["end_frame"]:return None
    return t

def human_export(reports,old_bank,src):
    # Transfer only trusted developmental answers whose original question and new cast overlap.
    internal=[]
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp)
        empty=temp/"empty.jsonl";empty.write_text("",encoding="utf8")
        desk=ReviewDesk(empty,root=ROOT,ledger=temp/"ledger.sqlite")
        uri=(ROOT/"private/human_annotations.sqlite").resolve().as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as archive, closing(desk.connect()) as cx, cx:
            archive.row_factory=sqlite3.Row
            for clip,(report,att,old) in reports.items():
                sha=report["sha256"]
                if src[sha]["usage"]!="development":continue
                registered={qid(dict(q,clip=clip,video_sha256=sha)):q for q in lines(OLD/clip/"ask-me.jsonl")}
                desk.media[sha]=ROOT/src[sha]["video"];desk.reports[sha]=report
                for e in report["events"]:
                    k=(e.get("attention_proof") or {}).get("clock",{}).get("turn_id")
                    if k:desk.events[sha,str(e["match"]["match_id"]),k]=e
                keys=set()
                rows=archive.execute("SELECT * FROM answers WHERE video_sha=? AND usage='development'",(sha,)).fetchall()
                for row in rows:
                    q=old_bank.get(row["qid"])
                    if not q or row["qid"] not in registered or q["video_sha256"]!=sha:continue
                    t=matched_turn(q,att["turns"],old)
                    if not t:continue
                    d=dict(row);evidence=json.loads(d["evidence"]);d["turn_id"]=t["turn_id"]
                    if evidence.get("reviewed_until_frame",t["start_frame"])>=t["end_frame"] or evidence.get("reviewed_from_frame",t["start_frame"])<t["start_frame"]:
                        evidence["review_crosses_clock"]=True
                    d["evidence"]=encode(evidence)
                    cx.execute("INSERT INTO answers("+",".join(d)+") VALUES("+",".join("?" for _ in d)+")",tuple(d.values()))
                    for table in ("review_observations","review_classifications"):
                        for saved in archive.execute(f"SELECT * FROM {table} WHERE qid=?",(row["qid"],)):
                            fields=saved.keys()
                            cx.execute(f"INSERT INTO {table}("+",".join(fields)+") VALUES("+",".join("?" for _ in fields)+")",tuple(saved))
                    keys.add((q["match_id"],t["turn_id"]))
                for mid,turn in keys:
                    desk._update_action(cx,dict(video_sha256=sha,match_id=mid,turn_id=turn))
            internal=[json.loads(r[0]) for r in cx.execute("select record from human_actions order by video_sha,match_id,turn_id")]
    atomic_text(ROOT/"private/cast-review-human-actions.jsonl","".join(encode(r)+"\n" for r in internal))
    return internal

def confidence(q,turn):
    if not turn:return None
    field=q["field_type"]
    rows=[r for r in turn["fields"] if r["field_type"]==field and r["status"]=="high-confidence" and r["candidates"]]
    names={r["candidates"][0]["value"] for r in rows}
    return next(iter(names)) if len(names)==1 else None

def analyze():
    cv.setNumThreads(1)
    batch=freeze()
    src=sources()
    old_q=lines(OLD/"ask-me-calibration.jsonl")
    bank={qid(q):q for q in old_q}
    boards={};cases={}
    for clip in CLIPS:
        p=OUT/clip
        report,att=read(p/"decisions.json"),read(p/"attention.json")
        old={t["turn_id"]:t for t in read(OLD/clip/"attention.json")["turns"]}
        boards[clip]=report,att,old
        training,qs=lines(p/"training.jsonl"),lines(p/"ask-me.jsonl")
        s=score(report,att,reference(clip),training,qs)
        s["tier_a_supplemented"]=score(report,att,reference(clip,True),training,qs)["tier_a"]
        s["rail_scan"]=att.get("rail_equipment_scan")
        s["phases"]=dict(Counter(t["phase"] for t in att["turns"]))
        s["controls"]=dict(Counter(t["control_mode"] for t in att["turns"] if t["phase"]=="cast"))
        s["equipment"]=dict(Counter((eq.get("set") or "未命名圆标")+" / "+eq["status"] for t in att["turns"] if (eq:=t["proof"].get("equipment"))))
        s["hybrid"]=[dict(time=e["time_s"],skill=e["skill"],primary=(e.get("command_target") or {}).get("unit"),area=e["effect_scope"])
                     for e in report["events"] if e.get("target_scope") in ("ally","enemy") and e.get("effect_scope") in ("all_allies","all_enemies")]
        s["impact"]=sum(t.get("impact_frame") is not None and t["phase"]=="cast" for t in att["turns"])
        s["settled"]=sum(t.get("settlement_frame") is not None and t["phase"]=="cast" for t in att["turns"])
        s["cam_pan_turns"]=sum(any(m["kind"]=="camera_pan" for m in t["proof"].get("scene_motion",())) for t in att["turns"])
        cases[clip]=s
    human=human_export(boards,bank,src)
    for clip,(report,att,_) in boards.items():
        published={e["attention_proof"]["clock"]["turn_id"]:e for e in report["events"] if e.get("attention_proof",{}).get("clock",{}).get("turn_id")}
        records=[]
        for r in human:
            if r["video_sha256"]!=report["sha256"]:continue
            source=published[r["turn_clock"]["turn_id"]]
            records.append(dict(r,time_s=source["time_s"],match_id=source["match"]["match_id"]))
        cases[clip]["human_a"]=score(report,att,reference(clip,True),records,[])["tier_a"]
    buckets=defaultdict(Counter)
    probes=defaultdict(Counter)
    details=[]
    group_pairs=[]
    with closing(sqlite3.connect((ROOT/"private/human_annotations.sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as cx:
        cx.row_factory=sqlite3.Row
        for row in cx.execute("""SELECT a.qid,a.kind,a.value,c.category,c.reason,o.note FROM answers a
                              LEFT JOIN review_classifications c USING(qid) LEFT JOIN review_observations o USING(qid)"""):
            q=bank.get(row["qid"])
            if not q or q["clip"] not in boards:continue
            clip=q["clip"];report,att,old=boards[clip];lo,hi=q["keyframes"]["before"],q["keyframes"]["settlement"]
            match=[t for t in att["turns"] if t["turn_id"].split("/")[0]==str(q["match_id"])]
            flags=set()
            if row["kind"]=="false_positive":
                words=(row["reason"] or "")+(row["note"] or "")
                if row["category"]=="尚未出招":flags.add("尚未出招")
                if "退出" in words or "逃跑" in words or clip=="tykki" and q["keyframes"]["highlight"]==8270:flags.add("退出弹窗")
                if "自动" in words or "auto" in words:flags.add("自动栏切换")
            new=matched_turn(q,match,old)
            for flag in flags:
                buckets[flag]["reviewed"]+=1
                suppressed=not any(t["phase"]=="cast" and lo<=t["release_frame"]<=hi for t in match)
                buckets[flag]["removed"]+=int(suppressed)
            if flags:
                buckets["三类去重"]["reviewed"]+=1
                buckets["三类去重"]["removed"]+=int(suppressed)
            if q["field_type"]!="目标" or row["kind"] not in ("value","false_positive"):continue
            label=confidence(q,new)
            if row["kind"]=="false_positive" and new and not lo<=new["release_frame"]<=hi:label=None
            correct=bool(label and row["kind"]=="value" and label==row["value"])
            p=probes["所有可判目标题"];p["total"]+=1;p["emitted"]+=bool(label);p["correct"]+=correct
            if q.get("calibration_probe"):
                p=probes["原高置信目标题"];p["total"]+=1;p["emitted"]+=bool(label);p["correct"]+=correct
                p["baseline_correct"]+=bool(q["candidates"] and q["candidates"][0]["value"]==row["value"] and row["kind"]=="value")
                details.append(dict(clip=clip,before=lo,highlight=q["keyframes"]["highlight"],new=label,reviewed=row["value"],kind=row["kind"]))
                old_scope=(q["candidates"] or [{}])[0].get("value")
                if (old_scope in {"all_enemies","all_allies"} and row["kind"]=="value" and
                        row["value"] not in {"all_enemies","all_allies","self","field","none"}):
                    old_turn=old.get(q.get("turn_id"),{})
                    group_pairs.append(dict(clip=clip,frame=q["keyframes"]["highlight"],old_skill=old_turn.get("skill"),
                                            old_scope=old_scope,human_primary=row["value"],new_primary=label))
        counts=dict(cx.execute("SELECT kind,count(*) FROM answers GROUP BY kind").fetchall())
        archival=cx.execute("SELECT count(*) FROM human_actions").fetchone()[0]
        dev_count=cx.execute("SELECT count(*) FROM crops c JOIN answers a USING(qid) WHERE a.usage='development' AND a.kind='value' AND c.video_sha=a.video_sha AND c.kind='portrait'").fetchone()[0]
        leaks=cx.execute("SELECT count(*) FROM crops c JOIN answers a USING(qid) WHERE a.usage='calibration_only'").fetchone()[0]
    result={"official_clips":list(CLIPS),"cases":cases,"batch":{"low":batch[0],"high":batch[1]},"prior_bank":counts,
            "reviewed_false_positives":buckets,"high_target":probes,"high_target_pairs":details,"old_group_vs_human_primary":group_pairs,
            "prior_human_actions":archival,"human_actions":len(human),"development_portraits":dev_count,"calibration_crops":leaks}
    save(OUT/"metrics.json",result)
    return result

if __name__=="__main__":
    r=analyze()
    print(json.dumps({k:v for k,v in r.items() if k not in {"cases","high_target_pairs"}},ensure_ascii=False))
