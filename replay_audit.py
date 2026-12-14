"""Compare the machine output with the separately recorded manual reviews."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3

from catalog import DEFAULT_DB, ROOT
from replay_analyze import atomic_text

from replay_scope import recording_pin

REVIEW_SHA256=recording_pin("audit")

def audit(out,db=DEFAULT_DB):
    bvid="BV1jkeS64Ebk"
    def read(path):
        return json.loads(path.read_text("utf-8"))
    summary=read(out/"summary.json")
    if summary["video"].get("sha256")!=REVIEW_SHA256:
        raise ValueError("The manual review belongs to a different recording")
    load_ref=lambda name:read(ROOT/"samples"/f"{name}-review-{bvid}.json")
    labels=[json.loads(x) for x in (out/"labels.jsonl").read_text("utf-8").splitlines()]
    hz=summary["video"]["sample_hz"]
    predictions={(x["i"]/hz,x["side"]):(x["name"],x["skin"]) for x in
                 map(json.loads,(out/"costume-frames.jsonl").read_text("utf-8").splitlines())}
    review=load_ref("costume")
    hidden={tuple(x) for x in review["unknown"]}
    true={(t,side):(who,skin) for t,side,who,skin in review["positive"]}
    cells=[(t,"cut_in") for t in review["battle"]]+[(t,side) for t in review["draft"] for side in ("left","right")]
    if not set(true)<=set(cells)-hidden:raise ValueError("Invalid visual review")
    per_form=defaultdict(Counter)
    false_labels=[]; misses=[];hit=0
    for key in cells:
        if key in hidden:continue
        expected=true.get(key);actual=predictions.get(key)
        if expected:
            per_form["·".join(expected)]["visible"]+=1
            if actual==expected:
                per_form["·".join(expected)]["correct"]+=1
                hit+=1
            else:misses.append({"where":key,"expected":expected,"read":actual})
        if actual and actual!=expected:false_labels.append({"where":key,"expected":expected,"read":actual})
    skin={"sample_frames":len(review["battle"])+len(review["draft"]),"regions":len(cells),
          "ungradable":len(hidden),"graded":len(cells)-len(hidden),"observable_positives":len(true),
          "correct":hit,"missed":misses,"false_labels":false_labels,"per_costume":per_form}
    names={(r["time_s"],r["side"]):r["name"] for r in labels if r["type"]=="draft_name"}
    dref=load_ref("draft")["frames"]
    dn=Counter();name_errors=[]
    for t,left,right in dref:
        for side,expected in (("left",left),("right",right)):
            actual=names.get((t,side));dn["regions"]+=1
            if expected:
                dn["readable"]+=1
                if actual==expected:dn["correct"]+=1
                else:name_errors.append([t,side,expected,actual])
            elif actual:dn["label_without_nameplate"]+=1
    check=load_ref("panel-skill")
    gear_records={r["time_s"]:r for r in labels if r["type"]=="gear"}
    sets=Counter();speeds=Counter();owners=Counter();panel_errors=[]
    for ex in check["gear"]:
        t=ex["t"];r=gear_records.get(t,{})
        if ex["panel"]=="bonus":
            expected=ex["speed"];sets["graded"]+=1;owners["graded"]+=1
            if r.get("four_piece_set")==ex["set"]:sets["correct"]+=1
            if r.get("form")==ex["form"]:owners["correct"]+=1
        else:expected={"base":ex["base"],"bonus":ex["bonus"]}
        speeds["graded"]+=1
        actual=r.get("attributes",{}).get("speed")
        if expected==actual and ex["panel"]==r.get("panel"):speeds["correct"]+=1
        else:panel_errors.append((t,expected,actual))
    skills=[r for r in labels if r["type"]=="skill"]
    test=check["skill_candidates_after_5707"]
    hits=sum(any(r["name"]==name and r["start_s"]<=t<=r["end_s"] for r in skills) for t,name in test)
    result={"recording":bvid,"input_resolution":[summary["video"]["width"],summary["video"]["height"]],
            "sample_hz":hz,"frames":summary["video"]["frames"],"catalog_revision":summary["catalog_revision"],
            "costumes":skin,"draft_names":{**dn,"review_frames":len(dref),"errors":name_errors},
            "gear":{"visible_four_piece_effect":sets,"shown_speed":speeds,"panel_owner":owners,"speed_errors":panel_errors},
            "skill_caption":{"graded_proposals":len(test),"matching_visible_titles":hits,
                            "full_recall":None,"verified_uses_by_player":None},
            "target":{"native_checked_caption_segments":len(skills),"candidate_positions":summary["target_candidates"],
                      "resolved_names":summary["resolved_targets"],"ground_truth_accuracy":None}}
    raw=read(ROOT/"samples"/f"chengbao-{bvid}.json")
    sp=next(x for x in raw["observations"] if x["id"]=="draft-detail")
    with sqlite3.connect(db) as cx:
        hp=cx.execute("SELECT hp FROM character_version WHERE rev=? AND name=?",
                      (summary["catalog_revision"],sp["form"]["name"])).fetchone()[0]
    result["stat_crosscheck"]={"form":sp["form"]["name"],"field":"base_hp","catalog":hp,
                               "observed":sp["panel_points"]["hp"]["base_display"],"time_s":sp["time_s"]}
    atomic_text(out/"audit.json",json.dumps(result,ensure_ascii=False,indent=2))
    return result
