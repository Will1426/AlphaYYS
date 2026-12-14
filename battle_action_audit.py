"""Compare time and position annotations with independent, transcribed video windows."""
import argparse
from collections import Counter
import json
from math import dist
from pathlib import Path

from replay_analyze import atomic_text
from replay_export import ass_time
from replay_viewport import rect_for, FULL
from replay_vision import cjk


def audit(out, reference):
    truth=json.loads(reference.read_text("utf-8"))
    stats=json.loads((out/"summary.json").read_text("utf-8"))
    meta=stats["video"]
    if meta["sha256"]!=truth["video_sha256"]:
        raise ValueError("Manual references belong to a different video")
    hz=meta["sample_hz"];viewport=meta.get("viewport",FULL)
    measured=[json.loads(s) for s in (out/"measurements.jsonl").read_text("utf-8").splitlines()]
    casts=[e for e in map(json.loads,(out/"labels.jsonl").read_text("utf-8").splitlines()) if e["type"]=="skill"]
    scenes=[];counts=Counter()
    for r in truth["scenes"]:
        row=measured[r["i"]]
        manual=r["manual"]=="battle";pred=row["scene"]=="battle"
        counts[{(True,True):"tp",(True,False):"fn",(False,True):"fp",(False,False):"tn"}[manual,pred]]+=1
        scenes.append({"time_s":r["i"]/hz,**r,"prediction":row["scene"]})
    length=truth["window_duration_s"]
    # Include the previous sampling interval at the left boundary. The manual
    # protocol includes a title already visible in the first native frame.
    selected=[i for i,e in enumerate(casts) if any(e["end_s"]+1/hz>=s and e["start_s"]<s+length
                                                for s in truth["window_start_s"])]
    used=set();actions=[]
    for g in truth["actions"]:
        t=g["visible_at_s"]
        possible=[i for i in selected if i not in used and g["title"] and
                  cjk(casts[i].get("name") or "")==cjk(g["title"]) and
                  casts[i]["start_s"]-1.25<=t<=casts[i]["end_s"]+1.25]
        i=min(possible,key=lambda j:abs(casts[j]["start_s"]-t)) if possible else None
        e=casts[i] if i is not None else {}
        if i is not None:used.add(i)
        p=e.get("selected_target") or {}
        raw_xy=None
        if p:
            x,y,w,h=rect_for(viewport,round(p["time_s"]*hz))
            raw_xy=[round(x+w*p["xy"][0]/852),round(y+h*p["xy"][1]/480)]
        correct_position=bool(raw_xy and g["raw_xy"] and p["side"]==g["selected_side"] and dist(raw_xy,g["raw_xy"])<=32)
        actions.append({**g,"matched_title":bool(e),"predicted_time_s":e.get("start_s"),
                        "predicted_actor":e.get("actor"),"predicted_target":p or None,"predicted_raw_xy":raw_xy,
                        "correct_owner":bool(g["owner"] and (e.get("actor") or {}).get("name")==g["owner"]),
                        "correct_position":correct_position})
    result={"video_sha256":meta["sha256"],"window_starts_s":truth["window_start_s"],"window_duration_s":length,
            "scene_confusion":{k:counts[k] for k in ("tp","fn","fp","tn")},"scene_rows":scenes,
            "match_rule":"One-to-one. Exact normalized title, observed time within 1.25 s of its interval; same target colour and within 32 pixels in the original 852x480 video.",
            "visible_title_segments":len(actions),"readable_title_segments":sum(bool(g["title"]) for g in actions),
            "title_hits":len(used),"owner_reference":sum(bool(g["owner"]) for g in actions),
            "owner_hits":sum(g["correct_owner"] for g in actions),"reference_visible_positions":sum(bool(g["raw_xy"]) for g in actions),
            "position_hits":sum(g["correct_position"] for g in actions),"emitted_window_segments":len(selected),
            "unmatched_window_predictions":[{k:casts[i].get(k) for k in ("start_s","end_s","name","actor","selected_target")} for i in selected if i not in used],
            "manual_action_rows":actions}
    if "prediction_spot_check" in truth:
        spots=[]
        for s in truth["prediction_spot_check"]["titles"]:
            e=casts[s["cast_index"]]
            if e["start_s"]!=s["time_s"]:raise ValueError("Spot-check index changed")
            title=s.get("transcribed")
            spots.append({**s,"prediction":e["name"],"correct":cjk(title)==cjk(e["name"]) if title and e["name"] else None})
        result["title_spot_check"]={"rows":spots,"drawn":len(spots),"legible":sum(r["correct"] is not None for r in spots),
                                    "correct":sum(r["correct"] is True for r in spots)}
    if "position_spot_check" in truth:
        result["position_spot_check"]=truth["position_spot_check"]
    if "candidate_review" in truth:
        result["candidate_review_outside_sample"]=truth["candidate_review"]
    atomic_text(out/"battle-action-audit.json",json.dumps(result,ensure_ascii=False,indent=2))
    # Deliver the manual reference as a separate track for easy side-by-side review.
    if (out/"actions.ass").is_file():
        lines=(out/"actions.ass").read_text("utf-8").split("Dialogue:",1)[0].rstrip().splitlines()
        for g in actions:
            t=g["visible_at_s"]
            title=g["title"] or "技能标题局部可见"
            text="人工复核　"+title+("　归属 "+g["owner"] if g["owner"] else "")
            lines.append(f"Dialogue: 0,{ass_time(t)},{ass_time(t+1.5)},Action,,0,0,0,,{text}")
            if g["raw_xy"]:
                x,y=g["raw_xy"]
                line=rf"{{\an5\pos({x},{y})\fs38\bord1\c&H68EBFF&}}◎"
                lines.append(f"Dialogue: 1,{ass_time(t-.37)},{ass_time(t+.08)},Action,,0,0,0,,{line}")
        for g in truth.get("candidate_review",[]):
            t=g["time_s"];x,y=g["raw_xy"]
            text=f"人工复核　{g['actor']} · {g['title']} → {g['target_name']}"
            lines.append(f"Dialogue: 0,{ass_time(t-.23)},{ass_time(t+1.7)},Action,,0,0,0,,{text}")
            mark=rf"{{\an5\pos({x},{y})\fs38\bord1\c&H68EBFF&}}◎"
            lines.append(f"Dialogue: 1,{ass_time(t-.31)},{ass_time(t+.08)},Action,,0,0,0,,{mark}")
        atomic_text(out/"manual-review.ass","\n".join(lines)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("reference",type=Path)
    a=p.parse_args();r=audit(a.out,a.reference)
    print({k:v for k,v in r.items() if isinstance(v,int) or k=="scene_confusion"})
