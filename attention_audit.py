"""Score only after prediction. Source frames, coordinates and semantic targets have separate denominators."""
from collections import Counter
from math import dist
import json
from pathlib import Path

from decision_audit import review_windows,window_index
from replay_analyze import atomic_text
from replay_vision import cjk


def score(report,attention,truth,training,questions):
    if report["sha256"]!=truth["video_sha256"]:raise ValueError("Reference source mismatch")
    windows=review_windows(truth)
    def inside(x):return window_index(x["time_s"],windows) is not None
    gold=[g for g in truth["actions"] if inside(g)]
    own=[e for e in report["events"] if inside(e) and (e.get("input_origin")=="manual_panel" or e.get("acting_side")=="ally")]
    pairs=sorted((abs(e["time_s"]-g["time_s"]),i,j) for i,e in enumerate(own) for j,g in enumerate(gold)
                 if window_index(e["time_s"],windows)==window_index(g["time_s"],windows) and abs(e["time_s"]-g["time_s"])<=.65)
    paired={}
    used=set()
    for _,i,j in pairs:
        if i not in paired and j not in used:
            paired[i]=gold[j]
            used.add(j)
    def measure(kind):
        name=kind=="named"
        eligible=lambda g:bool(g.get("target_name") and g.get("side")) if name else bool(g.get("xy") and g.get("side"))
        counts=Counter()
        errors=[]
        for i,e in enumerate(own):
            t=(e.get("target") if name else e.get("pointer_target")) or {}
            output=t.get("unit") if name else t.get("xy_852x480_video")
            if not output:continue
            counts["emitted"]+=1
            g=paired.get(i)
            if g is not None and not eligible(g) and not g.get("target_scope"):
                counts["unreviewable"]+=1
                continue
            if (name and g and not g.get("target_name") and g.get("target_scope") in {"ally","enemy"}
                    and t.get("side")==g.get("side")):
                counts["side_only_reference"]+=1
            correct=bool(g and eligible(g) and t.get("side")==g["side"] and
                         (output==g["target_name"] if name else dist(output,g["xy"])<=32))
            counts["correct"]+=correct
            if not correct:errors.append({"time_s":e["time_s"],"side":t.get("side"),"output":output,
                                         "expected":(g or {}).get("target_name" if name else "xy")})
        n=sum(map(eligible,gold))
        return {"correct":counts["correct"],"reference":n,"nonempty":counts["emitted"],
                "reviewable_nonempty":counts["emitted"]-counts["unreviewable"],"unreviewable":counts["unreviewable"],"errors":errors,
                **({"side_only_reference":counts["side_only_reference"],
                    "identity_reviewable_nonempty":counts["emitted"]-counts["unreviewable"]-counts["side_only_reference"]} if name else {})}
    enemies=[r for r in attention["turns"] if r["side"]=="enemy" and r["counted_turn"]]
    enemy={"detected":len(enemies),"with_actor":sum(bool(r["actor"]) for r in enemies),
           "with_skill":sum(bool(r["skill"]) for r in enemies),"with_named_target":sum(bool(r["target"]) for r in enemies),
           "with_scope_target":sum(bool(r["effect_target"]) for r in enemies),
           "actors":dict(Counter(r["actor"] for r in enemies if r["actor"])),
           "skills":dict(Counter(r["skill"] for r in enemies if r["skill"])),
           "targets":dict(Counter(r["target"]["unit"] for r in enemies if r["target"]))}
    soul=Counter((r["status"],r["name"]) for r in attention["soul_triggers"])
    by_status={s:{n:k for (status,n),k in sorted(soul.items()) if status==s} for s in ("high-confidence","uncertainty")}
    actions=[r for r in training if r["record_type"]=="action"]
    keyed={(e["match"]["match_id"],e["time_s"]):paired.get(i) for i,e in enumerate(own)}
    actual=errors=unreviewable=0
    for r in actions:
        label=r["label"]
        g=keyed.get((r["match_id"],r["time_s"]))
        if not g or not (g.get("actor") and g.get("skill") and (g.get("target_name") or g.get("target_scope"))):
            unreviewable+=1
            continue
        t=label["target"]
        correct=(label["actor"]==g["actor"] and cjk(label["skill"])==cjk(g["skill"]) and
                 (t.get("side")==g.get("side") and t.get("unit")==g["target_name"] if g.get("target_name")
                  else t.get("scope")==g["target_scope"]))
        actual+=bool(correct)
        errors+=not correct
    return {"sha256":report["sha256"],"manual":{"matched":len(used),"reference":len(gold),"proposals":len(own)},
            "semantic_target":measure("named"),"pointer_32px":measure("position"),
            "tier_a":{"correct":actual,"exported":len(actions),"confirmed_wrong":errors,"unreviewable":unreviewable},
            "enemy":enemy,"rail_turns":dict(Counter(r["side"] or "unknown" for r in attention["turns"] if r["counted_turn"])),
            "reacquisitions":sum(not r["counted_turn"] for r in attention["turns"]),
            "souls":by_status,"soul_phases":dict(Counter(r["phase"] for r in attention["soul_triggers"])),
            "soul_channels":dict(Counter("+".join(r["channels"]) for r in attention["soul_triggers"])),
            "ask_me":dict(Counter("probe" if r["calibration_probe"] else "uncertainty" for r in questions)),
            "tier_gates":dict(Counter(c for e in report["events"] for c in e.get("gate_reasons",())))}


def audit(out,reference):
    load=lambda name:json.loads((out/name).read_bytes())
    lines=lambda name:[json.loads(row) for row in (out/name).read_text("utf8").splitlines()]
    result=score(load("decisions.json"),load("attention.json"),json.loads(reference.read_bytes()),
                 lines("training.jsonl"),lines("ask-me.jsonl"))
    atomic_text(out/"attention-metrics.json",json.dumps(result,ensure_ascii=False,indent=2))
    return result


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("reference",type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.output,a.reference),ensure_ascii=False))
