"""Report recall, precision on reviewable nonempty predictions, and separately the unreviewable outputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
from decision_audit import audit
from replay_analyze import atomic_text
from replay_vision import cjk


def present(field,e):
    target=e.get("target") or {}
    return bool({"time":True,"actor":e.get("actor"),"skill":e.get("skill"),"side":target.get("side") or e.get("selected_target_side"),
                 "position":target.get("xy_852x480_video"),"named_target":target.get("unit"),
                 "complete":e.get("actor") and e.get("skill") and target.get("unit")}[field])


def ratios(correct, truth, emitted, ungraded):
    reviewed=emitted-ungraded
    return dict(correct=correct,reference=truth,emitted=emitted,unreviewable=ungraded,
                recall=round(correct/truth,4) if truth else None,
                precision=round(correct/reviewed,4) if reviewed else None,
                precision_lower_bound=round(correct/emitted,4) if emitted else None)


def evaluate(directory,reference,baseline=None):
    result=audit(directory,reference,baseline)
    report=json.loads((directory/"decisions.json").read_text("utf-8"))
    events={e["time_s"]:e for e in report["events"]}
    metrics={}
    for field,score in result["metrics"].items():
        rows=result["rows"]
        emitted=sum(present(field,r["prediction"]) for r in rows if r["prediction"])
        ungraded=sum(present(field,r["prediction"]) for r in rows if r["prediction"] and r["matched"][field] is None
                     and not (field in {"side","position","named_target","complete"} and
                              r["reference"].get("target_kind") in {"field","all_allies","all_enemies","summon_slot"}))
        emitted+=sum(present(field,events[t]) for t in result["unmatched_predictions"])
        metrics[field]=ratios(score["correct"],score["reference"],emitted,ungraded)
    def action_score(visual):
        count=unknown=correct=gold=0
        def emitted(e):
            return e.get("visual_tier")=="A" if visual else bool(e.get("training_action"))
        for r in result["rows"]:
            g,p=r["reference"],r["prediction"]
            scope=g.get("target_scope") or (g.get("target_kind") if g.get("target_kind") in
                                            {"all_allies","all_enemies","field","summon_slot","self"} else None)
            known=bool(g.get("actor") and g.get("skill") and (g.get("target_name") or scope))
            gold+=known
            if p and emitted(events[p["time_s"]]):
                count+=1
                if not known:
                    unknown+=1
                elif g.get("target_name") and scope not in {"all_allies","all_enemies","field","summon_slot","self","none"}:
                    correct+=bool(r["matched"]["complete"])
                else:
                    e=events[p["time_s"]]
                    label=e.get("training_action") or {"target":e.get("effect_target")}
                    correct+=bool(e.get("actor")==g["actor"] and cjk(e.get("skill") or "")==cjk(g["skill"])
                                  and (label.get("target") or {}).get("scope")==scope)
        count+=sum(emitted(events[t]) for t in result["unmatched_predictions"])
        return ratios(correct,gold,count,unknown)
    output=dict(version=report.get("version"),metrics=metrics,slot_buttons=result["seat_button_metrics"],
                training_actions=action_score(False),visual_actions=action_score(True),
                tiers=dict(Counter(e.get("tier","ungraded") for e in events.values())),
                visual_tiers=dict(Counter(e.get("visual_tier","ungraded") for e in events.values())),
                matches=report.get("matches",[]))
    atomic_text(directory/"confidence-audit.json",json.dumps(output,ensure_ascii=False,indent=2))
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("--baseline",type=Path)
    a=p.parse_args()
    print(json.dumps(evaluate(a.directory,a.reference,a.baseline)["metrics"],ensure_ascii=False))

