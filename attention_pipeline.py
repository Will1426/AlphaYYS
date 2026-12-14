"""Attach a two-sided visual clock to both fresh and SHA-verified cached manual observations."""
if __name__=="__main__":
    from replay_gpu import default_entry
    default_entry()

from bisect import bisect_right
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from action_semantics import SCOPED, apply_effect_scope, refresh_reviewed_options
from attention_evidence import fuse_manual
from attention_questions import question_context
from decision_tiers import candidate_action, confirmed_subjects, scoped_version
from replay_analyze import atomic_text
from replay_attention import capture, contexts, interpret


def jsonl(rows):
    return "".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows)


def integrate(report, raw, catalog, timeline=()):
    evidence,proofs=interpret(raw,report,catalog,timeline)
    originals=report["events"]
    history=contexts(originals,timeline)
    times=[t for t,_ in history]
    matches={m["match_id"]:m for m in report.get("matches",[])}
    fps=evidence["fps"]
    keyed={row["turn_id"]:row for row in evidence["turns"]}
    events=[]
    for i,event in enumerate(originals):
        # The archived detector can contain post-click diagnostics. Only its
        # original pre-state, panel evidence and pointer observation are reused.
        event.pop("retrospective_target",None)
        p=proofs.get(i,{})
        if p.get("clock",{}).get("action_class")=="duel_referee":
            report.setdefault("rejected_panel_proposals",[]).append({"proposal_s":event["time_s"],
                "turn_id":p["clock"]["turn_id"],"reason":"duel_referee","match_id":event["match"]["match_id"]})
            continue
        if p.get("clock",{}).get("phase")=="duplicate_holder_proposal":
            report.setdefault("rejected_panel_proposals",[]).append({"proposal_s":event["time_s"],
                "turn_id":p["clock"]["turn_id"],"reason":"duplicate_holder_proposal","match_id":event["match"]["match_id"]})
            continue
        event["attention_proof"]=p
        event["input_origin"]="manual_panel"
        lifecycle=p.get("clock",{})
        event["control_mode"]=lifecycle.get("control_mode","unknown")
        if lifecycle.get("release_basis") in {"manual_panel_closed","countdown_and_panel_closed"}:
            event["panel_proposal_s"]=event["time_s"]
            event["time_s"]=round(lifecycle["release_frame"]/fps,6)
        event["acting_side"]=p.get("actor_side") or "ally"
        event["pointer_target"]=event.get("target") or event["decision_evidence"].get("activation_click")
        refresh_reviewed_options(event,catalog)
        fuse_manual(event,p,catalog)
        if p:
            turn=keyed[p["clock"]["turn_id"]]
            turn.update(actor=event["actor"],skill=event["skill"],target=event["target"],
                        effect_target=event["effect_target"],target_evidence_source=event["target_evidence_source"])
        events.append(event)
    for row in evidence["turns"]:
        if row["manual_panel_count"] or not row["counted_turn"] or row.get("phase","cast")!="cast":continue
        observed=row["release_frame"] is not None
        stamp=(row["release_frame"] if observed else row["start_frame"])/fps
        i=bisect_right(times,row["start_frame"]/fps)-1
        mid=row["proof"]["clock"]["turn_id"].split("/")[0]
        mid=int(mid)
        match=history[i][1] if i>=0 and history[i][1]["match_id"]==mid else {
            "match_id":mid,"roster":{},"slots":[],"identity_conflicts":[],"locked_picks":{}}
        state=row["state_before"]
        pre={"time_s":state["frame"]/fps if state else None,"slots":state["seats"] if state else [],
             "action_order":state["rail"] if state else [],"orbs":state["orbs"] if state else None}
        events.append({"time_s":round(stamp,6),"time_basis":"local_title" if observed else "first_visible_rail_frame_only",
                       "match":match,"input_origin":"rail","control_mode":row.get("control_mode","unknown"),"acting_side":row["side"],
                       "actor":row["actor"],"skill":row["skill"],"target":row["target"],"effect_target":row["effect_target"],
                       "selected_target_side":(row["target"] or {}).get("side"),"actor_before":{"unit":None,"evidence":{}},
                       "state":{"before":pre},"buttons":[],"decision_evidence":{},"attention_proof":row["proof"]})
    for e in events:
        p=e["attention_proof"]
        mid=e["match"]["match_id"]
        m=matches.get(mid,{})
        sets={v["set"] for v in m.get("confirmed_draft_gear",{}).values()}
        sets.update(r["name"] for r in evidence["soul_triggers"] if r["match_id"]==mid and r["status"]=="high-confidence")
        version=report["version"]
        target=e.get("target") or {}
        roster=m.get("confirmed_picks") or {}
        masters=m.get("confirmed_masters") or {}
        participants=confirmed_subjects(e["match"]) | {name for names in roster.values() for name in names}
        bound=scoped_version(version,subjects=participants,masters=masters,actor=e.get("actor"),skill=e.get("skill"),
                             target=target.get("unit"),souls=sets,scope="action",complete=len(roster)==2 and len(masters)==2)
        row=next((r for r in catalog.skills.get(e.get("actor"),()) if r["name"]==e.get("skill")),{})
        scope=row.get("selection_scope") or bound.get("historical_scope_verified") or row.get("scope")
        rule=version.get("manual_choice_sources",{}).get(str(e.get("actor"))+"/"+str(e.get("skill")),{})
        if rule:e["decision_evidence"]["manual_target_rule"]=rule
        apply_effect_scope(e,scope,rule,row)
        e["target_scope"]=scope
        if p and p["clock"]["turn_id"] in keyed:
            turn=keyed[p["clock"]["turn_id"]]
            turn.update(target=e.get("target"),command_target=e.get("command_target"),effect_target=e.get("effect_target"),
                        effect_scope=e.get("effect_scope"),effect_timing=e.get("effect_timing"),scope=scope)
            if scope in SCOPED and e.get("skill"):
                e["target_evidence_source"]="catalog_scope"
                turn["target_evidence_source"]="catalog_scope"
        label,reasons=candidate_action(e,catalog,bound)
        # On a rail-only turn native title onset can occur after animation
        # startup. Without a witnessed pre-cast ready frame do not export it.
        if e["input_origin"]=="rail" and not p.get("precast_ready"):
            reasons.append("rail_only_precast_state_not_verified")
            label=None
        if e["input_origin"]=="manual_panel" and p:
            start=p["clock"]["start_frame"]
            if round((e["time_s"]-.25)*fps)<start:
                reasons.append("preclick_features_cross_turn_boundary")
                label=None
        if "hud_frames" in raw and (p.get("clock",{}).get("phase")!="cast" or
                e["input_origin"]=="manual_panel" and e.get("control_mode")!="manual"):
            label=None
            reasons.append("manual_cast_not_witnessed")
        if not bound["balance"]["eligible"]:
            reasons.append(bound["balance"]["reason"])
            label=None
        e.update(version=bound,training_action=label,training_lineup=m.get("training_lineup"),gate_reasons=reasons,
                 tier="A" if label else "B" if m.get("training_lineup") else "C")
        if p and p["clock"]["turn_id"] in keyed:keyed[p["clock"]["turn_id"]]["training_tier"]=e["tier"]
    for mid,m in matches.items():
        levels=Counter(e["tier"] for e in events if e["match"]["match_id"]==mid)
        m["tier"]="A" if levels["A"] else "B" if m.get("training_lineup") else "C"
        m["turn_tiers"]=dict(levels)
    report["events"]=sorted(events,key=lambda e:e["time_s"])
    report["schema_version"]=9
    report["attention_file"]="attention.json"
    complete_skill_questions(report,evidence,catalog)
    evidence["ask_me"]=question_context(evidence,report)
    return evidence


def clear_unobserved_release(report,evidence):
    """A clock proposal beyond a short interval was never an observed release."""
    unknown={}
    for turn in evidence["turns"]:
        f=turn.get("release_frame")
        if f is None or turn["start_frame"]<=f<turn["end_frame"]:continue
        if turn.get("matched_panel_s") is not None or turn.get("skill") or turn.get("target") or turn.get("training_tier")=="A":
            raise ValueError("An attributed release crossed the rail boundary")
        unknown[turn["turn_id"]]=turn["start_frame"]
        turn["release_frame"]=None
        turn["release_status"]="unobserved"
        turn["proof"]["clock"].update(release_frame=None,release_status="unobserved")
    for e in report["events"]:
        clock=(e.get("attention_proof") or {}).get("clock") or {}
        if clock.get("turn_id") not in unknown:continue
        if e.get("training_action") or e.get("input_origin")!="rail":
            raise ValueError("Ambiguous interval cannot have a training action")
        clock.update(release_frame=None,release_status="unobserved")
        e["time_s"]=round(unknown[clock["turn_id"]]/clock["fps"],6)
        e["time_basis"]="first_visible_rail_frame_only"
    if unknown:report["events"].sort(key=lambda e:e["time_s"])
    return len(unknown)


def confirm_group_command(event,turn,questions):
    """A group effect alone cannot identify its manually selected primary recipient."""
    if event.get("target_scope") not in {"ally","enemy"} or event.get("effect_scope") not in {"all_allies","all_enemies"}:
        return
    from attention_evidence import pointer_seat,relative_side
    proof=event["attention_proof"]
    side=relative_side(event.get("acting_side"),event["target_scope"])
    chosen=pointer_seat(event,event["target_scope"],event.get("acting_side")) if event.get("pointer_target") else None
    hits=[h for h in turn.get("seat_responses",[]) if h["side"]==side]
    beam=[h for h in hits if h.get("unit") and any(s["type"]=="target_beam" and s["registered"] for s in h["signals"])]
    share=proof.get("guard_intercept")
    if not chosen and share and share["side"]==side and share.get("primary"):
        chosen={"slot_id":share["primary_slot"],"unit":share["primary"],"side":side,"name_source":share["name_source"],"bound":True}
    if not chosen:
        if len(beam)==1:
            chosen=beam[0]
        else:
            first=[(s["frame"],h) for h in hits for s in h["signals"] if s.get("registered") and
                   s["type"] in {"hp","number","shield"}]
            peak=min((f for f,h in first),default=None)
            lead={h["slot_id"]:h for f,h in first if f==peak}
            if len(lead)==1 and len({h["slot_id"] for f,h in first})>1:
                chosen=next(iter(lead.values()))
        if chosen and not chosen.get("bound"):chosen=None
    if chosen and chosen.get("unit") and chosen.get("slot_id"):
        primary={k:chosen.get(k) for k in ("unit","side","slot_id","name_source")}
        if (event.get("target") or {}).get("slot_id")==primary["slot_id"]:primary=event["target"]
    else:primary=None
    prior=event.get("target") or {}
    if prior.get("slot_id")!=(primary or {}).get("slot_id"):event["training_action"]=None
    command={"mode":"select_unit",**{k:(primary or {}).get(k) for k in ("side","slot_id","unit")}}
    for obj in (event,proof,turn):obj.update(target=primary,command_target=command)
    if event.get("tier")=="A" and not event.get("training_action"):
        event["tier"]="B" if event.get("training_lineup") else "C"
    for q in list(turn.get("fields",()))+questions:
        if q["field_type"]!="目标":continue
        if primary:
            q.update(status="high-confidence",confidence=.95,reason="observed_primary_with_group_effect",
                     candidates=[{"value":primary["unit"],"score":.95}])
        else:
            roster=event.get("match",{}).get("roster",{}).get(side,[])
            q.update(status="uncertainty",confidence=0.,reason="group_effect_without_primary_evidence",
                     candidates=[{"value":n,"score":0.} for n in roster],calibration_probe=False)


def discard_opposite_panel(event,turn,questions):
    proof=event["attention_proof"];clock=proof["clock"]
    actor=event.get("actor")
    before=event.get("actor_before") or {}
    roster=event.get("match",{}).get("roster",{})
    if (clock.get("control_mode")!="enemy" or not actor or proof.get("actor_confirmed") or
            not (before.get("unit")==actor and before.get("side")=="ally" or
                 actor in roster.get("ally",()) and actor not in roster.get("enemy",()))):return
    # Another camp's visible panel can overlap the enemy portrait during a camera transition.
    # Keep independently localized enemy effects and the original pointer observation for diagnostics.
    event["actor"]=turn["actor"]=None
    if not proof.get("skill_confirmed"):
        for obj in (event,turn):
            obj.update(skill=None,effect_scope=None,effect_target=None)
        event["target_scope"]=None
        turn["scope"]=None
    if proof.get("target_source")=="confirmed_input_and_seat":
        for obj in (event,turn,proof):obj.update(target=None,command_target=None)
        event.update(selected_target_side=None,target_evidence_source=None)
        turn["target_evidence_source"]=None
        proof["target_source"]=None
        for q in questions+list(turn.get("fields",())):
            if q["field_type"]=="目标":
                q.update(status="uncertainty",confidence=0.,candidates=[],calibration_probe=False,reason="opposite_panel")

def complete_skill_questions(report,evidence,catalog):
    """Apply final same-turn actor evidence to the review choices after panel/rail fusion."""
    from collections import defaultdict
    from action_semantics import selectable_skills
    questions=defaultdict(list)
    for item in evidence.get("review_items",[])+evidence.get("ask_me",[]):
        if item["field_type"]=="技能":questions[item.get("turn_id")].append(item)
    events={e.get("attention_proof",{}).get("clock",{}).get("turn_id"):e for e in report["events"]}
    for turn in evidence["turns"]:
        if turn.get("phase")!="cast" or turn.get("action_class"):continue
        turn_id=turn["turn_id"]
        e=events.get(turn_id,{})
        roster=e.get("match",{}).get("roster",{})
        side=turn.get("side")
        other={"ally":"enemy","enemy":"ally"}.get(side)
        actor=turn.get("actor")
        owners=[actor] if actor else []
        if not turn.get("proof",{}).get("actor_confirmed"):
            for item in turn.get("fields",()):
                if item["field_type"]=="施法者":
                    owners.extend(c["value"] for c in item["candidates"] if c["score"]>0)
        owners=[n for n in dict.fromkeys(owners) if other is None or n in roster.get(side,()) or n not in roster.get(other,())][:2]
        if not owners:continue
        primary=[];extra=[]
        for owner in owners:
            choices=selectable_skills(catalog,[owner])
            observed={c.get("name") for b in e.get("buttons",[]) if b.get("appearance")=="visible"
                      for c in b.get("candidates") or [b] if c.get("kind")!="被动" and c.get("status")!="disabled"}
            for row in catalog.skills.get(owner,()):
                name=row["name"]
                if name not in choices:continue
                variant=bool(row.get("base_name") or row.get("availability")=="loadout" and name not in observed)
                (extra if len(choices)>6 and variant else primary).append(name)
        known=set(primary+extra)
        if not known:continue
        for q in questions[turn_id]+[r for r in turn.get("fields",()) if r["field_type"]=="技能"]:
            ranked={c["value"]:c["score"] for c in q["candidates"] if c["value"] in known}
            positive=sorted((n for n in ranked if ranked[n]>0),key=ranked.get,reverse=True)
            if q["status"]=="high-confidence" and not positive:
                q.update(status="uncertainty",confidence=0.,calibration_probe=False,reason="actor_skill_conflict")
            ordered=list(dict.fromkeys(positive+primary))
            q["candidates"]=[{"value":name,"score":ranked.get(name,0.)} for name in ordered]
            q["skill_owners"]=owners
            q["other_skill_forms"]=[name for name in dict.fromkeys(extra) if name not in ordered]


def accepted_casts(report,evidence):
    """Publish observed casts; retain rejected input proposals as timing diagnostics."""
    if not any("phase" in t for t in evidence["turns"]):return
    diagnostics=report.setdefault("rejected_panel_proposals",[])
    events=[]
    turns={t["turn_id"]:t for t in evidence["turns"]}
    sealed=set()
    for e in report["events"]:
        clock=(e.get("attention_proof") or {}).get("clock",{})
        if clock.get("turn_id") in sealed:
            diagnostics.append({"proposal_s":e["time_s"],"turn_id":clock["turn_id"],"reason":"duplicate_holder_proposal","match_id":e["match"]["match_id"]})
            continue
        if clock.get("phase")!="cast":
            diagnostics.append({"proposal_s":e.get("panel_proposal_s",e["time_s"]),"turn_id":clock.get("turn_id"),
                                "reason":clock.get("phase","unpaired_panel"),"match_id":e["match"]["match_id"]})
            continue
        sealed.add(clock["turn_id"])
        if e.get("input_origin")=="manual_panel" and clock.get("control_mode") in {"enemy","auto"}:
            e["input_origin"]="rail"
            e.setdefault("panel_proposal_s",e["time_s"])
            e["time_s"]=round(clock["release_frame"]/clock["fps"],6)
            e["time_basis"]=clock["release_basis"]
        if clock.get("turn_id") in turns:
            confirms=[q for q in evidence.get("ask_me",()) if q.get("turn_id")==clock["turn_id"]]
            turn=turns[clock["turn_id"]]
            if e.get("input_origin")=="rail" and e.get("panel_proposal_s") is not None:
                discard_opposite_panel(e,turn,confirms)
            if equipment:=turn.get("proof",{}).get("equipment"):
                e["attention_proof"]["equipment"]=equipment
            confirm_group_command(e,turn,confirms)
        if e.get("training_action") and clock.get("control_mode")!="manual":
            e.update(training_action=None,tier="B" if e.get("training_lineup") else "C")
            e.setdefault("gate_reasons",[]).append("manual_input_not_witnessed")
        events.append(e)
    report["events"]=sorted(events,key=lambda e:e["time_s"])
    by_turn={(e.get("attention_proof") or {}).get("clock",{}).get("turn_id"):e for e in events}
    for turn in evidence["turns"]:
        if turn.get("phase")!="cast":
            turn.update(counted_turn=False,skill=None,scope=None,target=None,effect_target=None,command_target=None,
                        effect_scope=None,training_tier=None,fields=[])
        elif turn["turn_id"] in by_turn:
            turn["training_tier"]=by_turn[turn["turn_id"]]["tier"]
    for m in report.get("matches",[]):
        levels=Counter(e["tier"] for e in events if e["match"]["match_id"]==m["match_id"])
        m.update(turn_tiers=dict(levels),tier="A" if levels["A"] else "B" if m.get("training_lineup") else "C")


def write_output(out,report,evidence,video=None,*,publish_review=False):
    if video is not None and not evidence.get("rail_equipment_scan"):
        from rail_equipment import rail_questions
        rail_questions(video,report,evidence)
    accepted_casts(report,evidence)
    clear_unobserved_release(report,evidence)
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    questions=evidence["ask_me"]
    for item in questions:
        item["calibration_probe"]=item["status"]=="high-confidence"
    atomic_text(out/"attention.json",json.dumps({k:v for k,v in evidence.items() if k!="ask_me"},ensure_ascii=False,separators=(",",":")))
    if publish_review:
        atomic_text(out/"ask-me.jsonl",jsonl(questions))
    report["offline_uncertainties"]=sum(q["status"]=="uncertainty" for q in questions)
    report["offline_probe_count"]=len(questions)-report["offline_uncertainties"]
    actions=[{"record_type":"action","match_id":e["match"]["match_id"],"time_s":e["time_s"],"tier":"A",
              "turn_clock":e["attention_proof"]["clock"],"version":e["version"],"label":e["training_action"],
              "state_before":e["state"]["before"],"pre_turn_buttons":e["buttons"]}
             for e in report["events"] if e.get("training_action")]
    lineups=[{"record_type":"lineup","tier":"B","match_id":m["match_id"],"version":m["version"],"label":m["training_lineup"]}
             for m in report.get("matches",()) if m.get("training_lineup")]
    atomic_text(out/"training.jsonl",jsonl(lineups+actions))
    if publish_review:report["ask_me_file"]="ask-me.jsonl"
    else:report.pop("ask_me_file",None)
    atomic_text(out/"decisions.json",json.dumps(report,ensure_ascii=False,separators=(",",":")))


def recheck_cached_icon_regions(video,report,raw):
    """Validate compact legacy observations against the native frame before aggregating them."""
    from collections import defaultdict
    import cv2 as cv
    from arena_seats import visible_bands
    from equipment_icons import hud_icon_obstruction
    from replay_viewport import normalized,rect_for
    groups=defaultdict(list)
    for row in raw["reads"]:
        box=row.get("box")
        if not box or row.get("kind") not in {"soul","skill","number","resist"}:continue
        w,h=box[2]-box[0],box[3]-box[1]
        if 6<=min(w,h) and max(w,h)<=min(62,1.7*min(w,h)):groups[row["frame"]].append(row)
    if not groups:return
    rejected=set()
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise OSError(video)
    try:
        prev=None
        for n,rows in sorted(groups.items()):
            if prev is None or n-prev>raw["fps"]:cap.set(cv.CAP_PROP_POS_FRAMES,n)
            else:
                for _ in range(prev+1,n):cap.grab()
            ok,frame=cap.read();prev=n
            if not ok:raise ValueError(f"不能核对缓存识别的原帧 {n}")
            image=normalized(frame,rect_for(report["viewport"],round(2*n/raw["fps"])))
            bands=visible_bands(image)
            rejected.update(id(r) for r in rows if hud_icon_obstruction(image,r["box"],bands))
    finally:cap.release()
    raw["reads"]=[r for r in raw["reads"] if id(r) not in rejected]


def cached_prediction(video,base,out,*,development_scan=None):
    from decision_catalog import DecisionCatalog
    from replay_version import replay_database
    import cv2 as cv
    cv.setNumThreads(1)
    report=json.loads(base.read_bytes())
    with video.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=report.get("sha256") or report.get("schema_version",0)>=8:
        raise ValueError("Expected manual observations for this exact source video")
    hints=report["version"]
    with replay_database(video,hints.get("recorded_at"),hints.get("pubdate")) as (db,binding):
        catalog=DecisionCatalog(db)
        for key in ("decision_patch_as_of","decision_patch_sha256","applied_patch_sha256","manual_choice_sources"):
            if key in binding:report["version"][key]=binding[key]
        if binding.get("visual_catalog_sha")!=hints.get("visual_catalog_sha"):
            raise ValueError("Historical visual catalog differs from the manual observations")
        if development_scan:
            with gzip.open(development_scan,"rt",encoding="utf8") as f:raw=json.load(f)
            if raw.get("video_sha256")!=digest:raise ValueError("Development scan source mismatch")
            raw["reads"]=[r for r in raw["reads"] if r.get("kind")!="soul"]
            recheck_cached_icon_regions(video,report,raw)
        else:raw=capture(video,report,catalog,db)
        from attention_native import refine_clock
        refine_clock(video,raw,report,db,contexts(report["events"]))
        evidence=integrate(report,raw,catalog)
    report["manual_observation_cache"]={"sha256":hashlib.sha256(base.read_bytes()).hexdigest(),"video_sha256":digest}
    write_output(out,report,evidence,video)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("video",type=Path)
    p.add_argument("manual_observations",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--development-scan",type=Path)
    a=p.parse_args()
    cached_prediction(a.video,a.manual_observations,a.out,development_scan=a.development_scan)
