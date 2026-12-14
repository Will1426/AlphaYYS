"""Causal, abstaining reconstruction from native observations in one rail interval."""
from collections import Counter, defaultdict
from hashlib import sha256
from math import dist
from statistics import median

from action_semantics import SCOPED
from replay_vision import cjk


def review(field, candidates, frames, confidence=0., high=False, reason=None):
    choices=[{"value":v,"score":round(float(s),3)} for v,s in candidates]
    return {"field_type":field,"candidates":choices,
            "confidence":round(min(.995,max(0.,float(confidence))),3),
            "frame_numbers":sorted(set(frames)),"status":"high-confidence" if high else "uncertainty",
            "reason":reason}


def ask_queue(items):
    items=[{**x,"candidates":x["candidates"] or [{"value":"无法辨认","score":0.0}]} for x in items]
    lows=[x for x in items if x["status"]=="uncertainty"]
    highs=[x for x in items if x["status"]=="high-confidence"]
    def order(x):
        return sha256(repr((x.get("match_id"),x.get("turn_id"),x["field_type"],x["frame_numbers"],x["candidates"])).encode()).digest()
    count=min(len(highs),max(1,round(len(lows)/4))) if highs else 0
    return [{**x,"calibration_probe":False} for x in lows]+[
        {**x,"calibration_probe":True} for x in sorted(highs,key=order)[:count]]


def bursts(reads,fps):
    """Group across frames only if the same localized print remains visible."""
    groups=[]
    for r in sorted(reads,key=lambda x:x["frame"]):
        nearby=[]
        for g in reversed(groups):
            if r["frame"]-g["last"]>max(2,round(.65*fps)): break
            kind,name,side,seat=g["key"]
            if (r["kind"],r["name"])!=(kind,name):continue
            if side and r["side"] and r["side"]!=side or seat and r["slot_id"] and r["slot_id"]!=seat:continue
            width=min(g["box"][2]-g["box"][0],r["box"][2]-r["box"][0])
            if dist(r["box"][:2],g["box"][:2])<=max(10,min(40,width*.62)):nearby.append(g)
        match=nearby[0] if len(nearby)==1 else None
        if match is None:
            match={"key":(r["kind"],r["name"],r["side"],r["slot_id"]),"box":r["box"],"samples":[]}
            groups.append(match)
        match["samples"].append(r)
        kind,name,side,seat=match["key"]
        match["key"]=(kind,name,side or r["side"],seat or r["slot_id"])
        match["last"]=r["frame"]
        # Keep the list ordered by most recent observation.
        if groups[-1] is not match:
            groups.remove(match)
            groups.append(match)
    out=[]
    for g in groups:
        rows=g["samples"]
        kind,name,side,seat=g["key"]
        frames=sorted({r["frame"] for r in rows})
        exact={r["frame"] for r in rows if r["channel"]!="icon" and
               (cjk(r.get("raw") or "")==name or kind=="number" and r["raw"]==name) and r["score"]>=.88}
        icons={r["frame"] for r in rows if r["channel"]=="icon" and r["score"]>=.86}
        spatial_exact=any(r["frame"] in exact and r["channel"] not in {"icon","floating","vertical_popup_text"}
                          and kind=="soul" and r["score"]>=.92 and r.get("localized_to_bar")
                          and r.get("seat_xy") and r["side"] in {"ally","enemy"}
                          and r.get("raw","").strip()==name for r in rows)
        high=bool(len(exact)>=2 or exact and icons or spatial_exact)
        if kind=="soul" and any(r["channel"]=="popup_circle" for r in rows):
            high=len(frames)>=2 and max(r["score"] for r in rows)>=.84
        best=max(r["score"] for r in rows)
        top=max(rows,key=lambda r:(r["frame"] in exact,r.get("localized_to_bar",False),r["score"]))
        out.append({"kind":kind,"name":name,"side":side,"slot_id":seat,
                    "unit":next((r["unit"] for r in rows if r["registered"] and r["unit"]),None),
                    "channels":sorted({r["channel"] for r in rows}),"frames":frames,"box":top["box"],
                    "peak_frame":top["frame"],"raw_text":top.get("raw"),"ocr_score":top["score"],
                    "review_options":top.get("review_options"),
                    "icon_box":(top["box"] if top["channel"]=="icon" else
                                top.get("left_icon_box") if top.get("left_icon_name")==name else None),
                    "localized_to_bar":top.get("localized_to_bar",False),
                    "support":"repeated_inner_circle" if kind=="soul" and high and top["channel"]=="popup_circle" else "repeated_exact" if len(exact)>=2 else "text_and_icon" if exact and icons else
                              "single_exact_at_observed_seat" if spatial_exact else "candidate_only",
                    "opening":any(r["opening"] for r in rows),"score":round(min(.985,best if high else min(.84,best)),3),
                    "status":"high-confidence" if high else "uncertainty"})
    return sorted(out,key=lambda b:b["frames"][0])


def relative_side(side,scope):
    if scope=="enemy":return {"ally":"enemy","enemy":"ally"}.get(side)
    if scope=="ally":return side
    return None


def corroborate_hidden_ring(event,p):
    """Recover the seat only when a separate native ring and a measured HP track agree."""
    if p.get("input_support")!="occluded_seat_and_visible_peers" or not p.get("xy"):return p
    d=event["decision_evidence"].get("pointer_motion") or {}
    native=(d.get("native") or {}).get("rings") or []
    known=[r for r in event.get("observed_target_rings",()) if r.get("slot_id")==p.get("slot_id") and r.get("unit")
           and r.get("position_evidence")=="observed_track" and r.get("side")==p.get("side")]
    if len(known)!=1:return p
    k=known[0]
    bars=[b for b in event["state"]["before"].get("slots",()) if b.get("slot_id")==k["slot_id"] and
          b.get("unit")==k["unit"] and b.get("measurement")=="stable_color_run" and b.get("hp_track_px")]
    if not bars:return p
    bar=bars[0]
    width=bar["hp_track_px"]
    candidates=[r for r in native if r["side"]==p["side"] and abs(r["vanished_s"])<=.18 and
                r["camera_shift_px"]<width*.1 and dist(r["xy"],p["xy"])<=width*.5 and
                abs(r["xy"][0]-(bar["bar_xy"][0]+width/2))<=width/2]
    if len(candidates)==1:
        return {**p,"unit":k["unit"],"name_source":k["name_source"],"position_evidence":"observed_track",
                "input_support":"independent_native_ring_and_stable_track","native_ring_xy":candidates[0]["xy"]}
    return p


def pointer_seat(event, scope, actor_side):
    """A ready-panel click needs both an input cue and a named logical seat."""
    p=event.get("pointer_target") or {}
    if p.get("target_icon_occluded"):p=corroborate_hidden_ring(event,p)
    evidence=event["decision_evidence"]
    if (scope in SCOPED or not all(p.get(k) for k in ("unit","side","slot_id","position_evidence","name_source","xy"))
            or p.get("target_icon_occluded") and p.get("input_support")!="independent_native_ring_and_stable_track"
            or p["side"] not in {"ally","enemy"}):return None
    camp=relative_side(actor_side,scope)
    if camp and camp!=p["side"] or evidence.get("ring_side") not in {None,p["side"]}:return None
    match=event.get("match") or {}
    if any(s.get("slot_id")==p["slot_id"] for s in match.get("identity_conflicts",())):return None
    actual=[s for s in match.get("slots",()) if s["slot_id"]==p["slot_id"] and s["side"]==p["side"]]
    if len(actual)!=1 or actual[0].get("unit")!=p["unit"] or actual[0].get("life_state")=="dead":return None
    if p.get("input_support") in {"pointer_and_disappearing_ring","coincident_ring_changes","local_ring_changed",
                                "native_cursor_and_vanishing_ring","independent_native_ring_and_stable_track"}:return p
    rings=event.get("observed_target_rings",())
    same=[r for r in rings if r.get("slot_id")==p["slot_id"] and r.get("unit")==p["unit"]
          and r.get("side")==p["side"] and r.get("xy") and dist(p["xy"],r["xy"])<=8]
    if (same and p.get("position_evidence")=="observed_track" and p.get("pointer_xy") and
            p.get("input_support")=="prior_ring_geometry_at_moving_pointer"):return p
    if same and p.get("method") in {"pointer_ring_and_match_slot","native_tap_ring"}:return p
    return None


def fuse_manual(event, proof, catalog):
    """Fuse each field separately. Keep the unmodified pointer for pixel scoring."""
    prior_actor,prior_skill=event.get("actor"),event.get("skill")
    before=event.get("actor_before") or {}
    native=event["decision_evidence"]
    conflicts=[]
    known_actor=proof.get("actor") if proof.get("actor_confirmed") else None
    known_skill=proof.get("skill") if proof.get("skill_confirmed") else None
    if known_actor and prior_actor and prior_actor!=known_actor and before.get("unit")==prior_actor:
        conflicts.append("actor")
    selected=(native.get("preclick_controls") or {}).get("selected_skill") or {}
    if known_skill and prior_skill and known_skill!=prior_skill and selected.get("skill")==prior_skill:
        conflicts.append("skill")
    actor=None if "actor" in conflicts else known_actor or prior_actor
    skill=None if conflicts else known_skill or (prior_skill if actor==prior_actor else None)
    side=proof.get("actor_side") or before.get("side") or "ally"
    row=next((r for r in catalog.skills.get(actor,()) if r["name"]==skill),{})
    scope=proof.get("scope") if known_skill and known_skill==skill else None
    if not scope and (actor,skill)==(prior_actor,prior_skill) and skill:
        reviewed = row.get("scope") if row.get("scope_evidence") in {"reviewed_snapshot_effect","dated_manual_choice"} else None
        scope=(event.get("version") or {}).get("historical_scope_verified") or reviewed or event.get("target_scope")
    scope=row.get("selection_scope") or scope or row.get("scope")
    pointer=pointer_seat(event,scope,side)
    unverified_side_click = None
    if event.get("control_mode")=="manual_side_unverified" and scope not in SCOPED and not pointer:
        # The red holder and the player's controls disagree on orientation. A documented
        # click can still identify an on-screen unit from its own ring and measured bar.
        observed = pointer_seat(event,None,side)
        if observed and observed.get("position_evidence")=="observed_track" and not proof.get("guard_intercept"):
            unverified_side_click = pointer = observed
    effect=proof.get("target")
    if (effect and not pointer and not skill and effect.get("name_source")=="match_commander_lock"
            and set(effect.get("independent_channels",()))=={"bar"} and not proof.get("guard_intercept")):
        # A passive HP change on a globally named seat identifies a recipient, not the command.
        proof["alternative_affected_seat"]=effect
        effect=None
    if effect and (scope in SCOPED or relative_side(side,scope) not in {None,effect.get("side")}):effect=None
    if pointer and row.get("selection_scope") and row.get("effect_scope"):
        proof["alternative_affected_seat"]=effect
        effect=None
    if effect and pointer and (effect["side"],effect["slot_id"])!=(pointer["side"],pointer["slot_id"]):
        conflicts.append("target")
        # Splash and reaction damage can give a strong HP edge on someone
        # other than the clicked unit. Keep the observed recipient separately.
        proof["alternative_affected_seat"]=effect
        if unverified_side_click or len(effect.get("independent_channels",()))<2:effect=None
    target=effect or pointer
    event.update(actor=actor,skill=skill,acting_side=side,target=target,
                 target_evidence_source="seat_response" if effect else "confirmed_input_and_seat" if pointer else None,
                 selected_target_side=(target or {}).get("side"),effect_target=proof.get("effect_target") or event.get("effect_target"))
    if proof:
        proof.update(target=target,target_source=event["target_evidence_source"],evidence_conflicts=conflicts)
        if not effect:proof["response_frames"]=[]
    return scope


def affected_seats(samples,release,reads,rail_names=(),sample_step=None):
    """Compare stable readings of the same logical occupant, in its own bar units."""
    by_seat=defaultdict(list)
    for sample in samples:
        f=sample["frame"]
        for s in sample["seats"]:
            if s["slot_id"]: by_seat[(s["side"],s["slot_id"])].append((f,s))
    hits=[]
    for (side,key),rows in by_seat.items():
        before=[(f,s) for f,s in rows if f<release][-2:]
        after=[(f,s) for f,s in rows if f>=release]
        if len(before)<2 or not after:continue
        cadence=sample_step or max(1,before[-1][0]-before[0][0])
        if release-before[-1][0]>2*cadence or before[-1][0]-before[0][0]>2*cadence:continue
        _,base=before[-1]
        unit=base["unit"]
        signals=[]
        def continuous(a,b):
            if a["generation"]!=b["generation"] or a["unit"]!=b["unit"]:return False
            if a["view"]!=b["view"]:
                return bool(a["registered"] and b["registered"] and a["unit"] and a["generation"] is not None)
            return bool(a["view"] is not None and (a["registered"] and b["registered"] or dist(a["xy"],b["xy"])<=15))
        if not continuous(before[0][1],base): continue
        prev=None
        named=bool(unit and base["registered"] and before[0][1]["registered"] and base["name_source"])
        for i,(f,s) in enumerate(after):
            if i and f-after[i-1][0]>1.7*cadence:prev=None
            if not continuous(base,s):
                prev=None
                continue
            if prev:
                pf,p=prev
                if continuous(p,s):
                    view_change=len({a["view"] for a in (before[0][1],base,p,s)})>1
                    if (not view_change and all(a["shield_px"] is not None for _,a in before) and p["shield_px"] is None and s["shield_px"] is None
                            and not any(x["type"]=="possible_shield_break" for x in signals)):
                        signals.append({"type":"possible_shield_break","frame":pf,"confirmed_frame":f,
                                        "magnitude":0,"registered":False})
                    for stat,tag,threshold in (("hp_px","hp",4),("shield_px","shield",4),("status_cells","new_status",1)):
                        four=(before[0][1],base,p,s)
                        ratio={"hp":"hp_ratio","shield":"shield_ratio"}.get(tag)
                        if ratio and all(a.get(ratio) is not None for a in four):
                            vals=[100*a[ratio] for a in four]
                            threshold=6
                        elif view_change and ratio:
                            continue
                        else:vals=[a[stat] for a in four]
                        if None in vals: continue
                        if stat=="shield_px" and not view_change and len({a.get("shield_row") for a in four})!=1: continue
                        if abs(vals[0]-vals[1])>(0 if tag=="new_status" else 3): continue
                        if abs(vals[2]-vals[3])>(0 if tag=="new_status" else 3):continue
                        d1,d2=vals[1]-vals[2],vals[1]-vals[3]
                        if tag=="new_status": d1,d2=-d1,-d2
                        if tag in {"hp","shield"} and d1<-threshold and d2<-threshold:
                            label="healing" if tag=="hp" else "shield_gain"
                        elif min(d1,d2)>=threshold: label=tag
                        else:continue
                        if any(x["type"]==label for x in signals):continue
                        signals.append({"type":label,"frame":pf,"confirmed_frame":f,
                                        "magnitude":round(min(abs(d1),abs(d2)),3),"xy":s["xy"],"view_change":view_change,
                                        "normalized_bar":bool(ratio and all(a.get(ratio) is not None for a in four)),
                                        "registered":p["registered"] and s["registered"]})
            prev=(f,s)
        for r in reads:
            if r["slot_id"]!=key or r["side"]!=side or r["frames"][0]<release:continue
            if r["kind"] in ("resist","number"):
                signals.append({"type":r["kind"],"frame":r["frames"][0],"confirmed_frame":r["frames"][-1],
                                "magnitude":0,"registered":r["unit"]==unit and r["status"]=="high-confidence"})
        for m in rail_names:
            if unit and m["unit"]==unit and m["side"]==side and m["frame"]>=release:
                signals.append({"type":m["kind"],"frame":m["frame"],"confirmed_frame":m["frame"],
                                "magnitude":0,"registered":False})
        if signals:
            hits.append({"slot_id":key,"side":side,"unit":unit,"name_source":base["name_source"],
                         "bound":named,"signals":signals,"xy":base["xy"]})
    return hits


def resolve_target(scope, actor_side, actor, hits, reads, pointer, fallback_frames):
    if scope in SCOPED:
        return {"scope":scope,"unit":actor if scope=="self" else None},None,review("目标",[(scope,.98)],fallback_frames,.98,True,"catalog_scope")
    camp=relative_side(actor_side,scope)
    if scope is None and actor_side in {"ally","enemy"}:
        # With no skill identity, report only a unique opposing damage
        # recipient. This cannot establish the command scope for training.
        damaged=[h for h in hits if any(s["type"] in {"hp","shield"} and s["registered"] for s in h["signals"])]
        if len(damaged)==1 and damaged[0]["side"]==relative_side(actor_side,"enemy"):
            camp=damaged[0]["side"]
        elif (pointer or {}).get("peer_slot") and (pointer or {}).get("side")==relative_side(actor_side,"enemy"):
            camp=pointer["side"]
    share=next((r["geometry"] for r in reads if r["kind"]=="damage_share" and r.get("geometry")),None)
    if share and scope in (None,"enemy") and share["side"]==relative_side(actor_side,"enemy"):
        unit=share["primary"];key=share["primary_slot"];frames=share["frames"]
        q=review("目标",[(unit or key,.96)],frames,.96,bool(unit),"physical_damage_share")
        target={"side":share["side"],"unit":unit,"slot_id":key,"name_source":share["name_source"],
                "method":"physical_damage_share","position_evidence":"registered_logical_seat",
                "independent_channels":["bar","intercept_motion"],"effect_xy":share["xy"],
                "scope_inferred_from_impact":scope is None,"evidence_frames":frames[1:]}
        return None,target,q
    pool=[h for h in hits if h["side"]==camp] if camp else list(hits)
    guards={r["slot_id"] for r in reads if r["kind"]=="soul" and r["name"]=="薙魂"
            and r["status"]=="high-confidence" and r["side"]==camp}
    if len(pool)>1 and guards and all(any(s["type"]=="hp" for s in h["signals"]) for h in pool):
        pool=[h for h in pool if h["slot_id"] not in guards]
    def stats(h):
        signals=h["signals"]
        positive={"hp","healing","shield","shield_gain","resist","number"}
        if scope=="ally":
            positive={"healing","shield_gain","resist","number"}
        strong=[s for s in signals if s["registered"] and s["type"] in positive]
        used=strong or signals
        return min(s["frame"] for s in used),max(s["magnitude"] for s in used),bool(strong)
    pool.sort(key=lambda h:(not stats(h)[2],stats(h)[0],-stats(h)[1],
                            not(pointer and pointer.get("slot_id")==h["slot_id"])))
    distinct=len(pool)==1
    if len(pool)>1:
        a,b=stats(pool[0]),stats(pool[1])
        # Splash: require both timing and amplitude when several seats react.
        distinct=a[2] and (not b[2] or a[0]<b[0] and a[1]>=max(5,b[1]*1.45))
        if not distinct:
            aligned=[h for h in pool if h["bound"] and h["slot_id"]==(pointer or {}).get("peer_slot")
                     and h["side"]==(pointer or {}).get("side") and stats(h)[2] and stats(h)[0]==a[0]]
            ranked=sorted(pool,key=lambda h:-stats(h)[1])
            peak=ranked[0]
            if aligned:
                pool.remove(aligned[0]);pool.insert(0,aligned[0]);distinct=True
            elif (scope=="enemy" and peak["bound"] and stats(peak)[2] and
                  stats(peak)[1]>=2*max(1,stats(ranked[1])[1]) and
                  any(s["type"]=="new_status" and s["registered"] and s["frame"]<=a[0] for s in peak["signals"])):
                pool=ranked;distinct=True
            elif (scope in {"enemy","ally"} and peak["bound"] and stats(peak)[2] and
                  all(not h["bound"] for h in ranked[1:]) and stats(peak)[1]>=max(15,3*stats(ranked[1])[1])):
                pool=ranked;distinct=True
    first=pool[0] if pool else {}
    certain=bool(camp and distinct and first.get("bound") and first.get("unit") and stats(first)[2])
    choices=[(h.get("unit") or h["slot_id"],.95 if certain and i==0 else max(.25,.76-.1*i)) for i,h in enumerate(pool)]
    frames=sorted({f for h in pool for s in h["signals"] for f in (s["frame"],s["confirmed_frame"])}) or fallback_frames
    question=review("目标",choices,frames,choices[0][1] if choices else 0,certain,
                    "seat_response" if certain else "insufficient_or_competing_seat_responses")
    if not certain:return None,None,question
    target={"side":camp,"unit":first["unit"],"slot_id":first["slot_id"],"name_source":first["name_source"],
            "method":"rail_aligned_effect","position_evidence":"registered_logical_seat",
            "independent_channels":sorted({"bar" if s["type"] in {"hp","shield","healing"} else s["type"]
                                            for s in first["signals"] if s["registered"]}),
            "effect_xy":next((s["xy"] for s in first["signals"] if s.get("xy")),first["xy"]),
            "scope_inferred_from_impact":scope is None,
            "evidence_frames":sorted({f for s in first["signals"] if s["registered"] for f in (s["frame"],s["confirmed_frame"])})}
    return None,target,question


def peer_pointer(event):
    """Find a contemporaneous, uniquely separated named ring near the tracked input.

    Occluded clicks are permitted to break an effect tie, never to label a
    seat by themselves. Distances are measured at the observed bar scale.
    """
    p=(event or {}).get("target") or {}
    if not p.get("xy") or not p.get("pointer_xy"):return p
    rings=[r for r in event.get("observed_target_rings",()) if r.get("unit") and r.get("slot_id")
           and r.get("side")==p.get("side") and r.get("position_evidence") in
           {"observed_track","joint_selectable_ring_registration","ring_track_registered_to_reference"}]
    lengths=[b["hp_track_px"] for b in event.get("state",{}).get("before",{}).get("slots",()) if b.get("hp_track_px")]
    if not lengths or len(rings)<2:return p
    width=median(lengths)
    ranked=sorted((dist(p["xy"],r["xy"]),i) for i,r in enumerate(rings))
    if ranked[0][0]<=width/2 and ranked[1][0]-ranked[0][0]>=width/2:
        return {**p,"peer_slot":rings[ranked[0][1]]["slot_id"]}
    return p


def basic_candidate(catalog,actor,scope_hit,reads,pre_orb,post_orb,covered,actor_confirmed,selected=None):
    if (not actor_confirmed or not actor or not covered or not scope_hit or pre_orb is None
            or post_orb is None or pre_orb!=post_orb or any(r["kind"]=="skill" for r in reads)):return None
    skills=catalog.skills.get(actor,[])
    basics={r["name"] for r in skills if r.get("slot")==1 and r.get("kind") in {"普攻","basic"} and r.get("scope")=="enemy"}
    competing=any(r.get("slot")!=1 and r.get("availability") not in {"passive","summon"} and
                  ((r.get("scope")=="enemy" and r.get("cost") in (None,0)) or
                   ("time_rift_min_cost" in r and r["time_rift_min_cost"] in (None,0) and
                    r.get("scope") in {"enemy","all_enemies","mixed","unknown"})) for r in skills)
    if len(basics)==1 and selected in (1,None) and (selected==1 or not competing):return next(iter(basics))
    return None
