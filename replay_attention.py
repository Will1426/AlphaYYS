"""Reconstruct observed turns from a registered recording, independently of manual input."""
from bisect import bisect_right
import arena_motion
from cast_lifecycle import observed_lifecycle
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from action_semantics import SCOPED, selectable_skills
from arena_seats import track_bands
from attention_clock import RailClock, dominant_rim, pair_panels, rail_sample, rim_side
from attention_evidence import (affected_seats, basic_candidate, bursts, relative_side, peer_pointer,
                                resolve_target, review)
from attention_readouts import LocalReads, Seats
from battle_hud import REFEREE_NAME
from decision_state import read_orbs
from match_tracker import IconIndex
from replay_viewport import normalized, rect_for
from replay_vision import cjk


def contexts(events,timeline=()):
    # In DecisionReader, match is the snapshot made before reading the click.
    rows=[(e["state"]["before"]["time_s"],e["match"]) for e in events if e["state"]["before"].get("time_s") is not None]
    return sorted([*timeline,*rows],key=lambda x:x[0])


def capture(video,report,catalog,db,context=(),sample_hz=6,viewport_hz=2):
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise OSError(video)
    fps=cap.get(cv.CAP_PROP_FPS)
    step=max(1,round(fps/sample_hz))
    clock=RailClock(fps)
    icons=IconIndex(db,report.get("sha256"))
    ocr=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,rec_batch_num=32)
    reader=LocalReads(db,ocr.text_rec)
    history=contexts(report["events"],context)
    times=[t for t,_ in history]
    states=[]
    opening={}
    pending={}
    geom=Seats()
    battle_seen={}
    previous_mid=None
    misses=0
    windows=report.get("windows_s") or [(0,cap.get(cv.CAP_PROP_FRAME_COUNT)/fps)]
    try:
        for start,end in windows:
            first=max(0,round(start*fps))
            cap.set(cv.CAP_PROP_POS_FRAMES,first)
            for n in range(first,min(round(end*fps)+1,int(cap.get(cv.CAP_PROP_FRAME_COUNT)))):
                if not cap.grab():break
                if (n-first)%step:continue
                ok,raw=cap.retrieve()
                if not ok:continue
                stamp=n/fps
                frame=normalized(raw,rect_for(report["viewport"],round(stamp*viewport_hz)))
                i=bisect_right(times,stamp)-1
                snap=history[i][1] if i>=0 else {}
                # No future names are available during an opening.
                mid=snap.get("match_id",1)
                if mid!=previous_mid:
                    geom=Seats()
                    previous_mid=mid
                    clock.previous=[]
                    reader.previous_icons.clear()
                bands=track_bands(frame)
                allowed=set(n for names in snap.get("roster",{}).values() for n in names)
                face,points=rail_sample(frame,icons,allowed)
                both=all(bands.get(s) for s in ("enemy","ally")) and sum(map(len,bands.values()))>=4
                scene=snap.get("phase")
                # Require two battle-like samples. The opening is scanned on its
                # own even if no enlarged portrait has appeared.
                if mid not in opening and both and (len(points)>=2 or scene=="battle" or min(map(len,bands.values()))>=2):
                    if mid in pending and n-pending[mid]<=step*2:
                        opening[mid]=pending[mid]
                    else: pending[mid]=n
                opening_active=(mid in pending and 0<=n-pending[mid]<=2*fps) or (mid in opening and 0<=n-opening[mid]<=2*fps)
                if scene in ("draft","settlement") and not both:
                    face,points=None,[]
                if (both or len(points)>2) and (mid in opening or both):
                    battle_seen[mid]=n
                active=n-battle_seen.get(mid,-1e9)<fps*1.0
                if not active and not opening_active:
                    clock.step(n,None,mid)
                    clock.previous=[]
                    continue
                rail=clock.track(points,n)
                clock.step(n,face,mid)
                seats=geom.read(frame,bands,snap,stamp)
                # A partial strip alone cannot establish a new match.
                if seats or opening_active:
                    reader.sample(n,frame,seats,opening_active,fps)
                orbs=None
                if face is not None and (n-first)//step%2==0:
                    ov=read_orbs(frame,ocr.text_rec)
                    if ov["current"] is not None:
                        orbs={"current":ov["current"],"progress":ov["progress"],"side":"ally","frame":n}
                for s in seats:s.pop("_icons",None)
                states.append({"frame":n,"match_id":mid,"seats":seats,"rail":rail,"orbs":orbs})
    finally:cap.release()
    reader.flush()
    return {"fps":fps,"sample_step":step,"turns":clock.finish(),"samples":states,
            "matches_opening":opening,"reads":reader.observations,"scans":reader.scans,
            "soul_names":len(reader.souls),"soul_icons":len(reader.art.names)}


def rail_effects(samples, palette=None):
    out=[]
    for s in samples:
        rows=[p for p in s["rail"] if p.get("dy_norm") is not None]
        if len(rows)<3:continue
        drift=float(np.median([p["dy_norm"] for p in rows]))
        for p in rows:
            delta=p["dy_norm"]-drift
            side=rim_side(p.get("colour"),palette)
            if .09<abs(delta)<.45 and p.get("unit") and side:
                out.append({"unit":p["unit"],"side":side,
                            "frame":s["frame"],"kind":"rail_advance" if delta>0 else "rail_delay"})
    return out


def interpret(raw,report,catalog,timeline=()):
    fps=raw["fps"]
    turns=raw["turns"]
    panels=report["events"]
    from turn_geometry import guard_intercept, lock_commanders
    master_locks=lock_commanders(raw,report,catalog)
    paired=pair_panels(turns,panels,fps)
    samples=raw["samples"]
    hud=raw.get("hud_frames")
    hud_stamps=[r["frame"] for r in hud] if hud else []
    previous={}
    for sample in samples:
        for s in sample["seats"]:
            key=(sample["match_id"],s["side"],s["slot_id"],s["view"],s["generation"],s["unit"])
            if not s["slot_id"] or not s["unit"] or s.get("projected"):continue
            last=previous.get(key)
            if last and not s["registered"] and sample["frame"]-last[0]<=raw["sample_step"]*1.5:
                if np.linalg.norm(np.subtract(s["xy"],last[1]))<=6:
                    s["registered"]=True
            if s["registered"]:previous[key]=(sample["frame"],s["xy"])
    stamps=[s["frame"] for s in samples]
    per_match=defaultdict(list)
    from arena_seats import in_player_avatar
    from attention_readouts import visible_enemy_avatars
    avatar_regions={}
    for read in raw["reads"]:
        if read["kind"]=="soul":continue
        index=bisect_right(stamps,read["frame"])-1
        if index>=0:
            sample=samples[index]
            if sample["frame"]==read["frame"] and read.get("box"):
                if index not in avatar_regions:
                    avatar_regions[index]=visible_enemy_avatars(sample.get("seats",()))
                if in_player_avatar(read["box"],avatar_regions[index]):continue
            mid=sample["match_id"]
            per_match[mid].append(read)
    groups=sorted(({**g,"match_id":mid} for mid,rs in per_match.items() for g in bursts(rs,fps)),
                  key=lambda g:g["frames"][0])
    all_questions=[]
    actions=[]
    manual_evidence={}
    palettes=defaultdict(dict)
    palette_support=defaultdict(set)
    portraits=defaultdict(list)
    skill_index=defaultdict(list)
    for owner,skills in catalog.skills.items():
        for entry in skills:
            if entry.get("availability") not in {"passive","summon","granted"} and entry.get("kind")!="被动":
                skill_index[cjk(entry["name"])].append((owner,entry["name"]))
    history=contexts(panels,timeline)
    context_times=[stamp for stamp,_ in history]
    for j,t in enumerate(turns):
        mid=t["match_id"]
        colours=Counter(t["colours"])
        t["colours"]=colours
        rim=dominant_rim(t)
        side=rim_side(rim,palettes[mid])
        panel_indices=paired.get(j,[])
        panel_index=next((i for i in panel_indices if round(panels[i]["time_s"]*fps)==t.get("manual_frame")),None)
        if panel_index is None and len(panel_indices)==1:panel_index=panel_indices[0]
        manual=panels[panel_index] if panel_index is not None else None
        low,high=t["start_frame"],t["end_frame"]
        if t.get("action_class")=="duel_referee":
            clock={"turn_id":f"{mid}/{low}","start_frame":low,"end_frame":high,"fps":fps,
                   "action_class":"duel_referee","executor":REFEREE_NAME,"source":"current_rail_red_hexagon",
                   "control_mode":"system","natural":False,"release_frame":None,"release_basis":"no_cast",
                   "search_anchor_frame":low,"state_frame":None,"portrait_rim_colour":None,
                   "manual_panel_count":len(panel_indices),"unseen_intervals":t.get("unseen_intervals",[])}
            if hud is not None:
                clock["phase"]="system_turn"
            proof={"clock":clock,"actor_side":None,"actor":None,"actor_confirmed":False,"skill_confirmed":False}
            for index in panel_indices:manual_evidence[index]=proof
            actions.append({**clock,"side":None,"actor":None,"skill":None,"scope":None,"counted_turn":False,
                            "target":None,"effect_target":None,"state_before":None,"matched_panel_s":None,
                            "face_box":t.get("face_box"),"boundary":t.get("boundary"),"seat_responses":[],
                            "rail_changes":[],"boundary_observations":[],"reads":[],"fields":[],"proof":proof})
            continue
        local=[s for s in samples[bisect_right(stamps,low-1):bisect_right(stamps,high-1)] if s["match_id"]==mid]
        reads=[g for g in groups if g["match_id"]==mid and low<=g["frames"][0] and g["frames"][-1]<high]
        name_votes=Counter(t["names"])
        rail_name=None
        if name_votes:
            ranking=name_votes.most_common(2)
            if ranking[0][1]>=2 and (len(ranking)==1 or ranking[0][1]>=3*ranking[1][1]):rail_name=ranking[0][0]
        pre_actor=(manual or {}).get("actor_before",{}).get("unit")
        if manual and pre_actor and not rail_name and t.get("manual_frame") is not None:
            visual=manual["actor_before"]
            observed_side=visual.get("side")
            camps=[camp for camp,names in manual["match"].get("roster",{}).items() if pre_actor in names]
            if observed_side is None and len(camps)==1 and (visual.get("evidence") or
                    len({s["slot"] for s in visual.get("skills",()) if s.get("owner")==pre_actor})>=2):
                observed_side=camps[0]
            if (observed_side in {"ally","enemy"} and
                    pre_actor in manual["match"].get("roster",{}).get(observed_side,()) and
                    not (manual["decision_evidence"].get("preclick_controls") or {}).get("conflicting_actor_sources")):
                if side and side!=observed_side:
                    pre_actor=None
                else:
                    side=observed_side
        # A blue tint may occur on other layouts. Learn it only from corroborated
        # friendly manual turns in this match, never from the direction of the camera.
        if manual and pre_actor and rim=="blue" and side!="enemy":
            visual=manual["actor_before"]
            roster=manual["match"].get("roster",{})
            if (pre_actor in roster.get("ally",()) and pre_actor not in roster.get("enemy",())
                    and visual.get("side") in {None,"ally"} and (rail_name==pre_actor or side=="ally")
                    and not (manual["decision_evidence"].get("preclick_controls") or {}).get("conflicting_actor_sources")):
                palette_support[mid].add(low)
                if len(palette_support[mid])>=2:palettes[mid]["blue"]="ally"
                side="ally"
        actor=rail_name or (pre_actor if side and manual and manual["actor_before"].get("side") in {None,side} else None)
        vector=t.get("descriptor")
        if not actor and side and vector is not None:
            matches={}
            for name,ref in portraits[mid,side]:
                matches[name]=max(matches.get(name,0.),float(vector @ ref))
            best=sorted(matches,key=matches.get,reverse=True)
            if best and matches[best[0]]>=.90 and (len(best)==1 or matches[best[0]]-matches[best[1]]>=.09):
                rail_name=actor=best[0]
        if pre_actor and rail_name and pre_actor!=rail_name and manual:actor=None
        if not side and rail_name:
            seen={s["side"] for a in local[:2] for s in a["seats"] if s["unit"]==rail_name and s["registered"]}
            if len(seen)==1:side=seen.pop()
        # A manual match with a red active portrait is ambiguous (e.g. a
        # controlled enemy), never an ordinary player policy example.
        native=[]
        if manual:
            release=round(manual["time_s"]*fps)
        else:
            native=[r["frames"][0] for r in reads if r["kind"]=="skill" and r["side"]==side]
            release=min(native) if native else min(high-1,low+raw["sample_step"]*2)
        life=None
        if hud is not None:
            interval=hud[bisect_right(hud_stamps,low-1):bisect_right(hud_stamps,high-1)]
            # A one-frame dialog may immediately precede reacquisition of the rail.
            before_dialog=[h for h in hud[bisect_right(hud_stamps,low-round(.35*fps)):bisect_right(hud_stamps,low-1)]
                           if h.get("exit_dialog")]
            cues=[{**r,"active_title":any((not actor or owner==actor) for owner,_ in skill_index.get(cjk(r["name"]),()))}
                  if r["kind"]=="skill" else r for r in reads]
            context=interval
            if manual:
                # Observe the adjacent open and two closed pixels even at a rail boundary.
                # Only a release inside this holder interval can be accepted.
                context=hud[bisect_right(hud_stamps,low-5):bisect_right(hud_stamps,high+2)]
            life=observed_lifecycle(before_dialog+context,local,cues,side,release if manual else None,
                                    fps,raw["sample_step"],bounds=(low,high))
            if life["release_frame"] is not None:release=life["release_frame"]
        def after_release(r):
            end=(life or {}).get("settlement_frame") or high
            return release<=r["frames"][0] and r["frames"][-1]<min(high,end)
        following=[r for r in reads if after_release(r)]
        slots=[s for a in local if a["frame"]<=release for s in a["seats"] if s.get("registered") and s["unit"]]
        options=[]
        closed_casts=set()
        ci=bisect_right(context_times,low/fps)-1
        snapshot=history[ci][1] if ci>=0 and history[ci][1]["match_id"]==mid else {}
        roster=snapshot.get("roster_evidence",{}).get(side,{})
        locked={name for name,source in roster.items() if source!="draft_preview"}
        for r in following:
            if r["kind"]!="skill" or side!=r["side"] or not side:continue
            entries=skill_index[r["name"]]
            owners={owner for owner,_ in entries}
            possible={s["unit"] for s in slots if s["side"]==side} | locked
            compatible=owners & possible
            if actor in owners:compatible={actor}
            for owner in compatible:
                if r["unit"] and r["unit"]!=owner:continue
                for name in {name for unit,name in entries if unit==owner}:
                    other_side=relative_side(side,"enemy")
                    exact=(r["raw_text"] or "").strip()==r["name"] and r["ocr_score"]>=.92 and r["localized_to_bar"]
                    other_names=snapshot.get("roster",{}).get(other_side,())
                    independent=bool(exact and len(owners)==1 and (r["unit"]==owner or rail_name==owner
                                     or owner in locked and owner not in other_names and r["side"]==side))
                    options.append(({**r,"name":name,"owner_corroborated_title":independent},owner))
                    if independent:closed_casts.add((owner,name))
                    if len(owners)==1 and owner in locked and r["slot_id"] and r["status"]=="high-confidence":
                        closed_casts.add((owner,name))
        confirmed={(o,r["name"]) for r,o in options if (r["status"]=="high-confidence" or r["owner_corroborated_title"]) and
                   (r["unit"]==o or rail_name==o or pre_actor==o or (o,r["name"]) in closed_casts)}
        skill=None
        skill_high=False
        skill_frames=[]
        skill_method=None
        if len(confirmed)==1:
            owner,skill=confirmed.pop()
            if actor and actor!=owner:skill=None
            else:
                actor,skill_high=owner,True
                skill_method="repeated_localized_title" if any(r["status"]=="high-confidence" for r,o in options
                            if o==owner and r["name"]==skill) else "exact_local_title_and_independent_owner"
                skill_frames=sorted({f for r,o in options if o==owner and r["name"]==skill
                                    and (r["status"]=="high-confidence" or r["owner_corroborated_title"]) for f in r["frames"]})
        if manual and side=="ally" and not skill and actor and actor==manual.get("actor"):
            evidence=manual["decision_evidence"]
            exact={o.get("text") for o in evidence.get("native_titles",()) if o.get("score",0)>=.84
                   and release<=round((manual["time_s"]+o["offset"])*fps)<high}
            skill=manual.get("skill")
            skill_high=bool(skill and cjk(skill) in exact and pre_actor==actor and
                            not (evidence.get("preclick_controls") or {}).get("conflicting_actor_sources"))
            skill_frames=sorted({round((manual["time_s"]+o["offset"])*fps) for o in evidence.get("native_titles",())
                                if skill and cjk(skill)==o.get("text") and o.get("score",0)>=.84
                                and release<=round((manual["time_s"]+o["offset"])*fps)<high})
            skill_method="native_title_and_pre_actor" if skill_high else None
        border=(((manual or {}).get("decision_evidence") or {}).get("preclick_controls") or {}).get("last_selected_border_candidate") or {}
        if life and life.get("selected_border") and manual and pre_actor:
            border={**life["selected_border"],"unit":pre_actor}
        if (life and life.get("control_mode")=="manual" and side=="ally" and actor and border.get("unit")==actor and
            border.get("skill") in selectable_skills(catalog,[actor]) and border.get("first_closed_frame")==release and
            border.get("last_visible_frame")==release-1 and border.get("support_frames",0)>=2 and
            (not skill or skill==border["skill"])):
            skill,skill_high,skill_method,skill_frames=border["skill"],True,"last_selected_border",[release-2,release-1]
        row=next((r for r in catalog.skills.get(actor,()) if r["name"]==skill),{})
        scope=row.get("scope") if skill_high else None
        if skill_high and manual and manual.get("actor")==actor and manual.get("skill")==skill:
            scope=(manual.get("version") or {}).get("historical_scope_verified") or scope
        if skill_high and row.get("selection_scope"):scope=row["selection_scope"]
        pointer=peer_pointer(manual)
        rail_moves=rail_effects(local,palettes[mid])
        boundary_events=[]
        if j+1<len(turns) and turns[j+1]["match_id"]==mid and turns[j+1]["start_frame"]==high:
            # A repeat portrait alone also occurs on normal speed laps. Record
            # a visible repeat as weak evidence; never infer a granted turn here.
            nxt=Counter(turns[j+1]["names"])
            if actor and actor in nxt and nxt[actor]>=2:
                boundary_events.append({"kind":"immediate_repeat_turn","unit":actor,"side":side,"frame":high,
                                        "status":"uncertainty","reason":"extra_turn_or_natural_lap"})
        response_end=release+round(fps*2.5)
        hits=affected_seats([s for s in local if s["frame"]<=response_end],release,
                            [r for r in following if r["frames"][-1]<=response_end],
                            [m for m in rail_moves if m["frame"]<=response_end],raw["sample_step"])
        for sample in local:
            beam=sample.get("target_beam")
            if not beam or not release-1<=sample["frame"]<=response_end or not beam["registered"]:continue
            hit=next((h for h in hits if h["side"]==beam["side"] and h["slot_id"]==beam["slot_id"] and h["unit"]==beam["unit"]),None)
            if hit:
                hit["signals"].append({"type":"target_beam","registered":True,"magnitude":0,
                    "frame":max(release,sample["frame"]),"confirmed_frame":max(release,sample["frame"]),"xy":beam["xy"]})
                if pointer is None:pointer={}
                pointer={**pointer,"peer_slot":beam["slot_id"],"side":beam["side"]}
        scene_motion=[{**s["scene_motion"],"frame":s["frame"]} for s in local if s.get("scene_motion")
                      and low<=s["scene_motion"]["from_frame"]<s["frame"]<=response_end]
        moving=any(m["kind"] in ("field_motion","camera_pan") for m in scene_motion)
        hits=arena_motion.target_evidence(hits,moving)
        fallback=[s["frame"] for s in local[:1]] or [low]
        # A catalog-compatible but unconfirmed panel title may narrow the
        # recipient camp. It cannot supply a confirmed skill for Tier A.
        search_scope=scope
        if not search_scope and manual and manual.get("actor") and manual.get("skill"):
            hint=next((r for r in catalog.skills.get(manual["actor"],()) if r["name"]==manual["skill"]),{})
            if hint:search_scope=hint.get("selection_scope") or (manual.get("version") or {}).get("historical_scope_verified") or hint.get("scope")
        guard=None
        if not moving and search_scope in (None,"enemy") and (life is None or life.get("phase")=="cast"):
            guard=guard_intercept(local,release,side,raw["sample_step"],fps)
        if guard:
            # A conflicting independently observed command blocks inference from an animated response.
            if (pointer or {}).get("peer_slot") not in (None,guard["primary_slot"]):guard=None
        if guard:
            following=following+[{"kind":"damage_share","name":"援护","side":guard["side"],"slot_id":guard["primary_slot"],
                "frames":guard["frames"][1:],"geometry":guard,"status":"high-confidence"}]
        effect,target,q=resolve_target(search_scope,side,actor,hits,following,pointer,fallback)
        before=[s for s in local if s["frame"]<release]
        after=[s for s in local if release<=s["frame"]<high]
        if not skill_high and actor and side and before and after:
            _,single,_=resolve_target("enemy",side,actor,hits,following,pointer,fallback)
            struck=[h for h in hits if h["side"]==relative_side(side,"enemy") and
                    any(s["type"] in {"hp","shield","number"} for s in h["signals"])]
            if len(struck)!=1 or not single or single["slot_id"]!=struck[0]["slot_id"]:single=None
            def balance(rows):
                vals={s["orbs"]["current"] for s in rows if s.get("orbs") and s["orbs"]["side"]==side}
                return next(iter(vals)) if len(vals)==1 else None
            end=min(high-1,release+round(fps*.9))
            scans=[n for n in raw["scans"] if release<=n<=end]
            covered=(end-release>=.65*fps and len(scans)>=3 and
                     max(np.diff([release,*scans,end]),default=0)<=raw["sample_step"]*1.5)
            selected=(manual or {}).get("decision_evidence",{}).get("selected_slot")
            orb_reads=[s["orbs"] for s in before[-3:]+after[:4] if s.get("orbs") and s["orbs"]["side"]==side]
            quiet=(len(orb_reads)>=3 and all(a.get("progress") is not None and b.get("progress") is not None
                   and b["progress"]>=a["progress"] and b["frame"]-a["frame"]<=2.5*raw["sample_step"]
                   for a,b in zip(orb_reads,orb_reads[1:])) and not any(r["kind"]=="soul" for r in reads))
            basic=basic_candidate(catalog,actor,single,reads,balance(before[-3:]),balance(after[:4]),covered and quiet,
                                  bool(rail_name==actor or pre_actor==actor),selected)
            if basic:
                skill,skill_high,scope=basic,True,"enemy"
                skill_method="no_banner_stable_orbs_single_response"
                skill_frames=single["evidence_frames"]
                effect,target,q=resolve_target(scope,side,actor,hits,following,pointer,fallback)
        qs=[q]
        s_options=[(skill,.95 if skill_high else .7)] if skill else [(r["name"],r["score"]) for r,o in options]
        if not s_options and actor:
            s_options=[(r["name"],0.) for r in catalog.skills.get(actor,()) if r.get("availability") not in {"passive","summon"}]
        ungrounded_enemy=(side=="enemy" and not q["candidates"] and
                          (moving or not (native or manual)))
        if ungrounded_enemy:
            q["reason"]="camera_motion_without_target_evidence" if moving else "enemy_target_without_cast_or_seat_evidence"
        elif not q["candidates"]:
            available={s["unit"] or s["slot_id"] for sample in local[-2:] for s in sample["seats"]
                       if s["slot_id"] and (not scope or s["side"]==relative_side(side,scope))}
            q["candidates"]=[{"value":n,"score":0.0} for n in sorted(available)]
        owners=[actor] if actor else [name for name,_ in name_votes.most_common(2)]
        closed=selectable_skills(catalog,owners)
        if closed:
            s_options=[(n,score) for n,score in s_options if n in closed]
            s_options+= [(n,0.) for n in closed if n not in {v for v,_ in s_options}]
        skill_review_frames=skill_frames or [n for r,_ in options for n in r["frames"]] or fallback
        skill_reason="localized_title_or_corroborated_basic" if skill_high else "missing_or_conflicting_title"
        border=((manual or {}).get("decision_evidence") or {}).get("preclick_controls",{}).get("last_selected_border_candidate")
        if (not skill and not options and border and border.get("skill") and side=="ally" and
                actor==border.get("unit") and low<=border["last_visible_frame"]<border["first_closed_frame"]<high):
            # Surface this uncalibrated hint for review; keep machine skill and training gates untouched.
            s_options=[(border["skill"],0.)]+[(name,score) for name,score in s_options if name!=border["skill"]]
            skill_review_frames=[border["last_visible_frame"],border["first_closed_frame"]]
            skill_reason="candidate_from_last_selected_border"
        qs.append(review("技能",list(dict.fromkeys(s_options)),skill_review_frames,
                         .95 if skill_high else .65 if skill else 0,skill_high,skill_reason))
        if not q.get("status")=="high-confidence":
            wanted=relative_side(side,search_scope)
            rosters=snapshot.get("roster",{})
            names=[n for camp,team in rosters.items() if not wanted or camp==wanted for n in team]
            from catalog_time_rift import GUARDIAN_TITLES
            names+=[unit for unit,owner in getattr(catalog,"summon_target_owners",{}).items() if owner in names]
            names+=[guardian for owner,guardian in GUARDIAN_TITLES.values() if owner in names]
            q["candidates"].extend({"value":n,"score":0.0} for n in dict.fromkeys(names)
                                   if n not in {x["value"] for x in q["candidates"]})
        if not actor:
            actor_options=[(n,min(.80,k/(sum(name_votes.values()) or 1))) for n,k in name_votes.most_common()]
            if not actor_options:actor_options=[(n,0.) for n in sorted(locked)]
            qs.append(review("施法者",actor_options,
                             fallback,reason="rail_identity_unconfirmed"))
        for r in following:
            if r["kind"]=="resist":
                qs.append(review("抵抗",[(r["name"],r["score"])],r["frames"],r["score"],r["status"]=="high-confidence"))
        from catalog_time_rift import observed_identity
        participants=set(locked) | {n for team in snapshot.get("roster",{}).values() for n in team}
        special,executor=observed_identity(following,catalog,participants)
        turn_id=f"{mid}/{low}"
        if life and life["phase"]!="cast":qs=[]
        for item in qs:all_questions.append({**item,"match_id":mid,"turn_id":turn_id})
        ready=[(a,b) for a,b in zip(before,before[1:]) if a.get("panel_ready") and b.get("panel_ready")
               and b["frame"]-a["frame"]==raw["sample_step"]]
        precast=ready[-1][1] if ready and side=="ally" else None
        prestate=precast or (before[0] if before else None)
        state_frame=prestate["frame"] if prestate else None
        if manual:
            pre_s=manual["state"]["before"].get("time_s")
            state_frame=round(pre_s*fps) if pre_s is not None else None
        observed_release=life["phase"]=="cast" if life else bool(manual or native)
        align={"turn_id":turn_id,"start_frame":low,"end_frame":high,
               "release_frame":release if observed_release else None,"search_anchor_frame":release,"state_frame":state_frame,
               "fps":fps,"commander_seats":{lock["side"]:lock["unit"] for lock in master_locks if lock["match_id"]==mid},
               "source":t.get("source","enlarged_rail"),"manual_panel_count":int(manual is not None),"panel_proposal_count":len(panel_indices),
               "release_basis":"observed_panel" if manual else "local_title" if native else "response_search_anchor",
               "portrait_rim_colour":rim,
               "unseen_intervals":t.get("unseen_intervals",[])}
        if life:
            align.update(life)
        if special:
            align.update(action_class=special,executor=executor,natural=False)
        verify_frames=(target or {}).get("evidence_frames",[])
        proof={"clock":align,"actor_side":side,"actor":actor,"skill":skill,"scope":scope,"skill_confirmed":skill_high,
               "actor_confirmed":bool(actor and (rail_name==actor or side=="ally" and pre_actor==actor or (actor,skill) in closed_casts)),
               "target":target,"effect_target":effect,"response_frames":verify_frames,"scene_motion":scene_motion,
               "skill_method":skill_method,"skill_frames":skill_frames,"precast_ready":precast is not None}
        if guard:proof["guard_intercept"]=guard
        if actor and side and vector is not None and proof["actor_confirmed"] and skill_high:
            portraits[mid,side].append((actor,vector))
        if manual:manual_evidence[panel_index]=proof
        for i in panel_indices:
            if i!=panel_index:manual_evidence[i]={"clock":{**align,"phase":"duplicate_holder_proposal"}}
        counted=t.get("boundary")!="reacquired_same_face" or bool(manual or skill_high)
        if special=="time_rift":counted=False
        actions.append({**align,"side":side,"actor":actor,"skill":skill if skill_high else None,"scope":scope,"counted_turn":counted,
                        "target":target,"effect_target":effect,"matched_panel_s":manual["time_s"] if manual else None,
                        "boundary":t.get("boundary"),"face_box":t.get("face_box"),"reconnections":t.get("reconnections",0),
                        "state_before":({"frame":prestate["frame"],"seats":[{**s,"unit":None,"name_source":None} if s.get("identity_retrospective")
                                      else s for s in prestate["seats"]],"rail":prestate["rail"],
                                         "orbs":prestate.get("orbs")} if prestate else None),
                        "seat_responses":hits,"rail_changes":rail_moves,"boundary_observations":boundary_events,
                        "reads":following,"fields":qs,"proof":proof})
    for r in groups:
        if r["kind"]!="soul":continue
        turn=next((t for t in actions if t["start_frame"]<=r["frames"][0]<=r["frames"][-1]<t["end_frame"]),None)
        r["phase"]="opening" if r["opening"] else ("caster" if turn and r["unit"] and r["unit"]==turn["actor"] and r["side"]==turn["side"] else
            "response" if turn and r["side"] and turn["side"] and r["side"]!=turn["side"] else "unassigned")
        r["turn_id"]=turn["turn_id"] if turn else None
        all_questions.append({**review("御魂",r.get("review_options") or [(r["name"],r["score"])],r["frames"],r["score"],r["status"]=="high-confidence",
                                      "+".join(r["channels"])),"evidence_box":r["box"],"peak_frame":r["peak_frame"],
                              "ocr_raw":r["raw_text"],"icon_box_game":r.get("icon_box"),
                              "match_id":r["match_id"],"turn_id":r["turn_id"],"phase":r["phase"]})
    for i,e in enumerate(panels):
        if i in manual_evidence or hud is not None:continue
        frame=round(e["time_s"]*fps)
        turn_id=f"panel/{frame}"
        m=e.get("match") or {}
        for field,key in (("施法者","actor"),("技能","skill"),("目标","target")):
            value=e.get(key)
            if key=="target":value=(value or {}).get("unit")
            choices=[(value,.55)] if value else []
            if not choices and key=="target":choices=[(n,0.) for names in m.get("roster",{}).values() for n in names]
            all_questions.append({**review(field,choices,[frame],.55 if value else 0.,reason="panel_without_unique_rail_interval"),
                                  "match_id":m.get("match_id"),"turn_id":turn_id})
    return {"fps":fps,"sample_step":raw["sample_step"],"opening_start_frames":raw["matches_opening"],
            "commander_locks":master_locks,"soul_dictionary_size":raw["soul_names"],"soul_icon_count":raw["soul_icons"],"turns":actions,
            "dense_scan":raw.get("dense_scan",{}),
            "popup_rescans":raw.get("popup_rescans",{}),
            "rail_observations":[{"frame":s["frame"],"match_id":s["match_id"],"positions":s["rail"]} for s in samples if s["rail"]],
            "soul_triggers":[r for r in groups if r["kind"]=="soul"],"review_items":all_questions},manual_evidence
