"""Reconstruct manual choices from a chronological match and its published skill catalog."""
if __name__=="__main__":
    from replay_gpu import default_entry
    default_entry()

import argparse
from collections import Counter
import hashlib
import json
from math import dist
from pathlib import Path

import cv2 as cv
import numpy as np

from action_semantics import SCOPED
from battle_hud import evidence
from catalog import ROOT, DEFAULT_DB
from replay_version import add_date_args, replay_database, video_dates
from replay_scope import check_source
from decision_tiers import MatchResults, grade
from decision_catalog import DecisionCatalog
from decision_evidence import NativeTitles, button_actor_candidates, button_panel, display_skills, infer_skill
from decision_casts import FieldTitles
from decision_draft_rounds import DraftRounds
from decision_match_appearance import MatchAppearance
from decision_actor_clusters import MatchActorClusters
from decision_panel_actor import PanelActorMemory, panel_signature
from decision_pointer import disappearing_rings, stable_pointer
from decision_pointer_motion import MotionTargetReader
from decision_public_icons import PublicSkillIcons, refine_layout
from decision_draft_portraits import DraftPortraits
from decision_preclick_panel import last_border_candidate, refine_panel, remember_selected_title, selected_skill_proof
from decision_faceoff_art import DecisionFaceoffArt
from decision_state import extract_state
from decision_viewport import panel_strength, recover_viewport
from decision_panel_geometry import align_panel_frames, panel_closes
from match_tracker import MatchTracker
from replay_actions import SelectionReader
from replay_analyze import atomic_text
from replay_viewport import FULL, normalized, rect_for, read_frame, detect_viewport, map_game_point, viewport_status
from replay_vision import scene as classify_scene
class DecisionReader:
    def __init__(self, db=DEFAULT_DB):
        self.catalog = DecisionCatalog(db)
        self.source_fps = 30.
        self.actor_clusters = MatchActorClusters()
        self.match_key = None
        self.learned_slots = {}
        self.titles = NativeTitles()
        self.field_titles = FieldTitles(self.catalog, self.titles.ocr.text_rec)
        self.draft_rounds = DraftRounds(self.catalog,self.titles.ocr.text_rec)
        self.appearance = MatchAppearance()
        self.panel_actors = PanelActorMemory(self.catalog)
        self.pick_portraits = DraftPortraits()
        self.prior_slot_evidence = {}
        self.public_icons = PublicSkillIcons(self.catalog)
        self.faceoff_art = DecisionFaceoffArt()
        self.faceoff_evidence = {}
        with np.load(ROOT/"data"/"replay-ui.npz") as ui, np.load(ROOT/"data"/"target-rings.npz") as rings:
            self.hud = dict(ui)
            self.pointer = SelectionReader(ui, rings)
        self.motion = MotionTargetReader(self.pointer)
        with np.load(ROOT/"data"/"viewport-anchors.npz") as extra:
            self.hud.update(extra)
    def select(self, pre, post, cursors):
        hands = [p[0] for p in cursors if p and p[1]>=.62]
        if len(hands)<2:
            return None
        tip = np.median(hands,axis=0)
        if sum(dist(tip,p)<=12 for p in hands)<2 or not 135<=tip[0]<=719 or not 90<=tip[1]<=443:
            return None
        rings = disappearing_rings(pre,post)
        near = []
        for ring in rings:
            d = dist(ring["xy"],tip)
            if d>36:
                continue
            # Other circles of the same colour disappearing simultaneously are
            # evidence against ordinary moving costumes or damage text.
            peers = [r for r in rings if r["side"]==ring["side"] and dist(r["xy"],ring["xy"])>=35
                     and abs(r["xy"][1]-ring["xy"][1])<=115 and r["colour_change"]>=17]
            if not peers and ring["colour_change"]<40:
                continue
            near.append((ring["colour_change"]-.38*d,ring))
        near.sort(key=lambda a:-a[0])
        if not near or (len(near)>1 and near[0][0]-near[1][0]<5):
            return None
        ring = near[0][1]
        return {**ring, "pointer_xy":np.rint(tip).astype(int).tolist()}

    def unique_tap(self,frames,tracker,post):
        """For touch video, require a unique expanding click outline on a selectable seat."""
        if -.10 not in frames:
            return None
        before=frames[-.10]
        candidates=[]
        angles=np.linspace(0,2*np.pi,64,endpoint=False)
        radii=np.arange(8,25)[:,None]
        xx=np.rint(radii*np.cos(angles)).astype(int)
        yy=np.rint(radii*np.sin(angles)).astype(int)
        for ring in disappearing_rings(before,post):
            x,y=ring["xy"]
            if not tracker.locate(ring["side"],[x,y]):
                continue
            if not self.pointer.ring_at(before,[x,y],radius=6,tracking=ring["side"]):
                continue
            observed=[]
            for dt in (-.05,-.03,.0,.03,.07,.13):
                if dt not in frames:
                    continue
                crop=frames[dt][y-26:y+27,x-26:x+27]
                if crop.shape[:2]!=(53,53):
                    continue
                gray=cv.cvtColor(crop,cv.COLOR_BGR2GRAY)
                edges=cv.dilate(cv.Canny(gray,55,130),np.ones((2,2),np.uint8))
                support=(edges[26+yy,26+xx]>0).mean(axis=1)
                radius=int(np.argmax(support))+8
                if max(support)>=.76:
                    observed.append(radius)
            if len(observed)>=3 and observed[-1]-observed[0]>=6 and min(np.diff(observed))>=-1:
                candidates.append({**ring,"method":"unique_expanding_tap_on_visible_ring","radii_px":observed})
        return candidates[0] if len(candidates)==1 else None

    def cursor_seat(self,images,pre,post,tracker):
        """Require a repeatable cursor and independent ring or seat evidence."""
        points=stable_pointer(images)
        for image in images:
            result=self.pointer.cursor_at(image)
            if result and result[1]>=.72:
                hands=[r[0] for r in (self.pointer.cursor_at(f) for f in images) if r and r[1]>=.72]
                if len(hands)>=2 and max(dist(hands[0],q) for q in hands)<=10:
                    points.append((.98,np.rint(np.median(hands,axis=0)).astype(int).tolist()))
                break
        if not points:
            return None
        changes=disappearing_rings(pre,post)
        found=[]
        for strength,xy in points:
            choices=[]
            for side in ("ally","enemy"):
                seat=tracker.locate(side,xy,frame=pre)
                match=self.pointer.ring_at(pre,xy,radius=22,tracking=side)
                nearby=[v for v in changes if v["side"]==side and dist(xy,v["xy"])<=24]
                if not match and not nearby:
                    continue
                if match:
                    center=list(match[0])
                    quality=match[2]
                else:
                    center=min(nearby,key=lambda v:dist(xy,v["xy"]))["xy"]
                    quality=.42
                seat=tracker.locate(side,center,frame=pre) or seat
                if not seat:
                    continue
                score=strength+.25*bool(match)+.22*bool(nearby)+.15*quality-dist(xy,center)/90
                choices.append((score,center,side))
            if choices:
                score,center,side=max(choices)
                found.append((score,{"xy":center,"pointer_xy":xy,"method":"cursor_and_selectable_seat","side":side}))
        found.sort(key=lambda v:-v[0])
        if not found or (len(found)>1 and dist(found[0][1]["xy"],found[1][1]["xy"])>27 and found[0][0]-found[1][0]<.13):
            return None
        return found[0][1]


    def read(self, time, frames, native_titles, tracker, panel_registration=None):
        pre_samples=[(time+k,frames[k]) for k in (-.25,-.18,-.10,-.05) if k in frames]
        post_images=[frames[k] for k in (.07,.13,.20) if k in frames]
        if len(pre_samples)<2 or not post_images:
            return None
        images=[f for _,f in pre_samples]
        pre=np.median(images,axis=0).astype(np.uint8)
        post=np.median(post_images,axis=0).astype(np.uint8)
        visual=tracker.actor(pre)
        panel_images,panel_rect=align_panel_frames(images,panel_registration)
        panel,selected=button_panel(panel_images,registered=True,registration=panel_registration)
        panel_images,panel_rect,panel,selected,preclick_controls=refine_panel(
            images,panel_images,panel_rect,panel,selected,self.titles.ocr.text_rec)
        flags=evidence(pre,self.hud)["visible"]
        corroborated=(panel_registration or {}).get("verification",{})
        fitted_battle=bool(corroborated.get("visible_rail_icons",0)>=3 and corroborated.get("orb_score",0)>=.72)
        if sum(flags.values())<2 and not (len(panel)>=2 and (visual["unit"] or flags["turn_order"] or fitted_battle)):
            return None
        for stamp,frame in (pre_samples[0],pre_samples[-1]):
            if stamp>tracker.clock:
                tracker.observe(stamp,frame,"battle")
        visual=tracker.actor(pre)
        roster=tracker.snapshot()
        picked=self.pick_portraits.identify(roster["match_id"],time,images,roster["locked_picks"])
        if picked:
            if visual.get("unit") in (None,picked["unit"]):
                visual={**visual,"unit":picked["unit"],"side":picked["side"],
                        "evidence":{**visual["evidence"],"confirmed_pick_card_to_enlarged_rail":picked}}
            else:
                preclick_controls["conflicting_actor_sources"]=[visual["unit"],picked["unit"]]
                visual={**visual,"unit":None,"side":None}
        possible_actors=button_actor_candidates(self.catalog,roster["roster"])
        art=self.public_icons.identify(panel_images,panel,possible_actors)
        if art and "conflicting_actor_sources" not in preclick_controls and visual.get("unit") in (None,art["unit"]):
            visual={**visual,**art}
            tracker.confirm_roster("ally",[art["unit"]],"pre_click_public_skill_icons")
            roster=tracker.snapshot()
        roster["faceoff_evidence"]=dict(self.faceoff_evidence.get(roster["match_id"],{}))
        self.actor_clusters.observe(roster["match_id"],time,pre,np.median(panel_images,axis=0).astype(np.uint8),panel)
        sig=panel_signature(panel_images,panel)
        if not visual.get("unit") and "conflicting_actor_sources" not in preclick_controls:
            panel_actor=self.panel_actors.identify(roster["match_id"],time,sig,button_actor_candidates(self.catalog,roster["roster"]))
            if panel_actor:
                visual={**visual,**panel_actor}
        if self.match_key != roster["match_id"]:
            self.match_key=roster["match_id"]
            self.learned_slots.clear()
            self.prior_slot_evidence.clear()
        pointer_frames=[frames[k] for k in (-.27,-.18,-.10) if k in frames]
        reference=np.median(pointer_frames,axis=0).astype(np.uint8)
        raw_target=self.select(reference,post,[self.pointer.cursor_at(f) for f in pointer_frames])
        if raw_target is None:
            raw_target=self.select(pre,post,[self.pointer.cursor_at(f) for f in images])
        if raw_target is None:
            raw_target=self.unique_tap(frames,tracker,post)
        if raw_target is None:
            raw_target=self.cursor_seat(images,pre,post,tracker)
        if raw_target is None and all(k in frames for k in (-.50,-.40,-.27)):
            earlier=[frames[k] for k in (-.50,-.40,-.27)]
            early=np.median(earlier,axis=0).astype(np.uint8)
            if panel_strength(early)>=.84:
                raw_target=self.cursor_seat(earlier,early,post,tracker)
        raw_target,pointer_evidence=self.motion.read(frames,roster["slots"],disappearing_rings,raw_target)
        offered=[]
        if raw_target:
            candidates=[]
            for ring in [raw_target]+disappearing_rings(pre,post):
                xy=ring["xy"]
                if ring["side"]!=raw_target["side"] or any(dist(xy,r["xy"])<25 for r in candidates):
                    continue
                if ring is not raw_target and not self.pointer.ring_at(pre,xy,radius=6,tracking=ring["side"]):
                    continue
                candidates.append(ring)
            registered=tracker.register_rings(candidates,pre)
            for ring in candidates:
                xy=ring["xy"]
                slot=registered.get((int(xy[0]),int(xy[1]),ring["side"])) or tracker.locate(ring["side"],xy,frame=pre) or {}
                offered.append({"xy":xy,"side":ring["side"],"unit":slot.get("unit"),"slot_id":slot.get("slot_id"),
                                "position_evidence":slot.get("position_evidence"),"name_source":slot.get("name_source")})
            raw_target.update(unit=offered[0]["unit"],slot_id=offered[0]["slot_id"])
            raw_target.update(position_evidence=offered[0]["position_evidence"],name_source=offered[0]["name_source"])
            if raw_target.get("target_icon_occluded"):
                raw_target.update(unit=None,name_source=None)
            raw_target.setdefault("method","pointer_ring_and_match_slot")
        side=raw_target["side"] if raw_target else None
        if not side:
            # Independent, disappearing corroborated circles can establish side without a click coordinate.
            sides=Counter(r["side"] for r in disappearing_rings(pre,post)
                          if self.pointer.ring_at(pre,r["xy"],radius=5,tracking=r["side"]))
            if len(sides)==1 and max(sides.values())>=2:
                side=next(iter(sides))
        history=[frames[k] for k in (-.50,-.33,-.25) if k in frames]
        observations=self.titles.read(pre,native_titles,history=history)
        pre_actor=visual.get("unit")
        layout=display_skills(self.catalog,pre_actor,panel,self.learned_slots.get(pre_actor,{}),roster["roster"])
        layout=refine_layout(layout,pre_actor,art)
        preclick_controls["selected_skill"]=selected_skill_proof(
            pre_actor,selected,layout,self.prior_slot_evidence,art,time-.25)
        border=last_border_candidate(frames.get("native_pointer_frames"),time,self.source_fps,
                                     panel,panel_rect,panel_registration,preclick_controls)
        if border:
            if (selected in (None,border["slot"]) and not preclick_controls.get("conflicting_selection")
                    and not preclick_controls.get("conflicting_actor_sources")):
                identity=selected_skill_proof(pre_actor,border["slot"],layout,self.prior_slot_evidence,art,time-.25)
                if identity:
                    border.update(unit=identity["unit"],skill=identity["skill"])
            preclick_controls["last_selected_border_candidate"]=border
        actor,name,method,obs=infer_skill(self.catalog,pre_actor,roster["roster"],selected,side,observations,layout,
                                          panel=panel,roster_evidence=roster["roster_evidence"],fps=self.source_fps,
                                          target_confirmed=bool(raw_target and raw_target.get("xy")))
        self.panel_actors.remember(roster["match_id"],time,sig,actor,name,method,selected,observations,
                                   fps=self.source_fps,visual_evidence=visual.get("evidence",{}))
        after=[(time+k,frames[k]) for k in (1.5,1.75,2.,2.25,2.5)
               if k in frames and sum(evidence(frames[k],self.hud)["visible"].values())>=2]
        state=extract_state(pre_samples,after,roster["slots"],recognizer=self.titles.ocr.text_rec)
        tracker.label_order(images[-1],state["before"]["action_order"])
        current=state.get("before",{}).get("orbs",{}).get("current")
        panel_pre=pre if panel_images[0] is images[0] else np.median(panel_images,axis=0).astype(np.uint8)
        costs=self.titles.ocr.text_rec([cv.resize(panel_pre[462:477,b["x"]-1:b["x"]+13],(44,45)) for b in panel])[0] if panel else []
        options=self.alternatives(panel,layout,pre_actor,roster,current,costs)
        by_actor={}
        candidate_sources=button_actor_candidates(self.catalog,roster["roster"]) if not pre_actor else {}
        for owner in candidate_sources:
            possible=display_skills(self.catalog,owner,panel,self.learned_slots.get(owner,{}),roster["roster"])
            by_actor[owner]=self.alternatives(panel,possible,owner,roster,current,costs)
        reconstructed=None
        if actor and actor!=pre_actor:
            layout=display_skills(self.catalog,actor,panel,self.learned_slots.get(actor,{}),roster["roster"])
            reconstructed=self.alternatives(panel,layout,actor,roster,current,costs)
        if obs and actor:
            if selected and any(s["name"]==name for s in layout.get(selected,())):
                self.learned_slots.setdefault(actor,{})[selected]=name
                if method=="native_title":
                    remember_selected_title(self.prior_slot_evidence,actor,name,selected,time,observations,self.source_fps)
            tracker.remember_actor(actor,pre)
            x,y,r,b=obs["box"]
            when,sample=min(native_titles,key=lambda pair:abs(pair[0]-obs["offset"]))
            from action_semantics import SCOPED
            scopes={s["scope"] for s in self.catalog.skills.get(actor,()) if s["name"]==name}
            recipient=None if scopes and scopes<=SCOPED else raw_target
            tracker.bind_choice(actor,[(x+r)/2,(y+b)/2],time+when,recipient,sample,visual,pre_frame=pre)
        selected_side=raw_target["side"] if raw_target else None
        peers=pointer_evidence.get("peer_rings",{})
        if not selected_side and obs and name and actor and side in ("enemy","ally"):
            from replay_vision import cjk
            scopes={s["scope"] for s in self.catalog.skills.get(actor,()) if s["name"]==name}
            opposite="enemy" if side=="ally" else "ally"
            if (obs["text"]==cjk(name) and scopes=={side} and len(peers.get(side,()))>=2
                    and not peers.get(opposite)):
                selected_side=side
        return {"actor":actor,"skill":name,"skill_method":method,"target":raw_target,
                "selected_target_side":selected_side,
                "match":roster,"actor_before":visual,"hud":flags,"state":state,
                "decision_evidence":{"selected_slot":selected,"button_geometry":panel,"button_coordinate_rect":list(panel_rect) if not (panel_registration or {}).get("measured_row") else None,"ring_side":side,"pointer_motion":pointer_evidence,
                                     "native_samples":len(native_titles),"native_titles":observations,
                                     "matched_title":obs,"public_skill_art":art,"preclick_controls":preclick_controls,"alternatives_actor_source":"before" if pre_actor else None},
                "observed_target_rings":offered,"buttons":options,"pre_turn_alternatives_by_actor":by_actor,
                "pre_turn_candidate_sources":candidate_sources,"retrospective_buttons":reconstructed}

    def alternatives(self,panel,layout,actor,match,current,costs):
        result=[]
        for button,(raw,confidence) in zip(panel,costs):
            display_cost=int(raw) if raw.isascii() and raw.isdigit() and len(raw)==1 and confidence>=.88 else None
            skills=layout.get(button["slot"],[])
            candidates=[]
            for skill in skills or [{}]:
                scope=skill.get("scope")
                base_cost=skill.get("cost")
                cost=display_cost if display_cost is not None else base_cost
                affordable=None if current is None or cost is None else current>=cost
                target_side="ally" if scope=="ally_multiple" else scope
                eligible=[s for s in match["slots"] if s.get("status") not in {"dead","absent"}
                          and s["side"]==target_side]
                if scope=="self":
                    targets=[{"unit":actor,"scope":"self"}]
                elif scope in SCOPED:
                    targets=[{"scope":scope}]
                else:
                    targets=[{"unit":s.get("unit"),"slot_id":s["slot_id"],"xy":s["xy"]} for s in eligible]
                status=("disabled" if button["appearance"]=="dark" else "appearance_unconfirmed" if button["appearance"]=="unknown" else "cost_exceeds_orbs" if affordable is False
                        else "form_unconfirmed" if len(skills)>1 else "resource_unobserved" if skill.get("resource")
                        else "target_rule_unresolved" if scope in (None,"unknown","mixed") else "candidate")
                candidates.append({**button,"name":skill.get("name"),"scope":scope,"kind":skill.get("kind"),
                               "base_cost":base_cost,"display_cost":display_cost,"affordable":affordable,"status":status,
                               "selection_mode":scope,"possible_units_from_bars":targets if status not in {"disabled","cost_exceeds_orbs"} else []})
            if len(candidates)==1:
                result.append(candidates[0])
            else:
                result.append({**button,"name":None,"status":"unresolved_skill_or_form","display_cost":display_cost,
                               "candidates":candidates})
        return result


def context_files(directory):
    labels=[]
    for line in (directory/"labels.jsonl").read_text("utf-8").splitlines():
        record=json.loads(line)
        if record["type"] in {"draft_name","gear"} or (record["type"]=="skill" and
                record.get("method") in {"caption_ocr","gold_plaque_ocr"}):
            labels.append(record)
    scenes={row["i"]:row["scene"] for row in
            map(json.loads,(directory/"measurements.jsonl").read_text("utf-8").splitlines())}
    return labels,scenes


def offline_target_names(events):
    # Backward attribution is useful for reviewing a recording. Never feed it
    # to the causal tracker, action-space generator or normal decision score.
    future={}
    for event in reversed(events):
        match=event["match"]
        target=event.get("target")
        event["retrospective_target"]=None
        for seat in match["slots"]:
            key=(match["match_id"],seat["slot_id"],seat["generation"])
            names=future.setdefault(key,{})
            if seat["unit"]:
                names[seat["unit"]]=event["time_s"]
            if (target and not target.get("unit") and target.get("slot_id")==seat["slot_id"]
                    and len(names)==1):
                name,stamp=next(iter(names.items()))
                if stamp>event["time_s"]:
                    event["retrospective_target"]={"unit":name,"slot_id":seat["slot_id"],
                                                   "observed_later_s":stamp,"generation":seat["generation"]}


def frames_at(cap,fps,time,viewport,hz,stop):
    count=int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    offsets=(-3.,-2.,-1.60,-1.5,-1.10,-.85,-.65,-.50,-.40,-.33,-.27,-.25,-.18,-.14,-.1,-.05,-.03,.0,.03,.07,.13,.17,.2,1.5,1.75,2.,2.25,2.5)
    indices={dt:round((time+dt)*fps) for dt in offsets if 0<=time+dt<stop}
    title_indices=range(max(0,int(np.ceil((time-.13)*fps))),min(count,int(np.floor(min(time+1.2,stop-1/fps)*fps))+1))
    pointer_indices=range(max(0,int(np.ceil((time-.60)*fps))),min(count,int(np.floor(min(time+.16,stop-1/fps)*fps))+1))
    wanted=({i for i in indices.values() if 0<=i<count}|set(title_indices)|set(pointer_indices))
    if not wanted:
        return {},[]
    first,last=min(wanted),max(wanted)
    cap.set(cv.CAP_PROP_POS_FRAMES,first)
    decoded={}
    for i in range(first,last+1):
        if not cap.grab():
            break
        if i in wanted:
            ok,frame=cap.retrieve()
            if ok:
                decoded[i]=normalized(frame,rect_for(viewport,round(i/fps*hz)))
    sampled={dt:decoded[i] for dt,i in indices.items() if i in decoded}
    sampled["native_pointer_frames"]={round(i/fps-time,6):decoded[i] for i in pointer_indices if i in decoded}
    return sampled, [(i/fps-time,decoded[i]) for i in title_indices if i in decoded]


def run_decisions(video,out,viewport=FULL,hz=2,windows=None,labels=(),scenes=None,frame_cache=None,casts=(),auto_view=True,
                  *,recorded_at=None,pubdate=None,bound=None,compatibility_regression=False):
    if bound is None:
        scope=check_source(video_dates(video,recorded_at,pubdate),video=video,compatibility=compatibility_regression)
        with replay_database(video,recorded_at,pubdate) as scoped:
            scoped[1]["dataset_scope"]=scope
            return run_decisions(video,out,viewport,hz,windows,labels,scenes,frame_cache,casts,auto_view,bound=scoped)
    db, version = bound
    if version.get("dataset_scope") != "compatibility_only":
        check_source(version)
    scenes=scenes or {}
    cv.setNumThreads(1)
    from coach_vision import BanReader
    readers_by_match={}
    reader=DecisionReader(db)
    labels=[e for e in labels if (e.get("type")!="draft_name" or
            (e.get("method")=="localized_vertical_ocr" and e.get("name") in reader.catalog.units))
            and (not e.get("owner") or e["owner"] in reader.catalog.units)]
    tracker=MatchTracker(labels,db=db,catalog=reader.catalog)
    attention_context=[]
    results=MatchResults()
    if version.get("dataset_scope")=="modern":
        from replay_lineup import LineupArt
        results.lineup_art=LineupArt()
    gear_frames = {}
    for label in labels:
        if label.get("type") == "gear" and label.get("time_s") is not None:
            gear_frames.setdefault(round(label["time_s"]*hz), []).append(label)
    reader.draft_rounds.with_labels(labels,hz)
    observed_drafts={(round(e["time_s"]*hz),e["side"]) for e in labels if e.get("type")=="draft_name"}
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(video)
    fps=cap.get(cv.CAP_PROP_FPS)
    source_size=tuple(int(cap.get(k)) for k in (cv.CAP_PROP_FRAME_WIDTH,cv.CAP_PROP_FRAME_HEIGHT))
    reader.source_fps=fps
    duration=cap.get(cv.CAP_PROP_FRAME_COUNT)/fps
    windows=[(0,duration)] if windows is None else windows
    timeline=cv.VideoCapture(str(video)) if frame_cache is None else None
    def settlement_frames(stamp):
        # One short overlap catches transitions spanning adjacent timeline samples.
        start=max(0,tracker.last_battle,stamp-1/hz-.20)
        first=max(0,int(np.floor(start*fps))-1)
        last=int(np.floor(stamp*fps+1e-6))
        cap.set(cv.CAP_PROP_POS_FRAMES,first)
        for number in range(first,last+1):
            ok,raw=cap.read()
            if not ok:
                break
            yield number,normalized(raw,rect_for(viewport,round(number*hz/fps)))

    def previous_native(stamp):
        if stamp<0:
            return None
        cap.set(cv.CAP_PROP_POS_FRAMES,round(stamp*fps))
        ok,frame=cap.read()
        return normalized(frame,rect_for(viewport,round(stamp*hz))) if ok else None
    index=0
    events=[]
    try:
        if frame_cache is not None:
            manifest=json.loads((frame_cache/"frames.json").read_text("utf-8"))
            with video.open("rb") as src:
                if hashlib.file_digest(src,"sha256").hexdigest()!=manifest["sha256"] or hz!=manifest["sample_hz"]:
                    raise ValueError("Source video or sample rate does not match cached frames")
            sample_ids=np.unique(np.linspace(0,manifest["frames"]-1,min(manifest["frames"],210),dtype=int))
            revised=recover_viewport((read_frame(frame_cache,int(i)) for i in sample_ids),viewport) if auto_view else viewport
            if revised!=viewport:
                viewport=revised
                scenes={}
                observed_drafts.clear()
                gear_frames.clear()
                reader.draft_rounds.with_labels([],hz)
                tracker=MatchTracker(db=db,catalog=reader.catalog)
        registration=viewport_status(viewport,source_size,manual=not auto_view)
        closure_evidence={}
        closes=sorted({t for start,end in windows for t in panel_closes(cap,fps,viewport,hz,start,end,closure_evidence,scenes)}) if registration["usable"] else []
        for n,t in enumerate([*closes,None]):
            stop_at=t-.25 if t is not None else min(duration,max((end for _,end in windows), default=0))
            if not registration["usable"]:
                break
            while index/hz<stop_at and (frame_cache is None or index<manifest["frames"]):
                stamp=index/hz
                if stamp<=tracker.clock:
                    index+=1
                    continue
                if frame_cache is not None:
                    frame=read_frame(frame_cache,index,viewport)
                else:
                    timeline.set(cv.CAP_PROP_POS_FRAMES,round(stamp*fps))
                    ok,raw=timeline.read()
                    if not ok:
                        break
                    frame=normalized(raw,rect_for(viewport,index))
                scene=scenes.get(index) or classify_scene(frame,reader.hud)
                if scene=="other" and tracker.phase != "battle":
                    from draft_card_rows import card_row
                    row = card_row(frame)
                    if (row is not None or tracker.phase == "draft") and reader.draft_rounds.read_frame(frame):
                        scene = "draft"
                if scene=="draft" and tracker.phase=="battle":
                    results.save(tracker)
                if scene=="draft" and index%max(1,round(hz))==0:
                    for camp,hit in reader.draft_rounds.read_frame(frame).items():
                        side={"ally":"left","enemy":"right"}[camp]
                        if hit and (index,side) not in observed_drafts:
                            tracker.ingest_draft(stamp,side,hit["name"],frame)
                if scene!="battle" and tracker.phase=="battle":
                    results.observe(tracker,stamp,frame,scene,reader.titles.ocr)
                    if results.reads.get(tracker.match_id) and results.reads[tracker.match_id][-1]["time_s"] == stamp:
                        earlier = stamp-min(.18, .49/hz)
                        if earlier > tracker.last_battle and not any(
                                abs(item["time_s"]-earlier)<.01 for item in results.reads[tracker.match_id]):
                            native = previous_native(earlier)
                            if native is not None:
                                results.observe(tracker,earlier,native,scene,reader.titles.ocr)
                    results.observe_native(tracker,stamp,scene,fps,lambda: settlement_frames(stamp),cue_horizon=1/hz)
                    results.save(tracker)
                tracker.observe(stamp,frame,scene)
                if version.get("collect_bans") and scene in ("draft","other") and tracker.phase!="battle":
                    ban=readers_by_match.get(tracker.match_id)
                    if ban is None:
                        ban=readers_by_match[tracker.match_id]=BanReader()
                    ban.scan(frame,stamp,reader.titles.ocr.text_rec,reader.catalog.units,tracker.icons,
                             reader.draft_rounds.read_frame)
                for observation in gear_frames.get(index, ()):
                    results.observe_gear(tracker,observation)
                if results.lineup_art is not None and scene != "battle":
                    results.lineup_art.observe(tracker.match_id,stamp,frame)
                for hit in reader.faceoff_art.observe(tracker.match_id,stamp,frame):
                    if hit["unit"] not in reader.catalog.units:
                        continue
                    tracker.confirm_roster(hit["side"],[hit["unit"]],hit["method"])
                    reader.faceoff_evidence.setdefault(tracker.match_id,{})[hit["side"]]=hit
                pick_names=reader.draft_rounds.step(tracker,stamp,frame,scene,native_frame=previous_native)
                if scene=="draft":
                    reader.pick_portraits.observe(tracker.match_id,stamp,frame)
                if results.lineup_art is not None and scene=="draft":
                    results.observe_final_pick(tracker,reader.draft_rounds,stamp,frame)
                for side,name in pick_names:
                    reader.appearance.draft(tracker.match_id,stamp,frame,side,name)
                if scene=="battle":
                    reader.field_titles.observe(tracker,stamp,frame,previous_native)
                    reader.appearance.field(tracker,stamp,frame)
                if scene=="battle" or not attention_context or attention_context[-1][1]["phase"]!=tracker.phase:
                    attention_context.append((stamp,tracker.snapshot()))
                index+=1
            if t is None:
                results.save(tracker)
                break
            next_start=closes[n+1]-.25 if n+1<len(closes) else duration
            frames,native=frames_at(cap,fps,t,viewport,hz,next_start)
            if -.18 not in frames:
                continue
            action=reader.read(t,frames,native,tracker,closure_evidence.get(round(t,3)))
            if action:
                if round(t,3) in closure_evidence:
                    action["decision_evidence"]["panel_closure"]=closure_evidence[round(t,3)]
                rect=rect_for(viewport,round(t*hz))
                target=action["target"]
                if target:
                    mapped=map_game_point(target["xy"],rect,source_size)
                    target["xy_source_px"]=mapped["xy_source_px"]
                    target["xy_852x480_video"]=[round(v) for v in mapped["xy_852x480_video"]]
                events.append({"time_s":round(t,3),**action})
    finally:
        cap.release()
        if timeline is not None:
            timeline.release()
    with video.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    from replay_scope import reviewed_source
    version = reviewed_source(version,digest)
    reader.actor_clusters.resolve(events,reader.catalog)
    matches=grade(events,results,reader.catalog,version)
    for match in matches:
        ban=readers_by_match.get(match["match_id"])
        if ban:match["confirmed_bans"]=dict(ban.bans)
    offline_target_names(events)
    report={"schema_version":7,"video":video.name,"sha256":digest,"duration_s":duration,
            "version":version,"matches":matches,"training_file":"training.jsonl",
            "diagnostic_fields":["actor","skill","target","retrospective_target","retrospective_buttons"],
            "windows_s":windows,"viewport":viewport,"panel_proposals":len(closes),"events":events,
            "source_size":source_size,"viewport_registration":registration,
            "coordinate_system":"852x480 normalized game; xy_852x480_video includes streamer border",
            "alternative_evidence":"Possible targets use pre-action slot state. Actual results may depend on post-action OCR."}
    from decision_output_gate import apply_to_report
    apply_to_report(report)
    from attention_pipeline import capture,integrate,write_output
    from attention_native import refine_clock
    from replay_attention import contexts
    raw=capture(video,report,reader.catalog,db,attention_context,viewport_hz=hz)
    refine_clock(video,raw,report,db,contexts(report["events"],attention_context),hz)
    attention=integrate(report,raw,reader.catalog,attention_context)
    write_output(out,report,attention,video)
    return report
if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_date_args(p)
    p.add_argument("--compatibility-regression",action="store_true",help="Run the archived Xu diagnostic clip without training exports")
    p.add_argument("video",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--frames",type=Path,help="Sample frame directory for automatic viewport registration")
    p.add_argument("--viewport",type=int,nargs=4,metavar=("X","Y","W","H"))
    p.add_argument("--window",nargs=2,type=float,action="append",metavar=("START_S","END_S"))
    p.add_argument("--base-run",type=Path,help="Use existing registered viewport and title annotations for this video")
    args = p.parse_args()
    hz = 2
    viewport = args.viewport or FULL
    labels = []
    scenes = {}
    if args.base_run:
        meta = json.loads((args.base_run/"summary.json").read_text("utf-8"))["video"]
        with args.video.open("rb") as src:
            if hashlib.file_digest(src,"sha256").hexdigest()!=meta["sha256"]:
                p.error("Baseline annotations belong to a different recording")
        hz = meta["sample_hz"]
        viewport = args.viewport or meta.get("viewport",FULL)
        labels, scenes = context_files(args.base_run)
    elif args.frames and not args.viewport:
        manifest = json.loads((args.frames/"frames.json").read_text("utf-8"))
        if manifest["input_name"]!=args.video.name:
            p.error("Frame cache belongs to a different recording")
        hz = manifest["sample_hz"]
        viewport = detect_viewport(args.frames,manifest["frames"])
    report = run_decisions(args.video,args.out,viewport,hz,args.window,labels,scenes,args.frames,auto_view=args.viewport is None,
                           recorded_at=args.recorded_at,pubdate=args.pubdate,compatibility_regression=args.compatibility_regression)
    print(f"{len(report['events'])} battle decisions from {report['panel_proposals']} panel closures")


