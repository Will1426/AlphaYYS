"""Isolate training labels from candidate diagnostics; never read references or retrospectively named seats."""
from collections import Counter, defaultdict
import hashlib

import cv2 as cv
import numpy as np
import re

from replay_vision import cjk
from action_semantics import apply_effect_scope, basic_button_path, selects_self, self_targets, skill_row, SCOPED


def _dimmed_shots(frames):
    """A drop in screen luminance proposes OCR. Only native text labels the outcome."""
    previous, group = None, []
    for index, image in frames:
        small = cv.resize(cv.cvtColor(image,cv.COLOR_BGR2GRAY),(64,36),interpolation=cv.INTER_AREA)
        if previous is not None:
            delta = float(np.mean(cv.absdiff(previous,small)))
            # The whole arena darkens when the result overlay opens. A second
            # cut ends the candidate even if the following screen is also dark.
            if delta>=15:
                if group:
                    yield group
                group = [(index,image)] if small.mean() < .80*previous.mean() else []
            elif group:
                group.append((index,image))
        previous = small
    if group:
        yield group


def _star_settlement(frame, ocr):
    """Find the native result heading or a signed star change next to its rank badge and report control."""
    height,width = frame.shape[:2]

    def region(rect,scale):
        left,top,right,bottom = rect
        ox,oy = round(width*left),round(height*top)
        patch = frame[oy:round(height*bottom),ox:round(width*right)]
        patch = cv.resize(patch,None,fx=scale,fy=scale,interpolation=cv.INTER_CUBIC)
        rows,_ = ocr(patch)
        items = []
        for box,raw,conf in rows or ():
            quad = np.asarray(box)/scale+[ox,oy]
            items.append({"text":raw.strip(),"score":round(float(conf),4),"quad":quad.round(2).tolist()})
        return items

    def centre(item):
        return np.mean(item["quad"], axis=0)

    # A continue or surrender dialog alone is insufficient. Confirmation
    # requires a native report button inside the settlement control area.
    buttons = [item for item in region((.84,.70,1,1),2.5)
               if cjk(item["text"]) in {"智能战报","战绩详情","战斗数据"} and item["score"]>=.90]
    if not buttons:
        return None
    words = {"胜利":"win","战斗胜利":"win","失败":"loss","战斗失败":"loss","败北":"loss"}
    titles = [item for item in region((.24,.02,.80,.30),2)
              if cjk(item["text"]) in words and item["score"]>=.90]
    results = {words[cjk(item["text"])] for item in titles}
    left = region((.06,.65,.39,.93),3)
    ranks = [item for item in left if cjk(item["text"]) in {"大名士","名士"} and item["score"]>=.90]
    # A score with its adjacent -1 must be a single reading. Other signed
    # rewards on the same overlay have different spatial anchors.
    stars = [item for item in left if re.fullmatch(r"[1-9]\d{0,2}-1",
             re.sub(r"\s+","",item["text"]).replace("−","-").replace("－","-")) and item["score"]>=.90]
    pairs = [(rank,star) for rank in ranks for star in stars
             if 0 < (centre(star)[0]-centre(rank)[0])/width < .24
             and -.01 < (centre(rank)[1]-centre(star)[1])/height < .11]
    if pairs:
        results.add("loss")
    if len(results)!=1:
        return None
    evidence = [*buttons,*titles]
    if pairs:
        evidence.extend(pairs[0])
    # Preserve whether the recognized fields themselves persisted unchanged
    # across source pictures. Stable UI is duration support, not new semantic evidence.
    fields = hashlib.sha256()
    for item in evidence:
        box = np.asarray(item["quad"])
        x0,y0 = np.floor(box.min(axis=0)).astype(int)
        x1,y1 = np.ceil(box.max(axis=0)).astype(int)
        fields.update(frame[max(0,y0):min(height,y1),max(0,x0):min(width,x1)].tobytes())
    return {"result":results.pop(),"controls":[item["text"] for item in buttons],"ocr":evidence,
            "settlement_card_rows":[],"proof_pixels_sha256":fields.hexdigest(),
            "native_settlement_proof":"native_title_and_report" if titles else "rank_badge_star_loss_and_report"}


"""Supplemental settlement evidence anchored to complete-frame OCR boxes."""
def _anchored_settlement(frame, ocr):
    height,width = frame.shape[:2]

    def read(image, zoom=1, origin=(0,0)):
        if zoom!=1:
            image = cv.resize(image,None,fx=zoom,fy=zoom,interpolation=cv.INTER_CUBIC)
        items=[]
        raw,_=ocr(image)
        for box,word,prob in raw or ():
            quad=np.asarray(box)/zoom+list(origin)
            items.append({"text":word.strip(),"score":round(float(prob),4),"quad":quad.round(2).tolist()})
        return items

    def rect(item):
        q=np.asarray(item["quad"])
        return (*q.min(axis=0),*q.max(axis=0))

    def geom(item):
        l,t,r,b=rect(item)
        return ((r+l)/2,(b+t)/2,max(1,b-t),max(1,r-l))

    def zoom(bounds):
        x0,y0,x1,y1=bounds
        x0,y0=max(0,int(np.floor(x0))),max(0,int(np.floor(y0)))
        x1,y1=min(width,int(np.ceil(x1))),min(height,int(np.ceil(y1)))
        if x1<=x0 or y1<=y0:
            return []
        return read(frame[y0:y1,x0:x1],3,(x0,y0))

    def number(item):
        return re.sub(r"\s+","",item["text"]).replace("−","-").replace("－","-")

    def same_row(left,right):
        lx,ly,lh,_=geom(left)
        rx,ry,rh,_=geom(right)
        return lx<rx and abs(ly-ry)<=max(lh,rh)

    def rank_left_of_star(rank,star):
        rx,ry,rh,_=geom(rank);sx,sy,sh,sw=geom(star)
        return 0<sx-rx<8*max(sh,rh,sw/3) and abs(ry-sy)<2.5*max(sh,rh)

    def evidence(result,method,control,items):
        fields=hashlib.sha256()
        for item in items:
            l,t,r,b=rect(item)
            fields.update(frame[max(0,int(t)):min(height,int(np.ceil(b))),max(0,int(l)):min(width,int(np.ceil(r)))].tobytes())
        return {"result":result,"controls":[control["text"]],"ocr":items,"settlement_card_rows":[],
                "proof_pixels_sha256":fields.hexdigest(),"native_settlement_proof":method}

    full=read(frame)
    reports=[i for i in full if cjk(i["text"]) in {"智能战报","战绩详情","战斗数据"} and i["score"]>=.90]
    prompts=[i for i in full if cjk(i["text"]) in {"点击屏幕继续","点击任意位置继续"} and i["score"]>=.92]
    if not (reports or prompts):
        return None
    definitions={"胜利":"win","战斗胜利":"win","失败":"loss","战斗失败":"loss","败北":"loss"}
    titles=[i for i in full if cjk(i["text"]) in definitions and i["score"]>=.90]
    verdicts={definitions[cjk(i["text"])] for i in titles}
    if len(verdicts)>1:
        return None
    for report in reports:
        cx,cy,ch,_=geom(report)
        stars=[i for i in full if re.fullmatch(r"[1-9]\d{0,2}-1",number(i)) and i["score"]>=.90]
        for star in stars:
            sx,sy,sh,sw=geom(star)
            if not (sx<cx and 0<cy-sy<8*max(sh,ch)):
                continue
            badge=lambda row:cjk(row["text"]) in {"名士","大名士"} and row["score"]>=.90 and rank_left_of_star(row,star)
            ranks=[i for i in full if badge(i)]
            if not ranks:
                # One badge and its title occupy a few text widths immediately
                # before the star total, including the animated border.
                l,t,r,b=rect(star)
                region=(l-2.5*sw,t-2*sh,r+1.2*sw,b+2*sh)
                ranks=[i for i in zoom(region) if badge(i)]
            if ranks and "win" not in verdicts:
                return evidence("loss","rank_badge_star_loss_and_report",report,[report,ranks[0],star])
    if len(verdicts)!=1:
        return None
    # The points page has a result heading, a bottom continue prompt, the
    # player's score, a separate reward amount and a rank field on one line.
    rank_columns=[i for i in full if ("世界" in i["text"] or "本服" in i["text"]) and i["score"]>=.75]
    amounts=[i for i in full if re.fullmatch(r"\+?\d{2,7}(?:[+-]\d{1,3})?",number(i)) and i["score"]>=.77]
    for prompt in prompts:
        px,py,ph,_=geom(prompt)
        for title in titles:
            tx,ty,th,_=geom(title)
            if not ty<py or th<=ph:
                continue
            for first in amounts:
                fx,fy,fh,_=geom(first)
                if not (ty<fy<py and 0<py-fy<8*max(ph,fh)):
                    continue
                rewards=[i for i in amounts if same_row(first,i)]
                for reward in rewards:
                    markers=[r for r in rank_columns if same_row(reward,r)]
                    if not markers:
                        continue
                    fl,ft,fr,fb=rect(first);rl,rt,rr,rb=rect(reward)
                    line=max(fb-ft,rb-rt)
                    cells=zoom((fl-3*line,min(ft,rt)-2*line,rr+3*line,max(fb,rb)+2*line))
                    # Read the score separately from its tiny adjacent change.
                    # Associate it to the original first cell, never to the reward cell.
                    values=[v for v in cells+full if re.fullmatch(r"[1-9]\d{2,3}",number(v)) and v["score"]>=.95
                            and fl-line*.35<=geom(v)[0]<=fr+line*.35 and abs(fy-geom(v)[1])<=line]
                    if values:
                        return evidence(definitions[cjk(title["text"])],"native_title_score_and_continue",prompt,
                                        [prompt,title,values[0],reward,markers[0]])
    return None


class MatchResults:
    """Look for a native settlement label together with settlement controls after battle."""
    def __init__(self):
        self.reads = defaultdict(list)
        self.snapshots = {}
        self.lineup_art = None
        self.settlement_ocr = None
        self.settlement_cues = {}
        self.final_pick_reads = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
        self.draft_gear = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))

    def observe_final_pick(self, tracker, draft, stamp, frame):
        if draft.last_count != 4:
            return
        direct = draft.read_frame(frame)
        for side, opposite, column in (("ally", "enemy", "left"), ("enemy", "ally", "right")):
            if direct.get(side) or not direct.get(opposite) or set(tracker.locked_picks[side]) != {1, 2, 3, 4}:
                continue
            from decision_lineup_proof import supporting_read
            read = supporting_read(frame, column, draft.names, draft.known)
            if read and read[0] not in tracker.locked_picks[side].values():
                self.final_pick_reads[tracker.match_id][side][read[0]][stamp] = read[1]

    def observe_gear(self, tracker, event):
        owner, soul = event.get("form"), event.get("four_piece_set")
        if (tracker.phase == "draft" and owner and soul and event.get("effect_ocr")
                and len(event.get("attributes") or {}) >= 2):
            self.draft_gear[tracker.match_id][owner][soul].add(event["time_s"])

    def known_souls(self, match_id, ally_names):
        out = {}
        for name, sets in self.draft_gear.get(match_id, {}).items():
            if name in ally_names and len(sets) == 1:
                (soul, times), = sets.items()
                if len(times) >= 2:
                    out[name] = {"set":soul, "reads_s":sorted(times)}
        return out

    def observe(self, tracker, stamp, frame, scene, ocr):
        if tracker.phase != "battle":
            return
        key = tracker.match_id
        if scene == "battle":
            return
        if scene != "other" or tracker.last_battle is None or not 0 < stamp-tracker.last_battle <= 15:
            return
        if self.reads[key] and self.reads[key][-1]["time_s"] == stamp:
            return
        rows, _ = ocr(frame)
        labels = {cjk(s): (box,float(score)) for box,s,score in (rows or []) if float(score)>=.9}
        words={"胜利":"win","战斗胜利":"win","胜利结算":"win","失败":"loss","战斗失败":"loss","败北":"loss"}
        controls = [word for word in labels if re.search(r"斗技积分|点击.*继续|战斗数据|智能战报|本场最佳|获得奖励|段位积分|战绩详情", word)]
        height, width = frame.shape[:2]
        # Exact words only open a native search. Confirmations must still pass the
        # native controls, relative score layout and repeated-source checks.
        if any(word in words or word in {"智能战报","战绩详情","战斗数据","点击屏幕继续","点击任意位置继续"} for word in labels):
            self.settlement_cues[key]=stamp
        h,s,v = cv.split(cv.cvtColor(frame, cv.COLOR_BGR2HSV))
        marks = (h>122)&(h<177)&(s>75)&(v>65)
        # Both rows of five portrait cards persist on the settlement page. The rows can be vertically staggered.
        row_proof = []
        for l, r in ((.045,.47),(.53,.955)):
            zone = marks[round(height*.50):round(height*.75), round(width*l):round(width*r)]
            line = int(zone.sum(axis=1).argmax())
            ink = (zone[max(0,line-2):line+3].mean(axis=0)>.12).astype("uint8").reshape(1,-1)
            # Join adjacent marks on one card without merging neighbouring cards.
            for fraction in (.0025,.006):
                kernel=np.ones((1,max(2,round(width*fraction))),np.uint8)
                joined=cv.morphologyEx(ink,cv.MORPH_CLOSE,kernel)
                groups=sorted(x+w/2 for x,y,w,ch in (cv.boundingRect(c) for c in
                    cv.findContours(joined,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]) if width*.033<w<width*.081)
                if len(groups)!=5:
                    continue
                gaps=np.diff(groups)
                if max(np.abs(gaps/np.median(gaps)-1))<.23:
                    row_proof.append({"centres":[round(x+width*l) for x in groups],"y":round(height*.50)+line})
                    break
        if len(row_proof)==2:
            # The combat title OCR uses a different detector configuration.
            # Small signed rank changes and native settlement type need a full-screen document pass.
            if self.settlement_ocr is None:
                from rapidocr_onnxruntime import RapidOCR
                self.settlement_ocr = RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
            extra,_=self.settlement_ocr(frame)
            rows=list(rows or ())+list(extra or ())
            for box,raw,score in extra or ():
                word=cjk(raw)
                if score>=.9 and word in words and (word not in labels or score>labels[word][1]):
                    labels[word]=(box,float(score))
        tokens=[word for word in words if word in labels]
        outcomes={words[token] for token in tokens}
        if len(row_proof)==2:
            if not tokens:
                header=frame[:round(height*.30),round(width*.24):round(width*.80)]
                more,_ = ocr(cv.resize(header,None,fx=2,fy=2,interpolation=cv.INTER_CUBIC))
                for box,raw,score in more or ():
                    word=cjk(raw)
                    if word in words and score>=.90:
                        labels[word]=([[x/2+round(width*.24),y/2] for x,y in box],score)
                        tokens.append(word)
                        outcomes.add(words[word])
            streak=next((raw for box,raw,score in rows or () if re.fullmatch(r"[2-9][0-9]*连胜",raw)
                         and score>=.96 and np.mean(box,axis=0)[1]<height*.40),None)
            # Only the signed change beside the left player's numeric rank is relevant.
            # Reward currency elsewhere on this page is also signed.
            raw_rows = [(raw.replace("−","-"),float(conf),np.asarray(box)) for box,raw,conf in rows or ()]
            if not outcomes:
                # Retain the sign beside the tiny rank changes on streamed video.
                # Restrict this second reading to the player's rank strip, then
                # apply the same score, alignment and proximity checks below.
                x0,x1=round(width*.10),round(width*.38)
                y0,y1=round(height*.69),round(height*.93)
                patch=cv.cvtColor(frame[y0:y1,x0:x1],cv.COLOR_BGR2GRAY)
                patch=cv.resize(patch,None,fx=3,fy=3,interpolation=cv.INTER_CUBIC)
                local,_=self.settlement_ocr(cv.cvtColor(patch,cv.COLOR_GRAY2BGR))
                for box,raw,conf in local or ():
                    word=raw.replace("−","-")
                    if re.fullmatch(r"-?[1-9]\d{0,4}",word):
                        raw_rows.append((word,float(conf),np.asarray(box)/3+[x0,y0]))
            scores = [(raw,conf,box) for raw,conf,box in raw_rows if re.fullmatch(r"[1-9]\d{2,4}",raw)
                      and conf>=.94 and width*.10<box[:,0].mean()<width*.36
                      and height*.68<box[:,1].mean()<height*.93]
            for score,base_conf,base_box in scores:
                line_height=max(1.,np.ptp(base_box[:,1]))
                for raw,conf,box in raw_rows:
                    gap=box[:,0].min()-base_box[:,0].max()
                    if (conf>=.68 and re.fullmatch(r"-[1-9]\d?",raw) and 0<=gap<line_height*2
                            and abs(box[:,1].mean()-base_box[:,1].mean())<line_height*.6):
                        outcomes.add("loss")
                        labels[raw]=(box,conf)
                        labels[score]=(base_box,base_conf)
                        tokens.extend(token for token in (raw,score) if token not in tokens)
            if streak and controls:
                outcomes.add("win")
                tokens.append(streak)
                labels[streak]=next((box,float(score)) for box,raw,score in rows if raw==streak)
        if len(outcomes)==1 and (controls or len(row_proof)==2):
            evidence=[{"text":token,"score":round(labels[token][1],3),
                       "quad":[[round(float(x),1),round(float(y),1)] for x,y in labels[token][0]]}
                      for token in [*tokens,*controls]]
            self.reads[key].append({"time_s":stamp,"result":outcomes.pop(),"controls":controls,"ocr":evidence,
                                    "settlement_card_rows":row_proof})

    def observe_native(self, tracker, stamp, scene, fps, frames, cue_horizon=.5):
        """Read briefly visible battlefield settlements between timeline samples."""
        if (tracker.phase != "battle" or scene != "other" or tracker.last_battle is None
                or not 0 < stamp - tracker.last_battle <= 15 or fps <= 0):
            return
        reads = self.reads[tracker.match_id]
        if self.outcomes(tracker.match_id)[0]:
            return
        seen_ids = {read["source_frame_index"] for read in reads if "source_frame_index" in read}
        seen_pixels = {read.get("source_pixels_sha256") for read in reads}
        min_gap = max(1, round(fps*.060))
        # A cache frame's OCR cue opens a source-frame search on both sides of
        # the nominal sample. It is not itself a second vote or an outcome.
        cue = self.settlement_cues.get(tracker.match_id)
        active_cue = cue is not None and abs(stamp-cue)<=max(cue_horizon,1/fps)+1e-6
        groups = [list(frames())] if active_cue else _dimmed_shots(frames())
        for group in groups:
            if len(group)<2:
                continue
            # The latest image usually contains the most legible UI. If it
            # qualifies, check separate native images from the same short shot.
            seeds = [len(group)-1,0,len(group)//2]
            if active_cue:
                seeds.extend([len(group)*3//4,len(group)//4])
            probe_order = list(dict.fromkeys([*seeds,*range(1,len(group)-1)]))
            found = False
            for attempt, position in enumerate(probe_order):
                if attempt>=len(seeds) and not found:
                    break
                source_index, image = group[position]
                if source_index/fps <= tracker.last_battle or any(abs(source_index-i)<min_gap for i in seen_ids):
                    continue
                pixels = hashlib.sha256(image).hexdigest()
                if pixels in seen_pixels:
                    continue
                if self.settlement_ocr is None:
                    from rapidocr_onnxruntime import RapidOCR
                    self.settlement_ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
                observation = _star_settlement(image, self.settlement_ocr)
                if observation is None and active_cue:
                    observation = _anchored_settlement(image,self.settlement_ocr)
                if observation is None:
                    continue
                observation.update(time_s=round(source_index/fps,6), source_frame_index=source_index,
                                   source_pixels_sha256=pixels)
                reads.append(observation)
                seen_ids.add(source_index)
                seen_pixels.add(pixels)
                found = True
                if self.outcomes(tracker.match_id)[0]:
                    return

    def save(self, tracker):
        if tracker.phase == "battle":
            snap = tracker.snapshot()
            snap["roster_evidence"] = {side: dict(confirmed) for side, confirmed in tracker.confirmed.items()}
            snap["draft_reads"] = {side: dict(counts) for side, counts in tracker.draft.items()}
            self.snapshots[tracker.match_id] = {k:snap[k] for k in (
                "match_id","locked_picks","roster_evidence","identity_conflicts","draft_reads")}

    def outcomes(self, match):
        reads = self.reads.get(match, [])
        values = {r["result"] for r in reads}
        classic = {r["time_s"] for r in reads if "native_settlement_proof" not in r}
        native = {r["source_frame_index"] for r in reads if "native_settlement_proof" in r}
        # A cache sample and its decoded original are not two source observations.
        repeated = len(classic)>=2 or len(native)>=2
        return (values.pop() if len(values)==1 and repeated else None), reads


def confirmed_subjects(snapshot):
    sides = snapshot.get("roster_evidence") or {}
    subjects = {name for side in sides.values() for name, method in side.items() if method != "draft_preview"}
    for picks in (snapshot.get("locked_picks") or {}).values():
        subjects.update(picks.values())
    return subjects


def scoped_version(version, *, subjects, masters, actor=None, target=None, skill=None, souls=(), scope, complete):
    from replay_scope import admission
    subjects = set(subjects) | set(version.get("source_review",{}).get("confirmed_appearing_units",()))
    reason = admission(version)
    if reason != "modern" or version.get("dataset_scope") == "compatibility_only":
        balance = {"eligible": False, "reason": reason if reason != "modern" else "compatibility_only",
                   "status": "outside_training_period", "patch_id": None, "patch_transition": None}
    else:
        from replay_balance import assess_balance
        balance = assess_balance(version, actors=[actor] if actor else (), targets=[target] if target else (),
                                 roster=sorted(set(subjects) | set(masters.values())), souls=sorted(set(souls)),
                                 skill=skill, scope=scope, roster_complete=complete)
    bound = {**version, "balance": balance, "patch_id": balance.get("patch_id"),
             "patch_transition": balance.get("patch_transition")}
    if balance["eligible"]:
        baseline = version.get("visual_catalog_sha") or version.get("catalog_sha")
        bound["training_catalog_sha"] = baseline
        bound["training_catalog_basis"] = ("dated_snapshot_with_subject_checks" if version.get("catalog_sha")
                                            else "reference_snapshot_with_historical_diffs")
    historical = balance.get("historical_override") or {}
    if actor and skill and historical.get("actor")==actor and historical.get("skill")==skill:
        bound["historical_scope_verified"] = historical.get("scope")
    return bound


def candidate_action(e, catalog, version):
    clock=(e.get("attention_proof") or {}).get("clock",{})
    if clock.get("action_class") in {"time_rift","guardian","summon","duel_referee"} or clock.get("control_mode") in {"auto","enemy"}:
        return None,["non_manual_execution"]
    if "attention_proof" in e:
        return attention_action(e,catalog,version)
    d = e["decision_evidence"]
    actor, name, target = e.get("actor"),e.get("skill"),e.get("target") or {}
    failures = []
    row = next((s for s in catalog.skills.get(actor, ()) if s["name"]==name), {})
    before = e["actor_before"]
    title = d.get("matched_title") or {}
    slot = d.get("selected_slot")
    buttons = [b for b in e["buttons"] if slot and b.get("slot")==slot and b.get("appearance")=="visible"]
    art = (d.get("public_skill_art") or {}).get("skills", ())
    agreement = any(b.get("name")==name for b in buttons) or bool(buttons and any(
        b.get("slot")==slot and b.get("name")==name for b in art))
    controls = d.get("preclick_controls") or {}
    proof = controls.get("selected_skill") or {}
    corroborated = bool(actor and before.get("unit")==actor and proof.get("unit")==actor
                        and proof.get("skill")==name and slot and proof.get("slot")==slot
                        and not controls.get("conflicting_actor_sources") and not controls.get("conflicting_selection"))
    closure = d.get("panel_closure") or {}
    fit = (closure.get("row_evidence") or {}).get("source")
    if fit == "two_local_preclick_fits" and not closure.get("verification"):
        # Short-lived circles can belong to an animation. Here no verified HUD
        # transition confirmed a manual panel, so require independent input.
        click = target or d.get("activation_click") or {}
        pointer_input = (click.get("method") == "moving_pointer_and_target" and
                         click.get("input_support") in {"coincident_ring_changes","pointer_and_disappearing_ring"})
        flare = controls.get("paired_selected_flares") or {}
        selected_input = bool(slot and flare.get("slot")==slot and flare.get("support_frames",0)>=2)
        if not (pointer_input or selected_input):
            failures.append("local_panel_fit_without_independent_manual_input")
    source = proof.get("source")
    if source == "prior_selected_slot_and_repeated_native_title":
        prior_s, available_s = proof.get("source_time_s"),proof.get("available_s")
        corroborated = (corroborated and isinstance(prior_s,(int,float)) and isinstance(available_s,(int,float))
                        and prior_s < available_s < e["time_s"]-.25)
    elif source == "public_skill_art":
        corroborated = corroborated and any(b.get("slot")==slot and b.get("owner")==actor and b.get("name")==name
                                               and b.get("support_frames",0)>=2 for b in art)
    elif source == "unique_catalog_display_slot":
        corroborated = corroborated and row.get("availability") not in {None,"loadout"}
    else:
        corroborated = False
    # Icon identity proves what is installed. A passive cast can show the same
    # title after a different input. Require the independent selected-state cue.
    manual_rule = d.get("manual_target_rule") or {}
    if manual_rule.get("same_title_can_trigger_automatically"):
        flare = controls.get("paired_selected_flares") or {}
        if not slot or flare.get("slot") != slot or flare.get("support_frames",0)<2:
            failures.append("automatic_followup_lacks_independent_selection_cue")
    agreement = agreement and corroborated
    owner_confirmed = bool(actor and before.get("unit")==actor and cjk(name or "")==title.get("text"))
    basic = basic_button_path(e,row,catalog)
    if not (owner_confirmed or basic):
        failures.append("actor_or_exact_native_title_uncorroborated")
    if not (row and agreement):
        failures.append("selected_button_and_title_not_confirmed")
    scope = row.get("selection_scope") or version.get("historical_scope_verified") or row.get("scope")
    if scope in ("enemy","ally") and target.get("side")==scope:
        value = target.get("unit")
        if not (value and target.get("slot_id") and target.get("position_evidence") and target.get("name_source")
                and target.get("method") and not target.get("target_icon_occluded")
                and target.get("input_support") not in {"prior_ring_geometry_at_moving_pointer","occluded_seat_and_visible_peers"}):
            failures.append("target_name_or_click_uncorroborated")
        if any(s["slot_id"]==target.get("slot_id") for s in e["match"]["identity_conflicts"]):
            failures.append("conflicting_target_identity")
        spec = {"side":scope,"unit":value,"slot_id":target.get("slot_id")}
    elif selects_self(row):
        side=e.get("acting_side") or before.get("side")
        spec,expected_command=self_targets(actor,side)
        if target!=spec or e.get("command_target")!=expected_command or e.get("effect_scope")!=row["effect_scope"]:
            failures.append("scope_not_confirmed")
    elif scope in SCOPED and not target:
        spec = e.get("effect_target") or {"scope":scope,"unit":actor if scope=="self" else None}
        if spec.get("scope")!=(manual_rule.get("primary_effect_scope") or scope):
            failures.append("scope_not_confirmed")
    else:
        failures.append("target_scope_unresolved_or_conflicting")
        spec = None
    if (row.get("scope_evidence")=="sourced_patch" and version.get("effective_utc")
            and version.get("historical_scope_verified") != scope):
        from replay_version import CN, as_time
        if (version.get("skill_data_provenance")!="dated_snapshot"
                and version["decision_patch_as_of"] > as_time(version["effective_utc"]).astimezone(CN).date().isoformat()):
            failures.append("undated_skill_override_after_recording")
    if failures:
        return None, failures
    command = ({"mode":"select_unit",**spec} if scope in {"ally","enemy"} else {"mode":"no_unit_choice"})
    if selects_self(row):command=expected_command
    label = {"actor":actor,"skill":name,"target":spec,"command_target":command,"effect_scope":row.get("effect_scope") or spec.get("scope") or scope,
             "effect_timing":row.get("effect_timing","on_cast"),
             "is_basic":row.get("kind") in {"普攻","basic"} and row.get("slot")==1,
             "confirmation":"exact_title_and_button" if owner_confirmed else "basic_button_actor_and_seat"}
    if e.get("effect_groups"):
        label["effect_groups"] = e["effect_groups"]
    return label, failures


def attention_action(event,catalog,version):
    """Labels may use responses. The policy state and every cue have separate frame bounds."""
    p=event.get("attention_proof") or {}
    clock=p.get("clock") or {}
    start,stop=clock.get("start_frame"),clock.get("end_frame")
    pre,release=clock.get("state_frame"),clock.get("release_frame")
    before=(event.get("state") or {}).get("before") or {}
    if (None in (start,stop,pre,release) or not start<=pre<release<stop
            or before.get("time_s") is None or round(before["time_s"]*clock["fps"])!=pre
            or clock.get("manual_panel_count",0)>1):
        return None,["unconfirmed_same_turn_pre_state"]
    # The orb reader can fall back to the preceding native frame.
    orb_time=(before.get("orbs") or {}).get("time_s")
    if orb_time is not None and not start<=round(orb_time*clock["fps"])<=pre:
        return None,["orb_state_crosses_turn_boundary"]
    if p.get("evidence_conflicts"):
        return None,["conflicting_panel_and_effect_evidence"]
    if (event.get("input_origin")=="manual_panel" and clock.get("manual_panel_count")==1
            and clock.get("release_basis") in {"observed_panel","manual_panel_closed","countdown_and_panel_closed"} and clock["source"] in {"manual_panel_and_rail","manual_panel"}
            and round(event["time_s"]*clock["fps"])==release and event.get("acting_side")=="ally"):
        # Re-evaluate the independently corroborated pre-click path with its
        # original gates. No prior export or reference label is consumed.
        panel={k:v for k,v in event.items() if k!="attention_proof"}
        label,_=candidate_action(panel,catalog,version)
        matched=(event["decision_evidence"].get("matched_title") or {})
        title_frame=round((event["time_s"]+matched.get("offset",0))*clock["fps"])
        independent=label and (label["confirmation"]=="basic_button_actor_and_seat" or
                               bool(matched) and release<=title_frame<stop)
        last_mark=max([release,title_frame]+list(p.get("response_frames") or ()))
        gap=any(pre<hi and lo<=last_mark for lo,hi in clock.get("unseen_intervals",()))
        if independent and not gap and (not event.get("target") or p.get("target_source") in {"seat_response","confirmed_input_and_seat"}):
            if p.get("target_source")!="seat_response" or (
                    p.get("response_frames") and all(release<=n<stop for n in p["response_frames"])):
                return {**label,"actor_side":"ally","confirmation":"verified_panel/"+label["confirmation"]},[]
    actor,name=event.get("actor"),event.get("skill")
    row=skill_row(event,catalog)
    if not (row and actor==p.get("actor") and name==p.get("skill") and p.get("actor_confirmed")
            and p.get("skill_confirmed") and p.get("actor_side") in {"ally","enemy"}):
        return None,["attention_actor_or_skill_uncorroborated"]
    marks=p.get("skill_frames") or []
    valid_marks=(marks==[release-2,release-1] and pre<=release-2 and clock.get("control_mode")=="manual"
                 if p.get("skill_method")=="last_selected_border" else all(release<=n<stop for n in marks))
    if not marks or not valid_marks:
        return None,["skill_evidence_crosses_turn_boundary"]
    last=max(marks+list(p.get("response_frames") or ()))
    if any(pre<hi and lo<=last for lo,hi in clock.get("unseen_intervals",())):
        return None,["rail_disappeared_between_state_and_response"]
    controls=event["decision_evidence"].get("preclick_controls") or {}
    rule=event["decision_evidence"].get("manual_target_rule") or {}
    if (controls.get("conflicting_actor_sources") or controls.get("conflicting_selection")
            or row.get("availability") in {"passive","summon","granted"} or row.get("kind")=="被动"):
        return None,["conflicting_or_involuntary_action"]
    slot=event["decision_evidence"].get("selected_slot")
    selected=controls.get("selected_skill") or {}
    if selected.get("skill") and selected["skill"]!=name:
        return None,["selected_skill_conflicts_with_response"]
    if rule.get("same_title_can_trigger_automatically"):
        flare=controls.get("paired_selected_flares") or {}
        if not slot or flare.get("slot")!=slot or flare.get("support_frames",0)<2:
            return None,["automatic_followup_lacks_independent_selection_cue"]
    if p.get("skill_method")=="native_title_and_pre_actor" and len(set(marks))<2 and selected.get("skill")!=name:
        return None,["single_native_title_without_selected_skill"]
    scope=row.get("selection_scope") or version.get("historical_scope_verified") or row.get("scope")
    if scope!=p.get("scope"):return None,["historical_scope_conflicts_with_response"]
    if (row.get("scope_evidence")=="sourced_patch" and version.get("effective_utc") and
            version.get("historical_scope_verified")!=scope and version.get("skill_data_provenance")!="dated_snapshot"):
        from replay_version import CN,as_time
        if version["decision_patch_as_of"]>as_time(version["effective_utc"]).astimezone(CN).date().isoformat():
            return None,["undated_skill_override_after_recording"]
    if selects_self(row):
        target,command=self_targets(actor,p["actor_side"])
        if event.get("target")!=target or event.get("command_target")!=command or event.get("effect_scope")!=row["effect_scope"]:
            return None,["scope_not_confirmed"]
    elif scope in SCOPED:
        target=event.get("effect_target") or p.get("effect_target")
        expected=(rule.get("primary_effect_scope") or scope)
        if event.get("target") or not target or target.get("scope")!=expected:
            return None,["scope_not_confirmed"]
        command={"mode":"no_unit_choice"}
    else:
        from attention_evidence import relative_side
        target=p.get("target") or {}
        frames=p.get("response_frames") or []
        if p.get("target_source")=="confirmed_input_and_seat" and event.get("input_origin")=="manual_panel":
            from attention_evidence import pointer_seat
            if pointer_seat(event,scope,p["actor_side"])==target and clock.get("manual_panel_count")==1:
                frames=[release]
        if not (scope in {"enemy","ally"} and target.get("side")==relative_side(p["actor_side"],scope)
                and target.get("unit") and target.get("slot_id") and target.get("name_source")
                and event.get("target")==target and frames and all(release<=n<stop for n in frames)):
            return None,["unconfirmed_same_turn_named_response"]
        if any(s["slot_id"]==target["slot_id"] for s in event["match"].get("identity_conflicts",())):
            return None,["conflicting_target_identity"]
        target={k:target[k] for k in ("side","unit","slot_id")}
        command={"mode":"select_unit",**target}
    return {"actor":actor,"actor_side":p["actor_side"],"skill":name,"target":target,"command_target":command,
            "effect_scope":row.get("effect_scope") or target.get("scope") or scope,"effect_timing":row.get("effect_timing","on_cast"),
            "confirmation":p["skill_method"],"is_basic":row.get("kind") in {"普攻","basic"} and row.get("slot")==1},[]


def grade(events, evidence, catalog, version):
    matches = {}
    participants = {}
    match_ids = set(evidence.snapshots) | {event["match"]["match_id"] for event in events}
    for mid in sorted(match_ids):
        snap = evidence.snapshots.get(mid, {})
        outcome, settlement_reads = evidence.outcomes(mid)
        roster, masters, inferred_picks = {}, {}, {}
        for side in ("ally", "enemy"):
            picks = dict(snap.get("locked_picks", {}).get(side, {}))
            missing = set(range(1, 6)) - set(map(int, picks))
            if len(missing) == 1:
                confirmed = snap.get("roster_evidence", {}).get(side, {})
                strong_cast = {"independently_named_player_cast","unique_active_caption_at_hp_track"}
                extra = {n for n in confirmed if n not in picks.values()
                         and catalog.units.get(n, {}).get("role") == "shikigami"}
                if len(extra) == 1:
                    name = extra.pop()
                    reads = snap.get("draft_reads", {}).get(side, {}).get(name, 0)
                    repeated = evidence.final_pick_reads[mid][side].get(name, {}) if missing == {5} else {}
                    if confirmed[name] in strong_cast and (reads >= 2 or len(repeated) >= 2):
                        index = missing.pop()
                        picks[index] = name
                        inferred_picks[side] = {"ordinal":index,"name":name,"draft_reads":reads,
                                                "battle_evidence":confirmed[name], "paired_final_nameplate_reads":repeated}
            if set(map(int, picks.keys())) == set(range(1, 6)) and len(set(picks.values())) == 5:
                roster[side] = [name for _, name in sorted(picks.items(), key=lambda pair:int(pair[0]))]
            known = [name for name, method in snap.get("roster_evidence", {}).get(side, {}).items()
                     if method != "draft_preview" and catalog.units.get(name, {}).get("role") == "onmyoji"]
            if len(known) == 1:
                masters[side] = known[0]
        more = evidence.lineup_art.resolve(mid, masters) if evidence.lineup_art and outcome else {}
        for side, hit in more.items():
            if catalog.units.get(hit["unit"], {}).get("role") == "onmyoji":
                masters[side] = hit["unit"]
        subjects = confirmed_subjects(snap)
        complete_roster = len(roster) == 2 and len(masters) == 2
        gear = evidence.known_souls(mid, set(roster.get("ally", ())) |
                                    {n for n, reason in snap.get("roster_evidence", {}).get("ally", {}).items()
                                     if reason != "draft_preview"})
        souls = {item["set"] for item in gear.values()}
        participants[mid] = subjects, masters, complete_roster, souls
        bound = scoped_version(version, subjects=subjects, masters=masters, scope="roster", souls=souls, complete=complete_roster)
        complete = bool(outcome and complete_roster)
        lineup = {"picks": roster, "onmyoji": masters, "result": outcome} if complete and bound["balance"]["eligible"] else None
        reasons = [] if bound["balance"]["eligible"] else [bound["balance"]["reason"]]
        if not complete_roster:
            reasons.append("incomplete_confirmed_roster")
        if not outcome:
            reasons.append("unconfirmed_settlement")
        matches[mid] = {"match_id": mid, "tier":"B" if lineup else "C", "visual_tier":"B" if complete else "C",
                        "version":bound, "gate_reasons":reasons, "training_lineup":lineup,
                        "confirmed_draft_gear":gear, "post_match_commander_evidence":more, "inferred_picks":inferred_picks, "confirmed_picks":roster, "confirmed_masters":masters,
                        "result_evidence":settlement_reads, "confirmed_result":outcome, "complete_draft_and_result":complete}
    for event in events:
        mid = event["match"]["match_id"]
        match = matches[mid]
        subjects, masters, complete_roster, souls = participants[mid]
        target = event.get("target") or {}
        bound = scoped_version(version, subjects=subjects | confirmed_subjects(event["match"]), masters=masters,
                               actor=event.get("actor"), target=(None if skill_row(event,catalog).get("scope") in SCOPED else target.get("unit")), skill=event.get("skill"),
                               souls=souls | set(event.get("confirmed_soul_sets", ())), scope="action", complete=complete_roster)
        known_scope=bound.get("historical_scope_verified") or skill_row(event,catalog).get("scope")
        choice=version.get("manual_choice_sources",{}).get(str(event.get("actor"))+"/"+str(event.get("skill")), {})
        apply_effect_scope(event,known_scope,choice,skill_row(event,catalog))
        event["target_scope"]=known_scope
        if choice:
            keys=("scope","effects","source","primary_effect_scope","effect_groups","same_title_can_trigger_automatically")
            event["decision_evidence"]["manual_target_rule"]={key:choice[key] for key in keys if key in choice}

        if event.get("target") and not known_scope:
            event["decision_evidence"]["selection_interpretation"]="observed_click_skill_scope_unknown"
        target = event.get("target") or {}
        candidate, reasons = candidate_action(event, catalog, bound)
        release_reasons = [] if bound["balance"]["eligible"] else [bound["balance"]["reason"]]
        if target.get("method") in {"native_expanding_annulus","native_ring_highlight"}:
            release_reasons.append("native_touch_precision_not_yet_validated_on_real_recordings")
        action = candidate if not release_reasons else None
        tier = "A" if action else "B" if match["training_lineup"] else "C"
        if action:
            match["tier"]="A"
        if candidate:
            match["visual_tier"]="A"
        event.update(tier=tier, version=bound, training_action=action, training_lineup=match["training_lineup"],
                     visual_tier="A" if candidate else "B" if match["complete_draft_and_result"] else "C",
                     gate_reasons=reasons+release_reasons)
    for mid, match in matches.items():
        match["turn_tiers"]=dict(Counter(e["tier"] for e in events if e["match"]["match_id"]==mid))
    return list(matches.values())
