"""Attach source-video coordinates and three causal context frames to review items."""
from math import ceil, floor
from attention_evidence import ask_queue
from replay_viewport import map_game_point, rect_for


def bounds(box,width,height):
    x,y,r,b=box
    return [max(0,min(width-1,floor(x))),max(0,min(height-1,floor(y))),
            max(1,min(width,ceil(r))),max(1,min(height,ceil(b)))]


def around(point,r):
    x,y=point
    return [x-r,y-r,x+r+1,y+r+1]


def question_context(evidence,report):
    fps=evidence["fps"]
    size=report.get("source_size") or [852,480]
    turns={r["turn_id"]:r for r in evidence["turns"]}
    events={}
    for e in report["events"]:
        clock=(e.get("attention_proof") or {}).get("clock") or {}
        events[clock.get("turn_id") or f'panel/{round(e["time_s"]*fps)}']=e
    total=max(1,round(report["duration_s"]*fps))
    questions=[]
    for q0 in evidence.pop("review_items"):
        q=dict(q0)
        key=q["turn_id"]
        t=turns.get(key,{})
        e=events.get(key,{})
        field=q["field_type"]
        target=e.get("target") or t.get("target") or {}
        if field=="目标" and e and e.get("input_origin")=="manual_panel":
            if (e.get("command_target") or {}).get("mode")=="select_self" and e.get("skill"):
                q.update(candidates=[{"value":"self","score":.96}],confidence=.96,status="high-confidence",
                         reason="catalog_self_selection",frame_numbers=[round(e["time_s"]*fps)])
            elif e.get("target_evidence_source")=="confirmed_input_and_seat":
                q.update(candidates=[{"value":target["unit"],"score":.95}],confidence=.95,status="high-confidence",
                         reason="confirmed_input_and_named_seat",frame_numbers=[round(e["time_s"]*fps)])
            elif e.get("effect_target") and not target and e.get("target_scope") not in {"enemy","ally"}:
                group=e["effect_target"].get("scope")
                if group and e.get("skill"):
                    q.update(candidates=[{"value":group,"score":.96}],confidence=.96,status="high-confidence",
                             reason="catalog_scope",frame_numbers=[round(e["time_s"]*fps)])
        qframes=q["frame_numbers"]
        peak=int(q.get("peak_frame",qframes[0]))
        lo=max(0,t.get("start_frame",min(qframes)-round(fps*.3)))
        hi=min(total-1,t.get("end_frame",max(qframes)+round(fps*1.5)+1)-1)
        lo=min(lo,peak);hi=max(peak,hi)
        raw_before=(e.get("state") or {}).get("before") or {}
        raw_settled=(e.get("state") or {}).get("settlement") or {}
        state=t.get("state_frame")
        if state is None and raw_before.get("time_s") is not None:state=round(raw_before["time_s"]*fps)
        seen_state=state is not None and lo<=state<peak
        prior=state if seen_state else max(lo,peak-max(1,round(.18*fps)))
        settled=raw_settled.get("time_s")
        post=round(settled*fps) if settled is not None and raw_settled.get("stable") else None
        if t.get("settlement_frame") is not None:post=t["settlement_frame"]
        if field=="目标" and t.get("impact_frame") is not None and lo<=t["impact_frame"]<=hi:
            peak=t["impact_frame"]
        observed=post is not None and peak<post<=hi
        if not observed:
            frames=[f for f in (t.get("proof") or {}).get("response_frames",[]) if peak<f<=hi]
            observed=bool(frames)
            post=max(frames) if frames else min(hi,max(max(qframes),peak+max(1,round(.4*fps))))
        box=q.get("evidence_box")
        source="observed_overlay" if box else None
        if field=="目标" and not box and target:
            xy=target.get("effect_xy") or target.get("xy")
            if xy:box,source=around(xy,22),"bound_seat"
        relevant=[r for r in t.get("reads",[]) if r["kind"]=={"抵抗":"resist","技能":"skill"}.get(field)
                  and (r["name"] in {x["value"] for x in q["candidates"]})]
        if relevant:
            read=min(relevant,key=lambda r:abs(r["peak_frame"]-peak))
            q["ocr_raw"]=read.get("raw_text")
        if not box and relevant:
            b=min(relevant,key=lambda r:abs(r["peak_frame"]-peak))
            box,peak,source=b["box"],b["peak_frame"],"observed_overlay"
        inputs=e.get("decision_evidence") or {}
        if not box and field=="技能":
            title=inputs.get("matched_title") or {}
            if title.get("box") and e.get("skill"):
                stamp=round((e["time_s"]+title["offset"])*fps)
                if lo<=stamp<=hi:
                    box,peak,source=title["box"],stamp,"observed_overlay"
                    q["ocr_raw"]=title.get("raw") or title.get("text")
            buttons=[b for b in inputs.get("button_geometry",()) if b.get("observed_xy")]
            selected=[b for b in buttons if b.get("selected")]
            if not box and buttons:
                boxes=[around(b["observed_xy"],b.get("observed_radius_px") or b.get("radius") or 20) for b in selected or buttons]
                box=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
                source="observed_button_row"
                if seen_state:peak=state
        if not box and field=="施法者" and t.get("face_box"):
            box,source=t["face_box"],"observed_rail_portrait"
        if not box and field=="施法者":
            rail=[r for r in raw_before.get("action_order",()) if r.get("x") is not None and r.get("y") is not None]
            if rail:
                last=max(rail,key=lambda r:r["y"])
                box,source=around([last["x"],last["y"]],26),"observed_rail_column"
        if not box and field=="目标":
            marks=[h for h in t.get("seat_responses",()) if h.get("xy") and
                   (h.get("unit") or h["slot_id"]) in {c["value"] for c in q["candidates"]}]
            if marks:
                boxes=[around(h["xy"],22) for h in marks]
                box,source=[min(b[0] for b in boxes),min(b[1] for b in boxes),
                            max(b[2] for b in boxes),max(b[3] for b in boxes)],"candidate_seats"
        if not box:
            box,source=([48,53,800,430],"searched_battlefield")
        peak=max(lo,min(hi,peak))
        settled_frame=post if observed else None
        prior=max(0,min(prior,peak-1));post=min(total-1,max(post,peak+1))
        game=bounds(box,852,480)
        rect=rect_for(report.get("viewport") or {},round(peak*2/fps))
        corners=[map_game_point(point,rect,size)["xy_source_px"] for point in (game[:2],game[2:])]
        asset=q.pop("icon_box_game",None)
        if asset:
            a,b=[map_game_point(pt,rect,size)["xy_source_px"] for pt in (asset[:2],asset[2:])]
            q["asset"]={"kind":"soul_icon","bbox":bounds(a+b,*size),"frame":peak}
        elif source=="observed_rail_portrait" and field=="施法者":
            q["asset"]={"kind":"portrait","bbox":bounds(corners[0]+corners[1],*size),"frame":peak}
        q.setdefault("ocr_raw",None)
        q.update(bbox=bounds(corners[0]+corners[1],*size),bbox_game=game,bbox_space="source_video_pixels",
                 bbox_source=source,keyframes={"before":prior,"highlight":peak,"settlement":post},
                 keyframe_evidence={"before":"observed_state" if seen_state and prior==state else
                                           "adjacent_context" if prior<lo else "context",
                                    "settlement":"observed_response" if post==settled_frame and post>peak else
                                                 "adjacent_context" if post>hi else "context"})
        questions.append(q)
        if t:
            for item in t["fields"]:
                if item["field_type"]==field and (len([z for z in t["fields"] if z["field_type"]==field])==1
                                                   or item["frame_numbers"]==qframes):
                    item.update({k:q[k] for k in ("bbox","bbox_space","keyframes","status","confidence","candidates","reason")})
    return ask_queue(questions)
