"""Score native-frame player decisions against separately transcribed recordings."""
import argparse
import hashlib
from collections import Counter
import json
from math import dist
from pathlib import Path

from replay_analyze import atomic_text
from replay_viewport import rect_for, map_game_point
from replay_vision import cjk
from decision_catalog import DecisionCatalog


def score_target_lists(turn, event, viewport, hz, source_size=(852,480)):
    rect = rect_for(viewport, round(turn["time_s"] * hz))
    seats = {unit["id"]: unit["xy"] for unit in turn["units"]}
    target = event.get("target") or {}
    output = {}
    def compare(observed, ids):
        expected = [seats[seat] for seat in ids]
        points = [map_game_point(hit["xy"],rect,source_size)["xy_852x480_video"] for hit in observed if hit.get("xy")]
        pairs = sorted((dist(p, q), i, j) for i, p in enumerate(points) for j, q in enumerate(expected)
                       if dist(p, q) <= 32)
        paired, used = set(), set()
        for _, i, j in pairs:
            if i not in paired and j not in used:
                paired.add(i)
                used.add(j)
        return {"correct": len(used), "reference": len(expected), "extra": len(points) - len(paired)}

    for button in turn["buttons"]:
        ids = button["targets"]
        if not ids or not all(seat in seats for seat in ids):
            continue
        name = button["name"].removesuffix("（普攻）")
        if name != button["name"]:
            observed = next((b.get("possible_units_from_bars", []) for b in event.get("buttons", [])
                             if b["name"] == name and b["appearance"] == "visible"), [])
            output["basic_candidates"] = compare(observed, ids)
        if name == turn["skill"]:
            rings = (event.get("observed_target_rings", []) if
                     event.get("skill") == name and target.get("side") == turn["side"] else [])
            output["selected_skill_rings"] = compare(rings, ids)
    return output


FIELDS = {"time":"出手时刻","actor":"施法者","skill":"实际技能","side":"目标阵营",
          "position":"目标位置","named_target":"具名目标","complete":"三项全对"}


def review_windows(ref):
    windows = ref.get("windows_s")
    if windows is None:
        return None
    normalized = []
    for first, last in sorted(windows):
        if not (0 <= first <= last < float("inf")):
            raise ValueError("Invalid manual review time window")
        if normalized and first <= normalized[-1][1]:
            normalized[-1][1] = max(last, normalized[-1][1])
        else:
            normalized.append([first, last])
    return normalized


def window_index(t, windows):
    if windows is None:
        return 0
    return next((i for i,(first,last) in enumerate(windows) if first<=t<=last), None)


def edits(a, b):
    previous = list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        current = [i]
        for j,cb in enumerate(b,1):
            current.append(min(previous[j]+1,current[-1]+1,previous[j-1]+(ca!=cb)))
        previous = current
    return previous[-1]


def observed_evidence(g, e):
    ev = e.get("decision_evidence") or {}
    vis = e.get("actor_before") or {}
    match = e.get("match") or {}
    target = e.get("target") or {}
    observations = ev.get("native_titles") or []
    nearest = None
    if g.get("skill") and observations:
        gold = cjk(g["skill"])
        ranked = sorted(((edits(cjk(o.get("text") or ""),gold), -o.get("score",0), index, o)
                         for index,o in enumerate(observations) if o.get("text")), key=lambda x:x[:3])
        if ranked:
            n,_,_,observation = ranked[0]
            nearest = {**observation,"edit_distance_to_reference":n}
    roster = match.get("roster") or {}
    slot = next((s for s in match.get("slots",[]) if target.get("slot_id") and s["slot_id"]==target["slot_id"]), None)
    return {
        "actor_before":vis, "roster":roster, "match_id":match.get("match_id"),
        "named_slots":sum(bool(s.get("unit")) for s in match.get("slots",[])),"slot_count":len(match.get("slots",[])),
        "target_slot":slot,"hud":e.get("hud",{}),"selected_slot":ev.get("selected_slot"),
        "button_geometry":ev.get("button_geometry"), "ring_side":ev.get("ring_side"),
        "native_samples":ev.get("native_samples"), "ocr_count":len(observations), "nearest_ocr":nearest,
        "matched_title":ev.get("matched_title"),"skill_method":e.get("skill_method"),
    }


def print_ocr(row):
    if not row:
        return "无"
    return f"「{row.get('text')}」（+{row.get('offset','?')} 秒，OCR 分数 {row.get('score','?')}）"


def field_notes(g, e, flags, ob, nearest_action):
    wrong = [k for k,v in flags.items() if v is False]
    if not wrong:
        return {}
    if not e:
        suffix = (f"最近的自动事件相差 {nearest_action:.3f} 秒。" if nearest_action is not None
                  else "本复核区间没有自动事件。")
        return {k:("时间容差内无可配对的独立自动事件。" + suffix if k=="time"
                   else "该人工回合未与自动事件配对，字段无输出。") for k in wrong}
    result = {}
    def shown(value):
        return str(value) if value is not None else "空"
    if "actor" in wrong:
        before = ob["actor_before"]
        candidates = set(n for names in ob["roster"].values() for n in names)
        recorded = ("有" if g.get("actor") in candidates else "未见") + "人工角色"
        evidence = json.dumps(before.get("evidence") or {}, ensure_ascii=False, separators=(",",":"))
        result["actor"] = (f"人工为{g['actor']}，自动为{shown(e.get('actor'))}。点击前识别为"
                           f"{shown(before.get('unit'))}，当局名单中{recorded}。点击前头像与立绘证据 {evidence}。")
    if "skill" in wrong:
        nearest = ob["nearest_ocr"]
        geometry = ob["button_geometry"]
        selected = shown(ob["selected_slot"])
        result["skill"] = (f"人工为{g['skill']}，自动为{shown(e.get('skill'))}。选中槽 {selected}，"
                           f"选圈阵营 {shown(ob['ring_side'])}。{shown(ob['native_samples'])} 个采样帧中记录了 {ob['ocr_count']} 个 OCR 候选。")
        if nearest:
            result["skill"] += (f" 最接近人工名的读数为{print_ocr(nearest)}，编辑距离 {nearest['edit_distance_to_reference']}。")
        if ob["matched_title"]:
            result["skill"] += " 程序采用的读数为"+print_ocr(ob["matched_title"])+"。"
        if geometry is not None and not selected.isdecimal():
            result["skill"] += f" 几何检测记录 {len(geometry)} 个技能槽。"
    p = e.get("target") or {}
    if "side" in wrong:
        result["side"] = (f"人工阵营 {g['side']}，自动阵营 {shown(p.get('side'))}。"
                          f"时序选圈阵营记录为 {shown(ob['ring_side'])}。")
    if "position" in wrong:
        predicted = p.get("xy_852x480_video")
        result["position"] = (f"人工点位 {g['xy']}，自动点位 {predicted}，相距 {dist(g['xy'],predicted):.1f} 像素；判定还要求阵营一致。"
                              if predicted else f"人工点位 {g['xy']}，程序未输出已确认的指针与消失选圈坐标。")
    if "named_target" in wrong:
        if not p:
            detail = "无已确认的点选位置，未进入站位绑定。"
        elif not p.get("slot_id"):
            detail = "已确认点选位置，未输出可绑定的站位编号。"
        else:
            slot = ob["target_slot"] or {}
            detail = (f"点选分配到 {p['slot_id']}，该槽身份 {shown(slot.get('unit'))}，"
                      f"身份来源 {shown(slot.get('name_source'))}。")
        result["named_target"] = (f"人工目标 {g['target_name']}，自动目标 {shown(p.get('unit'))}。{detail}"
                                  f"本局此刻 {ob['slot_count']} 个站位中 {ob['named_slots']} 个已有身份。")
    if "complete" in wrong:
        causes = [FIELDS[k] for k in ("actor","skill","named_target") if flags[k] is False]
        result["complete"] = "以下必要字段未通过逐项核对："+"、".join(causes)+"。"
    return result


def baseline_reference_key(row):
    return tuple(row.get(k) for k in ("time_s","actor","skill","side","target_name")) + (tuple(row.get("xy") or []),)


def add_baseline(result,path):
    raw = path.read_bytes()
    old = json.loads(raw)
    if old["video_sha256"]!=result["video_sha256"]:
        raise ValueError("Baseline audit belongs to a different video")
    if review_windows(old)!=result["windows_s"]:
        raise ValueError("Baseline and new manual review windows differ")
    older = {baseline_reference_key(r["reference"]):r for r in old["rows"]}
    if len(older)!=len(result["rows"]) or any(baseline_reference_key(r["reference"]) not in older for r in result["rows"]):
        raise ValueError("Baseline and new reference rows differ")
    changes = {}
    for key,current in result["metrics"].items():
        prev = old["metrics"].get(key,{"correct":0,"reference":0})
        n = current["reference"]
        if n!=prev["reference"]:
            raise ValueError(f"Different reference denominator for {key}")
        delta = current["correct"]-prev["correct"]
        changes[key] = {"previous_correct":prev["correct"],"current_correct":current["correct"],
                        "reference":n,"change_correct":delta,"change_percentage_points":round(delta*100/n,3) if n else None}
    for r in result["rows"]:
        previous = older[baseline_reference_key(r["reference"])]["matched"]
        r["baseline_changes"] = {k:("gained" if v else "lost") for k,v in r["matched"].items()
                                 if v is not None and v!=previous.get(k)}
    result["baseline"] = {"file":str(path.resolve()),"sha256":hashlib.sha256(raw).hexdigest(),
                          "previous_events":old["events_emitted"],"previous_extras":len(old["unmatched_predictions"]),
                          "metrics":changes}


def error_report(result):
    lines = ["# 手动决策逐回合核对","",f"视频 SHA-256 为 \x60{result['video_sha256']}\x60。"]
    scope=result["windows_s"]
    lines += ["","计分范围为"+("全片" if scope is None else "、".join(f"{s:g}–{t:g} 秒" for s,t in scope) or "空集")+"。"
              f"程序输出 {result['events_emitted']} 个事件，其中 {result['matched_events']} 个与人工记录配对，"
              f"另有 {len(result['unmatched_predictions'])} 个未配对。"
              "同一事件最多匹配一次，时间容差 0.65 秒。点位要求同阵营且原画面的距离不超过 32 像素。"]
    baseline=result.get("baseline")
    lines += ["","| 字段 | 本版正确 / 可核对 |"+(" 基准正确 / 可核对 | 正确数变化 | 命中率变化 |" if baseline else ""),
              "| --- | --- |"+(" --- | --- | --- |" if baseline else "")]
    for k,label in FIELDS.items():
        c=result["metrics"][k]
        row=f"| {label} | {c['correct']}/{c['reference']} |"
        if baseline:
            b=baseline["metrics"][k]; pts=b["change_percentage_points"]
            row+=f" {b['previous_correct']}/{b['reference']} | {b['change_correct']:+d} | "+(f"{pts:+.1f} 个百分点" if pts is not None else "无可核对项")+" |"
        lines.append(row)
    lines += ["","## 人工逐回合对照","",
              "以下归因仅列自动输出中可验证的证据与未通过的判定环节。遮挡、画质或模型内部原因需要另查原帧。"]
    if not result["rows"]:
        lines += ["","本范围人工确认 0 次手动出手，可核查误报，召回率无分母。"]
    for i,r in enumerate(result["rows"],1):
        g=r["reference"]; e=r["prediction"] or {}
        lines += ["",f"### {i}. {g['time_s']:.3f} 秒","",
                  f"人工记录为 {g.get('actor') or '待核'} · {g.get('skill') or '待核'} → {g.get('target_name') or g.get('target_scope') or g.get('target_kind') or '待核'}。"
                  f"自动输出为 {e.get('actor') or '空'} · {e.get('skill') or '空'} → {(e.get('target') or {}).get('unit') or (e.get('effect_target') or {}).get('scope') or '空'}。"]
        note=g.get("note") or g.get("manual_evidence")
        if note:
            lines.append("人工依据为"+note)
        for k,note in r["field_notes"].items():
            lines += ["",f"- **{FIELDS[k]}**　{note}"]
        if not r["field_notes"]:
            lines += ["","本回合所有有人工答案的字段均正确。"]
        if r.get("baseline_changes"):
            change=", ".join(f"{FIELDS[k]}{'新增命中' if v=='gained' else '由命中变为未命中'}" for k,v in r["baseline_changes"].items())
            lines += ["","基准对照中，"+change+"。"]
    lines += ["","## 额外事件",""]
    lines += [f"- {r['time_s']:.3f} 秒。{r['reason']}" for r in result["extra_events"]] or ["本次没有额外事件。"]
    return "\n".join(lines)+"\n"


def audit(run, reference, baseline=None):
    ref = json.loads(reference.read_text("utf-8"))
    report = json.loads((run/"decisions.json").read_text("utf-8"))
    from replay_scope import admission, COMPAT_CLIP, COMPAT_BVID
    dates = report.get("version") or {}
    compatibility = (dates.get("dataset_scope")=="compatibility_only" and dates.get("source_bvid")==COMPAT_BVID
                     and report.get("sha256")==COMPAT_CLIP)
    if not compatibility and admission(dates)!="modern":
        raise ValueError("Modern replay evaluation: "+admission(dates))
    if report["sha256"]!=ref["video_sha256"]:
        raise ValueError("Reference belongs to another recording")
    windows = review_windows(ref)
    truth = [g for g in ref["actions"] if window_index(g["time_s"],windows) is not None]
    predicted = [e for e in report["events"] if window_index(e["time_s"],windows) is not None and
                 (e.get("input_origin")=="manual_panel" or e.get("acting_side","ally")=="ally")]
    pairs = sorted((abs(e["time_s"]-g["time_s"]),i,j) for i,g in enumerate(truth)
                   for j,e in enumerate(predicted) if abs(e["time_s"]-g["time_s"])<=.65
                   and window_index(e["time_s"],windows)==window_index(g["time_s"],windows))
    matched,used = {},set()
    for _,i,j in pairs:
        if i not in matched and j not in used:
            matched[i]=j
            used.add(j)
    counts=Counter()
    total=Counter()
    rows=[]
    button_scored=button_hits=basic_hits=checked_turns=0
    detail=Counter()
    catalog=DecisionCatalog()
    for i,g in enumerate(truth):
        j=matched.get(i)
        e=predicted[j] if j is not None else {}
        p=e.get("target") or {}
        actor=bool(e.get("actor") and e["actor"]==g["actor"])
        skill=bool(e.get("skill") and g["skill"] and cjk(e["skill"])==cjk(g["skill"]))
        selected_side=p.get("side") or e.get("selected_target_side")
        side=bool(selected_side and selected_side==g["side"])
        pointer=(e.get("pointer_target") if "pointer_target" in e else p) or {}
        pos=bool(pointer.get("side")==g["side"] and g["xy"] and pointer.get("xy_852x480_video") and
                 dist(g["xy"],pointer["xy_852x480_video"])<=32)
        name=bool(p.get("side")==g["side"] and g["target_name"] and p.get("unit")==g["target_name"])
        checks={"time":(True,bool(e)),"actor":(g["actor"],actor),"skill":(g["skill"],skill),
                "side":(g["side"],side),"position":(g["xy"],pos),"named_target":(g["target_name"],name),
                "complete":(g["actor"] and g["skill"] and g["target_name"],actor and skill and name)}
        for field,(eligible,correct) in checks.items():
            if eligible:
                total[field]+=1
                counts[field]+=correct
        seats=[s for s in (e.get("match") or {}).get("slots",[]) if s.get("xy") and not s.get("summon")]
        detail["human_turns"]+=1
        detail["matched_turns"]+=bool(e)
        detail["turns_with_seats"]+=bool(seats)
        measured=[s for s in seats if s.get("hp_anchor_observed") or ("hp_anchor_observed" not in s and s.get("status")=="visible")]
        detail["turns_with_measured_seats"]+=bool(measured)
        detail["turns_with_both_sides_measured"]+={s["side"] for s in measured}=={"ally","enemy"}
        detail["turns_with_named_seats"]+=any(s.get("unit") for s in seats)
        detail["turns_with_seats_both_sides"]+={s["side"] for s in seats}=={"ally","enemy"}
        if p.get("slot_id") and pos:
            detail["correct_clicks_bound_to_seat"]+=1
        retrospective=e.get("retrospective_target") or {}
        if g.get("target_name"):
            detail["offline_named"]+=bool(name or (pos and retrospective.get("unit")==g["target_name"]))
        actor_options=e.get("pre_turn_alternatives_by_actor",{}).get(g.get("actor"),[])
        options=e.get("buttons",[])
        before={b["name"]:b["appearance"] for b in options if b.get("name")}
        assumed={b["name"]:b["appearance"] for b in actor_options if b.get("name")}
        checked=g.get("checked_buttons") or {}
        basic_names={s["name"] for s in catalog.skills.get(g.get("actor"),()) if s.get("slot")==1}
        for key,state in checked.items():
            detail["checked_names"]+=1
            detail["correct_names"]+=before.get(key)==state
            detail["names_given_actor"]+=(assumed if actor_options else before).get(key)==state
            if key in basic_names:
                detail["basic_names_checked"]+=1
                detail["basic_names_correct"]+=before.get(key)==state
        for button in g.get("checked_button_slots",[]):
            slot=next((b for b in options if b.get("slot")==button["slot"]),{})
            if button.get("role")=="basic":
                detail["basic_slots_checked"]+=1
                labeled=bool(slot.get("is_basic_slot") or slot.get("kind") in ("普攻","basic") or slot.get("name") in basic_names)
                detail["basic_slots_correct"]+=labeled and slot.get("appearance")==button.get("appearance")
            if button.get("appearance"):
                detail["slot_states_checked"]+=1
                detail["slot_states_correct"]+=slot.get("appearance")==button["appearance"]
            if button.get("selected") is not None:
                detail["selected_checked"]+=1
                detail["selected_correct"]+=slot.get("selected")==button["selected"]
        if checked and g.get("actor")=="藤原道长":
            checked_turns+=1
            basic_hits+=any(before.get(key)==checked[key] for key in checked if key in basic_names)
            button_hits+=sum(before.get(key)==state for key,state in checked.items())
            button_scored+=len(checked)
        rows.append({"reference":g,"prediction":None if not e else
                     {k:e.get(k) for k in ("time_s","actor","skill","skill_method","target","effect_target","selected_target_side","buttons")},
                     "matched":{k:bool(right) if eligible else None for k,(eligible,right) in checks.items()}})
        observation = observed_evidence(g,e)
        nearest = min((abs(other["time_s"]-g["time_s"]) for other in predicted
                       if window_index(other["time_s"],windows)==window_index(g["time_s"],windows)),default=None)
        rows[-1].update(evidence=observation,field_notes=field_notes(g,e,rows[-1]["matched"],observation,nearest))
        if "units" in g and "buttons" in g:
            rows[-1]["target_lists"] = score_target_lists(g,e,report["viewport"],ref["viewport_sample_hz"],
                                                         report.get("source_size",(852,480)))
    extra=[]
    for j,e in enumerate(predicted):
        if j in used:
            continue
        t=e["time_s"]
        near=min((abs(t-g["time_s"]) for g in truth if window_index(t,windows)==window_index(g["time_s"],windows)),default=None)
        reason=("本区间没有可确认的人工手动出手。" if near is None else
                f"最近人工出手相距 {near:.3f} 秒，"+("超出时间容差。" if near>.65 else "容差内的人工出手已与另一个事件配对。"))
        ob=observed_evidence({},e)
        reason+=f" 自动角色 {e.get('actor') or '空'}、技能 {e.get('skill') or '空'}，记录到 {ob['ocr_count']} 个标题读数。"
        extra.append({"time_s":t,"reason":reason,"evidence":ob})
    result={"video_sha256":report["sha256"],"windows_s":windows,
            "source_counts":{"raw_reference":len(ref["actions"]),"raw_predictions":len(report["events"])},
            "metrics":{k:{"correct":counts[k],"reference":total[k]} for k in FIELDS},
            "events_emitted":len(predicted),"matched_events":len(matched),
            "unmatched_predictions":[e["time_s"] for j,e in enumerate(predicted) if j not in used],
            "extra_events":extra,
            "emitted_fields":{"actor":sum(bool(e["actor"]) for e in predicted),"skill":sum(bool(e["skill"]) for e in predicted),
                              "position":sum(bool(((e.get("pointer_target") if "pointer_target" in e else e.get("target")) or {}).get("xy_852x480_video")) for e in predicted),
                              "named_target":sum(bool((e["target"] or {}).get("unit")) for e in predicted)},
            "checked_fuji_buttons":{"turns":checked_turns,"correct_buttons_with_state":button_hits,
                                    "reference_buttons":button_scored,"correct_basic":basic_hits},
            "seat_button_metrics":dict(detail),"rows":rows}
    if baseline:
        add_baseline(result,Path(baseline))
    atomic_text(run/"decision-audit.json",json.dumps(result,ensure_ascii=False,indent=2))
    atomic_text(run/"decision-errors.md",error_report(result))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("reference",type=Path)
    parser.add_argument("--baseline",type=Path,help="Previously scored audit for the same recording and reference")
    args=parser.parse_args()
    result=audit(args.run,args.reference,args.baseline)
    print(json.dumps({k:v for k,v in result.items() if k not in {"rows","extra_events"}},ensure_ascii=False))
