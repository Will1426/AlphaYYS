"""Score only sealed predictions. Historical correct answers, expected abstentions and skips have distinct denominators."""
import argparse
from collections import Counter,defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from ask_me_data import is_equipment_question
from attention_audit import score
from audit_cast_review import lines,qid,reference
from run_turn_regression import CASES,OUTPUTS,digest,save,supplement
from soul_review import LEDGER,ROOT,sources


def read(p):
    return json.loads(p.read_bytes())


def verify_predictions(out):
    receipt=read(out/"prediction-receipt.json");freeze=read(out/"recognition-freeze.json")
    if set(receipt)!=set(CASES):raise ValueError("Expected five sealed predictions before scoring")
    for clip in CASES:
        if ({k:digest(out/clip/k) for k in OUTPUTS}!=receipt[clip] or
                read(out/clip/"prediction-seal.json")["freeze"]!=digest(out/"recognition-freeze.json")):
            raise ValueError("Prediction seal changed: "+clip)
    extra=out/"ledger-supplement/ge"
    selo=read(extra/"prediction-seal.json")
    if selo["inputs"]["recognition_freeze"]!=digest(out/"recognition-freeze.json") or selo["outputs"]!={k:digest(extra/k) for k in OUTPUTS}:
        raise ValueError("Missing or invalid supplemental prediction seal")
    return freeze


def aligned(q,old,turns):
    peak=q["keyframes"]["highlight"]
    holder=[t for t in turns if t["start_frame"]<=peak<t["end_frame"]]
    if len(holder)==1:
        t=holder[0]
        if is_equipment_question(q) or t.get("action_class")=="duel_referee":return t
        release=t.get("release_frame")
        if release is not None and (old is None or old["start_frame"]<=release<old["end_frame"]):return t
    if is_equipment_question(q):return None
    k=q["keyframes"];lo,hi=sorted((k["before"],k["settlement"]))
    if old:lo=max(lo,old["start_frame"]);hi=min(hi,old["end_frame"]-1)
    matches=[t for t in turns if t.get("phase")=="cast" and lo<=t["release_frame"]<=hi]
    return matches[0] if len(matches)==1 else None


def field_value(q,t,attention):
    if not t:return None
    field=q["field_type"];proof=t.get("proof",{})
    if field=="御魂":
        if is_equipment_question(q):
            eq=proof.get("equipment") or {}
            return eq.get("set") if eq.get("status") in {"confirmed","high-confidence"} else None
        k=q["keyframes"];lo,hi=sorted((k["before"],k["settlement"]))
        hits={r["name"] for r in attention.get("soul_triggers",()) if str(r["match_id"])==str(q["match_id"])
              and r["status"]=="high-confidence" and any(lo<=f<=hi for f in r["frames"])}
        return next(iter(hits)) if len(hits)==1 else None
    if t.get("action_class")=="duel_referee":return t.get("executor") if field=="施法者" else None
    if t.get("phase")!="cast":return None
    if field=="施法者":return t.get("actor") if proof.get("actor_confirmed") else None
    if field=="技能":return t.get("skill") if proof.get("skill_confirmed") else None
    if field=="目标":
        command=t.get("command_target") or {};target=t.get("target") or {}
        if target.get("scope")=="self":return "self"
        if command.get("mode")=="select_unit":
            return target.get("unit") or (target.get("slot_id") if target.get("position_evidence") else None)
        if target.get("unit"):return target["unit"]
    labels={r["candidates"][0]["value"] for r in t.get("fields",()) if r["field_type"]==field and
            r.get("status")=="high-confidence" and r["candidates"]}
    return next(iter(labels)) if len(labels)==1 else None


def region_match(old,new):
    if not old or not new:return True
    x,y,r,b=old;a,c,d,e=new
    return max(0,min(r,d)-max(x,a))*max(0,min(b,e)-max(y,c))>=.3*max(1,min((r-x)*(b-y),(d-a)*(e-c)))


def false_alarm(q,turns,attention):
    key=q["keyframes"];lo,hi=sorted((min(key["before"],key["highlight"]),max(key["highlight"],key["settlement"])))
    if q["field_type"]!="御魂":
        return any(t.get("phase")=="cast" and lo<=t["release_frame"]<=hi for t in turns)
    if is_equipment_question(q):
        for t in turns:
            if not t["start_frame"]<=key["highlight"]<t["end_frame"]:continue
            eq=t["proof"].get("equipment") or {}
            if eq.get("basis") in {"inner_circle_art","unidentified_circle"} and eq.get("state_origin") not in {"unchanged","unchanged_appearance"}:
                if region_match(q.get("bbox_game"),eq.get("bbox_game")):return True
        return False
    return any(str(r.get("match_id"))==str(q["match_id"]) and any(lo<=f<=hi for f in r["frames"]) and
               region_match(q.get("bbox_game"),r.get("box")) for r in attention.get("soul_triggers",()))


def ledger_class(kind,value):
    if kind=="skip":return "excluded"
    if kind=="false_positive":return "negative"
    if kind in {"value","system_turn","summon"} and value:return "positive"
    raise ValueError("No scoring definition for ledger answer "+str(kind))


def fixed_self_reference(truth, db):
    """Derive a missing scope from independent, same-skill references and the historical active clause."""
    observed = defaultdict(set)
    for action in truth["actions"]:
        scope = action.get("target_name") or action.get("target_scope")
        if scope:
            observed[action.get("actor"), action.get("skill")].add(scope)
    actions = []
    evidence = []
    for action in truth["actions"]:
        actions.append(action)
        owner, skill = action.get("actor"), action.get("skill")
        if not owner or not skill or action.get("target_name") or action.get("target_scope"):
            continue
        if observed[owner, skill] != {"self"}:
            continue
        sql = """SELECT DISTINCT s.effect FROM skill_version s JOIN character_version c
                 ON c.id=s.character_id AND c.rev=s.rev WHERE c.name=? AND s.name=?"""
        texts = [row[0] or "" for row in db.execute(sql,(owner,skill))]
        clauses = {text.partition("【施放】")[2].strip() for text in texts}
        if len(clauses) != 1:
            continue
        clause, = clauses
        if ("提升自身" not in clause or any(word in clause for word in ("目标","全体","友方","敌方","选择","召唤","或"))):
            continue
        actions[-1] = {**action,"target_scope":"self"}
        evidence.append({"time_s":action["time_s"],"actor":owner,"skill":skill,
                         "independent_self_examples":[a["time_s"] for a in truth["actions"] if
                             a.get("actor")==owner and a.get("skill")==skill and a.get("target_scope")=="self"],
                         "historical_active_clause":clause})
    return {**truth,"actions":actions}, evidence


def commander_score(report, attention, truth, commanders):
    # Preserve every cast in the matcher, including events with a different target.
    events = []
    for event in report["events"]:
        target = event.get("target") or {}
        events.append(event if target.get("unit") in commanders else {**event, "target": None})
    actions = [a if a.get("target_name") in commanders else {**a, "target_name": None} for a in truth["actions"]]
    result = score({**report, "events": events}, attention, {**truth, "actions": actions}, [], [])
    return {key: result["semantic_target"][key] for key in ("correct", "nonempty", "reference")}


def measure(out):
    freeze=verify_predictions(out)
    cases={};results={};previous={};bank={};old_turns={}
    for period in ("scope-review","cast-review"):
        folder=ROOT/"results"/period
        for q in lines(folder/"ask-me-calibration.jsonl"):
            bank[qid(q)]=(period,q)
        for clip in (tuple(CASES)+("ge",) if period=="scope-review" else CASES):
            old_turns[period,clip]={t["turn_id"]:t for t in read(folder/clip/"attention.json")["turns"]}
    with closing(sqlite3.connect((ROOT/"data/onmyoji.sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as catalog:
        commanders = {row[0] for row in catalog.execute("SELECT name FROM decision_unit WHERE role='onmyoji'")}
    for clip in CASES:
        p=out/clip
        report=read(p/"decisions.json");att=read(p/"attention.json")
        if report["sha256"]!=freeze["cases"][clip]["video_sha256"]:raise ValueError("Unexpected recording")
        results[clip]=att
        previous[clip]=read(ROOT/"results/cast-review"/clip/"attention.json")
        train=lines(p/"training.jsonl"); gold=reference(clip)
        s=score(report,att,gold,train,[])
        supplemented = reference(clip,True)
        s["tier_a_supplemented"]=score(report,att,supplemented,train,[])["tier_a"]
        with closing(sqlite3.connect((ROOT/"data/onmyoji.sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as catalog:
            derived, s["mechanical_scope_evidence"] = fixed_self_reference(supplemented,catalog)
        s["tier_a_with_fixed_rule"] = score(report,att,derived,train,[])["tier_a"]
        ids=[e["attention_proof"]["clock"]["turn_id"] for e in report["events"]]
        s["repeated_active_casts"]=len(ids)-len(set(ids))
        s["proposal_rejections"]=dict(Counter(r["reason"] for r in report.get("rejected_panel_proposals",())))
        s["phases"]=dict(Counter(t.get("phase") for t in att["turns"]))
        s["quick"]=sum(e["attention_proof"]["clock"].get("release_basis")=="manual_panel_closed" for e in report["events"])
        s["commanders"]=att.get("commander_locks",[])
        named=[e for e in report["events"] if (e.get("target") or {}).get("unit")]
        s["commander_targets"]=sum((e["target"].get("slot_id") or "").endswith("-4") for e in named)
        s["guards"]=[{"turn_id":t["turn_id"],**t["proof"]["guard_intercept"]} for t in att["turns"] if t["proof"].get("guard_intercept")]
        s["commander_reference"] = commander_score(report, att, gold, commanders)
        prior_report = read(ROOT/"results/cast-review"/clip/"decisions.json")
        s["previous_commander_reference"] = commander_score(prior_report, previous[clip], gold, commanders)
        s["rail_named"] = sum(
            bool(eq.get("set") and eq.get("basis") in {"inner_circle_art", "unidentified_circle"}
                 and eq.get("status") in {"confirmed", "high-confidence"})
            for t in att["turns"] for eq in [t["proof"].get("equipment") or {}]
        )
        s["rail_scan"]=att["rail_equipment_scan"]
        s["offline_uncertainties"]=report["offline_uncertainties"]
        s["offline_probes"]=report["offline_probe_count"]
        cases[clip]=s
    results["ge"]=read(out/"ledger-supplement/ge/attention.json")
    extra_counts=Counter()
    splits=defaultdict(Counter);fields=defaultdict(Counter);groups=defaultdict(Counter);inventory=Counter();details=[]
    registry=sources()
    with closing(sqlite3.connect(LEDGER.resolve().as_uri()+"?mode=ro",uri=True)) as cx:
        cx.row_factory=sqlite3.Row
        sql="""SELECT a.qid,a.video_sha,a.usage,a.kind,a.value,a.field,c.category,c.reason,c.turn_side,o.note
               FROM answers a LEFT JOIN review_classifications c USING(qid) LEFT JOIN review_observations o USING(qid) ORDER BY a.qid"""
        for row in cx.execute(sql):
            group=ledger_class(row["kind"],row["value"]);usage=row["usage"];inventory[group]+=1
            counts=splits[usage];counts[group]+=1
            field=fields[row["field"]];field[group]+=1
            if group=="excluded":
                details.append({"qid":row["qid"],"usage":usage,"class":"excluded","scoring":"excluded_skip"})
                continue
            item=bank.get(row["qid"])
            if item is None:
                counts["unmapped_"+group]+=1
                details.append({"qid":row["qid"],"usage":usage,"class":group,"scoring":"unmapped_question"})
                continue
            period,q=item;clip=q["clip"]
            if q["video_sha256"]!=row["video_sha"]:raise ValueError("ledger source mismatch")
            if registry[row["video_sha"]]["usage"]!=usage:raise ValueError("split mismatch")
            if clip not in results:
                counts["outside_five_"+group]+=1;field["outside_five_"+group]+=1
                details.append({"qid":row["qid"],"usage":usage,"class":group,"scoring":"outside_five","clip":clip})
                continue
            if clip=="ge":counts["supplement_"+group]+=1
            historical=old_turns[period,clip].get(q.get("turn_id"))
            detail={"qid":row["qid"],"usage":usage,"clip":clip,"historical_bank":period,"match":q["match_id"],
                    "field":q["field_type"],"frame":q["keyframes"]["highlight"],"class":group,"scoring":"covered"}
            flags=[q["field_type"]]
            if is_equipment_question(q):flags.append("佩戴御魂")
            elif q["field_type"]=="御魂":flags.append("御魂触发")
            if q.get("calibration_probe") and q["field_type"]=="目标":flags.append("原高置信目标")
            if row["category"]:flags.append("复核_"+row["category"])
            if q["field_type"]=="施法者" and group=="positive" and row["kind"]=="system_turn":flags.append("系统回合")
            if row["category"]=="尚未出招" and row["turn_side"]=="enemy":flags.append("敌方等待")
            note=(row["reason"] or "")+" "+(row["note"] or "")
            if "拖屏" in note or "转镜头" in note or "挪动屏幕" in note:flags.append("拖屏")
            if "退出" in note or "逃跑" in note:flags.append("退出")
            versions=[("current",results[clip])]
            if clip in previous:versions.insert(0,("previous",previous[clip]))
            for version,att in versions:
                turns=[t for t in att["turns"] if t["turn_id"].split("/")[0]==str(q["match_id"])]
                base=version+"_"
                measured={base+group+"_covered":1}
                if group=="negative":
                    alarm=false_alarm(q,turns,att);detail[version+"_alarm"]=alarm
                    measured[base+"negative_suppressed"]=int(not alarm)
                else:
                    t=aligned(q,historical,turns);label=field_value(q,t,att)
                    detail[version+"_prediction"]=label
                    detail[version+"_correct"]=label is not None and label==row["value"]
                    measured[base+"positive_correct"]=int(label is not None and label==row["value"])
                    measured[base+"positive_emitted"]=int(label is not None)
                    if clip in CASES and label and t and (t.get("target") or {}).get("slot_id","") and q["field_type"]=="目标":
                        if t["target"]["slot_id"].endswith("-4"):groups["四号位具名输出"][base+"emitted"]+=1;groups["四号位具名输出"][base+"correct"]+=int(label==row["value"])
                cohorts=[groups[tag] for tag in flags] if clip in CASES else [extra_counts]
                for c in (counts,field,*cohorts):c.update(measured)
            details.append(detail)
    old_counts=Counter()
    for clip in CASES:
        for q in lines(ROOT/"results/cast-review"/clip/"ask-me.jsonl"):old_counts[q["status"]]+=1
    if len(details)!=sum(inventory.values()):raise ValueError("Unaccounted ledger rows")
    return {"official_clips":list(CASES),"cases":cases,"ledger_inventory":dict(inventory),
            "ledger_by_usage":splits,"ledger_by_field":fields,"cohorts":groups,"scored_items":details,
            "previous_offline_items":dict(old_counts),"ledger_supplement":{"clip":"ge","scores":dict(extra_counts)},"new_manual_tasks":0}


def fraction(a,b):
    return f"{a}/{b}（{a/b:.1%}）" if b else "0/0（无可判样本）"


def report_text(m):
    from collections import Counter
    cols=m["cases"];old=read(ROOT/"results/cast-review/metrics.json")
    sums=lambda g,c,k:sum(s[c].get(k,0) for s in g.values())
    def numbers(g):
        return [(sums(g,*a),sums(g,*b)) for a,b in [
            (("manual","matched"),("manual","reference")),
            (("semantic_target","correct"),("semantic_target","reference")),
            (("semantic_target","correct"),("semantic_target","nonempty")),
            (("tier_a_supplemented","correct"),("tier_a_supplemented","exported"))]]
    current=numbers(cols);baseline=numbers(old["cases"])
    out=["# 五场斗技录像的回合与御魂回归","",
         "识别输入在运行前冻结，五场预测全部封存后才读取参考答案。按录像摘要、场次、原题帧和逻辑回合对齐。"
         "开发片使用其他开发片的人工原型，十二夜梦只使用开发片原型。原快审队列和原始答案均保留。","",
         "| 冻结参考指标 | 上轮 | 本轮 |","|---|---:|---:|"]
    for label,a,b in zip(("我方参考出手命中","具名目标召回","具名目标非空精确率","自动 Tier A 已证正确 / 全部导出"),baseline,current):
        out.append(f"| {label} | {fraction(*a)} | {fraction(*b)} |")
    out+=["","| 录像 | 出手命中 | 具名目标召回 | 具名非空精确率 | 自动 Tier A |",
          "|---|---:|---:|---:|---:|"]
    for c,s in cols.items():
        name={"tykki":"Tykki-Mikk","main":"澄宝不睡觉","hen":"yys痕酱","kao":"yys靠脸混饭","control":"十二夜梦（独立校准）"}[c]
        out.append("| "+name+" | "+" | ".join(fraction(*p) for p in numbers({c:s}))+" |")
    tier=Counter()
    for s in cols.values():tier.update(s["tier_a_supplemented"])
    bridged = Counter()
    for case in cols.values():
        bridged.update(case["tier_a_with_fixed_rule"])
    out+=["",f"自动 Tier A 共 {tier['exported']} 条，其中 {tier['correct']} 条有原参考或既有补核支持，"
          f"{tier['confirmed_wrong']} 条判错，{tier['unreviewable']} 条原参考不足。可判部分精确率为 "
          f"{fraction(tier['correct'],tier['correct']+tier['confirmed_wrong'])}。","",
          f"再按同一录像其他人工确认的同角色同技能自指记录，并核对历史技能各版本的主动条款，得到 "
          f"{fraction(bridged['correct'],bridged['exported'])}。按技能规则补足的目标单独列于 metrics.json 的 mechanical_scope_evidence。","",
          "## 回合边界、四号位与挡刀",""]
    duplicates=sum(s["repeated_active_casts"] for s in cols.values())
    quick=sum(s["quick"] for s in cols.values())
    guards=sum(len(s["guards"]) for s in cols.values())
    out += [f"本轮有 {quick} 次手动出手在收栏前没有读到倒计时。每个已识别行动条回合内，重复发布的主动施放为 {duplicates}。"
            "该计数衡量同一已识别回合内的重复，行动条被遮挡后分段的实际错误另由历史等待负例衡量。","",
            "| 历史负例 | 上轮压下 | 本轮压下 |","|---|---:|---:|"]
    for tag in ("复核_尚未出招","敌方等待","拖屏","退出"):
        b=m["cohorts"].get(tag,{})
        out.append("| "+tag.removeprefix("复核_")+" | "+" | ".join(
            fraction(b.get(v+"_negative_suppressed",0),b.get(v+"_negative_covered",0)) for v in ("previous","current"))+" |")
    locks=sum(len(s["commanders"]) for s in cols.values());master=sum(s["commander_targets"] for s in cols.values())
    commander_lines = []
    for column in ("previous_commander_reference", "commander_reference"):
        summary = Counter()
        for case in cols.values():
            summary.update(case[column])
        commander_lines.append(f"{fraction(summary['correct'],summary['reference'])}，非空精确率 {fraction(summary['correct'],summary['nonempty'])}")
    out+=["", "以原参考点名阴阳师或英杰的目标核算，上轮召回 "+commander_lines[0]+"。本轮召回 "+commander_lines[1]+"。", "",
          f"整局锁定 {locks} 个阵营的四号位身份，产生 {master} 条四号位具名目标。观察到 {guards} 次满足"
          "同阵营一人离位、另一人原地、双人掉血与援护者归位的分担。无法用这些几何证据单独区分薙魂和式神自身援护。","",
          "## 人工账本",""]
    inv=m["ledger_inventory"]
    out += [f"账本共 {sum(inv.values())} 条，具体答案 {inv['positive']} 条，误报 {inv['negative']} 条，跳过 {inv['excluded']} 条。"
            "正例只认实际输出的正确值。误报按原窗口内是否仍报告动作或相应御魂证据计分。跳过仅登记数量。","",
            "| 用途 | 正例命中 / 可核正例 | 误报消除 / 可核负例 | 其中鸽海成路正例 / 负例 | 未映射正例 / 负例 | 跳过 |",
            "|---|---:|---:|---:|---:|---:|"]
    for split,b in m["ledger_by_usage"].items():
        out.append(f"| {split} | {fraction(b.get('current_positive_correct',0),b.get('current_positive_covered',0))} | "
                   f"{fraction(b.get('current_negative_suppressed',0),b.get('current_negative_covered',0))} | "
                   f"{b.get('supplement_positive',0)} / {b.get('supplement_negative',0)} | "
                   f"{b.get('unmapped_positive',0)} / {b.get('unmapped_negative',0)} | {b.get('excluded',0)} |")
    covered = Counter()
    for usage in m["ledger_by_usage"].values():
        covered.update(usage)
    out += ["",f"全部账本正例命中 {fraction(covered['current_positive_correct'],covered['current_positive_covered'])}，"
               f"压下既有误报 {fraction(covered['current_negative_suppressed'],covered['current_negative_covered'])}。"]
    out+=["","鸽海成路使用同一冻结识别器补验，单列于账本总计。下表与上版比较时使用共同的五场。","","| 账本正例子集 | 上轮正确 / 可核 | 本轮正确 / 可核 | 本轮正确 / 给出答案 |","|---|---:|---:|---:|"]
    for name in ("目标","原高置信目标","施法者","技能","抵抗","佩戴御魂","御魂触发"):
        b=m["cohorts"].get(name,{})
        out.append(f"| {name} | {fraction(b.get('previous_positive_correct',0),b.get('previous_positive_covered',0))} | "
                   f"{fraction(b.get('current_positive_correct',0),b.get('current_positive_covered',0))} | "
                   f"{fraction(b.get('current_positive_correct',0),b.get('current_positive_emitted',0))} |")
    stats=Counter();reject=Counter()
    for s in cols.values():
        stats.update(s["rail_scan"]["outcomes"]);reject.update(s["rail_scan"]["exclusions"])
    later=sum(s["offline_uncertainties"] for s in cols.values());probes=sum(s["offline_probes"] for s in cols.values())
    prev=m["previous_offline_items"].get("uncertainty",0)
    previous_total=sum(m["previous_offline_items"].values())
    current_total=later+probes
    out+=["","## 行动条御魂与待核量","",
          f"五场有 {stats['eligible_holders']} 个行动者、阵营与位置均获确认的式神回合，其中 {stats['circle_packets']} 个读到稳定圆标。"
          f"可命名的稳定圆标 {fraction(sum(s['rail_named'] for s in cols.values()),stats['circle_packets'])}。"
          f"散件确定检出 {stats['散件']} 个回合，已有套装随后消失 {stats['无生效套装']} 个回合。"
          f"跨回合确认状态变更 {stats['soul_state_change']} 次，沿用前次已识别或相同未命名圆标 "
          f"{stats['unchanged']+stats['unchanged_appearance']} 次。","",
          "按原帧统计的屏蔽原因包括 "+("、".join(f"{k} {n}" for k,n in reject.items()) or "无")+"。"
          "旧版全场御魂触发浮标与本轮行动条佩戴信息分开核验。","",
          f"五场按相同口径汇总抽样平衡前的待核项，由 {prev} 项变为 {later} 项，变化 {(later-prev)/max(prev,1):+.1%}。"
          f"加上高置信抽查候选，抽样前全部条目由 {previous_total} 变为 {current_total}（{(current_total-previous_total)/max(previous_total,1):+.1%}），"
          f"其中本轮高置信候选 {probes} 个。实际派发人工题 0 道。上轮页面显示的 375 道已经过平衡抽样。","",
          "## 机制依据与复算文件","",
          "行动条当前头像定位当手。花海、御魂和守护的触发条件用于区分主动输入和被动结算。"
          "倒计时的出现时点按这批实录 HUD 处理。"
          " [行动顺序](https://www.sohu.com/a/562137087_421894) · [花海回合初触发](https://m.ali213.net/news/gl2006/444593.html) · "
          "[御魂目录](https://yys.huijiwiki.com/wiki/御魂检索器)","",
          "[识别冻结清单](recognition-freeze.json) · [预测哈希](prediction-receipt.json) · [逐项对账](metrics.json)"]
    return "\n".join(out)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    out=parser.parse_args().output.resolve()
    # No answers are read until all six inference processes have exited and their hashes are sealed.
    supplement(out)
    metrics=measure(out)
    save(out/"metrics.json",metrics)
    from replay_analyze import atomic_text
    atomic_text(out/"ACCEPTANCE.md",report_text(metrics))
    print(json.dumps({k:metrics[k] for k in ("ledger_inventory","ledger_by_usage","new_manual_tasks")},ensure_ascii=False))
