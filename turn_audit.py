"""Blind, window-level review of frozen live observations. Scoring uses only local files."""
import argparse
from collections import Counter, defaultdict
from bisect import bisect_right
import csv
import json
from math import floor, isfinite
from pathlib import Path
import re

SHEET = "逐手核对.csv"
SNAPSHOT = "预测快照.json"
FIELDS = "片段 核验 编号 出手秒 行动者 可选键 可选技能提示 实际施法 实际点选 目标残血 我方白盾 敌方白盾 行动条下一位 鬼火 我方阴阳师 敌方阴阳师 证据图 核对提示".split()
TURN_FIELDS = "行动者 可选键 实际施法 实际点选 我方白盾 敌方白盾 行动条下一位 鬼火".split()
SIDES = {"ally": "我", "enemy": "敌"}
MASTERS = ("我方阴阳师", "敌方阴阳师")
TOLERANCE = .65
NO_PICK = "无需点人"
UNKNOWN = "不可判"


def write_csv(path, fields, rows, mode="w"):
    with path.open(mode, encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def label(side, name):
    return SIDES[side] + "/" + (name or "?") if side in SIDES else ""


def named(x):
    return bool(x and "/" in x and not x.endswith("/?"))


def buttons(row, active):
    """Only observed panel checks minus passive/disabled slots. Do not simulate legality."""
    if not row.get("button_check") or row.get("side") != "ally":
        return ""
    if row.get("command_count"):
        slots = {int(str(p)[0]) for p in row.get("skill_paths", {}).values() if p}
    else:
        slots = active.get(row.get("actor"))
        if not slots:
            return ""
    return "".join(map(str, sorted(slots - set(row.get("disabled_buttons", ()))))) or "无"


def pre(row, active):
    seats = row.get("slots", [])
    side, unit = row.get("rail_front") or (None, None)
    obs = {"行动者": (row.get("actor") or "") if row.get("side") == "ally" else "",
           "行动条下一位": label(side, unit), "可选键": buttons(row, active),
           "鬼火": str(row["orbs"]["ally"]) if (row.get("orbs") or {}).get("ally") is not None else ""}
    for camp, master in zip(SIDES, MASTERS):
        group = [s for s in seats if s["slot"].startswith(camp+"-")]
        obs[master] = next((s["unit"] for s in group if s["slot"] == camp+"-4" and
                            s.get("identity") and s.get("unit") and not s.get("conflict")), "")
        shields = [s["shield"] for s in group if s.get("registered") and s.get("shield") is not None]
        # The reader explicitly abstains on absence. Do not turn unknown into a negative.
        obs[SIDES[camp]+"方白盾"] = "有" if any(v > 0 for v in shields) else "无" if len(shields) == 6 else ""
    return obs


def targets(e):
    command = e.get("command_target") or {}
    target = e.get("target") or {}
    point = ""
    # Catalog-implied self casts do not prove the player pointed at anyone.
    if isinstance(command, dict) and command.get("mode") not in ("no_unit_choice", "select_self"):
        point = label(command.get("side"), command.get("unit"))
    hit = label(target.get("side"), target.get("unit")) if isinstance(target, dict) else ""
    return {"实际点选": point, "效果候选": hit}


def events(data, accept):
    # The same rail turn is re-emitted in a deque. Titles can mature after panel closure.
    seen = {}
    for r in data["rows"]:
        for e in r.get("actions", []):
            key = (r.get("match_id"), e["turn"])
            item = seen.setdefault(key, {"first": r["timestamp"]})
            if item.get("confirmed") and not e.get("confirmed"):
                e = {k: v for k, v in e.items() if k not in ("actor", "skill", "confirmed", "side")}
            item.update({k: v for k, v in e.items() if v is not None})
    out = []
    for e in seen.values():
        t = e["frame"]/data["hz"] if "frame" in e else e["first"]
        if e.get("side") != "ally" or not data["start"] <= t < data["stop"]:
            continue
        out.append({"t": t, "事件行动者": e.get("actor", ""), "实际施法": e.get("skill", ""),
                    **targets(e), "可归档": accept(e) is not None,
                    "依据": e.get("basis") or e.get("evidence", "")})
    return sorted(out, key=lambda e: e["t"])


def initialize(base, *, template=True):
    """Freeze the projection once, before scoring. Never replace labels or prior predictions."""
    from match_actions import confirmed_action
    from shikigami_registry import registry
    active = {n: {s["slot"] for s in registry.skills_of(n)
                  if s["kind"] != "passive" and s.get("castable", True)} for n in registry.names}
    clips = {}
    blanks = []
    for p in sorted((base/"frozen").glob("*.json")):
        raw = json.loads(p.read_text("utf-8"))
        key = raw["id"]
        if key != p.stem or key in clips:
            raise ValueError(p.name)
        hz = raw["hz"]
        clip = {k: raw[k] for k in ("video", "sha256", "start", "stop", "hz", "ocr")}
        clip.update(crop=raw["crop"], warm_from=raw.get("warm_from", 0))
        clip["events"] = events(raw, confirmed_action)
        clip["states"] = {str(round(r["timestamp"]*hz)): pre(r, active) for r in raw["rows"]}
        if len(clip["states"]) != len(raw["rows"]):
            raise ValueError(f"{key} 有重复采样时间")
        clips[key] = clip
        blanks.append({"编号": key, "片段": key, "核验": "待核",
                       "核对提示": f'{clip["start"]}至{clip["stop"]}秒，核完整段再标已核'})
        for i, e in enumerate(clip["events"], 1):
            blanks.append({"片段": key, "编号": f"{key}{i:02d}", "出手秒": e["t"],
                           "核对提示": "机器提议时刻，须核实、增删并查漏"})
    if not clips:
        raise ValueError("缺少 frozen 目录下的回放")
    with (base/SNAPSHOT).open("x", encoding="utf-8") as f:
        json.dump(clips, f, ensure_ascii=False, indent=1)
    if template and not (base/SHEET).exists():
        write_csv(base/SHEET, FIELDS, blanks, "x")


def load_labels(path, clips):
    groups = {k: [] for k in clips}
    headers, ids = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or sorted(reader.fieldnames) != sorted(FIELDS):
            raise ValueError("逐手核对表列名变动，请保留原表头和 UTF-8 CSV 格式")
        for line, raw in enumerate(reader, 2):
            if None in raw or None in raw.values():
                raise ValueError(f"第 {line} 行列数错误")
            row = {k: v.strip() for k, v in raw.items()}
            if not any(row.values()):
                continue
            key, uid = row["片段"], row["编号"]
            if key not in clips or not uid.startswith(key) or uid in ids:
                raise ValueError(f"第 {line} 行片段或编号错误、重复")
            ids.add(uid)
            if uid == key:
                if row["核验"] not in ("待核", "已核") or any(row[k] for k in ["出手秒","目标残血",*TURN_FIELDS]):
                    raise ValueError(f"{key} 的片段行只能核对片段信息和双方阴阳师")
                headers[key] = row
                continue
            if row["核验"] or any(row[k] for k in MASTERS):
                raise ValueError(f"{uid} 核验与阴阳师只填在片段行")
            clip = clips[key]
            t = float(row["出手秒"])
            if not isfinite(t) or not clip["start"] <= t < clip["stop"]:
                raise ValueError(f"{uid} 出手秒超出片段")
            row["t"] = t
            for k, allowed in [("目标残血", ("是", "否")), ("我方白盾", ("有", "无")),
                               ("敌方白盾", ("有", "无")), ("鬼火", tuple("012345678"))]:
                if row[k] not in ("", UNKNOWN, *allowed):
                    raise ValueError(f"{uid} 的{k}填写错误")
            for k in ("实际点选", "行动条下一位"):
                x = row[k]
                if x in ("", UNKNOWN) or (k == "实际点选" and x == NO_PICK):
                    continue
                if not re.fullmatch(r"[敌我]/(?:\?|[\u3400-\u9fff·]+)", x) or x.endswith("/不可判"):
                    raise ValueError(f"{uid} 的{k}请填 我/名字、敌/名字、我/?、敌/? 或不可判")
            x = row["可选键"]
            if x not in ("", UNKNOWN, "无") and (not re.fullmatch("[1-4]+", x) or "".join(sorted(set(x))) != x):
                raise ValueError(f"{uid} 可选键请按顺序填数字，例如 13")
            groups[key].append(row)
    if headers.keys() != clips.keys():
        raise ValueError("每个片段都需要一行片段信息")
    for key, rows in groups.items():
        rows.sort(key=lambda r: r["t"])
        if len({r["t"] for r in rows}) != len(rows):
            raise ValueError(f"{key} 有重复出手时刻")
        if headers[key]["核验"] == "已核":
            for r, fields in [(headers[key], MASTERS)] + [(r, TURN_FIELDS) for r in rows]:
                for field in fields:
                    if not r[field]:
                        raise ValueError(f'{r["编号"]} {field} 未填，无法确定请写不可判')
    return headers, groups


def align(times, predictions):
    """One-to-one chronological matching. Maximize hits, then minimize total time error."""
    n, m = len(times), len(predictions)
    best = [[(0, 0.) for _ in range(m+1)] for _ in range(n+1)]
    moves = {}
    for i in range(1, n+1):
        for j in range(1, m+1):
            d = abs(times[i-1]-predictions[j-1])
            options = [(best[i-1][j], (i-1, j)), (best[i][j-1], (i, j-1))]
            if d <= TOLERANCE+1e-9:
                hits, delta = best[i-1][j-1]
                options.append(((hits+1, delta-d), (i-1, j-1)))
            best[i][j], moves[i, j] = max(options)
    mapping = {}
    while n and m:
        i, j = moves[n, m]
        if i < n and j < m:
            mapping[i] = j
        n, m = i, j
    return mapping


def ratio(hit, total):
    return f"{hit}/{total}（{100*hit/total:.1f}%）" if total else "—"


def compare(x, y):
    return "不可计" if not x or x == UNKNOWN else "缺失" if not y else "正确" if x == y else "错误"


def review(clip, header, rows):
    predictions = clip["events"]
    matching = align([r["t"] for r in rows], [e["t"] for e in predictions])
    details = []
    for i, r in enumerate(rows):
        event = predictions[matching[i]] if i in matching else {}
        tick = floor((r["t"]-.5)*clip["hz"]+1e-8)
        state = event.get("before", clip["states"].get(str(tick), {}))
        predicted = {**state, **event}
        facts = {**r, **{k: header[k] for k in MASTERS}, "事件行动者": r["行动者"]}
        fields = ["行动者", "事件行动者", "可选键", "实际施法", *MASTERS, "我方白盾", "敌方白盾", "鬼火"]
        for k, side in [("实际点选", "点选阵营"), ("行动条下一位", "行动条阵营")]:
            for src in (facts, predicted):
                val = src.get(k, "")
                src[side] = val[0] if val.startswith(("我/", "敌/")) else ""
                src[k] = val if named(val) else ""
            fields += [side, k]
        facts["效果候选"] = facts["实际点选"]
        if not named(predicted.get("效果候选", "")):
            predicted["效果候选"] = ""
        fields += ["效果候选"]
        result = {k: compare(facts[k], predicted.get(k, "")) for k in fields}
        result["出手"] = "正确" if event else "缺失"
        status = result["实际施法"]
        result["确认技能"] = status if event.get("可归档") or status == "不可计" else "缺失"
        # Only an explicit command names a chosen unit. An area victim cannot certify a click.
        checks = [result["事件行动者"]]
        if r["实际点选"] != NO_PICK:
            checks.append(result["实际点选"])
        elif predicted.get("点选阵营"):
            checks.append("错误")
        for what, skill in (("整手识别","实际施法"), ("整手","确认技能")):
            result[what] = next((v for v in ("不可计", "缺失", "错误") if v in [*checks,result[skill]]), "正确")
        stamp = event.get("状态秒", tick/clip["hz"] if clip["states"] else "")
        details.append(dict(row=r, state=stamp, event=event, result=result, pred=predicted))
    extras = [e for j, e in enumerate(predictions) if j not in matching.values()]
    return details, extras


NAMES = {"行动者": "出手前行动者", "事件行动者": "事件内行动者", "实际施法": "技能名（含未确认）",
         "确认技能": "通过归档检查且技能名正确", "实际点选": "具名点选（严格）",
         "效果候选": "target 与点选同名（旁证）", "整手识别": "行动者、技能与必要点选均对", "整手": "上述整手且已过动作检查",
         "可选键": "面板可选键集合", "行动条下一位": "行动条下一位（阵营及名字）"}


def metric(entries, key):
    return Counter(d["result"][key] for d in entries)


def share(entries, key):
    c = metric(entries, key)
    return ratio(c["正确"], len(entries)-c["不可计"])


def breakdown(entries):
    lines = ["", "按实际点选阵营分组。先看画面能标出多少名字，再看机器在这些手里能读对多少。", "",
             "|点选方向|人工可具名 / 可判阵营|机器认对阵营|机器认对名字和阵营|",
             "|---|---:|---:|---:|"]
    for side in SIDES.values():
        part = [d for d in entries if d["row"]["实际点选"].startswith(side+"/")]
        count = sum(named(d["row"]["实际点选"]) for d in part)
        lines.append(f"|{side}方|{ratio(count,len(part))}|{share(part,'点选阵营')}|{share(part,'实际点选')}|")
    return lines


def summary(title, clips, details, extras):
    lines = ["", "## "+title, ""]
    if not clips:
        return lines + ["暂时没有已核片段。"]
    all_rows = [d for key in clips for d in details[key]]
    missed = sum(not d["event"] for d in all_rows)
    excess = [e for key in clips for e in extras[key]]
    hits = len(all_rows)-missed
    lines += [f"出手召回 {ratio(hits,len(all_rows))}，出手精确率 {ratio(hits,hits+len(excess))}。"
              f"漏 {missed} 手，多报 {len(excess)} 手。"
              f"通过现有归档检查的匹配事件有 {sum(bool(d['event'].get('可归档')) for d in all_rows)} 手。",
              "", "|片段|参考手数|出手命中|多报|出手前行动者|确认技能|具名点选|鬼火|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key in clips:
        subset = details[key]
        lines.append(f"|{key}|{len(subset)}|{share(subset,'出手')}|{len(extras[key])}|"
                     + "|".join(share(subset, col) for col in ("行动者", "确认技能", "实际点选", "鬼火")) + "|")
    first = [details[key][0] for key in clips if details[key]]
    lines += ["", f"每段第一手前，双方阴阳师按局分开核算。我方 {share(first, MASTERS[0])}，"
              f"敌方 {share(first, MASTERS[1])}。下表按手看中途是否丢失。",
              "", "|字段|读对 / 可判|有输出 / 可判|读对 / 有输出|缺失|错读|不计|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for col in ("行动者", "事件行动者", "可选键", "实际施法", "确认技能", "点选阵营", "实际点选", "效果候选",
                "整手识别", "整手", *MASTERS, "我方白盾", "敌方白盾", "行动条阵营", "行动条下一位", "鬼火"):
        c = metric(all_rows, col)
        good = c["正确"]
        emitted = good+c["错误"]
        valid = emitted+c["缺失"]
        lines.append(f"|{NAMES.get(col,col)}|{ratio(good,valid)}|{ratio(emitted,valid)}|{ratio(good,emitted)}|"
                     f"{c['缺失']}|{c['错误']}|{c['不可计']}|")
    states = ("我方白盾", "敌方白盾", "行动条下一位", "鬼火")
    cells = sum((metric(all_rows, c) for c in states), Counter())
    lines += ["", f"状态按可判字段合计 {ratio(cells['正确'], cells.total()-cells['不可计'])}，"
              "每手最多四项，不能解读为整盘状态完全正确。"]
    for col in states[:2]:
        subset = [d for d in all_rows if d["row"][col] == "有"]
        lines.append(f"- {col}有盾时检出 {share(subset,col)}。")
        absent = [d for d in all_rows if d["row"][col] == "无"]
        if absent:
            lines.append(f"- {col}确定无盾时，误报 {metric(absent,col)['错误']}/{len(absent)} 手，"
                         f"未报状态 {metric(absent,col)['缺失']} 手。")
        else:
            lines.append(f"- {col}没有确认无盾的反例，不能判断盾消失后是否仍会误报。")
    lines += ["", "### 漏在哪一步", ""]
    for col in ("出手", "行动者", "确认技能", "实际点选", *MASTERS, *states):
        c = metric(all_rows, col)
        if c["缺失"] + c["错误"]:
            ids = "、".join(d["row"]["编号"] for d in all_rows if d["result"][col] in ("错误", "缺失"))
            lines.append(f"- {NAMES.get(col,col)}漏 {c['缺失']}，错 {c['错误']}。{ids}")
    subset = [d for d in all_rows if d["result"]["确认技能"] == "正确"
              and d["result"]["事件行动者"] == "正确"]
    by_side = Counter(d["row"]["实际点选"] for d in all_rows)
    lines += ["", f"行动者和确认技能均正确的回合中，具名点选命中 {share(subset,'实际点选')}。"
              f"全段无需点人 {by_side[NO_PICK]} 手，仅知阵营 {by_side['我/?']+by_side['敌/?']} 手。"
              "这两类均不计入具名召回。", "",
              "|分组|手数|事件内行动者|确认技能|具名点选|整手|",
              "|---|---:|---:|---:|---:|---:|"]
    groups = defaultdict(list)
    for d in all_rows:
        r = d["row"]
        groups[r["行动者"] or UNKNOWN].append(d)
        if named(r["实际点选"]):
            groups["点选"+r["实际点选"][0]+"方"].append(d)
            group = {"是":"目标残血", "否":"目标非残血"}.get(r["目标残血"],"目标血量未定")
            groups[group].append(d)
    for name in ("目标残血", "目标非残血"):
        groups.setdefault(name, [])
    for group, part in groups.items():
        lines.append(f"|{group}|{len(part)}|"+ "|".join(share(part,k) for k in
                     ("事件行动者","确认技能","实际点选","整手"))+"|")
    if not groups["目标残血"] or not groups["目标非残血"]:
        lines += ["", "残血和非残血组缺少可比较的具名样本，无法判断残血是否更易漏。"]
    return lines + breakdown(all_rows)


def offline_clip(doc, clip):
    """Project the frozen video reader's outputs, without loading the learner or rescanning."""
    if doc["sha256"] != clip["sha256"]:
        raise ValueError("离线回放录像摘要不匹配")
    if doc.get("windows_s") and not any(a <= clip["start"] and b >= clip["stop"]
                                        for a, b in doc["windows_s"]):
        raise ValueError("录像分析未覆盖核对区间")
    predictions = []
    for e in doc["events"]:
        t = e["time_s"]
        if not clip["start"] <= t < clip["stop"]:
            continue
        if e.get("input_origin") != "manual_panel" and e.get("acting_side") != "ally":
            continue
        before = (e.get("state") or {}).get("before") or {}
        actor = e.get("actor_before") or {}
        keys = sorted({b["slot"] for b in e.get("buttons") or () if b.get("status") == "candidate"})
        orbs = (before.get("orbs") or {}).get("current")
        state = {"行动者": actor.get("unit") if actor.get("side") == "ally" else "",
                 "可选键": "".join(map(str, keys)), "鬼火": str(orbs) if orbs is not None else ""}
        for camp in SIDES:
            values = [s["white_shield_ratio"] for s in before.get("slots") or ()
                      if s.get("side") == camp and s.get("white_shield_ratio") is not None]
            state[SIDES[camp]+"方白盾"] = "有" if any(v > 0 for v in values) else "无" if len(values) == 6 else ""
        evidence = e.get("decision_evidence") or {}
        snippets = dict.fromkeys(o["text"] for o in evidence.get("native_titles") or () if o.get("text"))
        predictions.append({"t": t, "事件行动者": e.get("actor"), "实际施法": e.get("skill"), **targets(e),
                            "可归档": e.get("tier") == "A" and isinstance(e.get("training_action"), dict),
                            "before": state, "状态秒": before.get("time_s"), "等级": e.get("tier"),
                            "选圈阵营": SIDES.get(evidence.get("ring_side"), ""),
                            "指针候选阵营": SIDES.get((e.get("pointer_target") or {}).get("side"), ""),
                            "原因": e.get("gate_reasons") or [], "证据文本": "、".join(snippets),
                            "技能依据": e.get("skill_method"), "选键": evidence.get("selected_slot")})
    return dict(clip, events=sorted(predictions, key=lambda x: x["t"]), states={})


def rail_coverage(path, ds):
    """A necessary condition for naming the next unit. No inferred order or identity."""
    if not path.is_file():
        return
    raw = json.loads(path.read_text("utf-8"))
    obs = sorted(raw.get("rail_observations", ()), key=lambda o: o["frame"])
    stamps = [o["frame"]/raw["fps"] for o in obs]
    for d in ds:
        t = d["row"]["t"]-.5
        i = bisect_right(stamps, t)-1
        ok = i >= 0 and t-stamps[i] <= .25
        names = [p["unit"] for p in obs[i]["positions"] if p.get("unit")] if ok else []
        ref = d["row"]["行动条下一位"]
        d["rail"] = {"行动条参考": ref, "行动条秒": round(stamps[i],3) if ok else "",
                     "全条已具名": "、".join(names),
                     "该名在全条出现": "不可计" if not named(ref) else "是" if ref[2:] in names else "否"}


def contrasts(base, clips, headers, groups, live):
    lines = []
    controls = [base/"control"/SNAPSHOT, *sorted(base.glob("control-*/"+SNAPSHOT))]
    controls = [p for p in controls if p.is_file()]
    if controls:
        lines += ["", "## 同一战斗画面的对照", "",
                  "只改变从哪一秒开始读历史画面。两次读到的战斗区间相同。此对照不能把差异归因于某个具体识别器。",
                  "", "|片段|核验|历史|收栏|出手前行动者|事件内行动者|确认技能|鬼火|",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
    for path in controls:
        for k, alt in json.loads(path.read_text("utf-8")).items():
            if k not in clips or any(alt[f] != clips[k][f] for f in ("sha256","start","stop","hz","ocr")):
                raise ValueError("对照组录像或时间范围不一致")
            crop = clips[k].get("crop")
            if crop is None:
                crop = json.loads((base/"frozen"/(k+".json")).read_text("utf-8"))["crop"]
            if crop != alt["crop"]:
                raise ValueError("对照组裁剪范围不一致")
            test, _ = review(alt, headers[k], groups[k])
            for start, ds in [(clips[k].get("warm_from",0),live[k]),(alt["warm_from"],test)]:
                cols = ("出手","行动者","事件行动者","确认技能","鬼火")
                lines.append(f"|{k}|{headers[k]['核验']}|从 {start} 秒读起|"+"|".join(share(ds,c) for c in cols)+"|")
    paths = {k:base/"offline"/k/"decisions.json" for k in clips if re.fullmatch(r"[A-Za-z0-9_-]+", k)}
    available = {k:p for k,p in paths.items() if p.is_file()}
    if not available:
        return lines
    rows, data, lineups = [], {}, []
    lines += ["", "## 离线录屏识别", "",
              "按原视频自动定位游戏区，单独统计。下表各手均以核对表为分母，漏检也扣分。"
              "点选要求 command_target，旧字段取 target。A 级只统计同时有 training_action 的事件，未导入训练或记忆库。", "",
              "|片段|核验|参考|收栏|多报|事件行动者|技能|点选|旧字段同名|A 级|双方阴阳师输出（我 / 敌）|",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for k, path in available.items():
        doc = json.loads(path.read_text("utf-8"))
        ds, fp = review(offline_clip(doc, clips[k]), headers[k], groups[k])
        rail_coverage(path.with_name("attention.json"), ds)
        for m in doc["matches"]:
            picks = m.get("confirmed_picks") or (m.get("training_lineup") or {}).get("picks") or {}
            counts = [sum(bool(n) for n in (picks.get(s) or ())) for s in SIDES]
            outcome = {"win":"胜","loss":"负"}.get(m.get("confirmed_result"),"未确认")
            lineups.append(f"|{k}|{m.get('match_id','—')}|{counts[0]}|{counts[1]}|{outcome}|")
        # Only a single match is unambiguous without annotating match boundaries.
        masters = (doc["matches"][0].get("confirmed_masters") or {}) if len(doc["matches"]) == 1 else {}
        grade = headers[k]["核验"]
        data[k] = ds, fp, masters
        counts = [share(ds,c) for c in ("事件行动者","实际施法","实际点选","效果候选")]
        a = sum(bool(d["event"].get("可归档")) for d in ds)
        lines.append(f"|{k}|{grade}|{len(ds)}|{share(ds,'出手')}|{len(fp)}|"+"|".join(counts)
                     + f"|{a}|"+" / ".join(masters.get(c) or "—" for c in SIDES)+"|")
        for d in ds + [dict(row={},event=e,result={"出手":"多报"},pred=e,state="") for e in fp]:
            r, e = d["row"], d["event"]
            row = {"片段":k, "核验":grade, "编号":r.get("编号",""), "参考秒":r.get("t",""),
                   "事件秒":e.get("t",""), "状态秒":d["state"], "出手":d["result"]["出手"],
                   "等级":e.get("等级",""), "有A级动作":bool(e.get("可归档")),
                   "原因":" | ".join(e.get("原因",[]))}
            for c in ("行动者","事件行动者","可选键","实际施法","实际点选","效果候选","我方白盾","敌方白盾","鬼火"):
                row[c+"参考"] = r.get({"事件行动者":"行动者","效果候选":"实际点选"}.get(c,c),"")
                row[c+"输出"] = d["pred"].get(c,"")
                row[c] = d["result"].get(c,"")
            rows.append({**row, **d.get("rail",{}), **{c:e.get(c,"") for c in
                         ("选圈阵营","指针候选阵营","选键","技能依据","证据文本")}})
    missing = sorted(set(clips)-set(data))
    if missing:
        lines += ["", "未提供离线预测的片段不计入这组统计。缺 "+"、".join(missing)+"。"]
    if lineups:
        lines += ["", "### 整局输出与录屏导入条件", "",
                  "此表只列程序在整份原录像上最终确认的结果，不参与逐手评分。按 replay_records 的名单检查，"
                  "敌方确认数为 0 会跳过该局。大于 0 仍需检查其他条件。本轮没有导入。", "",
                  "|片段|录像内局号|我方确认式神数|敌方确认式神数|胜负输出|",
                  "|---|---:|---:|---:|---|", *lineups]
    for grade in ("已核", "待核"):
        keys = [k for k in data if headers[k]["核验"] == grade]
        if not keys:
            continue
        ds = [d for k in keys for d in data[k][0]]
        n = sum(bool(d["event"]) for d in ds)
        fp = sum(len(data[k][1]) for k in keys)
        lines += ["", "### 离线 · "+grade+"（"+"、".join(keys)+"）", "",
                  f"出手召回 {ratio(n,len(ds))}，精确率 {ratio(n,n+fp)}。技能名漏 {metric(ds,'实际施法')['缺失']}，"
                  f"错 {metric(ds,'实际施法')['错误']}。整手识别 {share(ds,'整手识别')}，其中同时满足 A 级 {share(ds,'整手')}。"]
        for side, col in zip(SIDES, MASTERS):
            refs = [k for k in keys if headers[k][col] not in ("", UNKNOWN)]
            ok = sum(headers[k][col] == data[k][2].get(side) for k in refs)
            lines.append(f"- {col}按整场确认 {ratio(ok,len(refs))}。")
        lines += ["", "|字段|读对 / 可判|缺失|错读|不计|", "|---|---:|---:|---:|---:|"]
        for col in ("行动者","事件行动者","可选键","实际施法","点选阵营","实际点选","效果候选","我方白盾","敌方白盾","鬼火"):
            c = metric(ds,col)
            lines.append(f"|{NAMES.get(col,col)}|{share(ds,col)}|{c['缺失']}|{c['错误']}|{c['不可计']}|")
        lines += breakdown(ds)
        seen = Counter(d["rail"]["该名在全条出现"] for d in ds if "rail" in d)
        if seen:
            lines += ["", f'在整条队列中能找到下一位姓名的比例是 {ratio(seen["是"],seen["是"]+seen["否"])}。'
                      "取收栏前半秒及此前 0.25 秒内最近的行动条观测。只查姓名是否出现，命中其他位置或同名对手也算出现，不能当作下一位识别率。"]
        side_rows = [d for d in ds if d["result"]["点选阵营"] != "不可计"]
        for c in ("选圈阵营","指针候选阵营"):
            checks = Counter(compare(d["row"]["实际点选"][0],d["event"].get(c)) for d in side_rows)
            ids = [d["row"]["编号"] for d in side_rows if d["event"].get(c)
                   and d["event"][c] != d["row"]["实际点选"][0]]
            lines += ["", f'{c}与实际点选方向一致 {checks["正确"]}，冲突 {checks["错误"]}，缺失 {checks["缺失"]}。'
                      + ("冲突手次 "+"、".join(ids)+"。" if ids else "")+"此项仅查中间线索。"]
        for col in ("出手", "事件行动者","实际施法","实际点选"):
            for grade_name in ("错误","缺失"):
                ids = [d["row"]["编号"] for d in ds if d["result"][col] == grade_name]
                if ids:
                    lines += ["", f"{col}{grade_name} · "+"、".join(ids)]
        additional = [f"{k} {e['t']:.2f} 秒" for k in keys for e in data[k][1]]
        if additional:
            lines += ["", "多报 · "+"、".join(additional)]
        reasons = Counter(v for d in ds for v in d["event"].get("原因",()))
        reasons_zh = {"date_outside_reviewed_public_notice_range":"录制日期超出已核验的版本范围",
                      "unconfirmed_same_turn_pre_state":"同一回合的出手前状态未确认",
                      "no_confirmed_actor_or_roster":"行动者或阵容未确认",
                      "attention_actor_or_skill_uncorroborated":"行动者或技能缺少交叉印证",
                      "unconfirmed_same_turn_named_response":"未确认同一回合的具名目标响应",
                      "single_native_title_without_selected_skill":"只有单帧技能标题，选键未确认"}
        lines += ["", "仅统计与参考匹配的动作。未放行原因可重复，一手可能有多项。"]
        lines += [f"- {v} 手 · {reasons_zh.get(reason,reason)}" for reason,v in reasons.most_common()] or ["- 无记录。"]
    lines += ["", "这里取离线事件自带的出手前状态和 candidate 键。状态时间见离线明细，可能与侧栏相差数帧。"
              "整手识别要求行动者、技能和必要的点选正确。阴阳师取单局全片的确认结果，可能使用后续画面。"
              "离线事件的行动条没有同义的下一位字段，下一位仅统计侧栏。"]
    fields = list(dict.fromkeys(k for row in rows for k in row)) or ["片段","核验","编号"]
    write_csv(base/"离线明细.csv", fields, rows)
    return lines


def score(base):
    clips = json.loads((base/SNAPSHOT).read_text("utf-8"))
    headers, groups = load_labels(base/SHEET, clips)
    details, extras = {}, {}
    lines = ["# 我方出手核对", "", "已核与待核分开统计。待核预标只能用于排查，不能作人工真值或整体准确率。",
             "", "|片段|核验|录像|区间（秒，左闭右开）|采样|录像摘要前 12 位|", "|---|---|---|---|---|---|"]
    export = []
    for key, clip in clips.items():
        status = headers[key]["核验"]
        lines.append(f'|{key}|{status}|{clip["video"]}|{clip["start"]}–{clip["stop"]}|'
                     f'{clip["hz"]} Hz · {clip["ocr"]}|{clip["sha256"][:12]}|')
        details[key], extras[key] = review(clip, headers[key], groups[key])
        for d in details[key]:
            r, event = d["row"], d["event"]
            line = {"片段":key, "核验":status, "编号":r["编号"], "参考秒":r["t"], "状态秒":d["state"],
                    "检出秒":event.get("t",""), "事件依据":event.get("依据",""), "可归档":bool(event.get("可归档"))}
            for col, value in d["result"].items():
                if col not in ("出手","确认技能","整手","整手识别"):
                    ref = {"事件行动者":"行动者","效果候选":"实际点选","点选阵营":"实际点选",
                           "行动条阵营":"行动条下一位"}.get(col,col)
                    line[col+"参考"] = headers[key][ref] if ref in MASTERS else r[ref]
                    line[col+"输出"] = d["pred"].get(col, "")
                line[col] = value
            export.append(line)
        for e in extras[key]:
            export.append({"片段":key,"核验":status,"出手":"多报","检出秒":e["t"],"事件依据":e["依据"],
                           **{k+"输出":e.get(k,"") for k in ("事件行动者","实际施法","实际点选","效果候选")}})
    lines += contrasts(base, clips, headers, groups, details)
    for status, title in [("已核", "侧栏读屏回放 · 人工已核"), ("待核", "侧栏读屏回放 · 待核预标")]:
        keys = [k for k in clips if headers[k]["核验"] == status]
        if keys or status == "已核":
            lines.extend(summary(title, keys, details, extras))
    lines += ["", "## 读数说明", "",
              "- 出手以我方收栏为准。同片段时间差不超过 0.65 秒，一对一按时间匹配。出手命中不要求姓名、技能或目标正确。",
              "- 侧栏读屏用人工指定的游戏区域回放，不含实时采集、推荐与操作。状态取收栏前 0.5 秒及以前最近的采样格，漏出手也评状态。阴阳师只取有身份证据且无冲突的四号位。",
              "- 可选键按面板检测扣掉禁用键及技能表被动键，阴阳师按面板路径。只测当时面板，不验证模拟器合法性。",
              "- 白盾指该方至少一条已定位的独立浅色副条。只有未读到副条时不推断无盾。行动条只看当前大头像上方最近的小头像。",
              "- 具名点选要求 command_target 的阵营和名字同时正确。技能表固定自身的 select_self 不推断鼠标点选。target 只作旁证。"
              "整手识别按事件行动者、技能及必要点选核算，另列同时通过动作检查的比例。通过检查不代表已写库或可入训。",
              "- 字段分母只取该项可判的参考手，没输出计缺失，无可判分母显示 —。多报单列，仅出手精确率包含多报。",
              "- 样本为指定录像的离线回放，可能包含开发中已看过的片段，不能与旧五场回归直接比较。"]
    cols = list(dict.fromkeys(k for r in export for k in r)) or ["片段","核验","出手"]
    write_csv(base/"比对明细.csv", cols, export)
    (base/"核对报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return sum(h["核验"] == "已核" for h in headers.values()), len(clips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--init", action="store_true", help="从 frozen 冻结预测并在缺表时生成核对表")
    args = parser.parse_args()
    try:
        if args.init:
            initialize(args.folder)
            for directory in args.folder.glob("control*"):
                if (directory/"frozen").is_dir():
                    initialize(directory, template=False)
        reviewed, total = score(args.folder)
        print(f"已核 {reviewed}/{total} 段。已更新核对报告.md 及逐手明细。")
    except (OSError, ValueError) as exc:
        parser.error(f"统计未刷新，请检查文件。{exc}")
