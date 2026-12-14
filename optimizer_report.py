"""Private, reproducible dressing lists and paired 6v6 comparisons."""
from collections import Counter
from dataclasses import asdict
from math import sqrt
import json
import os
from statistics import NormalDist, fmean
from tempfile import NamedTemporaryFile

from combat_souls import SOUL_IDS
from match_loadouts import STAT_LABEL as STAT_ABBR
from optimizer_inventory import FIELDS, STAT_NAMES

HEAD = ("生命", "攻击", "防御", "速度", "暴击", "暴伤", "命中", "抵抗")


def gear_info(item, owners):
    def line(row):
        kind, stat, unit, raw = row
        value = float(raw) * (100 if unit == "fraction" else 1)
        display = f"{value:.8f}".rstrip("0").rstrip(".") + ("%" if unit == "fraction" else "")
        return dict(kind=kind, stat=stat, value=raw, unit=unit, display=STAT_NAMES[stat] + " " + display)
    location = "背包闲置" if item.owner is None else owners.get(item.owner, "已穿戴实例") + "（当前穿戴）"
    return dict(soul_key=item.key, name=item.name, slot=item.slot, level=item.level, stars=item.stars,
                owner_key=item.owner, location=location, stats=[line(row) for row in item.lines])


def describe(outfit, bonuses):
    counts = Counter(x.name for x in outfit.items)
    pairs = {s: (1 + int(n == 6)) for s, n in counts.items() if s in bonuses and n >= 2}
    return dict(four=outfit.four, four_modeled=outfit.four in SOUL_IDS or outfit.four=="散件",
                slot_keys=[g.key for g in outfit.items], pieces=dict(counts), two_piece_bonuses=pairs, panel=asdict(outfit.panel))


def panel_string(load):
    p = load["panel"]
    return " | ".join(f"{p[k]:.3f}" if i < 4 else f"{100*p[k]:.3f}%" for i, k in enumerate(FIELDS))


def set_string(load):
    label = load["four"] if load["four_modeled"] else load["four"] + "（机制待补，仅面板）"
    return label + " · " + "、".join(f"{s}×{n}" for s, n in load["pieces"].items())


def weighted_metric(matrix, field, weights):
    total = sum(weights.get(name, 1.) for name in matrix)
    return sum(row[field] * weights.get(name, 1.) for name, row in matrix.items()) / total


def aggregate(matrix, k, z, weights=None):
    weights = weights or {}
    total = sum(weights.get(name, 1.) for name in matrix)
    mean = sum(val[k]["delta"] * weights.get(name, 1.) for name, val in matrix.items()) / total
    se = sqrt(sum((val[k]["se"] * weights.get(name, 1.)) ** 2 for name, val in matrix.items())) / total
    return {"delta": mean, "se": se, "ci95": [max(-1, mean-1.96*se), min(1, mean+1.96*se)],
            "simultaneous_ci": [max(-1, mean-z*se), min(1, mean+z*se)]}


def atomic_text(path, text):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                            prefix=path.name+".", suffix=".tmp", delete=False) as f:
        name = f.name
        try:
            f.write(text)
        except BaseException:
            f.close()
            os.unlink(name)
            raise
    try:
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def percentage(x):
    return f"{100*x:.1f}%"


def interval(d):
    lo, hi = d["ci95"]
    return f"{100*d['delta']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]"


def write_results(folder, inv, plans, matrix, meta, opponents, args, search_s, sim_s, confirmed, confirm_seed):
    folder.mkdir(parents=True, exist_ok=True)
    weights = {d["id"]: d.get("memory_weight", 1.) for d in opponents}
    base = {p.code.split("-")[0]:p for p in plans if p.code.endswith("-0")}
    z = NormalDist().inv_cdf(1 - .025 / max(1, len(plans)-len(base)))
    data = dict(mode=args.mode, n_per_cell=args.rollouts, seed=args.seed, max_turns=args.max_turns, workers=args.workers,
                rank="duel_2400", beam=args.beam, inventory_count=len(inv.items), equipped_count=len(inv.pool),
                max_abs_error_by_stat=inv.errors, search_seconds=search_s, simulation_seconds=sim_s,
                configuration=meta, opponents=opponents, plans={}, confirmation_seed=confirm_seed,
                confirmation_n=args.confirm_rollouts, confirmation=confirmed)
    for p in plans:
        team = p.code.split("-")[0]
        faces = []
        for hero, old, new in zip(p.heroes, base[team].outfits, p.outfits):
            changes = [dict(slot=g.slot, old=gear_info(a, inv.owners), new=gear_info(g, inv.owners))
                       for a, g in zip(old.items, new.items) if a.identity != g.identity]
            faces.append(dict(species=hero.species, instance=hero.key, original_instance_label=hero.label,
                              before=describe(old, inv.bonuses), after=describe(new, inv.bonuses), changed_slots=changes))
        def sorted_labels(when):
            return [f"{x['species']} {x[when]['panel']['speed']:.3f}" for x in
                    sorted(faces, key=lambda x:-x[when]["panel"]["speed"])]
        result = matrix[p.code]
        data["plans"][p.code] = dict(label=p.label, team=team, seats=faces, changed_count=sum(len(x["changed_slots"]) for x in faces),
           speed_before=sorted_labels("before"), speed_after=sorted_labels("after"), matchups=result,
           mean_expected_score=weighted_metric(result, "expected_score", weights),
           mean_win_rate=weighted_metric(result, "win_rate", weights),
           paired_score=aggregate(result, "paired_score", z, weights), paired_win=aggregate(result, "paired_win", z, weights))
    rows = data["plans"]
    data["leaders"] = {}
    for label in base:
        opts = [k for k, r in rows.items() if r["team"] == label and not k.endswith("-0")]
        if not opts:
            continue
        winner = max(opts, key=lambda k: (rows[k]["mean_expected_score"], rows[k]["mean_win_rate"], -rows[k]["changed_count"]))
        validation = aggregate(confirmed[winner], "paired_score", NormalDist().inv_cdf(1-.025/len(base)), weights)
        data["leaders"][label] = dict(plan=winner, improvement_supported=validation["simultaneous_ci"][0] > 0,
                                      confirmed_score=validation, confirmed_win=aggregate(confirmed[winner], "paired_win", 1.96, weights))
    md = ["# 斗技御魂换装实测", "", f"模式 {args.mode}，共 {len(inv.items):,} 件御魂。{len(inv.pool)} 个已穿满实例的八项面板最大绝对误差为 {max(inv.errors.values()):.3g}。",
          f"全库数学搜索 {search_s:.3f} 秒。{len(plans)} 套新旧配装 × {len(opponents)} 个对手 × {args.rollouts} 局，另用独立种子复测 {len(confirmed)*len(opponents)*args.confirm_rollouts} 局，两阶段模拟共 {sim_s:.3f} 秒。CPU 进程 {args.workers}，种子 {args.seed}，上限 {args.max_turns} 回合，2400 分段。",
          "", "## 对手与统计口径", ""]
    md.append("近期遭遇权重　"+" ｜ ".join("{} {:.2f}".format(d["name"],weights[d["id"]]) for d in opponents))
    for d in opponents:
        detail = "，".join(f"{h['name']}（{h['soul']}，{'/'.join(STAT_ABBR.get(m,m) for m in h['mains'])}，{h['speed'][0]}–{h['speed'][1]}）" for h in d["seats"])
        md += [f"- **{d['name']}**，{d['commander']}。{detail}。{d['notes']} " +
               " ".join(f"[{title}]({url})" for title, url in d["sources"])]
    md += ["", "每格复用相同的敌方装备种子和战斗种子，完全同速的列表先后各占一半。每个对手等权。胜率计胜局数除以局数，满回合时沿用 match_sim 的估值胜平负；连续期望分保留平滑估值。"
           "期望分差与标准误按先后手分层。每格胜率差按同局胜负翻转的两个方向构造 Wilson 联合区间，单位为绝对百分点。每队初筛第一名再与原装用独立种子复测，对两个推荐的期望分结论作 Bonferroni 校正。所有结果仅代表所列对手和当前模拟器。",
           "", "轮入道在回合末以20%概率获得额外回合。油赤子开局同队共享一份两层灵元，每层全队防御加8%，妖术缺火时逐层抵扣。钟灵的眩晕基础概率为10%，敌方无人眩晕时为20%。核对日期为2026-12-09，本地目录条目分别为9、66、12。灵元和愿力同时可用时，模拟先抵扣灵元，同场优先级待校准。[灰机御魂检索器](https://yys.huijiwiki.com/wiki/御魂检索器)",
           "", "同队双火灵只结算一次开场补火，双油赤子只生成一份灵元。搜索允许两套实际四件套同队，并在候选中加入固定其他四人的替换对照。单人换装保留其余四人的原面板；整队重配时每个改动席位均须通过角色约束。按最高速度逐槽取件的少换方案仅在这六个替换位的子集内比较件数。",
           "", "## 换装决策", ""]
    for label, leader in data["leaders"].items():
        k = leader["plan"]; row = rows[k]
        action = "配对证据支持换装" if leader["improvement_supported"] else "提升仍有抽样不确定性，保留原配装作对照"
        md += [f"- **{label} · {k}** {row['label']}，{row['changed_count']} 件变动。期望分差 {interval(row['paired_score'])} 个百分点，胜率差 {interval(row['paired_win'])} 个百分点。{action}。独立复测期望分差 {interval(leader['confirmed_score'])} 个百分点，胜率差 {interval(leader['confirmed_win'])} 个百分点。[查看这套的逐槽清单](#kit-{k.lower()})"]
    if "L16" in meta and meta["L16"]["unrestricted_speed_bound"] is not None:
        md += [f"- 阎魔在本搜索池的六个槽位各取最高速度，实际可达 **{meta['L16']['unrestricted_speed_bound']:.5f}**。各队友的穿戴冲突在生成可执行方案时单独处理。"]
    if "L16" in meta:
        speeds = meta["L16"]["fastest_four_piece_speeds"]
        if speeds:
            soul, best = max(speeds.items(), key=lambda item:item[1])
            md.append(f"- L16 全库最快的具名四件套为{soul}，速度 {best:.5f}；各套装可达上限见 JSON。")
    pressure = [d for d in opponents if any(h.get("uniform_speed") for h in d["seats"])]
    if pressure and "L16" in base:
        md += ["", "## 一速门槛", "", "| L16配装 | 阎魔速度 | 压力对手 | 我方首先行动 | 整局胜率 |",
               "|---|---:|---|---:|---:|"]
        for k,row in rows.items():
            if row["team"] != "L16":
                continue
            speed = next(s["after"]["panel"]["speed"] for s in row["seats"] if s["species"] == "阎魔")
            for opp in pressure:
                r=row["matchups"][opp["id"]]
                fraction=sum(n for key,n in r["first_actors"].items() if key.startswith("A")) / r["n"]
                md.append(f"| {k} | {speed:.4f} | {opp['name']} | {percentage(fraction)} | {percentage(r['win_rate'])} |")
    md += ["", "## 独立复测", "", "| 候选 | 对手 | 原装 → 换装胜率 | 胜率差 [95%区间] pp | 期望分差 [95%区间] pp |", "|---|---|---:|---:|---:|"]
    for label, leader in data["leaders"].items():
        for d in opponents:
            r = confirmed[leader["plan"]][d["id"]]
            md.append(f"| {leader['plan']} | {d['name']} | {percentage(r['baseline_win_rate'])} → {percentage(r['win_rate'])} | {interval(r['paired_win'])} | {interval(r['paired_score'])} |")
    md += ["", "## 全部候选与胜率", "", "| 配装 | 变更件数 | 各对手胜率（依上列顺序） | 平均胜率 | 平均期望分 |", "|---|---:|---|---:|---:|"]
    for k, row in rows.items():
        md.append(f"| {k} {row['label']} | {row['changed_count']} | " + " / ".join(percentage(row["matchups"][d["id"]]["win_rate"]) for d in opponents)
                  + f" | {percentage(row['mean_win_rate'])} | {percentage(row['mean_expected_score'])} |")
    md += ["", "## 每套方案的游戏内清单", "", "表中数值用于游戏筛选；JSON 同时保留导出原始小数、御魂键、原穿戴实例及各两件套加成。按新穿戴者列出的装备定位；先拆下涉及互换的旧件，再按槽位穿回。"]
    for k, row in rows.items():
        if k.endswith("-0"):
            continue
        md += ["", f'<a id="kit-{k.lower()}"></a>', "", f"### {k}　{row['label']}", "", "原速度顺序　" + " ＞ ".join(row["speed_before"]),
               "", "新速度顺序　" + " ＞ ".join(row["speed_after"]), "",
               "| 对手 | 原胜率 → 新胜率 | 配对差 [95%区间] pp | 期望分 原 → 新 | 配对期望分差 [95%区间] pp |",
               "|---|---:|---:|---:|---:|"]
        for d in opponents:
            r = row["matchups"][d["id"]]
            md.append(f"| {d['name']} | {percentage(r['baseline_win_rate'])} → {percentage(r['win_rate'])} | {interval(r['paired_win'])} | {r['baseline_expected']:.3f} → {r['expected_score']:.3f} | {interval(r['paired_score'])} |")
        md += ["", "| 实例 | 配装 | 四件套与件数 | " + " | ".join(HEAD) + " |", "|"+"---|"*11]
        for x in row["seats"]:
            for when, lab in [("before","原"),("after","新")]:
                md.append(f"| {x['species']} | {lab} | {set_string(x[when])} | {panel_string(x[when])} |")
        md += ["", "| 新穿戴者 | 槽 | 卸下 → 穿上 | 主属性 | 副属性 | 固定属性 | 当前所在 |", "|---|---:|---|---|---|---|---|"]
        for x in row["seats"]:
            for change in x["changed_slots"]:
                g = change["new"]
                def lines(kind):
                    return "、".join(a["display"] for a in g["stats"] if a["kind"] == kind) or "—"
                md.append(f"| {x['species']} | {g['slot']} | {change['old']['name']} → {g['name']} {g['stars']}星 +{g['level']} | {lines('main')} | {lines('sub')} | {lines('fixed')} | {g['location']} |")
    md += ["", "束搜索保留职能目标下的优先候选，并在实战模型中重新排序。除无速度两件套时的逐槽一速上界外，搜索没有全库全局最优证明。对手区间是教学约束上的估算，未覆盖全部名士翻牌分支。", ""]
    command = f"python soul_optimizer.py --mode {args.mode} --top-k {args.top_k} --beam {args.beam} --rollouts {args.rollouts} --confirm-rollouts {args.confirm_rollouts} --workers {args.workers} --max-turns {args.max_turns} --seed {args.seed}"
    md += ["在项目目录、使用项目 Python 环境复现本次计算。", "", "```powershell", command, "```", ""]
    data["command"] = command
    atomic_text(folder/"recommendations.json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    atomic_text(folder/"REPORT.md", "\n".join(md))
