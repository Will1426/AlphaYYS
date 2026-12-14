"""Local-only matrix serialization and paired comparisons against the predeclared base."""
from collections import Counter
from dataclasses import asdict
import json
from math import ceil, erfc, sqrt
from pathlib import Path
from statistics import NormalDist, fmean
from tempfile import NamedTemporaryFile

from combat_souls import SOUL_IDS
from match_loadouts import STAT_LABEL
from match_sim import standard_error, unique_warnings
from shikigami_registry import registry
from soul_inference import SCATTER


def gear_note(soul):
    return (f"{soul}：四件套机制未建模（仅面板生效）"
            if soul not in SOUL_IDS and soul!=SCATTER else "")


def _paired(samples, base, field):
    groups = [[x-y for x,y in zip(samples[k][field],base[k][field],strict=True)] for k in base]
    diff = fmean(fmean(row) for row in groups)
    se = sqrt(sum(standard_error(row)**2 for row in groups))/len(groups)
    return dict(delta=diff,se=se,ci95=[diff-1.959964*se,diff+1.959964*se])


def _holm(rows):
    pairs = []
    for i,row in enumerate(rows[1:],1):
        delta,se = (row["paired_score"][k] for k in ("delta","se"))
        p = erfc(abs(delta)/se/sqrt(2)) if se else float(delta==0)
        pairs.append((p,i))
    previous = 0.
    for j,(p,i) in enumerate(sorted(pairs)):
        previous = max(previous,min(1.,p*(len(pairs)-j)))
        rows[i]["holm_p"] = previous
    rows[0]["holm_p"] = 1.


def planning(stats):
    """Independent equal-sized arms; pilot design variance from the actual win indicator."""
    n = stats["n"]
    pilot_var = n*stats["win_rate_se"]**2
    # Endpoints have no empirical variation to plan from; do not report zero required trials.
    v = pilot_var if pilot_var>0 else .25
    z = NormalDist().inv_cdf
    return {"pilot_n":n,"pilot_win_rate_se":stats["win_rate_se"],"variance_used":v,
            "used_conservative_variance":pilot_var==0,
            "per_side":{str(gap):{"ci95":ceil(2*v*z(.975)**2/gap**2),
                                  "power80":ceil(2*v*(z(.975)+z(.80))**2/gap**2)}
                        for gap in (.05,.10)}}


def _atomic(path, content):
    with NamedTemporaryFile("w",encoding="utf8",newline="\n",dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(content)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_report(dest,data,pool,lineups,omitted,units,cells,n,limit,seed,owned_max=(), *, row_ids=None, rank_info=None, unique_species=False):
    dest = Path(dest)
    opponents = data["opponents"]
    keys = [x["id"] for x in opponents]
    by_row = [{} for _ in lineups]
    for index,k,stats,scores,wins,_ in cells:
        by_row[index][k] = (stats,scores,wins)
    ids = {h.key:f"I{i:02d}" for i,h in enumerate(pool,1)}
    ranked = []
    for i,(lineup,samples) in enumerate(zip(lineups,by_row,strict=True)):
        stats = {k:samples[k][0] for k in keys}
        ranked.append(dict(id=f"L{(row_ids[i] if row_ids is not None else i):02d}",change=lineup.change,commander=lineup.commander,
                    instances=[ids[h.key] for h in lineup.heroes],labels=[h.label for h in lineup.heroes],
                    unique_effects=unique_warnings(units[i]),
                    missing_souls=sorted({note for h in lineup.heroes if (note:=gear_note(h.soul))}),
                    cells=stats,expected_score=fmean(s["expected_score"] for s in stats.values()),
                    win_rate=fmean(s["win_rate"] for s in stats.values()),
                    paired_score=_paired(samples,by_row[0],1),paired_win_rate=_paired(samples,by_row[0],2)))
    _holm(ranked)
    base = ranked[0]
    ranked.sort(key=lambda r:(-r["expected_score"],-r["win_rate"],r["id"]))
    skill_notes = {}
    relevant = sorted({u.species for group in units for u in group}
                      | {s["name"] for o in opponents for s in o["seats"]}
                      | {o["commander"] for o in opponents} | set(owned_max))
    for name in relevant:
        if name not in registry.names:
            skill_notes[name] = [{"skill":"目录","note":"尚无声明，不能参与推演"}]
            continue
        skill_notes[name] = [{"skill":s["name"],"note":s["unmodeled_notes"],"source":s["source"]}
                             for s in registry.skills_of(name,skill_level="max") if s.get("unmodeled_notes")]
    inventory = [{"id":ids[h.key],"label":h.label,"species":h.species,"soul":h.soul,
                  "panel":asdict(h.panel),"warning":gear_note(h.soul)} for h in pool]
    confirmed = {name:{"owned_max":True,"equipped_instances":sum(h.species==name for h in pool)}
                 for name in owned_max}
    bench = cells[0]
    plan = planning(bench[2])
    policy = {"skill_level":"max","full_guardian":True,"rank_modifiers":rank_info or {"name":"fixture"}, "unique_species":unique_species,
              "tie_order":"偶数下标我方先列，奇数反列；先手由面板速度跑条",
              "decision":"action_evaluator.legal_actions + 启发式策略",
              "cutoff":"按剩余有效生命、盾和行动条估值；0.45 < score < 0.55 记平",
              "win_rate":"W/n，含上限判胜；平局不计胜","std_error":"expected_score 按同速顺序分层的标准误",
              "sampling":"每局重新分配整套合法六星+15词条；同对手各候选共享对应局敌方与战斗种子",
              "scope":"第一名阴阳师全量单换；其余阴阳师同五人对照。先取基准同名备用，再按公开斗技角色优先序整组纳入五种换位。"}
    report = dict(version=1,seed=seed,n=n,max_turns=limit,assumptions=policy,
                  calibration=data["calibration"],confirmed_by_user=confirmed,base_id=base["id"],inventory=inventory,
                  opponents=opponents,omitted_single_swap_inputs=[h.label for h in omitted],
                  candidates_without_kit=[h.label for h in pool if h.species not in registry.names],
                  lineups=ranked,skill_notes=skill_notes,
                  benchmark={"row":base["id"],"opponent":bench[1],"seconds":bench[-1],"sample_plan":plan})
    def pct(x):
        return f"{100*x:.1f}%"
    def pp(x):
        return f"{100*x:+.1f}"
    lines = ["# 阵容胜率对比", "", "**推荐区间估算，待实战校准。** 三组对手等权，胜率衡量本版本技能与御魂覆盖下的模拟表现。",
             "", f"固定种子 {seed}，每格 {n} 局，每局上限 {limit} 手。共 {len(lineups)} 套阵容、{len(cells)*n:,} 局。"
             " 达上限按连续估值判胜、平、负。胜率为胜局数除以全部局数，期望分保留截尾局的连续估值。", "", "## 公开教学对手",""]
    if rank_info:
        lines[2] += " 档位 {name}，生命 ×{max_hp}、治疗 ×{healing}、护盾 ×{shield}。{note}".format(**rank_info)
    for o in opponents:
        lines += [f"### {o['name']} · {o['commander']}","",o["notes"],"",
                  "| 式神 | 四件套 | 二四六 | 面板总速 | 配装约束与模拟覆盖 |","|---|---|---|---:|---|"]
        for seat in o["seats"]:
            flags = [x for x in ("满暴" if seat.get("full_crit") else "",f"两件套 {seat['pair']}" if seat.get("pair") else "",
                                  gear_note(seat["soul"])) if x]
            lines.append(f"| {seat['name']} | {seat['soul']} | {'／'.join(STAT_LABEL[s] for s in seat['mains'])} | "
                         f"{seat['speed'][0]}–{seat['speed'][1]} | {'，'.join(flags) or '面板与已建模效果'} |")
        lines += [""," · ".join(f"[{title}]({url})" for title,url in o["sources"]),""]
    lines += ["## 固定穿戴与候选范围","",
              f"当前完整配装 {len(pool)} 个实例、{len({h.species for h in pool})} 种式神。基准为"
              +"、".join(base["labels"])+f"，搭配{base['commander']}。各实例沿用导出的面板和御魂。",
              "",policy["scope"]+(" 本榜限五种不同式神。" if unique_species else " 允许同名不同实例。"),
              "", "因总量上限本轮未展开的替补为"+"、".join(h.label for h in omitted)+"。" if omitted else ""]
    for name,c in confirmed.items():
        lines += ["",f"{name}按玩家确认已满级满技能处理，当前导出中可映射的六件套实例为 {c['equipped_instances']} 个。"]
    lines += ["","## 推荐与对局矩阵","",
              "每格为 **胜率 / 期望分**。名次先按期望分，再按胜率。差值与同五人基准配对，单位为百分点。"
              " 星号表示经 Holm 多重比较后期望分差异达到 5% 显著水平。","",
              "| 排名 | 阵容 | 变动 | "+" | ".join(o["name"] for o in opponents)+" | 平均胜率 | 平均期望分 | Δ期望分 [95% CI] |",
              "|---:|---|---|"+"---:|"*len(keys)+"---:|---:|---:|"]
    for i,row in enumerate(ranked,1):
        d = row["paired_score"]
        lines.append(f"| {i} | {row['id']} | {row['change']} | "+" | ".join(
                     f"{pct(row['cells'][k]['win_rate'])} / {row['cells'][k]['expected_score']:.3f}" for k in keys)+
                     f" | {pct(row['win_rate'])} | {row['expected_score']:.3f} | {pp(d['delta'])} [{pp(d['ci95'][0])}, "
                     f"{pp(d['ci95'][1])}]{' ★' if row['holm_p']<.05 else ''} |")
    top = ranked[0]
    weak = min(opponents,key=lambda o:top["cells"][o["id"]]["expected_score"])
    lines += ["",f"榜首 {top['id']}，{'、'.join(top['labels'])} ＋ {top['commander']}。"
              f"其最低期望分对局是{weak['name']}，胜率 {pct(top['cells'][weak['id']]['win_rate'])}。",
              "", "## 御魂、唯一效果与技能覆盖",""]
    for h in inventory:
        if h["warning"]:
            lines.append(f"- {h['id']} {h['label']}，{h['warning']}。")
    duplicates = sorted({w for row in ranked for w in row["unique_effects"]})
    if duplicates:
        lines += ["",*["- "+w for w in duplicates]]
    lines += ["","双方用满级技能声明，阴阳师采用公开目录中的满级御灵总面板。名士段位血量倍率、部分场地与回合外响应仍待校准。"
              "缺伤害、控制、免伤或御魂机制的阵容可能被低估；对手缺机制也会抬高我方胜率。教学操作顺序由同一个启发式代理决定。",
              "","| 角色 | 待补机制及满级覆盖 |","|---|---|"]
    for name,notes in skill_notes.items():
        if notes:
            lines.append(f"| {name} | "+"；".join(f"{s['skill']} · {s['note']}" for s in notes)+" |")
    counts = Counter()
    for row in ranked:
        for s in row["cells"].values():
            counts["all"] += n
            counts["terminal"] += round(s["terminal_rate"]*n)
            counts["draw"] += s["draws"]
    lines += ["","## 性能与统计精度","",f"独立计时格为基准对{opponents[0]['name']}，{n} 局耗时 {bench[-1]:.3f} 秒，"
              f"包括每局按预算重抽敌方御魂与整局推演。全矩阵自然终局 {counts['terminal']}/{counts['all']}，平局 {counts['draw']}。",
              "",f"该格胜率标准误 {pct(plan['pilot_win_rate_se'])}。两臂独立且局数相同，双侧 95%，"
              "用试跑胜负指示量分层方差估计两组差的标准误。下表为每套阵容、每个对手的局数。",
              "","| 待区分胜率差 | 95% 差值区间半宽 | 80% 检验功效 |","|---:|---:|---:|"]
    for gap,m in plan["per_side"].items():
        lines.append(f"| {pct(float(gap))} | {m['ci95']} | {m['power80']} |")
    if plan["used_conservative_variance"]:
        lines += ["","试跑全胜或全负，规划使用方差上限 0.25。"]
    lines += ["","矩阵内使用相同敌方种子做配对比较。上述独立两臂局数用于规划后续独立复测；抽样标准误仅涵盖模拟噪声。"]
    dest.mkdir(parents=True,exist_ok=True)
    _atomic(dest/"matrix.json",json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    _atomic(dest/"REPORT.md","\n".join(lines)+"\n")
