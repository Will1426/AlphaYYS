"""Private in-game equip order and auditable, snapshot-bound team recommendations."""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

from calculator_prefix import MetricIndex, certify
from calculator_search import NAMES, display_panel, main_stat, target_sets
from inventory_plans import PLAN_NAME
from optimizer_crit import POLICY_VERSION, crit_rule
from optimizer_inventory import STAT_NAMES, readonly
from optimizer_report import atomic_text, weighted_metric
from stripped_optimizer import LABELS, priority, role


def json_text(payload):
    return json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+"\n"


def changes(old,kits,*,release_all=False):
    planned={g.key:k for k,(six,_) in kits.items() for g in six}
    held=set()
    rows=[]
    for c in old:
        if not c["worn_now"]:continue
        key=c["hero_key"]
        keys={g["key"] for g in c["pieces"]}
        same=key in kits and keys=={g.key for g in kits[key][0]}
        displaced=sorted({planned[i] for i in keys if i in planned and planned[i]!=key})
        keep=not release_all and (same or (key not in kits and not displaced))
        if keep:held.update(keys)
        rows.append(dict(number=c["number"],key=key,species=c["species"],keep=keep,same=same,
                         displaced=displaced,keys=[g["key"] for g in c["pieces"]]))
    return rows,held


def detail(g):
    fmt=lambda stat,unit,v: f"{STAT_NAMES[stat]} {float(v)*(100 if unit=='fraction' else 1):.2f}"+("%" if unit=="fraction" else "")
    main=next(fmt(s,u,v) for k,s,u,v in g.lines if k=="main")
    sub="、".join(fmt(s,u,v) for k,s,u,v in g.lines if k=="sub")
    fixed="、".join(fmt(s,u,v) for k,s,u,v in g.lines if k=="fixed")
    return f"| {g.slot} | {g.name} | {main} | {sub} | {fixed or '—'} |"


def sequential(inv,kits,pool,comparison,held,starters=(),flex=(),*,strict=False,ordered=False):
    available={g.key:g for g in inv.items if g.stars==6 and g.level==15 and not g.garbage and g.key not in held}
    kept={r["key"] for r in comparison if r["keep"]}
    left=[k for k in kits if k not in kept]
    cards=[]
    while left:
        # A legal maximum remains maximal as earlier instances consume disjoint pieces.
        # Only move a scarce-speed card earlier if it is already provable in that pool.
        def phase(key):
            if key in starters:return 0
            if key in flex:return 1
            return 3 if pool[key].species=="铁鼠" else 2
        order=left[:1] if ordered else sorted(left,key=lambda k:(phase(k),priority(pool[k].species),-pool[k].panel.speed,-pool[k].panel.effect_hit))
        selected=None
        for key in order:
            if selected and phase(key)>phase(selected[0]):
                break
            kit,d=kits[key]
            if any(g.key not in available for g in kit):
                raise ValueError("新顺序占用了已穿或已分配御魂")
            idx=MetricIndex(inv.bases[key],available.values(),inv.bonuses)
            four,_,pair=target_sets(kit,inv.bonuses)
            for metric in dict.fromkeys((d,3,6,0,2,5,4,7)):
                if metric is None:continue
                q=certify(idx,kit,metric,four,pair=pair)
                if q.get("verified") and (not strict or q['cutoff_independent']) and (selected is None or q["pre_ties"]<selected[2]["pre_ties"]):
                    selected=key,kit,q
                if q.get("cutoff_independent"):break
            if selected and selected[2]["cutoff_independent"]:break
        if not selected:
            raise ValueError("顺序反验失败：剩余方案均不能在可用池证明排名，不发布未经验证的新卡")
        key,kit,q=selected
        cards.append(dict(number=len(cards)+1,hero=key,species=pool[key].species,available=len(available),
                          pieces=[g.key for g in kit],panel=display_panel(inv.bases[key],kit,inv.bonuses).tolist(),**q))
        for g in kit:del available[g.key]
        left.remove(key)
    return cards


def publish(folder,inventory,account,stamp,inv,audit,others,old,kits,pool,policy,lineup,data):
    folder.mkdir(parents=True,exist_ok=True)
    physical=data.get("physical_baseline",False)
    comp,held=changes(old,kits,release_all=not physical)
    main_keys={h.key for h in lineup.heroes}
    cards=sequential(inv,kits,pool,comp,held,main_keys,data['flex_order'])
    main_done=max((c["number"] for c in cards if c["hero"] in main_keys),default=0)
    remaining_main=len(main_keys-{r["key"] for r in comp if r["keep"]})
    if data["opening_verified"] and main_done!=remaining_main:
        raise ValueError("在保留已穿御魂后的可用池中，首发五只的穿戴顺序未通过反验")
    policies=data['policies']
    labels={}
    previous={c["hero_key"]:c["number"] for c in old}
    for name in {r["species"] for r in audit.values()}:
        same=sorted((k for k in audit if audit[k]["species"]==name),key=lambda k:(previous.get(k,999),k))
        for i,k in enumerate(same,1):
            ls="/".join(str(v) for v in audit[k]["levels"])
            labels[k]=name+(f"〔{i}号 · {ls}〕" if len(same)>1 else "")
    def name(k):return labels.get(k,inv.owners.get(k,"未入候选实例"))
    def owner(row):
        return labels.get(row["key"],row["species"])
    unload="、".join(owner(r) for r in comp if not r["keep"])
    keep="、".join(owner(r) for r in comp if r["keep"])
    ready=f"穿完新 #{main_done:02d} 即可组成首发。" if main_done else "首发五只均已穿好。"
    md=["# 游戏内置御魂计算器 · 配装顺序","",
        "**⚠️ 第一步请先在游戏内一键卸载**　"+(unload or "无需卸载")+"。","",
        "**✅ 已在身上保持不动**　"+(keep or "无")+"。","",
        "**首发**　"+" + ".join(name(h.key) for h in lineup.heroes)+" + "+lineup.commander+"。","",
        ready+" 剩余卡片供摇摆或备用。","",
        "## 已穿变动对照表","","| 序号 | 实例 | 操作 | 原件去向 | 实际技能提醒 |","|---|---|---|---|---|"]
    for r in comp:
        dest="、".join(name(k) for k in r["displaced"])
        why=("原六件相同" if r["same"] else f"保留备用，已穿 {len(r['keys'])} 件从后续池扣除") if r["keep"] else ("供 "+dest if dest else "本实例重配")
        md.append(f"| #{r['number']:02d} | {owner(r)} | "+("✅ 保持不动" if r["keep"] else f"⚠️ 先卸 {len(r['keys'])} 件")+" | "+why+" | "+(audit.get(r["key"],{}).get("reason") or "—")+" |")
    md+=["","**接着按新卡从 01 开始。** 每张均选「未装备」「仅六星」「仅满级」，「排除已收藏的方案的御魂」留空。算完逐槽核对，立即装备，再做下一张。","",
         "下表的效果指标在「开始计算」前选择。标为「预筛唯一」的卡可直接清空属性限制计算，核对六件即可装备。同分卡需填写所列范围。输入精度为一位小数，百分比填界面显示值。","",
         "| 新顺序 | 用途 | 式神 | 效果指标 | 目标速度 |","|---|---|---|---|---:|"]
    for c in cards:
        rule = crit_rule(c["species"])
        raw = c["panel"][4] / 100
        c["critical"] = dict(purpose=rule.purpose, minimum=rule.minimum, effective=rule.effective(raw),
                             guaranteed=rule.guaranteed, meets=rule.meets(raw))
        use="首发" if c["hero"] in main_keys else "摇摆" if c["hero"] in data['flex_order'] else "备用"
        md.append(f"| {c['number']:02d} | {use} | {name(c['hero'])} | {c['metric']} | {c['panel'][3]:.2f} |")
    for c in cards:
        k=c["hero"];kit=kits[k][0]
        four,pair,bucket=target_sets(kit,inv.bonuses)
        all_sets=" + ".join(f"{s} ×{v}" for s,v in Counter(g.name for g in kit).most_common())
        selection=f"四件套选 {four}" if four else "不指定套装（散件）"
        if four and pair:selection+=f"，两件套选 {bucket}（目标 {pair}）"
        if four and not pair:selection+="；余位混搭的全部套装见下列名称，每种按实际件数选，不要求凑同名两件"
        def endpoints(n, bounds):
            unit = "%" if NAMES.index(n)>=4 else ""
            return n+" "+"、".join(label+f"{v:.1f}"+unit for label,v in zip(("下限","上限"),bounds) if v is not None)
        stats=" ｜ ".join(endpoints(n, bounds) for n,bounds in c["limits"].items())
        if c["cutoff_independent"]:
            proof="预筛唯一。遍历当前可用池，该指标只有目标六件达到最高值。属性限制可留空。"
            stats="属性限制留空"
        else:
            proof=f"预筛最高分有 {c['pre_ties']} 套同分；在本地保留整组并加限制后，目标排第 1。截图一次已有 4 个结果；游戏内若会提前合并同分方案，其行为待实机核验。"
        crit=c["critical"]
        actual=c["panel"][4]
        crit_note=f"面板暴击 {actual:.2f}%　暴击伤害 {c['panel'][5]:.2f}%　{crit['purpose']}"
        if crit["minimum"] or crit["guaranteed"]:
            crit_note += f"　对应输出暴击 {crit['effective']:.2%}"
        if not crit["meets"]:
            crit_note += f"　⚠️ 当前剩余可用池最高仍差 {100*crit['minimum']-actual:.3f} 个百分点"
        md+=["",f"## 新 #{c['number']:02d}　{name(k)}","",crit_note,"",
             f"**御魂指定**　{selection}。实际六件为 {all_sets}。效果指标选 **{c['metric']}**。","",
             ("⚠️ 本卡按满技能评估。现有技能待处理　"+audit[k]["reason"] if audit[k]["reason"] else "实际已满技能。"),"",
             "**2／4／6号位主属性**　"+"／".join(STAT_NAMES[main_stat(kit[i])] for i in (1,3,5))+"。","",
             f"**高级定制**　{stats}。范围「未装备」；排除已收藏的方案留空；勾选「仅六星」「仅满级」。","",
             f"**本地反验**　可用 {c['available']:,} 件。{proof}","",
             "| 槽位 | 套装 | 主属性 | 副属性（含速度） | 固有属性 |","|---|---|---|---|---|",*(detail(g) for g in kit)]
    md+=["","本地反验使用卡片所列四件套及两件套条件求可用库存内的精确最高值。普通两件套按同属性类别筛，首领两件套按名称筛。未公开的游戏内预筛条数与内部取整方式以实机为准。"]
    flex=list(data["flex_order"])
    for definition in data["definitions"]:
        options=[]
        for (v,l),scores in zip(data["qualified"],data["scores"]):
            different=[b for a,b in zip(lineup.heroes,l.heroes) if a.key!=b.key]
            stats=scores[definition["id"]]
            if v==policy and len(different)==1 and "expected_score" in stats:
                options.append((stats["expected_score"],different[0].key))
        if options:
            k=max(options)[1]
            if k not in flex and k not in main_keys:flex.append(k)
    plan=dict(version=2,crit_policy_version=POLICY_VERSION,account=account,snapshot=stamp,main=[h.key for h in lineup.heroes],flex=flex,commander=lineup.commander,
              outfits=[dict(hero=k,species=pool[k].species,pieces=[g.key for g in six],
                            soul=pool[k].soul,panel=asdict(pool[k].panel)) for k,(six,_) in kits.items()])
    weights=data["weights"]
    def scored(row):return weighted_metric(row,"expected_score",weights) if all('expected_score' in s for s in row.values()) else -1.
    def meanwin(row):return weighted_metric(row,"win_rate",weights)
    def condensed(cases,scores):
        return [dict(policy=policies[v],heroes=[h.key for h in team.heroes],change=team.change,by_opponent=r)
                for (v,team),r in zip(cases,scores)]
    results=data['scores'];winner=data['winner']
    defs=data['definitions'];ids=[d['id'] for d in defs]
    roster=" + ".join(h.label for h in lineup.heroes)
    count_verified=sum(c["cutoff_independent"] for c in cards)
    with readonly(inventory) as db:
        stats=db.execute("""SELECT count(*),sum(stars=6 AND level=15),
                         sum(stars=6 AND level=15 AND coalesce(garbage,0)=1) FROM soul WHERE account_key=?""",(account,)).fetchone()
        nh=db.execute("SELECT count(*) FROM hero_instance WHERE account_key=?",(account,)).fetchone()[0]
        ts=db.execute("SELECT captured_at FROM inventory_snapshot WHERE account_key=?",(account,)).fetchone()[0]
    report=["# 斗技主力与摇摆配装","",f"**推荐主力**　{roster} + {lineup.commander}。按近期遭遇加权的模拟胜率 {meanwin(results[winner]):.1%}，平均期望分 {scored(results[winner]):.3f}。"+ready,"",
            f"快照 {ts}。御魂 {stats[0]:,} 件，其中六星满级 {stats[1]:,} 件，扣除弃置 {stats[2]} 件，可用 {stats[1]-stats[2]:,} 件。共 {nh:,} 个式神实例。"+(f"穿戴基线来自快照中的 {len(comp)} 个实例。" if physical else "快照为全拆状态。"),"",
            f"全局互斥分配 {len(kits)} 套，共 {6*len(kits)} 个不同实体。旧已穿 {len(comp)} 套中保留 {sum(r['keep'] for r in comp)} 套。需执行的新卡 {len(cards)} 张，其中 {count_verified} 张在指标预筛前即是唯一最高。","",
            f"## 对手池 · {data['memory_games']} 场本机记忆","", "| 对手 | 遭遇权重 | 胜 / 平 / 负 | 模拟胜率 | 期望分 | 终局胜 / 回合上限判优 |","|---|---:|---:|---:|---:|---:|"]
    for d in defs:
        s=results[winner][d['id']]
        report.append(f"| {d['name']} | {weights[d['id']]:.2f} | {s['wins']} / {s['draws']} / {s['losses']} | {s['win_rate']:.1%} | {s['expected_score']:.3f} | {s['terminal_wins']} / {s['wins']-s['terminal_wins']} |")
    report+=["","## 主力与替补复测","","前五人按实例列出；同名异装分别计分。每格独立复测，每套对手复用同一组种子。","",
             "| 配装策略 | 五人阵容 | "+" | ".join(d['name'] for d in defs)+" | 加权胜率 | 加权期望分 |","|---|---|"+"---:|"*(len(defs)+2)]
    for i in sorted(range(len(results)),key=lambda i:-scored(results[i])):
        v,l=data["qualified"][i];r=results[i]
        vals=[f"{r[j]['win_rate']:.0%}" if "win_rate" in r[j] else "未完成" for j in ids]
        report.append("| "+" | ".join([policies[v],"、".join(name(h.key) for h in l.heroes),*vals,
                                      f"{meanwin(r):.1%}" if scored(r)>=0 else "—",f"{scored(r):.3f}" if scored(r)>=0 else "—"])+" |")
    report+=["","## 摇摆位按对手选择","",
             "在获选配装内，列出与首发实际相差一席且已经过独立复测的最高期望分替代。胜率相同时，保留首发同样合理。","",
             "| 已亮对手 | 可换出 → 换入 | 摇摆胜率 | 首发胜率 | 换入前技能提醒 |","|---|---|---:|---:|---|"]
    for d in defs:
        opp=d['id'];best=None
        for (v,l),r in zip(data['qualified'],results):
            diff=[(a,b) for a,b in zip(lineup.heroes,l.heroes) if a.key!=b.key]
            if v==policy and len(diff)==1 and 'win_rate' in r[opp]:
                val=r[opp]['expected_score']
                if best is None or val>best[0]:best=val,*diff[0],r[opp]['win_rate']
        if best:
            _,a,b,w=best
            report.append(f"| {d['name']} | {name(a.key)} → {name(b.key)} | {w:.1%} | {results[winner][opp]['win_rate']:.1%} | "+(audit[b.key]['reason'] or "已满")+" |")
        else:report.append(f"| {d['name']} | 首发；本配装无单换复测行 | — | {results[winner][opp]['win_rate']:.1%} | — |")
    report+=["","## 逐实例筛选与技能审计","",f"六星 40 级已觉醒共 {len(audit)+sum(others.values())} 只。已注册的 {len(kits)} 个实例按满技能参与对 {len(defs)} 套对手的初筛。实际技能差距在下表列出。","",
             "| 实例 | 技能等级 | 各技能上限 | 普攻 Lv.5 目录效果 | 评估依据 |","|---|---|---|---|---|"]
    for k,r in audit.items():
        why=LABELS[role(r['species'])]+(" · ⚠️ "+r['reason'] if r['reason'] else " · 实际已满技能")
        if k in kits and r['species']=="铁鼠":why+="；海选保留满技能群攻作对照，金币收益与斗技无关。配装放在备用，可跳过"
        if k in kits and r['species']=="独眼小僧":why+="；薙魂分担可模拟，金刚经反伤未完整建模"
        if k in kits and r['species']=="刻世命":why+="；无界拓印的伤害基数仍待校准，模拟中未开放"
        report.append(f"| {name(k)} | {'/'.join(map(str,r['levels']))} | {'/'.join(map(str,r['caps']))} | {r['basic']} | "+"入池 · "+why+" |")
    trainees=data['trainees']
    representative={pool[k].species:k for k in kits}
    report+=["","## 其余同名库存实例的海选对照","",
             f"已训练的 {len(pool)} 个实例覆盖 {len(representative)} 种式神。另有 {len(trainees)} 个已注册低等级、低星级或未觉醒实例。升至六星 40 级、觉醒满技能后，同名同装的模拟输入相同；下列实例可替换对应同名卡承接同一组实测模拟结果。六件仍按实体独占。","",
             "| 备用实例 | 当前星／级／觉醒 | 当前技能 | 对照配装 | 上阵前待处理 |","|---|---|---|---|---|"]
    sequence=Counter()
    for k,r in trainees.items():
        n=r["species"];sequence[n]+=1
        goals=[label for ok,label in ((r["stars"]<6,"升六星"),(r["level"]<40,"升至40级"),(not r["awake"],"觉醒")) if ok]
        if r["reason"]:goals.append(r["reason"])
        reference=name(representative[n]) if n in representative else "待生成满级面板"
        report.append(f"| {n} · 养成备选 {sequence[n]} | {r['stars']}星 / {r['level']}级 / "+("已觉醒" if r["awake"] else "未觉醒")+" | "+"/".join(str(i) if i is not None else "未解锁" for i in r["levels"])+f" | {reference} | "+ "、".join(goals)+" |")
    report+=["","未注册的六星 40 级觉醒实例按种类列出，均因缺少可执行技能定义未参与推演。","",
             "、".join(f"{n} ×{v}" for n,v in sorted(others.items()))+"。","",
             "612 为笼梦祸津神，613 为刻世命。两项映射保存在导入器，公开目录只读。[笼梦祸津神](https://yys.huijiwiki.com/wiki/笼梦祸津神) · [刻世命与技能等级](https://yys.huijiwiki.com/wiki/刻世命)","",
             "## 搜索与核验口径","",f"对照穿戴基线，比较多种全库分配顺序，再优先给入围首发分配御魂并复测。获选「{policies[policy]}」。初筛 {len(data['cases'])} 套，每格 {data['screen']} 局。入围及组合变阵 {len(results)} 套，每格 {data['n']} 局。种子 {data['seed']} / {data['seed']+1}，每局最多 {data['turns']} 手。数学搜索 {data['math_seconds']:.1f} 秒，模拟 {data['sim_seconds']:.1f} 秒。","",
             "各配装实体只使用一次，首领单件固有属性计入面板。按本机遭遇权重汇总各对手的期望分。带穿戴快照把可用现装一起比较，同分时优先保持已穿。结果适用于本次候选、对手池与模拟样本。"]
    report+=["","须佐处决葛叶大妖形态时会释放随其幻化的队友，再建立雷冢；已用致命伤与目标可选性专项回归核对。[葛叶技能说明](https://yys.huijiwiki.com/wiki/葛叶)"]
    failures=[s for rr in (*data['sample'],*results) for s in rr.values() if 'unavailable' in s]
    if failures:report+=["",f"有 {len(failures)} 个对位发生未建模交互，已记录在证明文件，整行不参与胜率排名。"]
    crit_rows=[c for c in cards if c["critical"]["minimum"] or c["critical"]["guaranteed"]]
    crit_summary=["## 输出位暴击核对","",
            "百分比按实际六件和觉醒面板重算。检查使用未四舍五入的数值，斗技里的敌方减暴、暴击抵抗另行结算。","",
            "| 卡号 | 式神 | 职责及生效条件 | 面板暴击 | 对应输出暴击 | 暴击伤害 |","|---:|---|---|---:|---:|---:|"]
    for c in crit_rows:
        r=c["critical"]
        mark="" if r["meets"] else " ⚠️ 库存缺口"
        crit_summary.append(f"| {c['number']:02d} | {name(c['hero'])} | {r['purpose']}{mark} | {c['panel'][4]:.2f}% | {r['effective']:.2%} | {c['panel'][5]:.2f}% |")
    crit_summary+=["","SSR 山风按自身技能必暴计算。不知火首形态提供结界，离殇输出计入形态的 30 个百分点。其余常规与兼任输出位要求面板至少 100%。[山风 · 2026-11-25正式服调整](https://www.gaoshouyou.com/zhuanqu/1002359.html) · [不知火 · 离殇](https://yys.huijiwiki.com/wiki/不知火)",""]
    md.extend(["",*crit_summary])
    report[6:6]=crit_summary
    proof=dict(crit_policy_version=POLICY_VERSION,development_candidates={k:{**r,"equivalent_instance":representative.get(r["species"])} for k,r in trainees.items()},version=2,account=account,snapshot=stamp,comparison=comp,cards=cards,eligible=len(pool),unconditional=count_verified,main_ready_at=main_done,selected_policy=policies[policy],
               lineup=lineup.change,baseline="equipment" if physical else "stripped",opponents=defs,memory_games=data["memory_games"],
               simulation=condensed(data['qualified'],results),screen=condensed(data['cases'],data['sample']))
    atomic_text(folder/"INGAME-PROOFS.json",json_text(proof))
    atomic_text(folder/"INGAME-CALCULATOR.md","\n".join(md)+"\n")
    atomic_text(folder/"REPORT.md","\n".join(report)+"\n")
    atomic_text(folder/PLAN_NAME,json_text(plan))
    print(f"全局互斥 {len(kits)} 套，新卡 {len(cards)}，预筛唯一最高 {count_verified}，获选 {policies[policy]}",flush=True)
