"""Publish the mutually exclusive Blank equip order and its measured live recall index."""
from collections import Counter, defaultdict
from dataclasses import asdict

from calculator_search import NAMES, main_stat, target_sets
from draft_benchmarks import digest
from inventory_plans import PLAN_NAME
from ladder_profiles import PROFILES
from optimizer_crit import POLICY_VERSION, crit_rule
from optimizer_inventory import STAT_NAMES
from optimizer_report import atomic_text
from stripped_optimizer import LABELS, POLICIES
from calculator_order import ranked_cards
from stripped_report import changes, detail, json_text


def index_for(groups, winners, pool):
    from draft_roster import priority
    from stripped_optimizer import CORE
    result=[]
    use=defaultdict(list)
    pool_order = {key: i for i, key in enumerate(pool)}
    for g in groups:
        name=g['name']+(' · 禁'+g['ban'] if g['ban'] else ' · 无 Ban')
        scores={key:.20 for key in g['fixed']}
        selected=winners[g['id'],g['ban']]
        def result_key(key):
            r=g['results'][key]
            return (-r['win'], -r['expected'], r['turns'] if r['win'] else 80,
                    priority(pool[key], CORE), pool_order[key])
        for i,key in enumerate(sorted(selected,key=result_key)):
            scores[key]=2.-i/10
            use[key].append(name)
        for key in g['fixed']:
            use[key].append('替补底盘 · 禁'+g['ban'] if g['ban'] else '常驻底盘')
        result.append(dict(id=g['id'],enemy=g['enemy'],ban=g['ban'],scores=scores))
    return result,{k:list(dict.fromkeys(v)) for k,v in use.items()}


def card_document(cards,kits,inv,audit,uses,labels,main,comparison,commander='神乐'):
    from combat_souls import SOUL_IDS
    fixed = "御魂选择范围选「未装备」，勾选「仅六星」「仅满级」，「排除已收藏的方案的御魂」留空。"
    md = ["# 游戏内置御魂计算器 · 依次穿戴", "",
          "**怎么穿**　按下表的穿戴号逐人计算。每人的「属性限制」都清空，点「开始计算」，结果页选「评分最高」。"
          "第一套的速度、攻击、生命与该行吻合后装备，再算下一人。", "",
          fixed, "",
          "顺序按当前库存每一步的唯一最高分生成。若游戏第一套数值有出入，可在其余结果中按面板找，"
          "同时核对六个槽位再装备。若都不符，先核对上方的具体套装及前面已经穿走的御魂。", ""]
    if comparison:
        def names(keep):
            return "、".join(labels.get(r["key"],r["species"]) for r in comparison if r["keep"] == keep) or "无"
        md += ["**⚠️ 第一步请先在游戏内一键卸载**　"+names(False)+"。", "",
               "**✅ 已在身上保持不动**　"+names(True)+"。", ""]
    else:
        md += ["起点是导出时的全拆库存。如果游戏里已有式神穿着本表该实例完全相同的六件，保留在身上，遇到它的编号直接跳过。", ""]
    main_numbers = [c["number"] for c in cards if c["hero"] in main]
    ready = (f"首发涉及 "+ "、".join(f"#{n:02d}" for n in main_numbers) +
             f"，新装穿到 #{max(main_numbers):02d} 即齐。" if main_numbers else "首发均已穿好。")
    md += [f"**上场首发**　{' + '.join(labels[k] for k in main)} + {commander}。{ready}", "",
           "| 穿戴号 | 式神 | 四件套／两件套筛选 | 2／4／6 号位主属性 | 效果指标 | 指标对应面板值 | 第 1 套速度 | 攻击 | 生命 |",
           "|---:|---|---|---|---|---:|---:|---:|---:|"]
    sections = []
    for c in cards:
        k = c["hero"]
        kit = kits[k][0]
        species = c["species"]
        four, pair_name, bucket = target_sets(kit,inv.bonuses)
        pair_filter = c["pair_filter"]
        if (c["four_filter"] != four or (pair_filter and pair_filter != bucket) or c["limits"]
                or not c["cutoff_independent"] or c["pre_ties"] != 1 or c["at_best_after_limits"] != 1):
            raise ValueError(f"{species} 的卡片条件未通过唯一首位核验")
        sets = " + ".join(f"{n} ×{v}" for n,v in Counter(p.name for p in kit).most_common())
        select = f"四件套选「{four}」" if four else "御魂套装留空（散件）"
        if four:
            if pair_filter:
                select += f"，两件套选「{pair_filter}」"
                if pair_filter != pair_name:
                    select += f"属性块。如果按具体御魂名筛选，目标两件是「{pair_name}」"
            else:
                select += "，两件套留空"
        filters = (four or "留空") + "／" + (pair_filter or "留空")
        if pair_filter and pair_filter != pair_name:
            filters += f"（{pair_name}×2）"
        duty = LABELS.get(PROFILES[species].role,PROFILES[species].role)
        if four and four not in SOUL_IDS:
            duty += "（四件套机制待建模，推演计入面板）"
        c.update(role=duty,recall=uses[k],range="未装备",exclude=[],sets=sets,skills=audit[k]["levels"],
                 mains=[STAT_NAMES[main_stat(kit[i])] for i in (1,3,5)])
        rule = crit_rule(species)
        c["critical"] = dict(purpose=rule.purpose,minimum=rule.minimum,
                             effective=rule.effective(c["panel"][4]/100),meets=rule.meets(c["panel"][4]/100))
        hp, atk, defense, speed, crit, cd, hit, resist = c["panel"]
        metric_value = f"{c['top']:.2f}" + ("%" if NAMES.index(c["metric"]) >= 4 else "")
        mains = "／".join(c["mains"])
        hint = "（同分看攻击、生命）" if c["display_tie"] else ""
        md.append(f"| #{c['number']:02d} | {labels[k]} | {filters} | {mains} | {c['metric']} | {metric_value}{hint} | {speed:.2f} | {atk:.1f} | {hp:.1f} |")
        sample = "、".join(uses[k][:4])+(f" 等 {len(uses[k])} 个场景" if len(uses[k])>4 else "")
        result_tip = (f"第一、二名的指标显示同分，认攻击 **{atk:.1f}**、生命 **{hp:.1f}**，然后核对六件。"
                      if c["display_tie"] else "")
        sections += ["",f"## #{c['number']:02d}　{labels[k]}","",
                     f"**御魂指定**　{select}。2／4／6 号位选 {mains}。效果指标选 **{c['metric']}**。","",
                     f"**属性限制留空**。选「评分最高」，第一套的{c['metric']}目标值为 **{metric_value}**。"+result_tip,"",
                     "| 速度 | 攻击 | 生命 | 防御 | 暴击 | 暴击伤害 | 效果命中 | 效果抵抗 |",
                     "|---:|---:|---:|---:|---:|---:|---:|---:|",
                     f"| **{speed:.2f}** | {atk:.1f} | {hp:.1f} | {defense:.1f} | {crit:.1f}% | {cd:.1f}% | {hit:.1f}% | {resist:.1f}% |","",
                     f"**六件实物**　{sets}。本地在本步 {c['available']:,} 件可用御魂中反验，只有这六件达到最高分。","",
                     f"**标准职责**　{duty}　**触发召回条件**　{sample}。","",
                     "当前实例技能　"+"／".join(str(v or "?") for v in c["skills"])+"。"+(audit[k]["reason"] or "已达标。"),"",
                     "| 槽位 | 套装 | 主属性 | 副属性 | 固有属性 |","|---:|---|---|---|---|",*(detail(p) for p in kit)]
    return "\n".join(md+sections)+"\n"


def publish(folder,account,stamp,inv,audit,unregistered,excluded,kits,pool,defs,first,final,winners,
            seed,screen,rollouts,passes,memory_games,strategies,chosen,*,verify_main=None,worn=(),main_keys=None):
    scenarios,uses=index_for(final,winners,pool)
    if set(uses)!=set(kits):
        raise ValueError('每个配装实例都需要至少一个实测召回场景')
    normal=[g for g in final if not g['ban']]
    weights={d['id']:d['memory_weight'] for d in defs}
    by_team=defaultdict(dict)
    for g in normal:
        for k,r in g['results'].items():
            by_team[tuple(g['teams'][k])][g['id']]=r
    complete=[t for t,cells in by_team.items() if set(cells)==set(weights)]
    def metric(t,field):
        return sum(weights[i]*r[field] for i,r in by_team[t].items())/sum(weights.values())
    main=tuple(main_keys) if main_keys else max(complete,key=lambda t:(metric(t,'expected'),metric(t,'win'),-metric(t,'turns')))
    holdout = verify_main(main) if verify_main is not None else None
    main_scores = holdout["by_opponent"] if holdout else by_team[main]
    def primary_score(metric_name):
        return sum(weights[i] * row[metric_name] for i, row in main_scores.items()) / sum(weights.values())
    labels={k:w.label for k,w in pool.items()}
    outfits=[dict(hero=k,species=w.species,pieces=[p.key for p in kits[k][0]],soul=w.soul,
                  panel=asdict(w.panel)) for k,w in pool.items()]
    cache=dict(loadouts=digest(outfits),scenarios=scenarios)
    flex=sorted((k for k in pool if k not in main),key=lambda k:-len(uses[k]))
    plan=dict(version=3,crit_policy_version=POLICY_VERSION,snapshot=stamp,account=account,main=list(main),
              commander='神乐',flex=flex,outfits=outfits,recall=cache)
    comparison,held=changes(worn,kits)
    cards=ranked_cards(inv,kits,pool,comparison,held,main)
    plan["wear_numbers"]={c["hero"]:c["number"] for c in cards}
    available=sum(g.stars==6 and g.level==15 and not g.garbage for g in inv.items)
    piece_ids=[p for c in cards for p in c['pieces']]
    if len(set(piece_ids))!=len(piece_ids) or len(cards)+sum(r['same'] and r['keep'] for r in comparison)!=len(pool):
        raise ValueError('每张新卡需要六件全局互斥的御魂')
    md=card_document(cards,kits,inv,audit,uses,labels,main,comparison)
    report=['# 全库御魂分配与翻牌实测','',
            '**主力**　'+' + '.join(labels[k] for k in main)+' + 神乐。','',
            f'六星满级且可用御魂 {available:,} 件，最终分配 {len(pool)} 套、{6*len(pool)} 件，其中 {len(cards)} 套需依次穿戴。{len(audit)} 个已注册六星满级觉醒实例逐只筛查。{len(defs)} 个对手来自公开攻略和本号遇敌，记忆库有 {memory_games} 局。缺少全服出场率数据，表内阵容用作对抗基准。','',
            f'主力按遭遇权重的模拟期望分为 {primary_score("expected"):.3f}，判胜比例为 {primary_score("win"):.1%}。每次推演上限 80 手，达到上限按当前局势估值。'+(f' 主力定案后另用一组种子对每套对手打 {holdout["samples_per_opponent"]} 局。下表的主力成绩均取自这轮独立复测。' if holdout else ''),'',
            f'每个初筛对位 {screen} 局，入围者使用独立种子每格 {rollouts} 局复测。释放落选者装备后用最终面板复测 {passes} 轮。每组的各落点共用对手装备与随机种子。记录了 {len(final)} 个不同的普通或底盘单 Ban 场景，其他单 Ban 直接排除被禁单位与不合法的敌方模板。小样本优势会随新录像和复测种子变化。','',
            '全库资源分配的主力底盘配对期望分为 '+'、'.join(f'{POLICIES[v]} {s:.3f}' for v,s in strategies)+'。本次采用'+POLICIES[chosen]+'。','',
            '候选按角色职能替换底盘中的一个位置，配装使用带套装、满暴和可复现约束的启发式分配。此搜索未穷举所有五人组合和全库装备排列。','',
            '| 对手 | 主力期望分 | 判胜 | 代表性可替换实例 | 依据 |','|---|---:|---:|---|---|']
    all_defs={d['id']:d for d in defs}
    normal_scores = {row['id']: row['scores'] for row in scenarios if not row['ban']}
    for g in normal:
        d=all_defs[g['id']]
        vals=main_scores[g['id']]
        picks=sorted(winners[g['id'],None],key=normal_scores[g['id']].__getitem__,reverse=True)
        links=d.get('sources',d.get('source',''))
        if isinstance(links,list):
            links=' '.join('[攻略]('+str(v.get('url','') if isinstance(v,dict) else v[-1] if isinstance(v,(list,tuple)) else v)+')' for v in links)
        alternatives = '、'.join(labels[k] for k in picks[:3]) or '维持首发'
        report.append(f"| {g['name']} | {vals['expected']:.3f} | {vals['win']:.0%} | {alternatives} | {links} |")
    report+=['','## 已配装与召回场景','','| 卡号 | 实例 | 标准职责 | 触发召回 |','|---:|---|---|---|']
    for c in cards:
        k=c['hero']
        report.append(f"| {c['number']:02d} | {labels[k]} | {c['role']} | "+'、'.join(uses[k])+' |')
    report+=['','## 未纳入配装池的六星角色及原因','','| 式神 | 技能 | 原因 |','|---|---|---|']
    for k in sorted(excluded,key=lambda k:audit[k]['species']):
        lv='/'.join(str(v or '?') for v in audit[k]['levels'])
        report.append(f"| {audit[k]['species']} | {lv} | {excluded[k]} |")
    for n,count in sorted(unregistered.items()):
        report.append(f'| {n} ×{count} | — | 尚未注册可执行技能 |')
    proof=dict(version=3,snapshot=stamp,account=account,baseline='equipped' if worn else 'blank',comparison=comparison,cards=cards,
               main_ready_at=max((c['number'] for c in cards if c['hero'] in main),default=0),main=list(main),
               eligible=len(audit),unconditional=len(cards),opponents=defs,excluded=excluded,unregistered=unregistered,
               selected_policy='全拆天梯配对',main_holdout=holdout,memory_games=memory_games,seed=seed,screen_rollouts=screen,
               final_rollouts=rollouts,passes=passes,allocation_strategies=strategies,allocation_variant=chosen,initial_scenarios=first,paired_scenarios=final,
               simulation=[dict(policy='全拆天梯配对',heroes=list(t),by_opponent={i:dict(n=s['n'],win_rate=s['win'],
                         expected_score=s['expected']) for i,s in cells.items()}) for t,cells in by_team.items()])
    for fname,body in [('INGAME-PROOFS.json',json_text(proof)),('INGAME-CALCULATOR.md',md),
                       ('REPORT.md','\n'.join(report)+'\n'),(PLAN_NAME,json_text(plan))]:
        atomic_text(folder/fname,body)
    print(f'最终 {len(pool)} 套，{6*len(pool)} 件互斥，计算器预筛唯一第 1 名 {len(cards)}/{len(cards)}',flush=True)
    return plan
