"""Export game calculator cards, with an exhaustive private-inventory inverse lookup."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from calculator_index import RangeJoin
from calculator_search import NAMES, PAIR_NAMES, Proof, display_panel, main_stat, target_sets
from optimizer_inventory import STAT_NAMES, load_inventory, validate_six
from optimizer_report import atomic_text
from soul_inference import PRIVATE_DB, PUBLIC_DB

ROOT=Path(__file__).resolve().parent
NEEDS="待核验：以实际游戏 UI 为准"
CORE=("神无月","阎魔","鬼王酒吞童子","禅心云外镜","封阳君","神启荒","葛叶","彼岸花")
METRICS={"阎魔":"速度","封阳君":"效果命中","彼岸花":"效果命中","伊邪那美":"效果命中","不见岳":"防御",
         "因幡辉夜姬":"暴击伤害","神无月":"生命","禅心云外镜":"生命","千姬":"速度","食灵":"生命",
         "卑弥呼":"速度","灶门祢豆子":"速度","稻荷神御馔津":"效果抵抗","独眼小僧":"效果抵抗",
         "心友犬神":"生命","梦引蝴蝶精":"生命","纺愿缘结神":"速度","鬼王酒吞童子":"速度"}
DIRECT={"速度":3,"生命":0,"防御":2,"效果命中":6,"效果抵抗":7,"暴击伤害":5}


def fields_for(species,metric):
    disabled = DIRECT.get(metric)
    preference = (1,0,2,5,3,6,7) if species=="铁鼠" else (0,1,2,3,5,6,7,4)
    return tuple(d for d in preference if d != disabled)[:4]


def assignments(inv,report,preferred=None,speed_floor=None):
    lookup={i.key:i for i in inv.items}
    all_kits={k:tuple(sorted(v,key=lambda g:g.slot)) for k,v in inv.worn.items()}
    primary=dict(all_kits)
    if preferred:
        moon=next((h for h in inv.pool if h.species=="神无月"),None)
        enma=next((h for h in inv.pool if h.species=="阎魔"),None)
        if not moon or not enma or preferred not in report.get("plans",{}):
            raise ValueError("找不到所选的神无月轮入道方案或阎魔实例，请核对库存及方案编号")
        plan=report["plans"][preferred]
        entry=next(e for e in plan["seats"] if e["instance"]==moon.key)
        primary[moon.key]=tuple(lookup[k] for k in entry["after"]["slot_keys"])
        if not all(g.owner is None for g in primary[moon.key]) or sum(g.name=="轮入道" for g in primary[moon.key])<4:
            raise ValueError("所选神无月方案已与现库存不符，请更新优化报告")
        moved=list(all_kits[enma.key])
        moved[1:3]=all_kits[moon.key][1:3]
        primary[enma.key]=tuple(moved)
        four=moved[3]
        if four.name!="火之车" or not any(kind=="main" and stat=="effect_hit" and abs(float(v)-.55)<1.e-6 for kind,stat,_,v in four.lines):
            raise ValueError("库存已变更，阎魔四号位命中主属性与折中方案不符")
        # Keep the speed mains and the selected accuracy piece. Allow one additional
        # slot only if needed, without displacing another planned six-piece outfit.
        base=inv.bases[enma.key]
        panel=display_panel(base,moved,inv.bonuses)
        if speed_floor is not None and panel[3]<speed_floor:
            reserved={g.identity for key,gs in primary.items() if key!=enma.key for g in gs}
            upgrades=[]
            for piece in inv.items:
                if piece.slot not in (1,5,6) or piece.level!=15 or piece.stars!=6 or piece.identity in reserved:
                    continue
                if main_stat(piece)!=main_stat(moved[piece.slot-1]):
                    continue
                candidate=moved.copy()
                candidate[piece.slot-1]=piece
                new=display_panel(base,candidate,inv.bonuses)
                if new[3]>=speed_floor and new[6]>=panel[6]-1e-8:
                    upgrades.append(((piece.owner is not None, new[3]-speed_floor, -new[6],piece.key), candidate))
            if upgrades:
                primary[enma.key]=tuple(min(upgrades,key=lambda pair:pair[0])[1])
    used=set()
    for kit in primary.values():
        validate_six(kit)
        for g in kit:
            if g.identity in used:raise ValueError("收藏顺序内出现御魂冲突")
            used.add(g.identity)
    order=sorted(inv.pool,key=lambda h:(CORE.index(h.species) if h.species in CORE else 99,-h.panel.speed,h.label))
    mapping={}
    for code,r in report["plans"].items():
        mapping[code]=[(s["instance"],tuple(lookup[k] for k in s["after"]["slot_keys"])) for s in r["seats"]]
    return order,primary,mapping


def kit_key(hero,kit):
    return hero,tuple(g.identity for g in kit)


def verify(inv,h,six,engine):
    metric=METRICS.get(h.species,"伤害输出")
    proof=Proof(inv.items,inv.bases[h.key],inv.bonuses,six,unused=all(g.owner is None for g in six))
    first=fields_for(h.species,metric)
    attempts=[first]
    for alternate in (3,5,6,7,0,1,2,4):
        if alternate not in first and alternate != DIRECT.get(metric):
            attempts.append((*first[:3],alternate))
    best=None
    for dims in attempts:
        limits,hits=proof.verify(dims,engine)
        scored=DIRECT.get(metric)
        if scored is not None:
            values=[display_panel(proof.base,[proof.items[i] for i in ids],proof.bonuses)[scored] for ids in hits]
            target=proof.panel[scored];better=int(sum(v>target+1.e-7 for v in values));ties=int(sum(abs(v-target)<=1.e-7 for v in values))
        else:
            better,ties=(0,1) if len(hits)==1 else (None,None)
        item=dict(metric=metric,dims=dims,limits=limits,found=len(hits),better=better,ties=ties,panel=proof.panel.tolist(),
                  matches=[tuple(proof.items[i].identity for i in ids) for ids in hits])
        if best is None or item["found"]<best["found"]:best=item
        if len(hits)==1:return item
    return best


def render(title,h,six,proof,bonuses,blocked,previous,owners):
    four,pair,bucket=target_sets(six,bonuses)
    setline="不指定套装（散件）" if not four else "仅选 "+four+"，两件套留空不选" if not pair else f"四件套 {four} ×4 ｜ 两件套 {bucket}（目标 {pair} ×2）"
    visible={g.identity for g in six}
    if visible & blocked:raise ValueError("排除项会排掉本卡")
    matches=[m for m in proof["matches"] if not blocked.intersection(m)]
    n=len(matches)
    verified=n==1
    outcome=f"共筛出 {n} 套，目标方案排第 1 名" if verified else f"共筛出 {n} 套，唯一第 1 名未证实"
    if not verified and proof["ties"] is not None:
        outcome+=f"（全范围领先 {proof['better']}、同分 {proof['ties']}）"
    ranges=" ｜ ".join(f"{NAMES[d]} {lo:.1f}–{hi:.1f}"+("（%）" if d>=4 else "") for d,(lo,hi) in zip(proof["dims"],proof["limits"]))
    owner="未装备" if all(g.owner is None for g in six) else "全部"
    main=" / ".join(STAT_NAMES[main_stat(g)] for g in six if g.slot in (2,4,6))
    donors="、".join(f"{g.slot}号位 {g.name}（{owners.get(g.owner,'已装备')}）" for g in six if g.owner and g.owner!=h.key)
    htxt=f"{title}　{h.species}　{proof['panel'][3]:.2f} 速"
    md=[f"### {htxt}","","| 御魂套装 | 效果指标 | 2 / 4 / 6号位主属性 | 御魂选择范围 |","|---|---|---|---|",
        f"| {setline} | {proof['metric']} | {main} | {owner} |","",f"**属性限制**　{ranges}  ",
        f"**排除已收藏的方案的御魂**　{previous}　｜　**星级等级限制**　仅六星、仅满级  ",
        f"**本地反验**　{outcome}。"]
    unseen=[f"{g.slot}号位「{STAT_NAMES[main_stat(g)]}」单选" for g in six if g.slot in (2,4,6) and not
            (g.slot in (2,4) and STAT_NAMES[main_stat(g)]=="攻击加成")]
    if four and four not in {"隐念","贝吹坊","兵主部","尘冢","狂骨","阴摩罗","心眼","鸣屋","狰","轮入道"}:
        unseen.append(f"四件套「{four}」")
    if unseen:
        md.append("  \n"+"、".join(unseen)+"的对应下拉项"+NEEDS+"。")
    if donors:md.append("  \n调入　"+donors+"。")
    if pair and pair not in bonuses and pair not in {"稻荷穗箭","纺缘锤","月之石","预言星盘","天羽羽斩"}:
        md.append("  \n两件套具名条目 "+pair+" 的列表位置"+NEEDS+"。")
    return md+[""],verified


def export(inventory=PRIVATE_DB,catalog=PUBLIC_DB,folder=ROOT/"results/soul-optimizer", *, moon_plan=None, enma_speed=None):
    folder=Path(folder)
    inv=load_inventory(inventory,catalog)
    folder.mkdir(parents=True,exist_ok=True)
    if not any(inv.worn.values()):
        from inventory_plans import PLAN_NAME, recommended_pool
        from match_loadouts import snapshot_account
        from optimizer_inventory import readonly
        from stripped_optimizer import run
        with readonly(inventory) as db:
            account=snapshot_account(db)
        saved=recommended_pool(inventory,catalog,account,folder/PLAN_NAME)
        card=folder/"INGAME-CALCULATOR.md"
        proof=folder/"INGAME-PROOFS.json"
        from optimizer_crit import POLICY_VERSION
        revision = json.loads(proof.read_text("utf-8-sig")).get("crit_policy_version") if proof.is_file() else None
        if not saved or not card.is_file() or revision != POLICY_VERSION:
            run(inventory,catalog,Path(catalog).with_name("meta_opponents.json"),folder,screen=8)
        return card
    report_path=folder/"recommendations.json"
    report=json.loads(report_path.read_text("utf-8-sig")) if report_path.is_file() else {"plans":{}}
    audit_file=folder/"INGAME-PROOFS.json"
    archive=json.loads(audit_file.read_text("utf8")) if audit_file.is_file() else {}
    settings=archive.get("settings",{})
    preferred=moon_plan if moon_plan is not None else settings.get("moon_plan")
    floor=enma_speed if enma_speed is not None else settings.get("enma_speed")
    order,primary,alts=assignments(inv,report,preferred,floor)
    roster={h.key:h for h in order}
    source_hash=hashlib.sha256()
    from inspect import getsource
    for definition in (verify,fields_for):
        source_hash.update(getsource(definition).replace("\r\n","\n").encode())
    source_hash.update(repr((METRICS,DIRECT)).encode())
    for filename in ("calculator_search.py","calculator_index.py","calculator_join.cs","optimizer_inventory.py"):
        source_hash.update(Path(__file__).with_name(filename).read_bytes())
    for row in (*inv.items,*inv.bases.items(),*sorted(inv.bonuses.items())):
        source_hash.update(repr(row).encode())
    stamp=source_hash.hexdigest()
    archive=archive if archive.get("input_revision")==stamp else {"input_revision":stamp,"proofs":{}}
    archive["settings"]={"moon_plan":preferred,"enma_speed":floor}
    checks={}
    index={}
    main_cards=[];other_cards=[];blocked=set();wins=0;alt_wins=0
    header=["# 游戏内御魂计算器填空卡","",
            "进入「御魂指定」「高级定制」，逐卡填入表内值，勾选「仅六星」「仅满级」，点「开始计算」。按编号先收藏，统一穿戴后再导出下一版库存。","",
            "六号位截图显示「暴击 暴击伤害」并列，各卡按目标主属性单选。属性限制用界面确认的一位小数。百分比直接填表中的数值。普通两件套按属性入口反验，同类套装一并参与。散件不限制任何套装。"
            "本地同时容纳按原始面板和按一位小数比较的边界；仅一套通过时，排序公式、同分规则均不影响第一名。伤害输出等复合指标的内部公式"+NEEDS+"。","",
            "第一组为可同时穿戴的全账号方案。备选区各队独立使用；不勾选第一组，以免排掉队伍需要借用的御魂。",""]
    if preferred:
        enma=next(h for h in order if h.species=="阎魔")
        original=inv.worn[enma.key]
        borrowed=list(original)
        moon=next(h for h in order if h.species=="神无月")
        borrowed[1:3]=inv.worn[moon.key][1:3]
        first=display_panel(inv.bases[enma.key],borrowed,inv.bonuses)
        final=display_panel(inv.bases[enma.key],primary[enma.key],inv.bonuses)
        header+=["神无月先收藏六件闲置轮入道方案。阎魔保留四号位火之车（效果命中 55%），接过神无月原二、三号位，"
                 f"仅换这两件为 {first[3]:.3f} 速。主卡为 {final[3]:.3f} 速、效果命中 {final[6]:.2f}%。请按卡片的调入栏取件。",""]
    with RangeJoin() as engine:
        def get(h,kit):
            key=kit_key(h.key,kit)
            if key not in checks:
                t=perf_counter()
                entry=hashlib.sha256(repr(key).encode()).hexdigest()
                prior=archive["proofs"].get(entry)
                if prior is None:
                    prior=verify(inv,h,kit,engine)
                    archive["proofs"][entry]=prior
                    atomic_text(audit_file,json.dumps(archive,ensure_ascii=False))
                checks[key]={**prior,"matches":[tuple(tuple(pair) for pair in outfit) for outfit in prior["matches"]]}
                print(f"{len(checks)} {h.species} 筛出 {checks[key]['found']}，{perf_counter()-t:.1f}s",flush=True)
            return checks[key]
        for i,h in enumerate(order,1):
            kit=primary[h.key];ok=get(h,kit);tag=f"#{i:02d}";index[kit_key(h.key,kit)]=tag
            rows,verified=render(tag,h,kit,ok,inv.bonuses,blocked,
                                 "留空" if i==1 else "#01" if i==2 else f"#01 至 #{i-1:02d}",inv.owners)
            main_cards+=rows
            wins+=int(verified);blocked.update(g.identity for g in kit)
        refs=[]
        for code,seats in alts.items():
            tags=[]
            for hero,kit in seats:
                h=roster[hero];key=kit_key(hero,kit)
                if key not in index:
                    tag=f"B{1+sum(v.startswith('B') for v in index.values()):02d}"
                    index[key]=tag
                    rows,verified=render(tag,h,kit,get(h,kit),inv.bonuses,set(),"独立备选，留空",inv.owners)
                    other_cards+=rows;alt_wins+=int(verified)
                tags.append(index[key])
            refs.append(f"| {code} | "+ "、".join(tags)+" |")
    result=[*header,f"账号 {len(inv.items):,} 件，其中六星满级 {sum(g.level==15 and g.stars==6 for g in inv.items):,} 件。主序列唯一第一 **{wins}/{len(order)}**。","",
            "## 全账号收藏顺序","",*main_cards,"## 模拟方案索引","",
            "复用主卡时沿用其属性、套装与范围，独立备选的「排除已收藏的方案的御魂」留空。","",
            "| 阵容方案 | 五张配装卡 |","|---|---|",*refs,"","## 其余配装卡","","各卡从全库独立反验。","",*other_cards]
    atomic_text(audit_file,json.dumps(archive,ensure_ascii=False))
    atomic_text(folder/"INGAME-CALCULATOR.md","\n".join(result))
    return dict(instances=len(order),first=wins,distinct=len(checks),plans=len(alts),extra_first=alt_wins)


def main():
    parser=argparse.ArgumentParser(description="将现装和优化方案反验后导出游戏计算器参数卡")
    parser.add_argument("--inventory",type=Path,default=PRIVATE_DB)
    parser.add_argument("--catalog",type=Path,default=PUBLIC_DB)
    parser.add_argument("--folder",type=Path,default=ROOT/"results/soul-optimizer")
    parser.add_argument("--moon-plan",help="神无月的库存优化方案编号，沿用上次反验设置")
    parser.add_argument("--enma-speed",type=float,help="阎魔保留命中时的目标速度下限")
    args=parser.parse_args()
    if not args.inventory.is_file() or not args.catalog.is_file():
        parser.exit(2,"需要本地个人库存和公开游戏目录才能导出配装卡。\n")
    if args.enma_speed is not None and args.enma_speed<=0:parser.error("速度下限须为正数")
    print(export(args.inventory,args.catalog,args.folder,moon_plan=args.moon_plan,enma_speed=args.enma_speed))

if __name__=="__main__":main()
