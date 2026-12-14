"""Refresh one snapshot's equipped roster using its existing matchup and Ban recall evidence."""
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from calculator_order import ranked_cards
from draft_benchmarks import digest
from inventory_plans import PLAN_NAME, audit_instances
from ladder_publication import card_document
from ladder_recall import eligible_instances
from loadout_settings import equip_order, validate
from optimizer_crit import POLICY_VERSION
from optimizer_inventory import load_inventory, readonly
from optimizer_report import atomic_text
from strategy_local import document, save_json
from stripped_optimizer import allocate, equipment_baseline
from stripped_report import changes


def seed_from(plan, proof):
    if (not plan or not proof or (plan.get("snapshot"),plan.get("account")) !=
            (proof.get("snapshot"),proof.get("account"))):
        raise ValueError("当前库存缺少同一快照的配装与证明，请先完成一次深度海选")
    if not plan.get("recall",{}).get("scenarios") or plan["recall"]["loadouts"]!=digest(plan["outfits"]):
        raise ValueError("配装与召回索引不匹配，请先完成深度海选")
    if proof.get("fast_source"):
        return proof["fast_source"]
    order=list(dict.fromkeys([*(c["hero"] for c in proof["cards"]),*(r["hero"] for r in plan["outfits"])]))
    return dict(order=order,main=plan["main"],names={r["hero"]:r["species"] for r in plan["outfits"]},
                commander=plan["commander"],scenarios=plan["recall"]["scenarios"],reference=plan["recall"]["loadouts"],
                variant=proof.get("allocation_variant",2))


def active_roster(seed, audit, settings):
    eligible, excluded=eligible_instances(audit)
    active=[k for k in seed["order"] if k in eligible and settings.get(audit[k]["species"],{}).get("enabled",True)]
    for k in eligible:
        if k not in active:
            excluded[k]="配装微调已禁用" if k in seed["order"] else "上轮海选未入选"
    if len(active)<5:
        raise ValueError("本次启用的已海选实例不足五人")
    main=[k if k in active else None for k in seed["main"]]
    for seat, key in enumerate(main):
        if key is not None: continue
        lost=seed["names"][seed["main"][seat]]
        candidates=[k for k in active if k not in main]
        scores=Counter()
        for g in seed["scenarios"]:
            if g["ban"]==lost: scores.update(g["scores"])
        from ladder_profiles import PROFILES
        from ladder_recall import orb_provider
        def replacement(k):
            n=audit[k]["species"]
            return (n==lost, lost=="神无月" and orb_provider(n,settings.get(n,{}).get("set")),
                    scores[k],PROFILES[n].role==PROFILES[lost].role)
        main[seat]=max(candidates,key=replacement)
    main,order,remap=equip_order(active,main,audit)
    scenarios=[dict(g,scores={remap[k]:v for k,v in g["scores"].items() if k in remap}) for g in seed["scenarios"]]
    return main,order,scenarios,excluded


def refresh_gear(inventory,catalog,previous,folder,*,account,stamp,settings,log=print):
    previous, folder=Path(previous),Path(folder)
    plan=document(previous/PLAN_NAME)
    old=document(previous/"INGAME-PROOFS.json")
    if (plan.get("account"),plan.get("snapshot"))!=(account,stamp):
        raise ValueError("快照已改变，请先执行深度海选")
    seed=seed_from(plan,old)
    settings=validate(settings,catalog)
    inv=load_inventory(inventory,catalog,account,registered_only=True)
    audit,others=audit_instances(inventory,catalog,account)
    main,order,scenarios,excluded=active_roster(seed,audit,settings)
    log(f"复用 {len(scenarios)} 个召回场景，为 {len(order)} 个实例分配六件并独立核验穿戴顺序")
    kits,pool=allocate(inv,audit,[],seed["variant"],only=set(order),equip_order=order,
                       unique_first=True,overrides=settings)
    with readonly(inventory) as db:
        worn=equipment_baseline(db,account)
    comparison,held=changes(worn,kits)
    cards=ranked_cards(inv,kits,pool,comparison,held,main)
    ready_at=max((c["number"] for c in cards if c["hero"] in main),default=0)
    outfits=[dict(hero=k,species=w.species,pieces=[g.key for g in kits[k][0]],soul=w.soul,panel=asdict(w.panel))
             for k,w in pool.items()]
    if len({p for r in outfits for p in r["pieces"]})!=6*len(outfits):
        raise ValueError("全队配装存在重复御魂")
    uses=defaultdict(list)
    names={g["id"]:g["name"] for g in old.get("opponents",())}
    for g in scenarios:
        scene=names.get(g["id"],g["id"])+(" · 禁"+g["ban"] if g["ban"] else " · 无 Ban")
        for k in g["scores"]: uses[k].append(scene)
    labels={k:w.label for k,w in pool.items()}
    for k in main: uses[k].insert(0,"常驻首发")
    commander=seed["commander"]
    md=card_document(cards,kits,inv,audit,uses,labels,main,comparison,commander)
    newplan=dict(version=3,crit_policy_version=POLICY_VERSION,snapshot=stamp,account=account,main=main,
                 flex=[k for k in order if k not in main],outfits=outfits,commander=commander,
                 candidate_species=sorted({seed["names"][k] for k in seed["order"]
                                           if k not in excluded or excluded[k]=="配装微调已禁用"}),
                 wear_numbers={c["hero"]:c["number"] for c in cards},
                 recall=dict(loadouts=digest(outfits),reference=seed["reference"],scenarios=scenarios))
    proof=dict(version=3,snapshot=stamp,account=account,baseline="equipped" if worn else "blank",
               comparison=comparison,cards=cards,main=main,main_ready_at=ready_at,unconditional=len(cards),
               eligible=len(audit),excluded=excluded,unregistered=others,opponents=old.get("opponents",[]),
               selected_policy="极速刷新",simulation=[],fast_source=seed)
    report=["# 极速配装报告","","首发　"+" + ".join(labels[k] for k in main)+" + "+commander+"。","",
            f"本次为 {len(pool)} 个实例分配 {6*len(pool)} 件互斥御魂，新增或调整的 {len(cards)} 张卡均按穿戴顺序在剩余未装备池独立验证，清空属性限制时目标六件的本地评分唯一第一。","",
            f"沿用上轮海选的 {len(scenarios)} 个翻牌场景。上轮全矩阵成绩对应当时面板，保存在同目录 DEEP-REPORT.md。本次首发和单 Ban 的轻量复测见报告末尾。","",
            "| 穿戴顺序 | 实例 | 技能 | 速度 | 效果命中 | 暴击 | 召回条件 |","|---:|---|---|---:|---:|---:|---|"]
    numbers={c["hero"]:c["number"] for c in cards}
    for k in sorted(order, key=lambda hero: numbers.get(hero, 0)):
        w=pool[k]
        from calculator_search import display_panel
        raw=display_panel(inv.bases[k],kits[k][0],inv.bonuses)
        skills="/".join(str(v or "?") for v in audit[k]["levels"])
        report.append(f"| {numbers.get(k,'已穿')} | {w.label} | {skills} | {raw[3]:.2f} | {raw[6]:.1f}% | {raw[4]:.1f}% | "+"、".join(uses[k])+" |")
    report+=["","## 待培养与未分配实例","","| 式神 | 技能 | 原因 |","|---|---|---|"]
    for k in sorted(excluded,key=lambda k:audit[k]["species"]):
        r=audit[k];skills="/".join(str(v or "?") for v in r["levels"])
        report.append(f"| {r['species']} | {skills} | {excluded[k]} |")
    for name,n in sorted(others.items()):report.append(f"| {name} ×{n} | — | 尚未注册可执行技能 |")
    folder.mkdir(parents=True,exist_ok=True)
    if not old.get("fast_source"):
        import shutil
        for name,archive in (("REPORT.md","DEEP-REPORT.md"),("INGAME-PROOFS.json","DEEP-PROOFS.json")):
            if (previous/name).is_file(): shutil.copyfile(previous/name,folder/archive)
    save_json(folder/"INGAME-PROOFS.json",proof)
    atomic_text(folder/"INGAME-CALCULATOR.md",md)
    atomic_text(folder/"REPORT.md","\n".join(report)+"\n")
    save_json(folder/PLAN_NAME,newplan)
    log(f"顺序反验通过 {len(cards)}/{len(cards)} 张，灰显冲突 0")
    return newplan


def fast_reallocate(**kwargs):
    from strategy_workflow import run_workflow
    return run_workflow("fast",**kwargs)


if __name__=="__main__":
    from time import perf_counter
    started=perf_counter()
    fast_reallocate()
    print(f"极速刷新完成，用时 {perf_counter()-started:.2f} 秒")
