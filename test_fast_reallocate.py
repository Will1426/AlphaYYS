from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
import unittest
import os
from unittest.mock import patch

from draft_advisor import Advisor, Draft, Suggestion
from draft_benchmarks import Benchmarks, digest
from fast_reallocate import active_roster, fast_reallocate
from inventory_plans import audit_instances
from ladder_recall import eligible_instances
from loadout_settings import OVERRIDES, save_override, validate
from strategy_local import PLAN, document, save_json, snapshot_rows
from strategy_workflow import GEAR_FOLDER, INVENTORY


class RefreshTests(unittest.TestCase):
    def test_control_build_frees_crit_but_pure_damage_still_requires_it(self):
        from optimizer_crit import crit_rule
        from stripped_optimizer import specifications
        for species in ("封阳君","彼岸花"):
            self.assertTrue(crit_rule(species).meets(.22))
            self.assertNotIn(4,specifications(species,2,0)[3])
            self.assertFalse(crit_rule(species,"damage").meets(.99))
        self.assertFalse(crit_rule("雪御前").meets(.99))

    def test_roster_keeps_opening_intact_prioritizes_skills_and_reenables_from_seed(self):
        names=["鬼王酒吞童子","禅心云外镜","神无月","封阳君","神启荒","伊邪那美","伊邪那美","晴思日和坊","因幡辉夜姬","阎魔"]
        keys=[f"hero-{i}" for i in range(len(names))]
        audit={k:dict(species=n,levels=(5,5,5),caps=(5,5,5)) for k,n in zip(keys,names)}
        audit[keys[5]]["levels"]=(1,5,5)
        audit[keys[7]]["levels"]=(1,1,1)
        seed=dict(order=keys,main=keys[:5],names=dict(zip(keys,names)),
                  scenarios=[dict(id="sample",ban="神无月",enemy=[],scores={k:1. for k in keys})])
        main,order,groups,excluded=active_roster(seed,audit,{})
        self.assertEqual(main,order[:5])
        self.assertEqual(order[5],keys[-1])
        self.assertLess(order.index(keys[6]),order.index(keys[5]))
        self.assertIn("待培养",excluded[keys[7]])
        self.assertNotIn(keys[7],groups[0]["scores"])
        changed=active_roster(seed,audit,{"神无月":{"enabled":False}})
        self.assertEqual(changed[0][2],keys[8])
        self.assertEqual(active_roster(seed,audit,{})[0],main)

    def test_worn_snapshot_fast_workflow_reserves_kept_and_proves_each_new_card(self):
        from import_inventory import import_file
        from optimizer_inventory import load_inventory
        from stripped_optimizer import allocate
        from test_strategy_app import synthetic_account
        names=("妖琴师","千姬","祸津神","禅心云外镜","食灵","白藏主")
        with TemporaryDirectory() as temp, patch("test_strategy_app.OWN",names):
            root=Path(temp)
            raw,catalog=synthetic_account(root)
            import_file(raw,root/INVENTORY,catalog)
            account,stamp,_=snapshot_rows(root/INVENTORY)[0]
            inv=load_inventory(root/INVENTORY,catalog,account,registered_only=True)
            audit,_=audit_instances(root/INVENTORY,catalog,account)
            ids={r["species"]:k for k,r in audit.items()}
            order=[ids[n] for n in names]
            kits,pool=allocate(inv,audit,[],2,only=set(order),equip_order=order,unique_first=True)
            outfits=[dict(hero=k,species=w.species,panel=asdict(w.panel),soul=w.soul,
                          pieces=[g.key for g in kits[k][0]]) for k,w in pool.items()]
            group=dict(id="team-0",enemy=["三尾狐","阎魔","铁鼠","神启荒","千姬"],ban=None,scores=dict.fromkeys(order,1))
            plan=dict(account=account,snapshot=stamp,main=order[:5],flex=order[5:],outfits=outfits,
                      commander="神乐",version=3,recall=dict(loadouts=digest(outfits),scenarios=[group]))
            output=root/GEAR_FOLDER
            save_json(output/PLAN,plan)
            save_json(output/"INGAME-PROOFS.json",dict(account=account,snapshot=stamp,cards=[dict(hero=k) for k in order],opponents=[]))
            save_override(root,names[0],dict(set="招财猫",min_speed=150.0))
            before=(root/INVENTORY).read_bytes()
            start=perf_counter()
            with patch("ladder_optimizer.benchmarks",side_effect=AssertionError("full screen")), \
                 patch("draft_policy_cache.warm_policy_cache",side_effect=AssertionError("all contexts")), \
                 patch("recording_ingest.scan_recordings",side_effect=AssertionError("OCR")):
                result=fast_reallocate(root=root,workers=1,log=lambda _:None)
            self.assertLess(perf_counter()-start,60)
            self.assertEqual((root/INVENTORY).read_bytes(),before)
            self.assertTrue(result["ban_top3"])
            proof=document(output/"INGAME-PROOFS.json")
            self.assertEqual(proof["baseline"],"equipped")
            held={k for r in proof["comparison"] if r["keep"] for k in r["keys"]}
            self.assertTrue(any(r["same"] and r["keep"] for r in proof["comparison"]))
            self.assertTrue(any(r["displaced"] and not r["keep"] for r in proof["comparison"]))
            for i,c in enumerate(proof["cards"],1):
                self.assertFalse(held.intersection(c["pieces"]))
                held.update(c["pieces"])
                self.assertEqual((c["number"],c["pre_ties"],c["at_best_after_limits"]),(i,1,1))
                self.assertNotIn(c["metric"],c["limits"])
            md=(output/"INGAME-CALCULATOR.md").read_text("utf8")
            self.assertIn("第一步请先在游戏内一键卸载",md)
            self.assertIn("已在身上保持不动",md)
            unchanged=(output/PLAN).read_bytes()
            save_override(root,names[0],dict(min_speed=999))
            with self.assertRaisesRegex(ValueError,names[0]):
                fast_reallocate(root=root,workers=1,log=lambda _:None)
            self.assertEqual((output/PLAN).read_bytes(),unchanged)

    def test_deep_ladder_path_reads_worn_slots_and_uses_durable_checkpoints(self):
        from import_inventory import import_file
        from stripped_optimizer import run
        from test_strategy_app import synthetic_account
        names=("妖琴师","千姬","祸津神","禅心云外镜","食灵","白藏主")
        with TemporaryDirectory() as td, patch("test_strategy_app.OWN",names):
            root=Path(td)
            raw,catalog=synthetic_account(root)
            import_file(raw,root/INVENTORY,catalog)
            opponents=root/"data/meta_opponents.json"
            defs=document(opponents)["opponents"][:1]
            defs[0]["id"]="dragon-masakado"
            save_json(opponents,{"opponents":defs})
            checkpoint=root/"private/checkpoints"
            preview=root/"stage"
            result=SimpleNamespace(score=.6,outcome="win",turns=14)
            with patch("ladder_optimizer.play_match",return_value=result),patch("ladder_cache.warm_ladder") as warm:
                run(root/INVENTORY,catalog,opponents,preview,workers=1,screen=1,rollouts=1,checkpoint=checkpoint)
            proof=document(preview/"INGAME-PROOFS.json")
            self.assertEqual(proof["baseline"],"equipped")
            self.assertTrue(any(row["keep"] for row in proof["comparison"]))
            self.assertTrue(list((checkpoint/"matchups").glob("*.json")))
            self.assertEqual(warm.call_args.kwargs["checkpoint_book"],checkpoint/"benchmarks.json")
            text=(preview/"INGAME-CALCULATOR.md").read_text("utf8")
            self.assertIn("已在身上保持不动",text)
            self.assertNotIn("请先卸下账号所有已装备御魂",text)
            held={r["key"] for r in proof["comparison"] if r["keep"]}
            first=[c["hero"] for c in proof["cards"] if c["hero"] in proof["main"]]
            self.assertEqual(first,[k for k in proof["main"] if k not in held])

    def test_reserved_speed_kit_is_still_in_the_first_cards_calculator_search(self):
        from optimizer_inventory import Intrinsic, Item
        from stripped_optimizer import allocate
        from stripped_report import sequential
        from match_loadouts import Worn
        from soul_inference import Panel
        base=Intrinsic((1000,100,100),(1000,100,100,115,.1,1.5,0,0))
        slots=("attack_flat","speed","defense_flat","hp_rate","hp_flat","defense_rate")
        items=[]
        for i,main in enumerate(slots,1):
            lines=(("main",main,"fraction" if "rate" in main else "points","0"),)
            items.append(Item("fixture",f"def-{i}","轮入道",i,15,6,None,
                              lines+(("sub","defense_flat","points","12"),("sub","speed","points","2"))))
            if i == 4:
                lines = (("main","effect_hit","fraction",".55"),)
            items.append(Item("fixture",f"fast-{i}",f"散件{i}",i,15,6,None,
                              lines+(("sub","speed","points","18"),)))
        inv=SimpleNamespace(items=items,bonuses={"轮入道":("attack_rate",.15)},
                            bases={n:base for n in ("神无月","阎魔")},
                            pool=[Worn(n,n,"散件",Panel(*base.naked)) for n in ("神无月","阎魔")])
        order=["神无月","阎魔"]
        kits,pool=allocate(inv,{n:{"levels":(5,5,5)} for n in order},[],2,equip_order=order,unique_first=True)
        cards=sequential(inv,kits,pool,[],set(),order,strict=True,ordered=True)
        self.assertEqual([(r["available"],r["pre_ties"]) for r in cards],[(12,1),(6,1)])
        self.assertEqual(pool["阎魔"].panel.speed,115+6*18)
        self.assertEqual(pool["阎魔"].soul,"散件")
        self.assertEqual({g.key for g in kits["神无月"][0]},{f"def-{i}" for i in range(1,7)})

    def test_override_validation_and_persistence(self):
        with TemporaryDirectory() as td:
            root=Path(td)
            save_override(root,"封阳君",dict(min_speed=241.5,set="魅妖"))
            save_override(root,"阎魔",dict(set="散件"))
            save_override(root,"封阳君",dict(enabled=False))
            self.assertEqual(document(root/OVERRIDES),{"封阳君":{"enabled":False},"阎魔":{"set":"散件"}})
            for row in ({"set":"示例错误套装"},{"min_speed":float("nan")},{"enabled":"true"}):
                with self.assertRaises(ValueError):validate({"阎魔":row})
            save_override(root,"封阳君",{})
            self.assertNotIn("封阳君",document(root/OVERRIDES))

    @unittest.skipUnless(os.name=="nt","Windows Tk")
    def test_native_editor_saves_speed_and_set_and_shared_task_mutex(self):
        import tkinter as tk
        from tkinter import ttk
        from strategy_app import StrategyApp
        with TemporaryDirectory() as td:
            root=Path(td)
            window=tk.Tk()
            app=StrategyApp(window,root)
            try:
                app.state["candidates"]=["封阳君"]
                dialog=app.tune()
                window.update_idletasks()
                entry=next(w for w in dialog.winfo_children() if w.winfo_class()=="TEntry")
                entry.insert(0,"241.5")
                sets=next(w for w in dialog.winfo_children() if isinstance(w,ttk.Combobox) and "散件" in w["values"])
                sets.set("魅妖")
                next(w for w in dialog.winfo_children() if isinstance(w,tk.Button)).invoke()
                self.assertEqual(document(root/OVERRIDES)["封阳君"],{"set":"魅妖","min_speed":241.5})
                app.busy(True)
                self.assertTrue(all(app.buttons[k]["state"]=="disabled" for k in ("fast","quick","full","tune")))
                self.assertEqual(app.buttons["coach"]["state"],"normal")
            finally:
                app.close()

    def test_orb_substitute_is_present_in_live_and_offline_draft_options(self):
        from match_loadouts import Worn
        from soul_inference import Panel
        base=("鬼王酒吞童子","禅心云外镜","神无月")
        names=(*base,"封阳君","神启荒","因幡辉夜姬","流光追月神","不知火")
        p=Panel(12000,2500,450,220,.5,1.5)
        roster=tuple(Worn(str(i),n,"火灵" if n=="不知火" else "招财猫",p) for i,n in enumerate(names))
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=Advisor(roster,base=base,private=root/"no.sqlite",catalog=root/"catalog",
                      table=root/"book",memory=root/"memory")
            d=Draft(ally=(*base[:2],None,None,None),mode="ban",bans=(None,"神无月"))
            for live in (True,False):
                choices={w.species for w,*_ in a.lineups(d,live=live)}
                self.assertEqual(choices,{"流光追月神","因幡辉夜姬","不知火"})


class CheckpointTests(unittest.TestCase):
    def test_resume_partial_matchup_without_replaying_completed_baseline_or_stale_engines(self):
        from ladder_optimizer import benchmarks
        from match_loadouts import Worn
        from soul_inference import Panel
        names=("鬼王酒吞童子","禅心云外镜","神无月","封阳君","神启荒","阎魔")
        p=Panel(10000.,1500.,400.,180.,.1,1.5)
        team={n:Worn(n,n,"招财猫",p) for n in names}
        guide=dict(id="fixture",name="样例",commander="神乐",seats=[dict(name=n) for n in names[:5]])
        result=SimpleNamespace(score=.6,outcome="win",turns=63)
        with TemporaryDirectory() as tmp,patch("ladder_optimizer.GuideTeam") as enemy, \
             patch("ladder_optimizer.catalog_panel",return_value=p):
            enemy.return_value.sample.return_value=()
            kw=dict(n=1,seed=27,workers=1,single_bans=False,cache=Path(tmp))
            with patch("ladder_optimizer.play_match",side_effect=[result,InterruptedError()]):
                with self.assertRaises(InterruptedError):benchmarks(team,[guide],"fixture",**kw)
            self.assertEqual(len(list(Path(tmp).glob("*.progress.json"))),1)
            with patch("ladder_optimizer.play_match",return_value=result) as play:
                rows=benchmarks(team,[guide],"fixture",**kw)
                self.assertEqual(play.call_count,1)
                self.assertTrue(all(r["n"]==1 for r in rows[0]["results"].values()))
                play.reset_mock()
                self.assertEqual(benchmarks(team,[guide],"fixture",**kw),rows)
                play.assert_not_called()
                benchmarks(team,[guide],"fixture",**dict(kw,seed=33))
                self.assertGreater(play.call_count,0)
                play.reset_mock()
                with patch("draft_benchmarks.engine_revision",return_value="different simulator"):
                    benchmarks(team,[guide],"fixture",**kw)
                self.assertGreater(play.call_count,0)

    def test_warm_context_is_saved_before_interruption_and_small_sample_is_upgraded(self):
        from draft_policy_cache import warm_policy_cache
        state=Draft(mode="ban")
        card=Suggestion("阎魔","slot","阎魔",.75,"百局复测",100)
        with TemporaryDirectory() as temp:
            path=Path(temp)/"book.json"
            class Fake:
                base=("阎魔",)
                definitions=[]
                experience=SimpleNamespace(ban_counts=lambda side:Counter())
                def __init__(self):self.book=Benchmarks(path)
                def advice_key(self,d,t,w):return str((t,d.bans))
                def cached_advice(self,d,t,w):return tuple(Suggestion(**r) for r in self.book.advice.get(self.advice_key(d,t,w),()))
                def resolve(self,picks):return [SimpleNamespace(key=n) for n in picks]
            a=Fake()
            short=dict(asdict(card),samples=6)
            a.book.advice[a.advice_key(state,"ban",None)]=[short]
            with patch("draft_policy_cache.evaluate_context",side_effect=[((card,),0),InterruptedError()]):
                with self.assertRaises(InterruptedError):warm_policy_cache(a,None,map)
            self.assertEqual(Fake().cached_advice(state,"ban",None),(card,))
            with patch("draft_policy_cache.evaluate_context",return_value=((card,),0)) as evaluation:
                warm_policy_cache(Fake(),None,map)
                self.assertTrue(all(call.args[2]!="ban" for call in evaluation.call_args_list))
