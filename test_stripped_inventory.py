from collections import Counter
from dataclasses import astuple, replace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from calculator_prefix import MetricIndex, certify
from calculator_search import display_panel, main_stat
from ingame_calculator import fields_for
from inventory_plans import recommended_pool, skill_check
from match_loadouts import inventory_lineup_pool, snapshot_account
from optimizer_inventory import FIELDS, Intrinsic, Item, load_inventory, readonly
from stripped_report import changes
from test_soul_optimizer import BASE, make_fixture
from contextlib import closing
import sqlite3


def piece(slot,label,name,spd,health=0,owner=None):
    main=("hp_flat","speed","defense_flat","hp_rate","hp_flat","defense_rate")[slot-1]
    return Item("example",f"{label}-{slot}",name,slot,15,6,owner,
                (("main",main,"fraction" if main.endswith("rate") else "points","0"),
                 ("sub","speed","points",str(spd)),("fixed","hp_flat","points",str(health))))


class ExactPrefixTests(unittest.TestCase):
    def test_dynamic_program_matches_enumeration_before_any_ranges(self):
        sets={"甲":("hp_rate",.15),"乙":("hp_rate",.15)}
        pieces=[piece(i,k,k,3+i%2 if k=="首领" else 2,30 if k=="首领" else 2) for i in range(1,7) for k in ("甲","乙","首领")]
        index=MetricIndex(BASE,pieces,sets)
        for four,metric in product((None,"甲"),(0,3)):
            kit,value,witness=index.best(metric,(None,)*3,four,witnesses=True)
            combos=[p for p in product(*(pieces[i:i+3] for i in range(0,18,3)))
                    if not four or sum(g.name==four for g in p)>=4]
            scores=[display_panel(BASE,p,sets)[metric] for p in combos]
            expected=max(scores)
            self.assertAlmostEqual(value,expected)
            self.assertEqual({frozenset(index.items[i].key for i in ids) for ids in witness},
                             {frozenset(g.key for g in p) for p,v in zip(combos,scores) if abs(v-expected)<1.e-7})

    def test_post_filter_unique_but_cut_from_prefilter_is_rejected(self):
        best=tuple(piece(i,"fast","甲",10,100) for i in range(1,7))
        slow=replace(best[1],key="second",lines=(*best[1].lines,("sub","speed","points","-2")))
        ix=MetricIndex(BASE,(*best,slow),{"甲":("hp_rate",.15)})
        self.assertFalse(certify(ix,(best[0],slow,*best[2:]),3,"甲")["verified"])
        self.assertTrue(certify(ix,best,3,"甲")["cutoff_independent"])
        self.assertNotIn("速度",certify(ix,best,3,"甲")["limits"])

    def test_garbage_and_wrong_slot_mains_do_not_win(self):
        kit=tuple(piece(i,"kit","混搭",1) for i in range(1,7))
        bad=replace(kit[1],key="garbage",garbage=True,lines=(*kit[1].lines,("sub","speed","points","100")))
        other=replace(kit[1],key="other",lines=(("main","hp_rate","fraction",".55"),("sub","speed","points","90")))
        ix=MetricIndex(BASE,(*kit,bad,other),{})
        self.assertEqual(ix.best(3,tuple(main_stat(kit[i]) for i in (1,3,5)))[0],kit)
        self.assertNotIn(0,fields_for("神无月","生命"))
        self.assertNotIn(3,fields_for("阎魔","速度"))

    def test_genuine_tie_and_available_range(self):
        kit=tuple(piece(i,"alpha","套",1,20) for i in range(1,7))
        same=replace(kit[3],key="same")
        less=piece(4,"less","套",1,5)
        proof=certify(MetricIndex(BASE,(*kit,same,less),{}),kit,3,None)
        self.assertEqual(proof["pre_ties"],3)
        self.assertFalse(proof["verified"])
        proof=certify(MetricIndex(BASE,(*kit,less),{}),kit,3,None)
        self.assertEqual((proof["pre_ties"],proof["at_best_after_limits"]),(2,1))


class DamageCritTests(unittest.TestCase):
    def test_full_crit_uses_unrounded_panel_and_only_documented_exceptions(self):
        from optimizer_crit import crit_rule
        for name in ("雪御前","神启荒","龙珏","寻香行","葛叶","猫川"):
            self.assertFalse(crit_rule(name).meets(.99999))
            self.assertTrue(crit_rule(name).meets(1.0))
        self.assertTrue(crit_rule("山风").meets(.01))
        self.assertEqual(crit_rule("山风").effective(.01),1.)
        self.assertFalse(crit_rule("不知火").meets(.69999))
        self.assertEqual(crit_rule("不知火").effective(.70),1.)
        self.assertEqual(crit_rule("不知火","attack").minimum,1.)
        self.assertTrue(crit_rule("神无月").meets(.05))
        self.assertTrue(crit_rule("封阳君","control").meets(.15))
        from stripped_optimizer import specifications
        self.assertTrue(set(specifications("雪御前",2,0)[3]) <= {0,2,3,4,5,6,7})
        self.assertFalse(crit_rule("鬼王酒吞童子","attack").meets(.98))

    def test_damage_ranker_only_selects_reachable_full_crit_across_retained_and_new_kits(self):
        from types import SimpleNamespace
        from match_loadouts import Worn
        from stripped_optimizer import allocate
        name="雪御前"
        base=Intrinsic((1000.,100.,100.),(1000.,100.,100.,115.,.1,1.5,0.,0.))
        main=("attack_flat","attack_rate","defense_flat","attack_rate","hp_flat","crit_damage")
        items=[Item("fixture",f"normal-{i}", "破势",i,15,6,None,
                    (("main",m,"fraction" if "rate" in m or m=="crit_damage" else "points","0"),))
               for i,m in enumerate(main,1)]
        max_cd=replace(items[5],lines=(("main","crit_damage","fraction","1.2"),("sub","crit_rate","fraction",".54999")))
        crit=replace(items[5],key="crit-six",lines=(("main","crit_rate","fraction",".55"),("sub","attack_flat","points","48")))
        pieces=[*items[:5],max_cd,crit]
        pieces[4]=replace(pieces[4],lines=(*pieces[4].lines,("sub","crit_rate","fraction",".35")))
        inv=SimpleNamespace(items=pieces,bonuses={"破势":("crit_damage",.2)},bases={"k":base},
                            pool=(Worn("k",name,"散件",base.panel(pieces[:6],{})),))
        old=[dict(number=1,hero_key="k",worn_now=True,pieces=[dict(key=g.key) for g in pieces[:6]])]
        for variant in (0,2):
            chosen,pool=allocate(inv,{"k":{}},old,variant)
            self.assertIn(crit,chosen["k"][0])
            self.assertEqual(pool["k"].panel.crit,1.)
        inv.items=pieces[:6]
        chosen,pool=allocate(inv,{"k":{}},[],2)
        self.assertAlmostEqual(pool["k"].panel.crit,.99999)
        from optimizer_crit import crit_rule
        self.assertFalse(crit_rule(name).meets(pool["k"].panel.crit))

    def test_ui_two_piece_class_counts_same_set_six_and_named_boss_pair(self):
        from calculator_search import target_sets
        bonuses={"甲":("crit_rate",.15),"乙":("crit_rate",.15),"丙":("attack_rate",.15)}
        byslot=[[piece(i,n,n,j+int(i%2==0)*j) for j,n in enumerate(("甲","乙","丙","首领"))] for i in range(1,7)]
        index=MetricIndex(BASE,[g for row in byslot for g in row],bonuses)
        combos=[p for p in product(*byslot) if sum(g.name=="甲" for g in p)>=4]
        for bucket in ("暴击","攻击加成","首领"):
            eligible=[p for p in combos if target_sets(p,bonuses)[2]==bucket]
            goal=max(display_panel(BASE,p,bonuses)[3] for p in eligible)
            kit,actual,witness=index.best(3,(None,)*3,"甲",pair=bucket,witnesses=True)
            self.assertAlmostEqual(actual,goal)
            expected={tuple(g.key for g in p) for p in eligible if abs(display_panel(BASE,p,bonuses)[3]-goal)<1e-7}
            observed={tuple(g.key for g in sorted((index.items[j] for j in ids),key=lambda g:g.slot)) for ids in witness}
            self.assertEqual(observed,expected)
            proof=certify(index,kit,3,"甲",pair=bucket)
            self.assertEqual(proof["pre_ties"],len(observed))
        self.assertIsNone(index.best(3,(None,)*3,"甲",pair="不存在"))

    def test_guaranteed_skills_do_not_reward_gear_crit_twice(self):
        from soul_inference import Panel
        from stripped_optimizer import utility
        low=Panel(10000,3000,500,140,.05,2.3)
        self.assertEqual(utility("山风",low,1),utility("山风",replace(low,crit=1.),1))
        self.assertLess(utility("雪御前",low,1),utility("雪御前",replace(low,crit=1.),1))


class FirstTeamTests(unittest.TestCase):
    def test_starters_and_substitute_take_their_items_before_the_reserve(self):
        from types import SimpleNamespace
        from stripped_report import sequential
        kits={name:(tuple(piece(i,name,name,speed,30) for i in range(1,7)),3) for name,speed in zip("甲乙丙",(10,12,14))}
        all_items=[g for six,_ in kits.values() for g in six]
        subjects={name:SimpleNamespace(species=name,panel=BASE.panel(six,{})) for name,(six,_) in kits.items()}
        inv=SimpleNamespace(items=all_items,bases=dict.fromkeys(kits,BASE),bonuses={n:("hp_rate",.15) for n in kits})
        cards=sequential(inv,kits,subjects,[],set(),{"丙"},{"乙"})
        self.assertEqual([c["hero"] for c in cards],["丙","乙","甲"])
        self.assertEqual([c["available"] for c in cards],[18,12,6])
        self.assertTrue(all(c["cutoff_independent"] for c in cards))

    def test_stripped_account_with_different_species_can_field_a_team(self):
        from match_loadouts import Worn
        from soul_inference import Panel
        from stripped_optimizer import roster_cases
        examples=["阎魔","妖琴师","彼岸花","龙珏","天剑韧心鬼切","阎魔"]
        pool={str(i):Worn(str(i),name,"散件",Panel(10000,3000,450,120)) for i,name in enumerate(examples)}
        lineups=roster_cases([pool])
        self.assertTrue(all(len({h.key for h in row.heroes})==5 for _,row in lineups))
        self.assertEqual({h.key for _,row in lineups for h in row.heroes},set(pool))

    def test_coach_completes_opening_with_all_five_saved_instances(self):
        from draft_advisor import Advisor, Draft
        from match_loadouts import Worn
        from soul_inference import Panel
        species=["鬼王酒吞童子","荒骷髅","神无月","天剑韧心鬼切","不知火","封阳君","神启荒"]
        rows=[Worn(str(i),n,"散件",Panel(10000,3000,450,120),i if i<5 else None) for i,n in enumerate(species)]
        with TemporaryDirectory() as tmp:
            advisor=Advisor(rows,catalog=Path(tmp)/"absent.sqlite",memory=Path(tmp)/"memory.sqlite")
            opening=next(team for choice,team,_,_ in advisor.lineups(Draft()) if choice==rows[0])
            self.assertEqual(opening,tuple(rows[:5]))

    def test_first_team_screen_uses_distinct_complete_full_rebuilds(self):
        from types import SimpleNamespace
        from stripped_optimizer import opening_shortlists
        def row(names):
            return SimpleNamespace(heroes=tuple(SimpleNamespace(key=k,species=k) for k in names))
        candidates=[(0,row("ABCDE")),(1,row("ABCDE")),(2,row("ABCDE")),(1,row("ABCDX")),(1,row("ABCXY"))]
        scores=[{"对手":{"expected_score":v}} for v in (1.,.99,.98,.96,.95)]
        scores[-1]={"对手":{"unavailable":"fixture"}}
        picks=list(opening_shortlists(candidates,scores))
        self.assertEqual(len(picks),2)
        self.assertEqual(picks[0],(1,tuple("ABCDE"),{"X":4}))
        self.assertEqual(picks[1][1],tuple("ABCDX"))


class StrippedSnapshotTests(unittest.TestCase):
    def stripped(self,tmp):
        path,cat=make_fixture(tmp)
        with closing(sqlite3.connect(path)) as db,db:
            db.executescript("""CREATE TABLE inventory_snapshot(account_key,selected_data_sha256);
                INSERT INTO inventory_snapshot VALUES('fixture','snapshot-A');
                ALTER TABLE hero_instance ADD rarity_stars INTEGER DEFAULT 6;
                UPDATE hero_instance SET catalog_name='神乐';
                DELETE FROM equipment;
                UPDATE hero_panel SET flat_add=0,rate_add_fraction=0,total_value=base_value WHERE stat_type='hp';
                ALTER TABLE soul ADD garbage INTEGER DEFAULT 0;""")
            db.execute("UPDATE hero_instance SET catalog_name='阎魔'")
        return path,cat

    def test_empty_equipment_reads_real_account_and_naked_panel(self):
        with TemporaryDirectory() as tmp:
            path,cat=self.stripped(Path(tmp))
            inv=load_inventory(path,cat)
            self.assertEqual(inv.worn["unit"],())
            self.assertEqual(inv.bases["unit"].naked,(1000,100,100,120,.1,1.5,.3,.75))
            self.assertEqual(inv.bases["unit"].base,(1000,100,100))
            with readonly(path) as db:self.assertEqual(snapshot_account(db),"fixture")
            with closing(sqlite3.connect(path)) as db,db:db.execute("UPDATE soul SET garbage=1 WHERE slot=4")
            self.assertEqual(len(load_inventory(path,cat).items),5)

    def test_coach_uses_only_snapshot_bound_nonconflicting_real_pieces(self):
        with TemporaryDirectory() as tmp:
            path,cat=self.stripped(Path(tmp))
            plan=Path(tmp)/"TEAM-LOADOUTS.json"
            row={"hero":"unit","pieces":list(map(str,range(1,7)))}
            payload=dict(account="fixture",snapshot="snapshot-A",outfits=[row],main=["unit"])
            def save():plan.write_text(json.dumps(payload),encoding="utf-8")
            save()
            w,=inventory_lineup_pool(path,catalog=cat,plan=plan)
            self.assertEqual((w.species,w.soul,w.panel.hp),("阎魔","生命套",1363))
            payload["outfits"]*=2;save()
            with self.assertRaises(ValueError):recommended_pool(path,cat,"fixture",plan)
            payload["snapshot"]="newer";save()
            self.assertFalse(recommended_pool(path,cat,"fixture",plan))
            with readonly(path) as db:self.assertEqual(db.execute("SELECT count(*) FROM equipment").fetchone()[0],0)

    def test_game_skill_codes_warnings_and_full_level_projection(self):
        rows=[(1,"一","",json.dumps([dict(level=5,effect="增加一次攻击")])),
              (2,"二","","[]"),(3,"三","",json.dumps([dict(level=5,effect="增强")]))]
        observation=skill_check("123",{"1231":1,"1233":3,"1232":1},rows,"示例")
        self.assertEqual(observation["levels"],[1,1,3])
        self.assertEqual(observation["caps"],[5,1,5])
        self.assertIn("三 3/5",observation["reason"])
        self.assertIn("含机制",observation["reason"])
        self.assertNotIn("二 1/1",observation["reason"])
        from match_loadouts import Worn
        from soul_inference import Panel
        hero=Worn("unit","阎魔","散件",Panel(1000,100,100,100))
        self.assertEqual(hero.unit(1).skills[0].effects[0]["multipliers"],[1.25])

    def test_only_worn_old_cards_reserve_physical_items(self):
        old=lambda i,k,kit: dict(number=i,hero_key=k,species=k,worn_now=i>=2,
                                  pieces=[{"key":g.key} for g in kit])
        first=tuple(piece(i,"loose","甲",1) for i in range(1,7))
        kept=tuple(piece(i,"kept","甲",1) for i in range(1,7))
        release=tuple(piece(i,"release","甲",1) for i in range(1,7))
        replacement=(release[0],*first[1:])
        rows,blocked=changes([old(1,"A",first),old(2,"B",kept),old(3,"C",release)],
                             {"B":(kept,None),"D":(replacement,3)})
        self.assertEqual([r["keep"] for r in rows],[True,False])
        self.assertEqual(blocked,{g.key for g in kept})
        self.assertEqual(rows[1]["displaced"],["D"])
        fresh,blocked=changes([old(2,"B",kept)],{"B":(kept,0)},release_all=True)
        self.assertFalse(fresh[0]["keep"])
        self.assertFalse(blocked)


class TombAndFoxTeamTests(unittest.TestCase):
    def test_tomb_releases_passenger_and_preserves_normal_body_for_revival(self):
        from test_combat_mechanics import character,fighter,grant
        from test_duel_extended import duel
        sky=character("须佐之男","B",attack=10000)
        b=duel(character("葛叶"),fighter("友","A"),sky)
        grant(b,"葛叶","渡灵","友")
        before=b.max_hp_of("葛叶")
        grant(b,"葛叶","归源术","友")
        self.assertIn("友",b._field.untargetable)
        b.act("狐言","须佐之男")
        grant(b,"须佐之男","雷霆式","葛叶")
        self.assertIn("葛叶",b._field.tombs)
        self.assertEqual(b._field.tombs["葛叶"].old_max,before)
        self.assertNotIn("友",b._field.untargetable)
        self.assertIn("友",b._gauges)
        self.assertAlmostEqual(b.hp_of("友"),b.max_hp_of("友")*.1)
        self.assertIn("友",b._field.targets(sky,"all_enemies",None))
