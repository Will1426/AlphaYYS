import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from coach_dock import dock_rect, overlap
from coach_session import FriendlyInputs, Session
from coach_skills import submenu_paths
from coach_state import BattleAdvisor, GearMemory, accepted_target, highlight, observed_slots, skill_paths
from coach_ui import arena_positions, search
from coach_vision import BanReader
from draft_advisor import Advisor, BASE, Draft, best_template
from match_loadouts import Worn, combatant
from match_tracker import PICK_SEAT
from soul_inference import Panel

P=Panel(15000,3500,550,176,.7,1.7)
FOE=("妖琴师","卑弥呼","因幡辉夜姬","时曜泷夜叉姬","食灵")
TEAM=(*BASE,"封阳君","阎魔")


def advisor():
    pool=tuple(Worn(f"instance-{i}",n,"散件",P) for i,n in enumerate((*TEAM,"阎魔","鬼王酒吞童子","帝释天","神启荒")))
    return Advisor(pool,catalog="absent-public-catalog.sqlite")


class DraftCases(unittest.TestCase):
    def setUp(self):
        self.a=advisor()

    def test_normal_fixed_three_each_step(self):
        for index,name in enumerate(BASE):
            d=Draft((*BASE[:index],*(None,)*(5-index)))
            self.assertEqual(self.a.recommend(d,samples=1,depth=2)[0].species,name)

    def test_bans_from_both_sides_replacement_reserves_next_cards(self):
        d=Draft(bans=(BASE[0],"封阳君"),ban_seen=True)
        rec=self.a.recommend(d,samples=2,depth=2)
        self.assertEqual(len(rec),3)
        self.assertTrue(all(r.species not in {*BASE,"封阳君"} for r in rec))
        self.assertFalse(Draft(mode="ordinary",bans=d.bans).excluded)
        self.assertEqual(Draft(mode="ban",bans=d.bans).excluded,set(d.bans))

    def test_four_five_commander_condition_on_reveals(self):
        a=Draft((*BASE,None,None),FOE)
        ids=best_template(FOE,self.a.templates)
        self.assertEqual([self.a.templates[i][0] for i in ids],["琴茶抢速"])
        self.assertNotEqual(ids,best_template(("荒骷髅","禅心云外镜"),self.a.templates))
        for ally in (a.ally,(*BASE,"阎魔",None),(*BASE,"阎魔","阎魔")):
            cards=self.a.recommend(Draft(ally,FOE),samples=2,depth=3)
            self.assertEqual(len(cards),3)
            self.assertTrue(all(0<=c.score<=1 for c in cards))
        self.assertEqual({c.species for c in cards},{"神乐","晴明","源赖光"})

    def test_same_species_distinct_instances_and_unique_aura(self):
        d=Draft(("instance-0","鬼王酒吞童子",None,None,None))
        worn=self.a.resolve(d.ally)
        self.assertEqual(len({h.key for h in worn}),2)
        self.assertEqual({h.species for h in worn},{"鬼王酒吞童子"})
        self.assertRaises(ValueError,self.a.resolve,("instance-0","instance-0"))
        from combat_sim import Battle
        def field(copies):
            team=tuple(combatant("神无月",P,"ally",f"A{i}") for i in range(copies))
            return Battle((*team,combatant("阎魔",P,"enemy","E")))._field.aura_factor("A0","taken")
        self.assertLess(field(1),1.)
        self.assertAlmostEqual(field(1),field(2))

    def test_same_name_gear_evidence_reserves_exact_match(self):
        candidates=(Worn("one","阎魔","招财猫",P),Worn("two","阎魔","火灵",P))
        a=Advisor(candidates,catalog="absent.sqlite")
        self.assertEqual([w.key for w in a.resolve(("阎魔","阎魔"),{1:"招财猫"})],["two","one"])

    def test_clean_clone_fallback(self):
        with TemporaryDirectory() as t:
            a=Advisor(private=Path(t)/"missing.sqlite",catalog=Path(t)/"public.sqlite")
            self.assertTrue(a.fallback)
            self.assertEqual(a.recommend(Draft(),samples=1,depth=1)[0].species,BASE[0])
            self.assertFalse(list(Path(t).iterdir()))

    def test_ban_label_temporal_confirmation(self):
        r=BanReader()
        r.ingest([("ally","等级60",.99,"阎魔")])
        self.assertFalse(r.seen)
        for _ in range(2):
            r.ingest([("ally","我方禁选",.96,"卑弥呼"),("enemy","敌方禁用",.95,"不知火")])
        self.assertEqual(r.bans,{"ally":"卑弥呼","enemy":"不知火"})
        r.reset()
        self.assertFalse(r.seen)

    def test_initials_and_chinese_search(self):
        self.assertEqual(search(["鬼王酒吞童子","神乐"],"gwjttz"),["鬼王酒吞童子"])
        self.assertEqual(search(["禅心云外镜","云外镜"],"禅镜"),["禅心云外镜"])


class BattleCases(unittest.TestCase):
    def setUp(self):
        self.a=advisor()
        self.d=Draft(TEAM,FOE)
        self.row=dict(match_id=1,turn=1,orbs={"ally":5},orb_progress=3,rail=[],slots=[])
        self.slots=observed_slots(self.row,self.d,self.a)
        for k in ("ally-4","enemy-4"):
            self.slots[k]["unit"]="神乐"
        self.ai=BattleAdvisor(self.a)

    def test_paths_passive_and_actual_child_geometry(self):
        u=combatant("封阳君",P,"ally","ally-1")
        observed=submenu_paths(2,[(760,"望月星河"),(704,"龙韬豹略")])
        paths,n,_=skill_paths(u,{"封阳君":observed})
        self.assertEqual((paths["龙韬豹略"],paths["望月星河"],n),("2-1","2-2",3))
        self.assertEqual(submenu_paths(3,[(724,"甲"),(765,"乙")])["甲"],"3-1")
        self.assertFalse(submenu_paths(2,[(720,None),(760,"孤立读数")]))
        raw,_,_=skill_paths(u)
        self.assertEqual(raw["望月星河·艳阳"],"3")
        self.assertIn(2,skill_paths(combatant("阎魔",P,"ally","A"))[2])
        paths,n,locked=skill_paths(combatant("神乐",P,"ally","AC"))
        self.assertEqual((n,paths["通灵·冥蝶"],locked),(4,"3",[4]))

    def test_high_confidence_selection_distinct_from_scope(self):
        key="enemy-2"
        seat=self.slots[key]
        seat.update(registered=True,hp=.55)
        mixed={"target_key":key,"effect_scope":"all_enemies"}
        self.assertEqual(highlight(mixed,self.slots)["name"],FOE[0])
        seat["registered"]=False
        self.assertEqual(highlight(mixed,self.slots)["target"],key)
        self.assertIsNone(highlight(mixed,self.slots)["warning"])
        self.assertIsNone(highlight(mixed,self.slots)["area"])
        seat.update(registered=True,conflict=True)
        self.assertFalse(accepted_target(seat))
        for scope,area in (("all_allies","ally"),("all_enemies","enemy"),("field","field")):
            self.assertEqual(highlight(dict(target_key=None,effect_scope=scope),{})["area"],area)
        self.slots["ally-3"].update(registered=True)
        self.assertEqual(highlight({"target_key":"ally-3","effect_scope":"self"},self.slots)["name"],BASE[1])

    def test_four_phase_hydration_does_not_retrigger_pre_turn(self):
        self.slots["ally-2"].update(hp=.40,shield=.12,registered=True)
        self.slots["enemy-1"]["life"]="dead"
        self.row["rail"]=[{"side":"enemy","unit":FOE[0],"y":.66}]
        b,_,_=self.ai.snapshot(self.row,self.d,self.slots,"ally-2",{"enemy-3":("火灵",True)})
        self.assertEqual(b.begin_turn(),"ally-2")
        self.assertEqual(b.orbs_for("ally"),5)
        self.assertEqual(b._orbs["ally"].progress,3)
        self.assertAlmostEqual(b.hp_of("ally-2")/b.max_hp_of("ally-2"),.4)
        self.assertAlmostEqual(b.shield_of("ally-2")/b.max_hp_of("ally-2"),.12)
        self.assertNotIn("enemy-1",b._gauges)
        self.assertAlmostEqual(float(b.gauge_of("enemy-2")),.8)

    def test_live_equipment_debounce_and_seal_keep_posterior(self):
        g=GearMemory()
        key="enemy-2"
        self.assertTrue(g.update(key,"青女房"))
        names={key:"帝释天"}
        inf=self.ai.beliefs(names,P,g.values,1)
        first=inf.top_souls(key)
        self.assertFalse(g.update(key,"青女房"))
        self.assertIs(self.ai.beliefs(names,P,g.values,1),inf)
        self.assertTrue(g.update(key,"无生效套装"))
        sealed=self.ai.beliefs(names,P,g.values,1)
        self.assertTrue(sealed.observed_seals[key])
        self.assertEqual(sealed.top_souls(key),first)
        self.assertTrue(g.update(key,"散件"))
        self.assertFalse(g.update(key,"散件"))
        self.assertFalse(g.update("ally-1","火灵"))
        new=self.ai.beliefs(names,P,g.values,1)
        self.assertEqual(new.top_souls(key,k=1)[0][0],"散件")

    def test_evaluator_real_registry_and_belief(self):
        rec=self.ai.advise(self.row,self.d,self.slots,"ally-1",{})
        self.assertEqual(rec["unit"],"封阳君")
        self.assertEqual(len({s["skill"] for s in rec["choices"]}),1)
        self.assertEqual(len({s["target_key"] for s in rec["choices"]}),len(rec["choices"]))
        self.assertTrue(all(s["path"] and math.isfinite(s["score"]) for s in rec["choices"]))

    def test_new_turn_only_and_reject_stale_result(self):
        ready,release=Event(),Event()
        class Slow:
            def advise(self,*args):
                ready.set();release.wait(2);return dict(choices=[],actor="ally-3")
        s=Session(self.a,simulate=Slow())
        try:
            row=dict(scene="battle",match_id=1,side="ally",turn=1,actor=BASE[1],actor_slot="ally-3",
                     timestamp=1,phase="waiting",panel=True,slots=[],picks={"ally":{2:BASE[1]}})
            s.ingest(dict(row,phase="pre_turn",panel=False))
            self.assertEqual(s.requests,0)
            s.ingest(row);self.assertTrue(ready.wait(1))
            for _ in range(3):s.ingest(row)
            s.ingest(dict(row,turn=2,side="enemy",actor=None,panel=False))
            release.set()
            self.assertEqual(s.requests,1)
            self.assertIsNone(s.view()["mark"].get("target"))
            self.assertFalse(s.view()["result"])
        finally:
            release.set();s.close()

    def test_recent_vitals_do_not_certify_an_occluded_target(self):
        s=Session(self.a)
        try:
            base=dict(scene="battle",match_id=1,turn=1,side="enemy",phase="waiting",picks={"enemy":{1:FOE[0]}})
            key="enemy-2"
            s.ingest(dict(base,timestamp=1.,slots=[dict(slot=key,unit=FOE[0],hp=.4,shield=.15,registered=True)]))
            s.ingest(dict(base,timestamp=1.5,slots=[]))
            seat=s.view()["slots"][key]
            self.assertEqual((seat["last_hp"],seat["last_shield"]),(.4,.15))
            self.assertFalse(accepted_target(seat))
            s.ingest(dict(base,timestamp=8.,slots=[]))
            self.assertNotIn("last_hp",s.view()["slots"][key])
        finally:
            s.close()

    def test_timer_and_rail_reacquisition_within_open_panel(self):
        c=FriendlyInputs()
        r=dict(side="ally",actor_slot="ally-3",panel=True,phase="waiting",turn=2,countdown=20,timestamp=8.)
        self.assertEqual(c.key(r),2)
        self.assertEqual(c.key(dict(r,turn=3,countdown=19,timestamp=8.9)),2)
        self.assertEqual(c.key(dict(r,turn=4,countdown=None,timestamp=9.4,side="enemy",actor_slot=None,phase="pre_turn")),2)
        self.assertEqual(c.key(dict(r,turn=4,countdown=18,timestamp=9.7,side="enemy",actor_slot=None)),2)
        self.assertEqual(c.key(dict(r,turn=4,countdown=18,timestamp=9.9)),2)
        c.key(dict(r,turn=4,panel=False,countdown=None,phase="cast_animation",timestamp=10.))
        self.assertEqual(c.key(dict(r,turn=5,countdown=20,timestamp=10.4)),5)


class DockCases(unittest.TestCase):
    primary=dict(rect=(0,0,3840,2160),work=(0,0,3840,2100),scale=1.75)
    left=dict(rect=(-1920,-160,0,920),work=(-1920,-160,0,880),scale=1.)
    def test_physical_negative_origin_and_dpi(self):
        g=(-1600,-90,-510,550)
        self.assertEqual(dock_rect(g,[self.left,self.primary]),(-510,-90,-158,550))
        g=(200,85,1980,1370)
        box=dock_rect(g,[self.primary])
        self.assertEqual(box,(1980,85,2596,1370))
        self.assertFalse(overlap(g,box))
        new=dock_rect((200,85,2250,1170),[self.primary])
        self.assertEqual(new,(2250,85,2866,1170))

    def test_left_bottom_and_nowhere(self):
        m=dict(rect=(0,0,1200,1000),scale=1.)
        self.assertEqual(dock_rect((470,0,1150,630),[m]),(118,0,470,630))
        self.assertEqual(dock_rect((55,0,1150,650),[m]),(55,650,407,1000))
        self.assertIsNone(dock_rect((0,0,1200,1000),[m]))

    def test_camera_reversal_uses_game_floor_and_pick_seat(self):
        a=arena_positions(320,460,"ally_near");e=arena_positions(320,460,"enemy_near")
        self.assertLess(a["ally-1"][0],a["ally-6"][0])
        self.assertGreater(e["ally-1"][0],e["ally-6"][0])
        self.assertGreater(a["ally-4"][1],a["ally-3"][1])
        self.assertEqual(PICK_SEAT,{1:2,2:3,3:5,4:1,5:6})


if __name__=="__main__":
    unittest.main()
