"""Local sidebar regressions. No capture device, player profile or match archive required."""
from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from action_evaluator import _play, legal_actions
from coach_command_menu import _references, command_menu
from coach_commanders import PRESETS, commander_unit, live_paths
from coach_compute import battle_seconds, draft_seconds
from coach_session import FriendlyInputs, Session
from coach_state import BattleAdvisor, target_label
from coach_ui import Sidebar
from match_sim import _validate_team
from match_tracker import MatchTracker, PICK_SEAT
from test_live_reliability import encounter


class RevealTests(unittest.TestCase):
    def test_previews_never_appear_as_a_ranked_alternative_to_the_fixed_opener(self):
        ui=Sidebar.__new__(Sidebar)
        ui.editor=ui.archive=None
        ui.dock=Mock()
        ui.last_revision=-1
        ui.stage="draft"
        ui.title=Mock()
        ui.master=Mock()
        ui.next=Mock()
        ui.buttons={}
        ui.suggestions=[Mock() for _ in range(3)]
        _,draft,_,_=encounter()
        cards=[dict(species=name,label=name,score=score,samples=7,tag=tag)
               for name,score,tag in (("神无月",.14,"固定底盘"),("龙珏",.57,"配对"))]
        v=dict(stage="draft",match=1,revision=1,draft=draft,public=False,next_pick=3,cards=cards)
        ui.render(dict(v,refining=True))
        self.assertTrue(all("龙珏" not in w.configure.call_args.kwargs["text"] for w in ui.suggestions))
        ui.render(dict(v,revision=2,refining=False))
        self.assertIn("模拟最高 龙珏",ui.next.configure.call_args.kwargs["text"])
        self.assertIn("固定首发 神无月",ui.suggestions[0].configure.call_args.kwargs["text"])

    def test_separate_mirrors_have_separate_slots(self):
        tracker=MatchTracker.__new__(MatchTracker)
        tracker.match_id=0
        tracker.reset_match()
        tracker.roles={"禅心云外镜":"shikigami","神无月":"shikigami"}
        for side in ("ally","enemy"):
            tracker.registered_sides.add(side)
            for i in (2,5):
                key=f"{side}:{PICK_SEAT[i]}"
                tracker.logical_seats[key]=dict(logical_id=key,side=side,slot_id=key,generation=1)
                self.assertTrue(tracker.lock_pick(side,i,"禅心云外镜"))
            self.assertTrue(tracker.lock_pick(side,2,"禅心云外镜"))
            self.assertFalse(tracker.lock_pick(side,2,"神无月"))
            self.assertEqual(tracker._roster(side),["禅心云外镜"]*2)
            for i in (2,5):
                self.assertEqual(tracker.logical_seats[f"{side}:{PICK_SEAT[i]}"]["unit"],"禅心云外镜")

    def test_five_reveals_do_not_restart_a_missing_hand(self):
        a,draft,_,_=encounter()
        s=Session(a,simulate=object())
        try:
            picks=dict(enumerate(draft.ally[:4],1))
            for n in (5,4,None):
                s.ingest(dict(scene="draft",match_id=1,match_stage="draft",revealed_rounds=n,
                              draft_count=n,picks={"ally":picks}))
                v=s.view()
                self.assertEqual(v["next_pick"],6)
                self.assertFalse(v["refining"] or v["cards"])
                self.assertIn("补齐",v["error"])
        finally:
            s.close()

    def test_live_commander_grid_has_six_valid_presets(self):
        a,draft,_,_=encounter()
        entries=list(a.lineups(replace(draft,commander=None),live=True))
        self.assertEqual({e[0] for e in entries},set(PRESETS))
        for n,team,_,_ in entries:
            units=a.allies(team,n,live=True)
            _validate_team(units)
            self.assertEqual(units[-1],commander_unit(n,"ally","AC"))
            self.assertEqual({s.name for s in units[-1].skills if s.castable},set(PRESETS[n]))
        with self.assertRaises(ValueError):
            _validate_team(units[:-1]+(replace(units[-1],species="未登记"),))


class CommandTests(unittest.TestCase):
    def setUp(self):
        a,self.draft,self.row,self.slots=encounter()
        self.key="ally-4"
        self.advice=BattleAdvisor(a,fast=True)

    def snapshot(self,name,**kw):
        self.slots[self.key].update(unit=name)
        paths,count=live_paths(name,{}, {})
        row=dict(self.row,actor_slot=self.key,actor=name,command_count=count,skill_paths=paths)
        row.update(kw)
        battle,_,_=self.advice.snapshot(row,replace(self.draft,commander=name),self.slots,self.key,{})
        return battle,row

    def test_matching_both_icons_and_skipping_locked_skill(self):
        def icon(ref):
            return np.pad(ref,3,mode="edge")
        # Keep the full matching / disabled-button assertions without shipping art.
        rng = np.random.default_rng(321)
        refs = {name: rng.integers(0, 256, (3, 16, 16), dtype=np.uint8) for name in PRESETS}
        self.enterContext(patch("coach_command_menu._references", return_value=refs))
        self.assertEqual(set(refs),set(PRESETS))
        blank=np.zeros((22,22),np.uint8)
        for owner,(basic,second,third) in refs.items():
            panels=[blank,icon(basic),icon(second),icon(third)]
            name,paths,count=command_menu(panels)
            self.assertEqual((name,count),(owner,3))
            self.assertEqual(paths,{n:str(i) for i,n in enumerate(PRESETS[name],1)})
        first,_,gust=refs["神乐"]
        self.assertIsNone(command_menu([blank,icon(first),blank,blank]))
        menu=[blank,icon(first),icon(gust),blank]
        self.assertEqual(command_menu(menu),("神乐",{"伞击":"1","通灵·疾风":"2"},2))
        menu[2]//=3
        self.assertEqual(command_menu(menu),("神乐",{"伞击":"1"},2))

    def test_gust_is_button_two_with_friendly_targets_and_no_orb_reading(self):
        paths={"伞击":"1","通灵·疾风":"2"}
        battle,row=self.snapshot("神乐",orbs={},command_count=2,skill_paths=paths)
        opts=legal_actions(battle)
        self.assertEqual({o.skill_name for o in opts},set(paths))
        self.assertEqual({o.target_key for o in opts if o.skill_name=="通灵·疾风"},
                         {f"ally-{i}" for i in PICK_SEAT.values()})
        def rollout(world,option,*args,**kwargs):
            return (1. if option.skill_name=="通灵·疾风" else 0.),(0.,0.,None),"terminal"
        with patch("action_evaluator._rollout",side_effect=rollout):
            advice=self.advice.advise(row,self.draft,self.slots,self.key,{})
        self.assertEqual(advice["count"],2)
        self.assertEqual(len(advice["choices"]),5)
        for choice in advice["choices"]:
            self.assertEqual(choice["path"],"2")
            self.assertIn("我方",target_label(choice,self.slots))
            self.assertIn("号位·",target_label(choice,self.slots))

    def test_law_notes_and_two_different_enemy_spells(self):
        battle,_=self.snapshot("藤原道长",notes=2)
        opts=legal_actions(battle)
        self.assertNotIn("神鸟惊弦",{o.skill_name for o in opts})
        hit=next(o for o in opts if o.skill_name=="破阵奏曲")
        _play(battle,hit)
        self.assertEqual(battle._kit.counters[self.key,"律音"],3)
        battle,_=self.snapshot("藤原道长")
        control=next(o for o in legal_actions(battle) if o.skill_name=="神鸟惊弦")
        _play(battle,control)
        self.assertEqual(battle._kit.counters[self.key,"律音"],0)
        self.assertIn("缴械",battle._field.states[control.target_key])

    def test_alternate_presets_have_legal_targets(self):
        for owner in PRESETS:
            with self.subTest(owner=owner):
                battle,_=self.snapshot(owner)
                options=legal_actions(battle)
                self.assertEqual({o.skill_name for o in options},set(PRESETS[owner]))
                for o in options:
                    _play(battle.clone(seed=11),o)
                    if o.skill_name=="占卜之印":
                        self.assertTrue(o.target_key.startswith("ally-"))
                    elif o.skill_name in ("星之咒","破阵奏曲","神鸟惊弦"):
                        self.assertTrue(o.target_key.startswith("enemy-"))

    def test_dark_button_is_not_played(self):
        key=self.row["actor_slot"]
        battle,_,_=self.advice.snapshot(dict(self.row,disabled_buttons=[3]),self.draft,self.slots,key,{})
        names={o.skill_name for o in legal_actions(battle)}
        self.assertNotIn("天火怒焱",names)
        self.assertIn("焚天",names)

    def test_orb_discount_does_not_prefer_a_zero_cost_caster_in_a_tie(self):
        key=next(k for k,s in self.slots.items() if k.startswith("ally") and s["unit"]=="神无月")
        def rollout(world,option,*args,**kwargs):
            return (1. if option.skill_name=="美梦赐予" else 0.),(0.,0.,None),"terminal"
        with patch("action_evaluator._rollout",side_effect=rollout):
            result=self.advice.advise(self.row,self.draft,self.slots,key,{})
        first=result["choices"][0]
        self.assertEqual(first["skill"],"美梦赐予")
        self.assertNotIn(first["target_key"],(key,"ally-4"))
        self.assertIn("省火",first["tie_reason"])

    def test_two_raw_turn_ids_one_open_menu_and_paced_budget(self):
        clock=FriendlyInputs()
        row=dict(self.row,actor_slot=self.key,actor="神乐",countdown=20)
        first=clock.key(row)
        self.assertEqual(first,clock.key(dict(row,turn=2,timestamp=1.4,countdown=19)))
        self.assertLess(battle_seconds(row,False),3.)
        self.assertLess(battle_seconds(dict(row,quick_input=True),False),1.5)
        self.assertLess(battle_seconds(dict(row,quick_input=True,short_inputs=2),False),.9)
        self.assertGreater(battle_seconds(self.row,False),4.)

    def test_time_for_finding_the_pick_or_target_includes_recognition_delay(self):
        self.assertEqual(10-draft_seconds(0.),6.)
        self.assertEqual(10-1.25-draft_seconds(1.25),6.)
        self.assertEqual(20-battle_seconds(dict(countdown=20),False),13.5)
        self.assertEqual(20-2-battle_seconds(dict(countdown=18,input_delay=2.),False),13.5)
        self.assertLessEqual(battle_seconds(dict(countdown=12),False),1.)
