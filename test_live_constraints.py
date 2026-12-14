"""Observed, synthetic live turns: buttons, life, protected targets, and review."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from action_evaluator import legal_actions
from coach_casts import LiveCasts
from coach_field import FriendlyLife, LANES, friendly_bars
from coach_session import FriendlyInputs
from coach_skills import BUTTON_X, unavailable_buttons
from coach_state import BattleAdvisor, highlight, target_label
from live_match_memory import LiveMatchArchive
from live_match_state import MatchPresence
from match_actions import compare_command, shown_command
from match_learner import MatchMemory
from test_classic_duels import arena, character, fighter, grant
from test_live_reliability import encounter


class TimersAndScreen(unittest.TestCase):
    def test_missing_tens_digit_and_multiple_raw_ticks(self):
        clock=FriendlyInputs()
        row=dict(side="ally",panel=True,phase="waiting",actor_slot="ally-6")
        for i,(raw,digit) in enumerate([(12,17),(12,None),(12,7),(12,16),(13,16),(13,16),(14,15),(15,14)]):
            self.assertEqual(clock.key(dict(row,turn=raw,timestamp=i/3,countdown=digit)),12)
        clock.key(dict(row,turn=15,timestamp=3.,panel=False,phase="cast_animation"))
        self.assertEqual(clock.key(dict(row,turn=16,timestamp=3.4,countdown=20)),16)

    def test_one_draft_read_or_a_live_rail_cannot_erase_a_battle(self):
        p=MatchPresence()
        p.observe(0,"battle")
        for t in (.1,.1,.4):
            self.assertFalse(p.admit_draft(t,True))
        self.assertFalse(p.admit_draft(.9,True,arena=True))
        self.assertFalse(p.admit_draft(1.,True))
        self.assertFalse(p.admit_draft(1.3,True))
        self.assertTrue(p.admit_draft(1.6,True))

    def test_dark_buttons_independent_of_portrait(self):
        frame=np.full((480,852,3),180,np.uint8)
        for x in BUTTON_X[-2:]:
            cv.circle(frame,(x,446),27,(23,25,39),-1)
            cv.line(frame,(x-15,462),(x+15,430),(0,0,184),4)
        self.assertEqual(unavailable_buttons(frame),(2,3))
        self.assertEqual(unavailable_buttons(frame,2),(2,))

    def test_lanes_ignore_occlusion_and_confirm_return(self):
        frame=np.zeros((480,852,3),np.uint8)
        for i,(x,_,_) in enumerate(LANES):
            y=[252,227,219,329,225,275][i]
            frame[y-2:y+3,x:x+67]=(27,134,219)
        self.assertIn(6,friendly_bars(frame))
        life=FriendlyLife()
        def sample(n,panel=False):
            slots=[dict(slot=f"ally-{i}") for i in range(1,7)]
            life.update(frame,dict(timestamp=n*.3,camera="ally_near",slots=slots,panel=panel),[])
            return slots[-1].get("life")
        for n in range(5):
            sample(n)
        frame[259:290,650:760]=0
        for n in range(5,29):
            self.assertNotEqual(sample(n,panel=True),"dead")
        for n in range(29,51):
            state=sample(n)
        self.assertEqual(state,"dead")
        frame[273:278,682:749]=(27,134,219)
        self.assertEqual(sample(51),"dead")
        sample(52)
        self.assertEqual(sample(53),"alive")


class LiveLegality(unittest.TestCase):
    def test_hydrated_snow_only_pulls_an_eligible_ally_once(self):
        snow="蝉冰雪女"
        b=arena(character(snow),fighter("甲","A"),fighter("乙","A"),fighter("丙","A"),fighter("敌","B"))
        b.observe_input_phase(snow,{"甲":{"dead":True},"乙":{"dead":True,"revivable":False},
                                     "丙":{"dead":True}},{"A":0})
        self.assertEqual({o.target_key for o in legal_actions(b) if o.skill_name=="息吹"},{"甲","丙"})
        b.act("息吹","甲")
        self.assertEqual([b.hp_of(k) for k in "甲乙丙"],[1000,0,1000])
        self.assertGreater(b._gauges["甲"].position,b._gauges["丙"].position)
        b=arena(character(snow),fighter("甲","A"),fighter("敌","B"))
        b.observe_input_phase(snow,{"甲":{"dead":True},snow:{"spring_spent":True}},{"A":8})
        self.assertNotIn("息吹",[o.skill_name for o in legal_actions(b)])

    def test_blue_selection_marker_confirmed_and_named(self):
        frame=np.zeros((480,852,3),np.uint8)
        cv.circle(frame,(424,268),12,(166,155,68),-1)
        casts=LiveCasts()
        def sample(t):
            slots=[dict(slot="ally-1",life="dead"),dict(slot="ally-3",life="dead",unit="禅心云外镜",identity=True)]
            row=dict(timestamp=t,actor="蝉冰雪女",actor_slot="ally-6",side="ally",camera="ally_near",
                     panel=True,slots=slots,turn=1,actions=[])
            casts.watch(frame,row,[])
            return {s["slot"]:s for s in slots}
        for t in (0.,0.):
            self.assertNotIn("revivable",sample(t)["ally-1"])
        slots=sample(.4)
        self.assertFalse(slots["ally-1"]["revivable"])
        self.assertTrue(slots["ally-3"]["revivable"])
        action=dict(skill="息吹",target_key="ally-3",target_fallen=True)
        self.assertEqual(highlight(action,slots)["target"],"ally-3")
        self.assertIn("拉条",target_label(action,slots))

    def test_no_ghost_orbs_or_blocked_skills(self):
        a,draft,row,seats=encounter()
        adv=BattleAdvisor(a)
        for actor,balance,locked,skills in (("ally-1",0,(),{"龙叱","龙息之力"}),
                                            ("ally-1",8,(2,3),{"龙叱"}),
                                            ("ally-3",0,(),{"水无垠"})):
            battle,_,_=adv.snapshot(dict(row,orbs={"ally":balance},disabled_buttons=locked),
                                    draft,seats,actor,{})
            self.assertEqual({o.skill_name for o in legal_actions(battle)},skills)
        seats["ally-2"]["life"]="dead"
        seats["ally-2"]["hp"]=None
        battle,_,_=adv.snapshot(dict(row,orbs={"ally":8}),draft,seats,"ally-5",{})
        self.assertNotIn("ally-2",[o.target_key for o in legal_actions(battle)])

    def test_serpent_damage_immunity_is_not_a_team_wide_buff(self):
        b=arena(fighter("甲","A"),fighter("蛇","B"),fighter("茨","B"))
        b.observe_input_phase("甲",{"茨":{"serpent_source":"蛇","shield":.12}},{"A":0})
        before=b.shield_of("茨")
        hit=b.act("普攻","茨").hits[0]
        self.assertEqual((hit.damage,b.hp_of("茨"),b.shield_of("茨")),(0.,1000,before))
        grant(b,"茨","普攻","甲")
        self.assertIn("不洁之力",b._field.states["茨"])
        for _ in range(2):
            grant(b,"蛇","普攻","甲")
        self.assertNotIn("不洁之力",b._field.states["茨"])

    def test_no_protection_from_the_roster_alone(self):
        casts=LiveCasts()
        frame=np.zeros((480,852,3),np.uint8)
        def sample(t,skills=()):
            slots=[dict(slot="enemy-1",unit="八岐大蛇"),dict(slot="enemy-2",unit="茨木童子")]
            row=dict(timestamp=t,side="enemy",camera="ally_near",slots=slots,actions=[])
            with patch("coach_casts.banner",side_effect=lambda _,s,bounds:s in skills):
                casts.watch(frame,row,[])
            return slots[1].get("serpent_source")
        self.assertIsNone(sample(0.,["地狱之手"]))
        self.assertIsNone(sample(1.,["不洁之力"]))
        self.assertEqual(sample(5.,["地狱之手"]),"enemy-1")


class DecisionHistory(unittest.TestCase):
    def setUp(self):
        self.rec=shown_command(dict(stage="battle",side="ally",turn=12,
            result=dict(unit="蝉冰雪女",choices=[dict(skill="玉响",path="1",target_key="enemy-2",observed_target="茨木童子")])))
        self.event=dict(turn=15,actor="蝉冰雪女",side="ally",skill="玉响",confirmed=True)

    def test_missing_target_is_not_compliance(self):
        self.assertEqual(compare_command(self.rec,self.event)["comparison"],"unknown")
        def compare(skill,slot):
            event=dict(self.event,skill=skill,command_target={"slot_id":slot},target={"slot_id":"enemy-2"})
            return compare_command(self.rec,event)["comparison"]
        self.assertEqual(compare("玉响","enemy-2"),"same")
        self.assertEqual(compare("玉响","enemy-1"),"changed_target")
        self.assertEqual(compare("息吹","ally-3"),"changed_both")
        self.assertIsNone(compare_command(self.rec,dict(self.event,confirmed=False)))
        self.assertIsNone(compare_command(self.rec,dict(self.event,side="enemy")))

    def test_late_win_and_manual_target_do_not_duplicate_or_rewrite_actions(self):
        with TemporaryDirectory() as tmp:
            memory=MatchMemory(Path(tmp)/"memory.sqlite")
            arc=LiveMatchArchive(memory,source="live:local-review")
            try:
                row=dict(scene="battle",match_id=3,picks={"enemy":["茨木童子"]},panel=True)
                for turn in (12,13,15):
                    arc.observe(dict(row,turn=turn,recommendation=self.rec))
                event=dict(self.event,skill="息吹")
                arc.observe(dict(row,turn=16,panel=False,actions=[event]))
                arc.observe(dict(row,match_reset="battle_exit"))
                self.assertTrue(arc.manual_result("win"))
                record=arc.review()
                self.assertEqual(len(record["decisions"]),1)
                self.assertEqual(record["decisions"][0]["comparison"],"changed_skill")
                self.assertFalse(arc.correct_command("stale",15,"玉响"))
                self.assertTrue(arc.correct_command(record["game"],15,"玉响",{"slot_id":"enemy-1"}))
            finally:
                arc.close()
            [stored]=memory.rows()
            self.assertEqual(stored["result"],"win")
            self.assertEqual(stored["actions"][0]["skill"],"息吹")
            self.assertEqual(stored["decisions"][0]["comparison"],"changed_target")
            self.assertEqual(stored["decisions"][0]["observed"]["actual"]["skill"],"息吹")
            review=memory.recent_review()
            self.assertTrue(review["read_only"])
            self.assertEqual(review["decisions"],stored["decisions"])
