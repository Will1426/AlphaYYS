"""Lookahead is a planning hint. Official advice only uses observed, legal actions."""
from dataclasses import replace
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from action_evaluator import evaluate_actions, legal_actions
from coach_forecast import Lookahead, forecast, next_ally
from coach_state import BattleAdvisor
from coach_vision import _queued_portrait
from match_tracker import signature
from test_live_reliability import encounter


class EnemyLookahead(unittest.TestCase):
    def setUp(self):
        a,self.draft,self.row,self.slots=encounter()
        self.advisor=BattleAdvisor(a)
        self.enemy=dict(self.row,side="enemy",actor="龙珏",actor_slot="enemy-1",panel=False,
                        rail=[dict(side="ally",unit="百羽凤凰火",y=.31),
                              dict(side="ally",unit="鬼王酒吞童子",y=.62)])
        self.cache=Lookahead()

    def project(self,**kw):
        return forecast(self.advisor,dict(self.enemy,**kw),self.draft,self.slots,"ally-2",{},
                        deadline=monotonic()+1,cancelled=lambda:False)

    def test_half_portrait_is_only_a_roster_constrained_hint(self):
        rng=np.random.default_rng(9988)
        first,second=rng.integers(0,256,(2,20,20,3),dtype=np.uint8)
        index=SimpleNamespace(names=np.array(["甲","乙"]),vectors=np.stack([signature(first),signature(second)]))
        picture=np.zeros((40,40,3),np.uint8)
        picture[10:20,10:30]=first[:10]
        p=dict(x=20,y=20,radius=14)
        self.assertEqual(_queued_portrait(picture,p,index,{"甲","乙"}),"甲")
        picture[20:30,10:30]=second[10:]
        self.assertIsNone(_queued_portrait(picture,p,index,{"甲","乙"}))
        self.assertNotIn("unit",p)

    def test_two_distinct_samples_then_once_until_the_next_enemy_turn(self):
        turn=(1,7)
        self.assertIsNone(self.cache.observe(self.enemy,self.slots,turn))
        self.assertIsNone(self.cache.observe(self.enemy,self.slots,turn))
        again=dict(self.enemy,timestamp=1.25)
        self.assertEqual(self.cache.observe(again,self.slots,turn),"ally-2")
        self.assertIsNone(self.cache.observe(dict(again,timestamp=1.5),self.slots,turn))
        self.assertIsNone(next_ally(dict(again,queue_candidate=None),self.slots))
        self.assertIsNone(next_ally(dict(again,panel=True),self.slots))
        self.slots["ally-1"]["unit"]="鬼王酒吞童子"
        self.assertIsNone(next_ally(again,self.slots))

    def test_response_branches_and_displaced_actor(self):
        plan=self.project()
        self.assertEqual({b["skill"] for b in plan["branches"]},{"飞龙行道","龙叱"})
        self.assertTrue(any(b["reply"] for b in plan["branches"]))
        gust=self.project(actor="神乐",actor_slot="enemy-4")
        wind=next(b for b in gust["branches"] if b["skill"]=="通灵·疾风")
        self.assertIsNone(wind["reply"])
        self.cache.plan=gust
        actual=dict(self.row,actions=[dict(turn=1,side="enemy",confirmed=True,skill="通灵·疾风")])
        self.assertEqual(self.cache.consume(actual,self.slots,"ally-2",self.draft),())
        self.assertFalse(self.project(actor=None)["branches"])
        self.assertIsNone(forecast(self.advisor,self.enemy,self.draft,self.slots,"ally-2",{},
                                   deadline=monotonic()+1,cancelled=lambda:True))

    def test_stale_or_changed_board_is_never_used_or_consumed_twice(self):
        plan=self.project(actor=None)
        for delta in (dict(timestamp=21),dict(orbs={"ally":2}),dict(disabled_buttons=[3]),
                      dict(nonstandard=True),dict(soul_seals={"enemy-1":True})):
            self.cache.plan=plan
            self.assertFalse(self.cache.consume(dict(self.row,**delta),self.slots,"ally-2",self.draft))
        for change in (dict(life="dead"),dict(hp=.5),dict(conflict=True),dict(equipment="火灵")):
            self.cache.plan=plan
            seats=dict(self.slots)
            seats["ally-1"]=dict(seats["ally-1"],**change)
            self.assertFalse(self.cache.consume(self.row,seats,"ally-2",self.draft))
        for who,draft in (("ally-6",self.draft),("ally-2",replace(self.draft,commander="晴明"))):
            self.cache.plan=plan
            self.assertFalse(self.cache.consume(self.row,self.slots,who,draft))
        self.cache.plan=plan
        self.assertEqual(self.cache.consume(self.row,self.slots,"ally-2",self.draft),(plan["neutral"],))
        self.assertFalse(self.cache.consume(self.row,self.slots,"ally-2",self.draft))

    def test_confirmed_forecast_reduces_work_but_every_legal_target_is_still_tested(self):
        world,_,_=self.advisor.snapshot(self.row,self.draft,self.slots,"ally-2",{})
        moves=legal_actions(world)
        seen=[]
        def score(trial,action,*args,**kw):
            seen.append(action)
            return (1. if action.skill_name=="天火怒焱" else 0.),(0.,0.,None),"terminal"
        def run(guess):
            with patch("action_evaluator._rollout",side_effect=score):
                return evaluate_actions(world,total_rollouts=512,live_targets=set(self.slots),
                                        forecast_moves=(guess,),forecast_stop=lambda:True)
        hit=run(("天火怒焱","ally-2"))
        self.assertTrue(hit.forecast_confirmed)
        self.assertEqual(set(moves),set(seen))
        self.assertEqual(hit.total_rollouts,len(seen))
        miss=run(("焚天","enemy-1"))
        self.assertFalse(miss.forecast_confirmed)
        self.assertLess(hit.total_rollouts,miss.total_rollouts)
        self.assertEqual(hit.options[0].skill_name,miss.options[0].skill_name)
        self.assertEqual(hit.options[0].win_rate,1.)
