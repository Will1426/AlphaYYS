"""Deterministic HUD, action and inference boundaries. No private profiles or videos."""
from collections import deque
from dataclasses import replace
from random import Random
from unittest import TestCase
from unittest.mock import patch

import cv2 as cv
import numpy as np

from action_evaluator import evaluate_actions
from coach_field import FriendlyLife, detail_overlay
from coach_impacts import Opening, classify, crit_digits, flower_bar, simple_multiplier
from coach_reactive import ReactiveGear
from coach_session import Session
from coach_state import BattleAdvisor, ordered_cards
from coach_ui import draft_prefix
from combat_sim import Battle, HitResult, OrbRules
from decision_state import wish_crescents
from match_actions import pre_state
from soul_inference import Panel
from test_combat_mechanics import character, fighter, grant
from test_soul_inference import public_particles, BASE, RULER


class HudTests(TestCase):
    def test_wishes_add_only_after_normal_cells(self):
        frame=np.zeros((480,852,3),np.uint8)
        for i in range(2,7):
            x=round(419+26.1*i)
            cv.circle(frame,(x,441),7,(230,199,50),-1)
        frame[430:451,round(419+26.1*6)-10:round(419+26.1*6)+10]=(15,182,240)
        self.assertEqual(wish_crescents(frame,2),5)
        self.assertEqual(wish_crescents(frame,8),0)
        self.assertEqual(wish_crescents(frame,0),0)
        self.assertIsNone(wish_crescents(frame,None))

    def test_manual_edge_survives_one_explicit_unknown_only(self):
        from live_pipeline import LiveTurns
        from cast_lifecycle import manual_edges
        turns=LiveTurns(4)
        turns.manual_lock=True
        turns.last_panel=(2,"禅心云外镜",{"万法皆空"})
        rows=[dict(frame=i,panel=p,countdown=12 if i==0 else None)
              for i,p in enumerate((True,True,True,False,None,False))]
        self.assertFalse(list(manual_edges(rows,4)))
        self.assertEqual([e[0] for e in manual_edges(turns.release_rows(rows),4)],[3])
        self.assertIsNone(rows[4]["panel"])
        for flag in [dict(panel=True),dict(toggle="自动"),dict(countdown=11),
                     dict(exit_dialog=True),dict(frame=7)]:
            check=[*rows[:4],dict(rows[4],**flag),rows[5]]
            self.assertIs(turns.release_rows(check),check)
        turns.last_panel=None
        self.assertIs(turns.release_rows(rows),rows)

    def test_tooltip_stops_ingest(self):
        frame=np.full((480,852,3),183,np.uint8)
        self.assertFalse(detail_overlay(frame))
        frame[190:380,250:595]=28
        for y in range(197,360,13):
            frame[y:y+6,292:405]=205
        self.assertTrue(detail_overlay(frame))
        Session.ingest(None,dict(detail=True))

    def test_orphaned_capsule_veto_does_not_borrow_centre(self):
        life=FriendlyLife()
        p=(395,399,.96,155)
        life.formation.points={"ally":[p]}
        frame=np.zeros((480,852,3),np.uint8)
        self.assertTrue(life._displaced(frame,"ally",4,(394,332),{}))
        self.assertFalse(life._displaced(frame,"ally",4,(394,332),{3:p}))
        self.assertFalse(life._displaced(frame,"ally",3,(394,264),{}))
        frame[270:275,254:318]=(19,26,51)
        frame[270:275,252:254]=(150,188,222)
        self.assertTrue(life._displaced(frame,"ally",2,(252,271),{}))

    def test_ko_requires_two_portraits_and_survives_tracker_reassignment(self):
        life=FriendlyLife()
        seat=dict(slot="ally-3",unit="神无月",identity=True)
        row=dict(timestamp=1.,slots=[seat],scene="battle")
        with patch("coach_capsules.ko_pair",return_value=("enemy-2","ally-3")), \
                patch("coach_capsules.ko_badges",return_value=()):
            life.banner(None,row,{"x":1})
            self.assertNotIn("life",seat)
            row["timestamp"]=1.25
            life.banner(None,row,{"x":1})
        self.assertEqual(seat["life"],"dead")
        seat.update(life="alive",hp=.4,registered=True,life_proof=None)
        life.respect_announcements(row)
        self.assertIsNone(seat["hp"])
        seat.update(life="alive",life_proof="menu")
        life.respect_announcements(row)
        self.assertEqual(seat["life"],"alive")
        self.assertFalse(life.announced)

    def test_trigger_requires_owner_and_distinct_frames(self):
        art=ReactiveGear()
        slot=dict(slot="enemy-6",unit="灼华桃花妖",identity=True,position=[262,120],registered=True)
        row=dict(slots=[slot],timestamp=1,actor_slot="ally-6")
        with patch.object(art,"match",return_value=("地藏像",.82)):
            art.observe(None,row,None)
            art.observe(None,row,None)
            self.assertNotIn("gear_events",row)
            row["timestamp"]=1.25
            art.observe(None,row,None)
            self.assertEqual(row["gear_events"][0]["slot"],"enemy-6")
            self.assertEqual(pre_state(row)["slots"][0]["equipment"],"地藏像")
            slot.update(equipment=None,unit="神无月")
            row["timestamp"]=1.5
            art.observe(None,row,None)
            self.assertIsNone(slot["equipment"])

    def test_teamwide_white_shield_is_not_an_owner(self):
        art=ReactiveGear()
        seat=dict(slot="enemy-2",unit="千姬",identity=True,registered=True,position=[506,140],shield=.2)
        f=np.full((480,852,3),240,np.uint8)
        for t in (1,1.25,1.5):
            art.observe(f,dict(timestamp=t,slots=[seat]),None)
        self.assertNotIn("equipment",seat)
        banner=dict(unit="千姬",registered=True,slot_id="enemy-2",box=[486,134,525,150],score=.98,name="木魅")
        for t in (2,2.25):
            art.observe(f,dict(timestamp=t,slots=[seat],proc_titles=[banner]),None)
        self.assertEqual(seat["equipment"],"木魅")

    def test_repeated_summon_and_overlapping_sliver(self):
        f=np.zeros((480,852,3),np.uint8)
        f[153:156,482:548]=(17,27,177)
        self.assertIsNone(flower_bar(f))
        f[158:161,470:535]=(26,35,66)
        f[158:161,472:478]=(20,26,165)
        self.assertLess(flower_bar(f),.15)
        state=Opening()
        row=dict(scene="battle",camera="ally_near",timestamp=1,turn=11,
                 slots=[dict(slot="enemy-2",unit="雪御前",identity=True)])
        state.observe(f,row)
        self.assertNotIn("summons",row)
        row["timestamp"]=1.25
        state.observe(f,row)
        self.assertEqual(row["summons"][0]["name"],"龙胆蓝璃")
        self.assertTrue(state.closed)

    def test_score_order_and_real_ties(self):
        cards=[dict(tag="配对",samples=4,score=n) for n in (.75,.90,.75)]
        order=ordered_cards(cards)
        self.assertEqual([x["score"] for x in order],[.9,.75,.75])
        self.assertEqual([draft_prefix(order,i) for i in range(3)],["首选","备选","备选"])
        order[1]["score"]=.899
        self.assertEqual(draft_prefix(order,0),"首选")
        order[1]["score"]=.9
        self.assertEqual(draft_prefix(order,1),"并列最高")
        cards[2].update(tag="固定底盘",score=.5)
        self.assertEqual(draft_prefix(ordered_cards(cards),1),"模拟最高")


    def test_strategy_is_separate_from_highest_estimate(self):
        cards=ordered_cards([dict(tag="策略优先·全为截断估值·保留变阵空间",score=.89,samples=4),
                             dict(tag="提前亮输出",score=1.,samples=4)])
        self.assertEqual([draft_prefix(cards,i) for i in range(2)],["估值最高","翻牌建议"])


class CombatTests(TestCase):
    def test_masakado_sampling_recomputes_initial_stance_but_keeps_explicit_change(self):
        b=Battle([character("平将门"),fighter("敌","B")],rng=Random(3))
        key="平将门"
        def sample(attack):
            u=b._units[key]
            b.replace_loadout(key,hp=u.hp,attack=attack,defense=500,speed=u.speed,
                              crit=u.crit,crit_damage=u.crit_damage,
                              effect_hit=u.effect_hit,effect_resist=u.effect_resist,soul=u.soul)
        sample(3501)
        self.assertEqual(b.stance_of(key),"攻击架势")
        sample(3500)
        self.assertEqual(b.stance_of(key),"防守架势")
        b._field.hp[key] *= .5
        old=b._field.hp[key]
        b._masakado.on_hit(key)
        self.assertGreater(b._field.hp[key],old)
        b._masakado.stance(key,True)
        sample(3000)
        self.assertEqual(b.stance_of(key),"攻击架势")

    def test_zero_copy_segment_skipped_other_segments_preserved(self):
        b=Battle([character("天照"),fighter("友","A",attack=200),fighter("甲","B",hp=5000)],
                 orbs=OrbRules(initial=8),rng=Random(3))
        grant(b,"天照","神圣裁决","甲")
        b.grant_turn("友")
        self.assertEqual(b.begin_turn(),'友')
        kit=b._classic.by_key["天照"]
        hit=HitResult(0,False,0,100,100,"甲")
        with patch.object(kit,"strike") as strike:
            kit.cast(b._units["友"],b._units["友"].skills[0],"甲",[hit,replace(hit,multiplier=1)],0)
            self.assertEqual(strike.call_count,1)
            self.assertEqual(strike.call_args.args[2],.7)

    def test_flower_never_refills_on_rescan_and_rejects_damage_only(self):
        b=Battle([character("百羽凤凰火",speed=200),character("雪御前","B"),
                  fighter("客","B")],orbs=OrbRules(initial=0),rng=Random(11))
        b.observe_input_phase("百羽凤凰火",{},{"A":0})
        self.assertTrue(b._summons.observe_body("雪御前","龙胆蓝璃",.08))
        body=b.summon_for("B")
        maximum=b.max_hp_of(body.key)
        self.assertTrue(b._summons.observe_body("雪御前","龙胆蓝璃",.08))
        self.assertAlmostEqual(b.hp_of(body.key),maximum*.08)
        self.assertEqual(b._summons.received("雪御前"),0)
        report=evaluate_actions(b,total_rollouts=32,max_turns=3,live_targets=set(),seed=1)
        self.assertTrue(report.options)
        self.assertNotIn("雪御前",[x.target_key for x in report.options])
        self.assertTrue(report.skill_comparison)
        self.assertFalse(b._summons.observe_body("客","海原贝戟",.7))

    def test_critical_earth_statue_refreshes_without_stacking(self):
        b=Battle([fighter("打手","A",attack=10,crit=1),fighter("桃","B",soul="地藏像"),
                  fighter("队友","B")],rng=Random(2))
        with patch.object(b._souls,"roll",return_value=True):
            grant(b,"打手","普攻","桃")
            self.assertGreater(b.shield_of("桃"),0)
            old=b.shield_of("队友")
            self.assertGreater(old,0)
            grant(b,"打手","普攻","桃")
            self.assertEqual(b.shield_of("队友"),old)


class InferenceTests(TestCase):
    def test_crit_not_white_and_normalized_kit_only(self):
        f=np.full((50,65,3),230,np.uint8)
        n=dict(box=[0,0,65,50],name="1234",score=.99,localized_to_bar=True)
        self.assertFalse(crit_digits(f,n))
        f[:]=(20,30,170)
        f[8:28,10:45]=(30,192,248)
        self.assertTrue(crit_digits(f,n))
        self.assertEqual(simple_multiplier("百羽凤凰火","唤羽"),1.25)
        self.assertIsNone(simple_multiplier("龙珏","龙叱"))

    def test_stable_crit_single_segment_and_vetoes(self):
        window=deque()
        key="enemy-1"
        for i,hp in enumerate([1.,1.,.8,.8,.8]):
            window.append((i*.25,dict(laps=0,blocked=False,extra=False,roster=set(),orbs={},
                seats={key:dict(unit="三尾狐",hp=hp,shield=0),"ally-2":dict(unit="百羽凤凰火",hp=1.)},
                casts=[(2,"ally","百羽凤凰火","唤羽")] if i==1 else [],
                numbers=[(key,True,"8000")] if i==2 else [])))
        self.assertEqual(classify(window,key,1,.8)[1][1],key)
        window[2][1]["seats"][key]["shield"]=None
        self.assertIsNone(classify(window,key,1,.8)[1])
        window[2][1]["seats"][key]["shield"]=0
        window[1][1]["roster"].add("椒图")
        self.assertIsNone(classify(window,key,1,.8)[1])

    def test_known_opening_without_ruler_updates_in_both_directions(self):
        bank=tuple(p.for_duel(2.42) for p in public_particles(BASE,draws=36,souls=("地藏像",),seed=3))
        for outgoing in (True,False):
            c=BattleAdvisor(None)
            c.bank=lambda *args:bank
            key="enemy-1"
            own=Panel(12500,7000,500,180,1,2.1)
            panel=bank[0].panel
            ratio=(panel.attack*panel.crit_damage*300/(own.bulk*2.42) if outgoing
                   else own.attack*own.crit_damage*300/panel.bulk)
            number=round(ratio*(own.hp*2.42 if outgoing else panel.hp))
            hit=(1,key,"三尾狐","ally-2","百羽凤凰火",outgoing,1.,1.-ratio,1.,None if outgoing else 0,str(number))
            before=c.beliefs({key:"三尾狐"},RULER,{},1).probabilities(key).copy()
            inf=c.beliefs({key:"三尾狐"},RULER,{},1,hp_scale=2.42,opening=((hit,own),))
            self.assertFalse(np.allclose(before,inf.probabilities(key)))
            self.assertEqual(inf.scale(0).mean,1.)
            self.assertEqual(c.opening_checks[0]["stat"],"crit_power" if outgoing else "bulk")
            self.assertEqual(inf.sample_enemy_team(Random(32))[key].soul,"地藏像")
