"""Deterministic HUD-to-battle regressions. No recordings or client installation."""
import unittest
from random import Random
from unittest.mock import patch
import numpy as np

import action_evaluator as ae
from combat_sim import Battle
from combat_effects import Status
from coach_state import BattleAdvisor
from coach_vision import RefereeClock
from coach_state_icons import StatusReader
from coach_client_index import compatible_title, portrait_owner
from coach_capsules import Formation, LAYOUTS
from decision_state import _shield
from duel_ranks import RANK_PROFILES
from live_pipeline import LiveTurns
from test_combat_mechanics import fighter
from test_live_reliability import encounter


class RefereeTests(unittest.TestCase):
    def test_clock_ignores_queue_gaps_and_mid_recording_offset(self):
        clock=RefereeClock()
        def read(t,face=None,scene="battle"):
            row={"timestamp":t,"scene":scene,"rail":[{"unit":"裁决鬼王"}]}
            clock.observe(row,face)
            return row
        ref={"action_class":"duel_referee"}
        holder={"unit":"龙珏"}
        self.assertIsNone(read(0,ref)["referee_laps"])
        clock=RefereeClock()
        read(0,scene="draft")
        self.assertEqual(read(1,holder)["referee_laps"],0)
        for t,face in [(1.1,ref),(1.2,ref),(1.6,None),(1.8,ref),(2,holder),(2.5,holder)]:
            self.assertEqual(read(t,face)["referee_laps"],1)
        self.assertEqual(read(3,ref)["referee_laps"],2)
        self.assertIsNone(read(12,holder)["referee_laps"])

    def test_real_snapshot_and_particle_keep_laps_and_statuses(self):
        advisor,draft,row,slots=encounter()
        slots["enemy-1"].update(observed_states=["双封","免控"])
        slots["enemy-2"].update(observed_states=["沉睡"],conflict=True)
        slots["enemy-3"].update(observed_states=["缴械"],registered=False)
        b,inference,_=BattleAdvisor(advisor).snapshot(dict(row,referee_laps=3),draft,slots,"ally-2",{})
        world=ae.sample_battle(b,inference,Random(41),seed=7)
        for game in (b,world):
            f=game._field
            self.assertEqual(f.referee_laps,3)
            self.assertTrue(f.flag("enemy-1","seals_passive"))
            self.assertTrue(f.flag("enemy-1","seals_soul"))
            self.assertTrue(f.immune_to_control("enemy-1"))
            self.assertFalse(f.blocked("enemy-2"))
            self.assertNotIn("缴械",f.states["enemy-3"])

    def test_observed_laps_survive_next_natural_arrival_and_extra_turn(self):
        b=Battle([fighter("a","A"),fighter("b","B")],rank="duel_2400",rank_profiles=RANK_PROFILES)
        b.observe_input_phase("a", {},{},referee_laps=3)
        b.grant_turn("b")
        b.act("普攻","b")
        b.begin_turn()
        self.assertEqual(b._field.referee_laps,3)
        b.act("普攻","a")
        b.begin_turn()
        self.assertEqual(b._field.referee_laps,4)

    def test_multipliers_true_damage_and_no_double_referee(self):
        def pressure(n,true_damage):
            b=Battle([fighter("a","A"),fighter("b","B")],rank="duel_2400",rank_profiles=RANK_PROFILES)
            b.observe_input_phase("a",{}, {},referee_laps=n)
            b._field.put_status("a",Status("增伤","buff",1,damage_factor=1.2),1.)
            b._field.put_status("b",Status("减伤","buff",1,taken_factor=.8),1.)
            policy=ae._TurnPolicy(b,b._units["a"])
            row=dict(multipliers=(1.,),true_damage=true_damage)
            score=dict(policy.damage_features(row,"b","b"))["damage_pressure"]
            if not true_damage:
                t=b.act("普攻","b")
                self.assertAlmostEqual(t.hits[0].hp_loss,100*1.2*.8*(1+.15*n))
            return score
        self.assertAlmostEqual(pressure(3,False)/pressure(0,False),1.45)
        self.assertEqual(pressure(0,True),pressure(3,True))

    def test_timed_immunity_is_limited_to_controls_and_consumes_no_additional_turn(self):
        b=Battle([fighter("a","A"),fighter("b","B")])
        b.observe_input_phase("a",{"a":{"observed_states":["免控","晕眩"]}}, {})
        f=b._field
        self.assertFalse(f.blocked("a"))
        self.assertIsNone(f.application_chance("b","a",Status("晕","control",1),1.))
        self.assertEqual(f.application_chance("b","a",Status("减防","debuff",1),1.),1.)
        b.act("普攻","b")
        self.assertFalse(f.immune_to_control("a"))


class ReadingTests(unittest.TestCase):
    def test_shadow_lane_and_mint_are_not_hp_caps(self):
        f=np.full((480,852,3),200,np.uint8)
        f[100:104,150:213]=(24,35,165)
        f[100:104,170:174]=255
        f[104:106,150:213]=58
        self.assertEqual(_shield(f,150,100,4,67),(None,None))
        f[108,150:188]=128
        self.assertEqual(_shield(f,150,100,4,67)[0],38)
        f[106:111,150:218]=50
        f[107:109,151:157]=(166,187,150)
        self.assertEqual(_shield(f,150,100,4,67)[0],6)

    def test_multiple_flanks_relocate_together(self):
        formation=Formation()
        def bands(_,side):
            return [(x,y+shift if side=="ally" else y-shift//2,1.,170) for x,y in LAYOUTS[0][side]]
        with patch("coach_capsules.capsules",side_effect=bands):
            shift=0
            formation.observe(None)
            formation.observe(None)
            shift=40
            self.assertFalse(formation.observe(None)[1])
            result,ok=formation.observe(None)
            self.assertTrue(ok and formation.relocated)
            self.assertIn(1,result["enemy"])
            self.assertIn(6,result["enemy"])
            self.assertIn(2,result["ally"])

    def test_title_without_reported_owner_cannot_cross_kits(self):
        clock=LiveTurns(4)
        clock.actor="鬼王酒吞童子"
        clock.side="ally"
        clock.publish(8,"test")
        title=dict(kind="skill",active_title=True,side="ally",frames=[8])
        clock.confirm_titles([dict(title,name="飞龙行道")])
        self.assertIsNone(clock.events[-1]["skill"])
        clock.confirm_titles([dict(title,name="天火怒焱",status="high-confidence")])
        self.assertTrue(clock.events[-1]["confirmed"])
        self.assertFalse(compatible_title("龙珏","龙叱","神无月"))

    @patch("coach_client_index.client_index",return_value=({},{"skin-a":"龙珏","skin-b":"神无月"}))
    def test_skin_requires_unique_owner(self,_):
        self.assertEqual(portrait_owner({"skin":"skin-a"}),"龙珏")
        self.assertIsNone(portrait_owner({"skin":"skin-a","model_key":"skin-b"}))
        self.assertIsNone(portrait_owner({"skin":"默认"}))

    @patch("coach_state_icons.atlas",return_value=True)
    @patch("coach_state_icons.locate",return_value={"ally-1":{"status_seal_both","status_other_a","status_serpent_bond","status_other_b"}})
    def test_two_frames_and_unique_recent_caster(self,*_):
        reader=StatusReader()
        def sample(t,history=()):
            row=dict(timestamp=t,turn=3,slots=[
                dict(slot="ally-1",unit="茨木童子",position=(150,250),registered=True),
                dict(slot="ally-2",unit="八岐大蛇",identity=True)])
            reader.observe(None,row,history)
            return row
        self.assertFalse(sample(1)["observed_states"])
        self.assertEqual(sample(1.25)["observed_states"],{"ally-1":["双封"]})
        r=sample(1.50,[dict(side="ally",actor="八岐大蛇",skill="不洁之力",confirmed=True)])
        self.assertEqual(r["slots"][0]["serpent_source"],"ally-2")
        self.assertEqual(sample(1.55)["slots"][0]["serpent_source"],"ally-2")
        self.assertFalse(sample(5)["observed_states"])

    def test_mirror_requires_release_new_mark_and_hp_conversion(self):
        reader=StatusReader()
        reader.last=1.
        marks={("ally-1","龙珏"):{"status_mirror_guard"}}
        slots=[dict(slot="ally-"+str(i),hp=1.,registered=True) for i in range(1,5)]
        row=dict(timestamp=1,turn=4,side="ally",actor="禅心云外镜",panel=True,panel_owner=True,slots=slots)
        reader.confirm_mirror(row,{})
        e=dict(side="ally",turn=4,actor=row["actor"],skill=None)
        row.update(panel=False,timestamp=1.25,actions=[e])
        reader.previous=marks
        reader.confirm_mirror(row,marks)
        self.assertIsNone(e["skill"])
        for s in slots[1:]:
            s["hp"]=.47
        reader.confirm_mirror(row,marks)
        self.assertIsNone(e["skill"])
        slots[0]["hp"]=.29
        reader.confirm_mirror(row,marks)
        self.assertEqual(e["skill"],"万法皆空")
        self.assertTrue(e["confirmed"])

    def test_dream_is_new_observed_effect_not_an_inferred_click(self):
        for preexisting in (False, True):
            r = StatusReader()
            target=dict(slot="ally-2",unit="龙珏",identity=True,registered=True)
            row=dict(turn=5,actor="神无月",side="ally",panel=True,panel_owner=True,
                     actor_slot="ally-1",slots=[dict(slot="ally-1",unit="神无月",identity=True),target])
            if preexisting:
                target.update(dream_source="ally-1",dream_charges=2)
            for stamp in (1.,1.25):
                r.confirm_dream(dict(row,timestamp=stamp))
            cast=dict(turn=5,actor="神无月",side="ally",skill=None)
            row.update(panel=False,actions=[cast])
            target.update(dream_source="ally-1",dream_charges=2)
            r.confirm_dream(dict(row,timestamp=2.))
            self.assertIsNone(cast["skill"])
            r.confirm_dream(dict(row,timestamp=2.25))
            if preexisting:
                self.assertIsNone(cast["skill"])
            else:
                self.assertEqual(cast["skill"],"美梦赐予")
                self.assertEqual(cast["target"]["unit"],"龙珏")
                self.assertNotIn("command_target",cast)

    def test_partial_gust_needs_a_matching_available_menu(self):
        clock=LiveTurns(4)
        title=dict(name="疾风",title_owner="木之本樱",side="ally")
        menu=dict(panel=True,panel_owner=True,side="ally",actor="神乐",skill_paths={"通灵·疾风":"2"})
        self.assertEqual(clock.resolve_banner(title,3),title)
        clock.remember_panel(2,dict(menu,disabled_buttons=[2]))
        self.assertEqual(clock.resolve_banner(title,3),title)
        clock.remember_panel(2,menu)
        self.assertEqual(clock.resolve_banner(title,3)["name"],"通灵·疾风")
        self.assertEqual(clock.resolve_banner(dict(title,side="enemy"),3)["name"],"疾风")
        self.assertEqual(clock.resolve_banner(title,9),title)

    def test_panel_edge_precedes_new_rail_and_late_title_is_not_second_cast(self):
        clock=LiveTurns(4)
        clock.side="ally"
        clock.remember_panel(5,dict(panel=True,panel_owner=True,side="ally",actor="神启荒"))
        clock.publish(6,"countdown_and_panel_closed")
        self.assertEqual(clock.events[-1]["actor"],"神启荒")
        banner=dict(kind="skill",name="星流霆击",active_title=True,side="ally",frames=[7])
        clock.confirm_titles([banner])
        clock.turn+=1
        clock.publish(11,"localized_title")
        clock.confirm_titles([dict(banner,title_owner="神启荒",status="high-confidence",frames=[11])])
        self.assertEqual(len(clock.events),1)
        self.assertEqual(clock.events[0]["frame"],6)
        self.assertTrue(clock.events[0]["confirmed"])

    def test_icon_actor_without_a_draft_requires_two_unique_matching_slots(self):
        import base64
        from types import SimpleNamespace
        from coach_skills import SkillMenu
        menu=SkillMenu()
        frame=np.full((480,852,3),150,np.uint8)
        frame[318:335,803:837]=30
        rows=[dict(owner="龙珏",name=name,source_image_id=str(i),official_skill_id=i,
                   luma_grid_b64=base64.b64encode(bytes([150])*1024))
              for i,name in enumerate(("龙叱","龙息之力","飞龙行道"),1)]
        menu.art=SimpleNamespace(rows=rows,references=np.eye(3)[:,None,:])
        index={("龙珏",r["name"],str(i),str(i)):0 for i,r in enumerate(rows,1)}
        info={r["name"]:{"slot":i} for i,r in enumerate(rows,1)}
        with patch("coach_client_index.client_index",return_value=(index,{})), \
                patch("coach_skills.menu_reference",return_value=info), \
                patch("coach_skills._vector",side_effect=list(np.eye(3))*3):
            self.assertIsNone(menu._unbound(frame,1.,{}))
            result=menu._unbound(frame,1.25,{})
            self.assertEqual(result[:2],(None,"龙珏"))
            self.assertIsNone(menu._unbound(frame,1.5,{"ally-"+str(k):"其他" for k in (1,2,3,5,6)}))

        # With only one slot left, require a previously established portrait.
        menu.art.references[[0,2]]=0.
        menu.probe=None
        with patch("coach_client_index.client_index",return_value=(index,{})), \
                patch("coach_skills.menu_reference",return_value=info), \
                patch("coach_skills._vector",side_effect=list(np.eye(3))*4):
            self.assertIsNone(menu._unbound(frame,3.,{}))
            self.assertEqual(menu._unbound(frame,3.25,{})[2],{"龙息之力":"2"})
            self.assertIsNone(menu._unbound(255-frame,3.5,{}))
            menu.panel_portraits.clear()
            self.assertIsNone(menu._unbound(frame,3.75,{}))

    def test_date_does_not_certify_rules_outside_reviewed_coverage(self):
        import replay_version
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE revision(sha TEXT, upstream_time TEXT)")
            replay_version.sync_patches(db)
            unknown = replay_version.bind(db,{"effective_utc":None})
            future = replay_version.bind(db,{"effective_utc":"2099-01-01"})
            self.assertTrue(unknown["visual_review_only"])
            self.assertTrue(future["visual_review_only"])
            self.assertIsNone(future["version_interval"])

    def test_depth_cutoff_smooths_only_recent_positions(self):
        b=Battle([fighter("a","A",hp=100000.),fighter("b","B",hp=100000.)],rng=Random(42))
        b.observe_input_phase("a",{},{})
        from policy_weights import DEFAULT_WEIGHTS
        with patch.object(ae,"_position_value",side_effect=[.95,.8,.2,.3,.4]):
            score,_,end=ae._rollout(b,ae.legal_actions(b)[0],"A",16,DEFAULT_WEIGHTS,horizon_average=True)
        self.assertEqual(end,"depth")
        self.assertAlmostEqual(score,.3)

    def test_advisor_keeps_fixed_comparison_budget_but_honors_cancel_and_urgency(self):
        from time import monotonic
        advisor,draft,row,slots=encounter()
        ai=BattleAdvisor(advisor)
        class Checked(Exception):
            pass
        with patch("coach_state.evaluate_actions",side_effect=Checked) as call:
            for limit,fixed in ((None,True),(.8,False),(5.,False)):
                deadline=None if limit is None else monotonic()+limit
                with self.assertRaises(Checked):
                    ai.advise(row,draft,slots,"ally-2",{},deadline=deadline,cancelled=lambda:True)
                opts=call.call_args.kwargs
                self.assertEqual(opts["selection_stop"] is None,fixed)
                self.assertTrue(opts["stop"]())
