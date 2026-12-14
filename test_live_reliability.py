"""End-to-end regressions for the live coach. Fixtures are public and need no account files."""
from dataclasses import replace
from pathlib import Path
from random import Random
from threading import Event
from time import monotonic
import unittest
from unittest.mock import Mock, patch

from action_evaluator import ActionEstimate, EvaluationReport, _TurnPolicy, evaluate_actions, legal_actions, sample_battle
from coach_compute import battle_seconds, FULL_DRAFT, SHORT_DRAFT
from coach_session import FriendlyInputs, Session
from coach_state import BattleAdvisor, battle_choices, highlight, observed_slots, rail_order, target_label, vital
from coach_ui import Sidebar, battle_estimate, estimate_text
from coach_vision import CoachReads
from combat_effects import Status
from draft_advisor import Advisor, BASE, Draft, Suggestion
from ladder_profiles import PROFILES
from match_loadouts import Worn
from soul_inference import equip
from policy_weights import DEFAULT_WEIGHTS
from test_live_coach import FOE, advisor


ALLY = (*BASE, "龙珏", "百羽凤凰火")
ENEMY = ("封阳君", "禅心云外镜", "天照", "龙珏", "荒骷髅")


def encounter(enemy=ENEMY):
    a = advisor()
    draft = Draft(ALLY, enemy, commander="神乐")
    row = dict(scene="battle", match_id=4, turn=1, timestamp=1., side="ally",
               actor=ALLY[0], actor_slot="ally-2", panel=True, phase="waiting",
               countdown=16, orbs={"ally":8}, camera="ally_near", slots=[],
               picks={side:dict(enumerate(names,1)) for side,names in (("ally",ALLY),("enemy",enemy))})
    slots = observed_slots(row, draft, a)
    for key, seat in slots.items():
        if key.endswith("-4"):
            seat["unit"]="神乐"
        seat.update(registered=True, identity=True, life="alive", hp=1.)
    row["slots"]=list(slots.values())
    return a, draft, row, slots


class LiveEnemies(unittest.TestCase):
    def test_default_ladder_damage_and_control_keep_their_specialty(self):
        ai=BattleAdvisor(Advisor(catalog=Path("absent-public-catalog")))
        for name,profile in PROFILES.items():
            with self.subTest(name=name):
                bank=ai.bank(name)
                self.assertTrue(all(p.panel.hp>=35000 for p in bank))
                if profile.role=="damage" and profile.mains[-1]=="crit_rate":
                    self.assertTrue(all(p.panel.crit==1. and p.panel.crit_damage>=2.20 for p in bank))
                specialty=profile.mains[1]
                if profile.role=="control" and specialty in ("effect_hit","effect_resist"):
                    self.assertTrue(all(getattr(p.panel,specialty)>=1.20 for p in bank))

    def test_localized_damage_reweights_ladder_worlds_and_unknown_shield_is_one_sided(self):
        a,d,row,slots=encounter()
        ai=BattleAdvisor(a)
        _,prior,_=ai.snapshot(row,d,slots,"ally-2",{})
        key="enemy-2"
        name=slots[key]["unit"]
        hp=[p.panel.hp for p in prior.banks[key]]
        before=prior.probabilities(key)
        amount=round(min(hp)*.30)
        reader=CoachReads()
        seat=dict(slot_id=key,unit=name,registered=True,hp_ratio=1.,shield_ratio=0.)
        self.assertFalse(reader.hp_drops([seat],1.))
        drop=reader.hp_drops([dict(seat,hp_ratio=.7)],1.25)
        number=dict(slot_id=key,unit=name,name=str(amount),score=.99)
        reader.record_hp_numbers(drop,[number,number],None)
        self.assertFalse(reader.hp_hits)
        reader.record_hp_numbers(drop,[number],None)
        _,posterior,_=ai.snapshot(dict(row,hp_hits=tuple(reader.hp_hits)),d,slots,"ally-2",{})
        after=posterior.probabilities(key)
        self.assertLess(sum(x*w for x,w in zip(hp,after)),sum(x*w for x,w in zip(hp,before)))
        unchanged=after.copy()
        self.assertFalse(posterior.observe_hp_loss(key,max(hp),.25,shield_unknown=True))
        self.assertEqual(tuple(posterior.probabilities(key)),tuple(unchanged))
        unknown=reader.hp_drops([dict(seat,hp_ratio=.6,shield_ratio=None)],1.5)
        self.assertTrue(unknown[key][2])

    def test_unseen_posterior_is_equipped_and_rank_hp_is_applied_once(self):
        a,d,row,slots=encounter()
        ai=BattleAdvisor(a)
        slots["enemy-2"]["hp"]=.61
        b,belief,_=ai.snapshot(row,d,slots,"ally-2",{})
        for seed in range(8):
            sampled=belief.sample_enemy_team(Random(seed))
            world=sample_battle(b,belief,Random(seed),seed=seed)
            for key,p in sampled.items():
                self.assertGreaterEqual(p.panel.hp,35000)
                self.assertEqual(p.sets.count(p.soul),4)
                self.assertAlmostEqual(equip(p.base,p.pieces,p.sets).panel.hp,p.equipment_panel.hp)
                self.assertAlmostEqual(world.max_hp_of(key),p.panel.hp)
                self.assertEqual(world._units[key].soul,p.soul)
            self.assertAlmostEqual(world.hp_of("enemy-2")/world.max_hp_of("enemy-2"),.61)
            self.assertGreater(sampled["enemy-2"].panel.effect_hit,1.10)
            damage=sampled["enemy-5"].panel
            self.assertAlmostEqual(damage.crit,1.)
            self.assertGreaterEqual(damage.crit_damage,2.)

    @patch("action_evaluator.load_weights",return_value=DEFAULT_WEIGHTS)
    def test_equipped_healthy_openers_compare_tempo_and_aoe_without_private_data(self,_weights):
        catalog=Path("absent-public-catalog")
        base=BattleAdvisor(Advisor(pool=(),catalog=catalog))
        pool=[]
        for name in ALLY:
            p=base.bank(name)[0]
            pool.append(Worn(name,name,p.soul,p.equipment_panel))
        a=Advisor(pool=pool,catalog=catalog)
        d=Draft(ALLY,ENEMY,commander="神乐")
        row=dict(scene="battle",side="ally",turn=1,match_id=1,camera="ally_near",slots=[])
        slots=observed_slots(row,d,a)
        for s in slots.values():
            s.update(unit=s.get("unit") or "神乐",hp=1.,shield=0.,identity=True,registered=True,life="alive")
        ai=BattleAdvisor(a)
        for name,fire,expected in ((ALLY[0],8,"天火怒焱"),("龙珏",6,"飞龙行道"),(ALLY[0],0,"焚天")):
            key=next(k for k,s in slots.items() if k.startswith("ally") and s["unit"]==name)
            start=monotonic()
            reply=ai.advise(dict(row,actor=name,orbs={"ally":fire}),d,slots,key,{})
            self.assertLess(monotonic()-start,3.)
            self.assertTrue(64<=reply["rollouts"]<=128)
            self.assertTrue(15<=reply["depth"]<=20)
            skills=[c["skill"] for c in reply["choices"]]
            self.assertEqual(set(skills),{expected})
            targets=[c["target_key"] for c in reply["choices"]]
            if expected=="天火怒焱":
                self.assertEqual(targets,[key])
                self.assertTrue(reply["choices"][0]["target_self"])
            else:
                self.assertCountEqual(targets,[k for k in slots if k.startswith("enemy-")])
            self.assertEqual(len({c["samples"] for c in reply["choices"]}),1)

    def test_ladder_prior_survives_world_replacement_in_all_seats(self):
        a, d, row, slots = encounter()
        ai=BattleAdvisor(a)
        b, belief, _=ai.snapshot(row,d,slots,"ally-2",{})
        self.assertEqual(len(belief.keys),5)
        for key,bank in belief.banks.items():
            name=slots[key]["unit"]
            self.assertIn(b.active_soul(key),PROFILES[name].sets)
            self.assertTrue(all(len(p.pieces)==6 and p.soul in PROFILES[name].sets for p in bank))
            self.assertNotEqual(b._units[key].speed,a.public_panel(name).speed)
        ctl, resist = belief.banks["enemy-2"], belief.banks["enemy-3"]
        self.assertGreater(sum(p.panel.effect_hit for p in ctl)/len(ctl),1.20)
        self.assertGreater(sum(p.panel.effect_resist for p in resist)/len(resist),1.15)
        for seed in range(4):
            world=sample_battle(b,belief,Random(seed),seed=seed)
            for key in belief.keys:
                unit=world._units[key]
                self.assertIn((unit.speed,unit.soul),[(p.panel.speed,p.soul) for p in belief.banks[key]])

    def test_missing_identity_and_observed_off_profile_gear_and_speed(self):
        a,d,row,slots=encounter()
        slots["enemy-5"].update(unit=None,identity=False)
        row["measured_speeds"]=[dict(unit=ENEMY[0],side="enemy",method="direct_panel",lower=246.5,upper=246.5)]
        b,belief,approx=BattleAdvisor(a).snapshot(row,d,slots,"ally-2",{"enemy-2":("木魅",False)})
        self.assertTrue(approx)
        self.assertIn(b._units["enemy-5"].species,PROFILES)
        self.assertIsNotNone(b.active_soul("enemy-5"))
        self.assertIsNone(slots["enemy-5"]["unit"])
        lo,hi=belief.speed_bounds("enemy-2")
        self.assertAlmostEqual(lo,246.5)
        self.assertAlmostEqual(hi,246.5)
        for p in belief.banks["enemy-2"]:
            self.assertEqual(p.soul,"木魅")
            self.assertAlmostEqual(p.panel.speed,246.5)
            self.assertEqual(sum(s=="木魅" for s in p.sets),4)

    @patch("action_evaluator.load_weights", return_value=DEFAULT_WEIGHTS)
    def test_default_budget_deadline_and_changing_orbs(self, _weights):
        a,d,row,slots=encounter(FOE)
        ai=BattleAdvisor(a)
        start=monotonic()
        full=ai.advise(row,d,slots,"ally-2",{})
        self.assertLess(monotonic()-start,3.)
        self.assertTrue(64<=full["rollouts"]<=128)
        self.assertTrue(15<=full["depth"]<=20)
        self.assertTrue(full["choices"])
        self.assertTrue(all(0<c["samples"]<=full["rollouts"] for c in full["choices"]))
        self.assertTrue(all(c["terminal"]+c["cutoffs"]+c["unmodeled"]==c["samples"] for c in full["choices"]))
        # Across full-orb positions the live search can prefer a tempo skill.
        hurt={k:dict(s,hp=.006 if k=="enemy-2" else .85) if k.startswith("enemy-") else s for k,s in slots.items()}
        finish=ai.advise(dict(row,turn=2),d,hurt,"ally-2",{})
        self.assertTrue(any(result["choices"][0]["skill"] != "焚天" for result in (full, finish)))
        # With a single orb, only a legal basic can be offered.
        fast=BattleAdvisor(a,fast=True).advise(dict(row,orbs={"ally":1}),d,slots,"ally-2",{})
        self.assertTrue(all(c["skill"]=="焚天" for c in fast["choices"]))
        self.assertIn("低置信",battle_estimate(fast["choices"][0],fast))
        b,belief,_=ai.snapshot(row,d,slots,"ally-2",{})
        timed=evaluate_actions(b,belief,total_rollouts=80,max_turns=16,stop=lambda:True)
        self.assertEqual((timed.total_rollouts,timed.options),(0,()))

    def test_generic_tempo_and_unlock_value(self):
        a,d,row,slots=encounter()
        b,_,_=BattleAdvisor(a).snapshot(dict(row,turn=2),d,slots,"ally-2",{})
        choices=legal_actions(b)
        actor=b._units["ally-2"]
        target="enemy-2"
        b._gauges[target].position=0
        policy=_TurnPolicy(b,actor)
        self.assertEqual(policy.ready[target],0.)
        push=dict(type="push",fraction=.4)
        self.assertGreater(dict(policy.effect_features(push,target,None))["gauge_push"],.2)
        self.assertGreater(dict(policy.effect_features(dict(type="pull",fraction=.4),"ally-3",None))["gauge_pull"],.2)
        stance=next(o for o in choices if o.skill_name=="天火怒焱")
        future=policy.features(stance)["stance_change"]
        self.assertGreater(future,1.)
        # Renaming the actor and both skills preserves the stance dependency and its value.
        start=policy.skills[stance.skill_name]
        form=policy.skills["烈焰焚天"]
        renamed=replace(actor,species="测试角色",skills=(replace(start,name="新姿态"),replace(form,name="新招式")))
        generic=_TurnPolicy(b,renamed)
        self.assertAlmostEqual(generic.features(replace(stance,skill_name="新姿态"))["stance_change"],future)
        no_unlock=_TurnPolicy(b,replace(actor,skills=(start,)))
        self.assertEqual(no_unlock.features(stance)["stance_change"],1.)
        self.assertNotEqual(max(choices,key=policy.score).skill_name,"焚天")
        b.apply_status(actor.key,target,Status("锁条","buff",2,gauge_locked=True))
        self.assertEqual(policy.tempo(target,.4,push=True),0.)

    def test_relative_order_invariant_to_pixel_spacing(self):
        _,_,_,slots=encounter()
        def points(values):
            return [dict(side="enemy",unit=name,y=y) for name,y in zip(ENEMY,values)]
        a=rail_order(points((.2,.31,.55)),slots)
        self.assertEqual(a,rail_order(points((.201,.202,.99)),slots))
        self.assertLess(a["enemy-2"],a["enemy-3"])
        self.assertEqual(rail_order(points((.2,)) * 2,slots),{})
        self.assertEqual(rail_order([dict(side=None,unit=ENEMY[0],y=.5)],slots),{})


class LivePresentation(unittest.TestCase):
    def test_timer_budgets_favour_complete_target_blocks_and_short_clocks(self):
        advisor,draft,row,slots=encounter()
        actor=next(key for key,seat in slots.items() if key.startswith('ally') and seat['unit']=='龙珏')
        row=dict(row,countdown=20,actor_slot=actor,actor='龙珏')
        seconds=battle_seconds(row,False)
        self.assertGreater(seconds,3.)
        self.assertLess(seconds,10.)
        self.assertLess(battle_seconds(dict(row,countdown=3),False),3.)
        self.assertLessEqual(battle_seconds(row,True),3.)
        self.assertEqual(battle_seconds({},False),3.)
        def rollout(world,option,*args,**kwargs):
            return (.8 if option.skill_name=='飞龙行道' else .1),(0.,0.,None),'depth'
        with patch('action_evaluator._rollout',side_effect=rollout):
            result=BattleAdvisor(advisor).advise(row,draft,slots,actor,{},deadline=monotonic()+seconds)
        self.assertTrue(128<result['rollouts']<=512)
        self.assertEqual(result['depth'],20)
        self.assertEqual(len(result['choices']),6)
        self.assertEqual(len({item['samples'] for item in result['choices']}),1)
        self.assertGreater(result['choices'][0]['samples'],30)
        self.assertTrue(result['choices'][0]['tie_reason'])
        self.assertNotIn('100%',estimate_text(dict(samples=128,score=1.)))

    def test_extended_draft_uses_the_start_of_the_hand_and_never_restarts_for_timer_noise(self):
        advisor,_,_,_=encounter()
        with patch('coach_session.ComputeWorker') as worker:
            worker.return_value.run.return_value=[]
            session=Session(advisor)
            self.addCleanup(session.close)
            draft=dict(scene='draft',match_stage='draft',match_id=1,draft_count=3,
                       picks={'ally':dict(enumerate(BASE,1))},captured_at=monotonic())
            session.ingest(draft)
            with session.condition:
                self.assertTrue(session.condition.wait_for(lambda:not session.refining,1.))
            budget=worker.return_value.run.call_args.args[4]
            self.assertTrue(SHORT_DRAFT<budget<=FULL_DRAFT)
            for second in range(9,2,-1):
                session.ingest(dict(draft,countdown=second))
            self.assertEqual(worker.return_value.run.call_count,1)
            session.draft_started=monotonic()-8
            session.edit('enemy',1,'龙珏')
            with session.condition:
                self.assertTrue(session.condition.wait_for(lambda:not session.refining,1.))
            self.assertEqual(worker.return_value.run.call_args.args[4],SHORT_DRAFT)

    def test_open_timer_holds_through_camera_noise_and_three_unclassified_frames(self):
        advisor,_,row,_=encounter()
        item=dict(skill='焚天',target_key='enemy-2',path='1',score=.61,samples=40)
        simulation=Mock()
        simulation.advise.return_value=dict(unit=ALLY[0],choices=[item])
        session=Session(advisor,simulate=simulation)
        self.addCleanup(session.close)
        session.ingest(row)
        with session.condition:
            self.assertTrue(session.condition.wait_for(lambda:session.replies==1,1.))
        original=session.view()
        for frame in range(1,7):
            record=dict(row,frame=frame,timestamp=1+frame/4,countdown=15,match_stage='battle',camera=None)
            if 2<=frame<=4:
                record.update(scene='other',phase='waiting_rail',panel=None,countdown=None,actor=None,side=None,actor_slot=None)
            session.ingest(record)
            view=session.view()
            self.assertEqual(view['revision'],original['revision'])
            self.assertEqual(view['mark'],original['mark'])
            self.assertIs(view['result'],original['result'])
        simulation.advise.assert_called_once()
        session.ingest(dict(row,frame=7,timestamp=3.,panel=False,countdown=None,phase='cast_animation'))
        self.assertFalse(session.view()['result'])

    def test_all_evaluated_rows_have_numbers_and_tied_actions_have_one_primary(self):
        for score in (1.,.999,.67,0.):
            label=estimate_text(dict(score=score,samples=6))
            self.assertRegex(label,r"约\d+%")
            self.assertIn("低置信",label)
            self.assertNotIn("100%",label)
        self.assertIn("暂无估值",estimate_text(dict(score=None,samples=0)))
        def option(skill,target,immediate):
            return ActionEstimate(skill,target,"enemy",.67,0.,6,0.,0.,0.,None,0,6,0,immediate,True)
        options=(option("群攻","enemy-2",2.),option("群攻","enemy-3",.3),option("普攻","enemy-2",.4))
        choices=battle_choices(EvaluationReport("ally-2","ally","belief",options,30,16),{}, {})
        self.assertEqual([c["skill"] for c in choices],["群攻","群攻"])
        self.assertEqual([c["target_key"] for c in choices],["enemy-2","enemy-3"])
        self.assertTrue(all(c["tied"] for c in choices))
        self.assertEqual(choices[0]["score"],choices[1]["score"])

    def test_target_names_come_from_the_turn_roster_without_hp_bars_or_camera(self):
        a,d,row,_=encounter()
        slots=observed_slots(dict(row,slots=[]),d,a)
        def option(key):
            return ActionEstimate("技能",key,"all_enemies",.6,0.,6,0.,0.,0.,None,0,6,0)
        report=EvaluationReport("ally-2","ally","belief",tuple(map(option,("enemy-1","enemy-4"))),12,16)
        first,master=battle_choices(report,slots,{})
        label=f"敌方4号位·{ENEMY[3]}"
        self.assertEqual(target_label(first,{}),label)
        self.assertEqual(target_label(master,{}),"敌方阴阳师")
        self.assertIsNone(highlight(first,slots,camera_known=False)["target"])
        self.assertEqual(highlight(first,slots)["target"],"enemy-1")
        slots["enemy-1"].update(unit="阎魔",conflict=True)
        self.assertEqual(target_label(first,slots),label)
        self.assertIsNone(highlight(first,slots)["target"])
        self.assertEqual(target_label(dict(target_key=None,effect_scope="all_allies"),{}),"我方全体")

    def test_live_target_scores_are_actual_matched_rollouts_of_the_chosen_skill(self):
        a,d,row,slots=encounter()
        actor=next(k for k,s in slots.items() if k.startswith("ally") and s["unit"]=="龙珏")
        battle,_belief,_=BattleAdvisor(a).snapshot(row,d,slots,actor,{})
        draws={}
        def rollout(world,option,*args,**kwargs):
            draw=world._rng.random()
            draws.setdefault((option.skill_name,option.target_key),[]).append(draw)
            value=.10
            if option.skill_name=="飞龙行道":
                value=.55+.03*int(option.target_key.split("-")[1])
            return value+.01*draw,(0.,0.,None),"depth"
        with patch("action_evaluator._rollout",side_effect=rollout):
            report=evaluate_actions(battle,total_rollouts=80,max_turns=16,seed=17,
                                    weights=DEFAULT_WEIGHTS,live_targets=set(slots))
        self.assertEqual(report.total_rollouts,sum(map(len,draws.values())))
        self.assertLessEqual(report.total_rollouts,80)
        self.assertEqual({o.skill_name for o in report.options},{"飞龙行道"})
        self.assertEqual([o.target_key for o in report.options],[f"enemy-{n}" for n in range(6,0,-1)])
        common=set.intersection(*(set(draws[o.skill_name,o.target_key]) for o in report.options))
        for o in report.options:
            self.assertEqual(o.rollouts,len(common))
            base=.55+.03*int(o.target_key.split("-")[1])
            self.assertAlmostEqual(o.win_rate,base+.01*sum(common)/len(common))

    def test_identical_input_does_not_redraw_or_repeat_and_confirmed_owner_replaces_it(self):
        a,_,row,seats=encounter()
        class Recorder:
            def advise(self,frame,draft,slots,actor,evidence):
                return dict(unit=slots[actor]["unit"],actor=actor,choices=[])
        s=Session(a,simulate=Recorder())
        self.addCleanup(s.close)
        def put(i,**kw):
            s.ingest(dict(row,frame=i,timestamp=i/4,**kw))
        put(0,orbs={},orb_progress=None)
        self.assertTrue(s.view()["waiting_orbs"])
        self.assertEqual(s.requests,0)
        put(1)
        with s.condition:
            self.assertTrue(s.condition.wait_for(lambda:s.replies==1,1))
        for i in range(2,7):
            put(i)
        revision=s.view()["revision"]
        for i in range(7,11):
            put(i,countdown=14)
            self.assertEqual(s.view()["revision"],revision)
        key=next(k for k in seats if k.startswith("ally") and seats[k]["unit"]=="龙珏")
        put(11,actor="龙珏",actor_slot=key)
        self.assertFalse(s.view()["result"])
        put(12,actor="龙珏",actor_slot=key)
        with s.condition:
            self.assertTrue(s.condition.wait_for(lambda:s.replies==2,1))
        self.assertEqual(s.view()["actor"],"龙珏")
        self.assertEqual(s.requests,2)

    def test_unregistered_life_and_brief_portrait_gaps_hold_the_same_open_input(self):
        a,_,row,seats=encounter()
        class Recorder:
            def advise(self,frame,draft,slots,actor,evidence):
                return dict(unit=slots[actor]["unit"],actor=actor,choices=[])
        s=Session(a,simulate=Recorder())
        self.addCleanup(s.close)
        s.ingest(dict(row,frame=0,timestamp=0.))
        with s.condition:
            self.assertTrue(s.condition.wait_for(lambda:s.replies==1,1))
        first=s.view()["result"]
        unseen=[dict(seat,life="dead",registered=False,hp=None) if key=="ally-5" else seat
                for key,seat in seats.items()]
        for i in range(1,10):
            owner={} if i%2==0 else dict(actor=None,actor_slot=None)
            s.ingest(dict(row,frame=i,track=i+35,timestamp=i/4,slots=unseen,**owner))
            self.assertIs(s.view()["result"],first)
        self.assertEqual(s.requests,1)
        for i in range(10,22):
            s.ingest(dict(row,frame=i,timestamp=i/4,countdown=14-i//4,actor=None,actor_slot=None,side=None))
            self.assertIs(s.view()["result"],first)
        self.assertEqual(s.requests,1)
        new_owner=next(k for k,v in seats.items() if k.startswith("ally") and v["unit"]=="龙珏")
        s.ingest(dict(row,frame=22,timestamp=5.5,actor="龙珏",actor_slot=new_owner))
        self.assertFalse(s.view()["result"])
        s.ingest(dict(row,frame=23,timestamp=5.75,actor=None,actor_slot=None))
        self.assertFalse(s.view()["result"])

    def test_shields_expire_on_next_input_or_observed_hp_loss(self):
        a,_,row,seats=encounter()
        s=Session(a,simulate=Mock())
        self.addCleanup(s.close)
        key="enemy-3"
        row=dict(row,side="enemy",actor=None,panel=False)
        def put(t,turn,hp,shield):
            target=dict(seats[key],hp=hp,shield=shield)
            s.ingest(dict(row,timestamp=t,turn=turn,slots=[target]))
            return vital(s.view()["slots"][key],"shield")
        self.assertEqual(put(1.,1,1.,.18),(.18,"当前读条"))
        self.assertEqual(put(1.2,1,1.,None),(.18,"估算"))
        self.assertEqual(put(1.4,2,1.,None),(None,None))
        self.assertEqual(put(1.6,2,1.,.15),(.15,"当前读条"))
        self.assertEqual(put(1.8,2,.9,None),(None,None))

    def test_single_frame_does_not_retarget_true_death_and_revival_each_refresh_once(self):
        a,_,row,seats=encounter()
        class Recorder:
            def advise(self,frame,draft,slots,actor,evidence):
                target="enemy-3" if slots["enemy-2"]["life"]=="dead" else "enemy-2"
                return dict(actor=actor,unit=slots[actor]["unit"],
                            choices=[dict(skill="焚天",path="1",target_key=target,effect_scope="enemy",
                                          score=.55,samples=12)],rollouts=80)
        session=Session(a,simulate=Recorder())
        self.addCleanup(session.close)
        def frame(i,life,**updates):
            new=[dict(s) for s in seats.values()]
            target=next(s for s in new if s["slot"]=="enemy-2")
            target.update(life=life,hp=0. if life=="dead" else .65)
            session.ingest(dict(row,slots=new,frame=i,timestamp=i*.18,**updates))
        def wait_for(n):
            with session.condition:
                self.assertTrue(session.condition.wait_for(lambda:session.replies==n,1.))
            return session.view()
        frame(1,"alive")
        first=wait_for(1)["result"]
        for i in range(2,7):
            frame(i,"alive")
        frame(7,"dead",turn=2,countdown=19)
        for _ in range(6):
            frame(7,"dead",turn=2,countdown=19)
        frame(8,"alive",turn=2,countdown=15)
        self.assertIs(session.view()["result"],first)
        for i in range(9,13):
            frame(i,"dead",turn=2,countdown=15)
            self.assertEqual(session.view()["mark"]["target"],"enemy-2")
        self.assertEqual(session.requests,1)
        frame(13,"dead",turn=2,countdown=15)
        self.assertEqual(wait_for(2)["mark"]["target"],"enemy-3")
        for i in range(14,19):
            frame(i,"alive",turn=2,countdown=14)
            if i<18:
                self.assertEqual(session.view()["slots"]["enemy-2"]["life"],"dead")
        self.assertEqual(wait_for(3)["mark"]["target"],"enemy-2")
        frame(19,"alive",turn=2,countdown=14)
        self.assertEqual(session.requests,3)

    def test_reopened_input_can_advance_even_if_raw_turn_was_missed(self):
        clock=FriendlyInputs()
        r=dict(actor_slot="ally-2",turn=4,countdown=5,panel=True,side="ally",phase="waiting",timestamp=2.)
        self.assertEqual(clock.key(r),4)
        for t in (2.2,2.4):
            clock.key(dict(r,turn=0,panel=False,countdown=None,phase="cast_animation",timestamp=t))
        self.assertEqual(clock.key(dict(r,countdown=18,timestamp=2.6)),5)
        self.assertEqual(clock.key(dict(r,turn=5,countdown=17,timestamp=2.8)),5)

    def test_target_identity_cannot_be_relabelled_between_frames(self):
        _,_,_,slots=encounter()
        key="enemy-2"
        choice=dict(target_key=key, observed_target=slots[key]["unit"])
        self.assertEqual(highlight(choice,slots)["target"],key)
        slots[key]["unit"]="阎魔"
        self.assertIsNone(highlight(choice,slots)["target"])

    def test_speed_sources_persist_and_cached_hp_is_labelled(self):
        a,_,row,seats=encounter()
        session=Session(a,simulate=Mock())
        self.addCleanup(session.close)
        row=dict(row,side="enemy",actor=None,panel=False)
        key="enemy-2"
        def reading(method,lo,hi):
            return [dict(unit=ENEMY[0],side="enemy",method=method,lower=lo,upper=hi)]
        session.ingest(dict(row,measured_speeds=reading("opening_gauge",228.,248.)))
        seat=session.view()["slots"][key]
        self.assertEqual((seat["speed_bounds"],seat["speed_exact"]),((228.,248.),False))
        self.assertEqual(vital(seat,"hp"),(1.,"当前读条"))
        session.ingest(dict(row,timestamp=1.3,slots=[],measured_speeds=reading("direct_panel",243.5,243.5)))
        seat=session.view()["slots"][key]
        self.assertTrue(seat["speed_exact"])
        self.assertEqual(vital(seat,"hp"),(1.,"估算"))
        session.ingest(dict(row,timestamp=8.,slots=[],measured_speeds=reading("opening_order",250.,270.)))
        seat=session.view()["slots"][key]
        self.assertEqual(seat["speed_bounds"],(243.5,243.5))
        self.assertEqual(vital(seat,"hp"),(None,None))

    def test_pending_draft_hides_old_percentages_and_final_is_shared(self):
        a,_,_,_=encounter()
        entered,release=Event(),Event()
        def recommend(draft, cancelled):
            if draft.enemy[0]:
                entered.set()
                release.wait(2.)
            value=.25 if draft.enemy[0] else 1.
            return [Suggestion("封阳君","one","封阳君",value,"当前对位",10)]
        a.recommend=recommend
        session=Session(a,simulate=Mock())
        self.addCleanup(session.close)
        self.addCleanup(release.set)
        row=dict(scene="draft",match_stage="draft",match_id=8,timestamp=1,picks={})
        session.ingest(row)
        with session.condition:
            self.assertTrue(session.condition.wait_for(lambda:not session.refining,1))
        self.assertNotIn("100%",estimate_text(session.view()["cards"][0]))
        session.ingest(dict(row,picks={"enemy":{1:"祸津神"}}))
        self.assertTrue(entered.wait(1.))
        pending=session.view()
        self.assertTrue(pending["refining"])
        self.assertTrue(all(c["score"] is None for c in pending["cards"]))
        # Exercise the actual render method with small stand-ins for native labels.
        ui=Sidebar.__new__(Sidebar)
        ui.editor=ui.archive=None
        ui.dock=Mock()
        ui.last_revision=-1
        ui.stage="draft"
        ui.session=session
        ui.view={}
        ui.title=Mock(); ui.master=Mock(); ui.next=Mock()
        ui.buttons={}
        ui.suggestions=[Mock() for _ in range(3)]
        ui.render(pending)
        self.assertIn("计算中",ui.next.configure.call_args.kwargs["text"])
        release.set()
        with session.condition:
            self.assertTrue(session.condition.wait_for(lambda:not session.refining,1))
        final=session.view()
        ui.render(final)
        text=estimate_text(final["cards"][0])
        self.assertIn("25%",text)
        self.assertIn("低置信",text)
        self.assertIn(text,ui.next.configure.call_args.kwargs["text"])
        self.assertIn(text,ui.suggestions[0].configure.call_args.kwargs["text"])
        self.assertNotIn("100%",text)

    def test_board_and_list_publish_the_same_battle_estimate(self):
        a,d,row,seats=encounter()
        item=dict(skill="焚天",score=1.,target_key="enemy-2",path="1",samples=10,terminal=10)
        result=dict(choices=[item],approximate=True,rollouts=40,depth=16)
        v=dict(stage="battle",revision=1,match=None,phase="waiting",camera="ally_near",
               slots=seats,mark={},result=result,side="ally",actor=ALLY[0],rail_seen=True)
        ui=Sidebar.__new__(Sidebar)
        ui.editor=ui.archive=None; ui.dock=Mock(); ui.last_revision=-1; ui.stage="battle"
        ui.title=Mock(); ui.arena=Mock(); ui.choices=Mock(); ui.view={}
        ui.arena.winfo_width.return_value=352; ui.arena.winfo_height.return_value=480
        ui.render(v)
        expected=battle_estimate(item,result)
        self.assertIn("低置信",expected)
        self.assertNotIn("100%",expected)
        self.assertIn(expected,ui.choices.configure.call_args.kwargs["text"])
        self.assertTrue(any(expected in c.kwargs.get("text","") for c in ui.arena.create_text.call_args_list))


if __name__=="__main__":
    unittest.main()
