import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from draft_advisor import Advisor, BASE, Draft
from draft_benchmarks import Benchmarks, SEED, signature
from live_match_memory import LiveMatchArchive
from match_learner import Experience, MatchMemory, replay_records
from match_loadouts import Worn, combatant
from match_observations import OpeningTravel, record_speed
from match_sim import matchup_winrate, seed_for
from optimizer_report import aggregate, weighted_metric
from soul_inference import Panel

ALLY=(*BASE,"阎魔","神启荒")
ENEMY=("卑弥呼","妖琴师","因幡辉夜姬","时曜泷夜叉姬","食灵")
P=Panel(12500.,3600.,450.,190.,.8,1.7)


def roster(name, group):
    return dict(id=name,name=name,commander="神乐",seats=[dict(name=n,soul="火灵",speed=[185.,216.]) for n in group])


def event():
    return dict(source="example-live",game="1",played=1000.,personal=True,picks=dict(ally=ALLY,enemy=ENEMY),
                masters=dict(ally="神乐",enemy="晴明"),seats={"1":dict(name=ENEMY[0],soul="散件",soul_confirmed=True,
                         speed=[201.,218.],speed_measured=True)},result="win")


class LearningCases(unittest.TestCase):
    def test_import_actual_replay_format_guard_and_dedup(self):
        with TemporaryDirectory() as td:
            root=Path(td);folder=root/"replay";folder.mkdir()
            m=dict(match_id=1,confirmed_picks=dict(ally=ALLY,enemy=ENEMY),confirmed_masters=dict(ally="神乐"),
                   confirmed_result="win",measured_speeds=[dict(unit=ENEMY[0],side="enemy",method="opening_order",lower=205.)])
            dest=folder/"decisions.json"
            dest.write_text(json.dumps(dict(version=dict(pubdate=2100),sha256="fixture-video",matches=[m])),encoding="utf8")
            turns=[dict(turn_id="1/180",side="enemy",proof=dict(equipment=dict(status=status,side="enemy",unit=ENEMY[0],set=soul)))
                   for status,soul in (("confirmed","散件"),("uncertainty","薙魂"))]
            (folder/"attention.json").write_text(json.dumps(dict(turns=turns)),encoding="utf8")
            def load():return next(replay_records(folder,annotations=root/"private/annotations.sqlite"))
            memory=MatchMemory(root/"private/match_memory.sqlite")
            self.assertFalse(memory.path.exists())
            self.assertTrue(memory.store(load()))
            self.assertFalse(memory.store(load()))
            row,=memory.rows()
            self.assertEqual((row["seats"]["1"]["soul"],row["seats"]["1"]["speed"]),("散件",[205.,None]))
            self.assertFalse(row["personal"])
            (root/"data").mkdir()
            (root/"data/review-sources.json").write_text(json.dumps([dict(sha256="fixture-video",usage="calibration_only")]))
            with self.assertRaisesRegex(ValueError,"校准"):load()

    def test_unknown_manual_precedence_and_separate_games(self):
        with TemporaryDirectory() as td:
            m=MatchMemory(Path(td)/"memory.sqlite");r=event()
            m.store(dict(r,result=None));m.store(dict(r,result="loss",manual=True))
            m.store(r);m.store(dict(r,game="2",result=None))
            self.assertEqual(sorted((x["result"] or "unknown") for x in m.rows()),["loss","unknown"])

    def test_recent_profiles_observations_and_personal_beta(self):
        defs=[roster("A",ENEMY),roster("B",ALLY)]
        with TemporaryDirectory() as td:
            m=MatchMemory(Path(td)/"memory.sqlite");m.store(event())
            m.store(dict(event(),source="tutorial",personal=False,result="loss"))
            m.store(dict(event(),game="unresolved",result=None))
            ex=Experience(m.rows(),now=1000.)
            a,b=ex.profiles(defs)
            self.assertGreater(a["memory_weight"],b["memory_weight"])
            self.assertEqual(a["seats"][0]["observed_souls"],{"火灵":2.,"散件":3.})
            self.assertGreater(a["seats"][0]["speed"][0],185)
            self.assertEqual(defs[0]["seats"][0]["speed"],[185.,216.])
            self.assertAlmostEqual(ex.calibrated(.5,ALLY,"神乐","A",defs),7/13)
            self.assertEqual(ex.calibrated(.5,ALLY,"晴明","A",defs),.5)
            self.assertLess(Experience(m.rows(),now=1000+180*86400).profiles(defs)[0]["memory_weight"],a["memory_weight"])

    def test_read_opening_speed_only_before_first_turn(self):
        def points(r,e,x):
            return [dict(unit=n,side=s,y=v) for n,s,v in (("我","ally",r),("敌","enemy",e),("另","enemy",x))]
        o=OpeningTravel({"我":200.})
        self.assertFalse(o.measure(points(.10,.30,.20),True,0.))
        obs=o.measure(points(.30,.55,.35),True,.5)
        found=next(s for s in obs if s["unit"]=="敌")
        self.assertLessEqual(found["lower"],250.)
        self.assertGreaterEqual(found["upper"],250.)
        self.assertFalse(o.measure(points(.45,.65,.40),False,1.))
        self.assertFalse(o.measure(points(.55,.75,.50),True,1.5))
        seats={}
        record_speed(seats,["敌"]*2,found)
        self.assertFalse(seats)

    def test_live_archive_worker_never_blocks_frame_or_button(self):
        entered=Event();release=Event();saved=[]
        class Slow:
            def store(self,row):
                entered.set();release.wait(3);saved.append(row)
        arc=LiveMatchArchive(Slow(),source="example-live",clock=lambda:1000.)
        def frame(scene,**extra):
            return dict(scene=scene,match_id=1,picks=dict(ally=ALLY,enemy=ENEMY),**extra)
        try:
            arc.observe(frame("draft"));arc.observe(frame("battle",slots=[dict(slot="enemy-2",identity=True,unit=ENEMY[0])],
                        gear_event=dict(slot="enemy-2",name="散件")))
            arc.observe(frame("other",settled_result="win"));self.assertTrue(entered.wait(1))
            self.assertFalse(saved)
            self.assertTrue(arc.manual_result("loss"))
            arc.observe(frame("draft"))
        finally:
            release.set();arc.close()
        self.assertEqual([r["result"] for r in saved],["win","loss"])
        self.assertEqual(saved[0]["game"],saved[1]["game"])
        self.assertEqual(saved[0]["seats"]["1"]["soul"],"散件")

    def test_transferred_soul_observed_without_overwriting_starting_equipment(self):
        from match_observations import record_equipment, equipment_fact
        seat={"name":"例"}
        record_equipment(seat,"火灵","first_observation")
        record_equipment(seat,"薙魂","soul_state_change")
        self.assertEqual(seat["soul"],"火灵")
        self.assertEqual(seat["soul_history"],["火灵","薙魂"])
        self.assertIsNone(equipment_fact({"status":"confirmed","set":"无生效套装"}))

    def test_new_draft_files_unread_result_without_counting_loss(self):
        with TemporaryDirectory() as td:
            mem=MatchMemory(Path(td)/"memory.sqlite")
            arc=LiveMatchArchive(mem,source="local-example")
            try:
                for scene in ("draft","battle","draft"):
                    arc.observe(dict(scene=scene,match_id=1,picks={"enemy":ENEMY}))
            finally:arc.close()
            r,=mem.rows()
            self.assertIsNone(r["result"])

    def test_optimizer_frequency_weights_and_uncertainty(self):
        a,b=dict(value=.1,paired=dict(delta=.1,se=.01)),dict(value=.9,paired=dict(delta=.9,se=.03))
        cells={"a":a,"b":b};w={"a":3.,"b":1.}
        self.assertAlmostEqual(weighted_metric(cells,"value",w),.3)
        merged=aggregate(cells,"paired",1.96,w)
        self.assertAlmostEqual(merged["delta"],.3)
        self.assertAlmostEqual(merged["se"],(.03**2+.03**2)**.5/4)


class KnownEnemy:
    bases=(P,)*5
    def sample(self,rng):
        return tuple(combatant(n,P,"enemy",f"E{i}") for i,n in enumerate(ENEMY))+(combatant("神乐",P,"enemy","EC"),)


class DraftLearningCases(unittest.TestCase):
    def test_best_instance_per_species_with_double_pick_still_legal(self):
        with TemporaryDirectory() as td:
            p=Path(td);units=[Worn("id-"+str(i),n,"散件",P) for i,n in enumerate((*BASE,"阎魔","阎魔","彼岸花","神启荒"))]
            units[4]=replace(units[4],panel=replace(P,speed=263.),soul="火灵")
            a=Advisor(units,private=p/"inventory",catalog=p/"catalog",table=p/"table",memory=p/"memory")
            self.assertNotEqual(a.resolve(("阎魔","阎魔"))[0].key,a.resolve(("阎魔","阎魔"))[1].key)
            from types import SimpleNamespace
            def outcome(ally,enemy,rng,**options):
                self.assertGreaterEqual(options["max_turns"],80)
                win=ally[4].species=="阎魔" and ally[4].speed>260
                return SimpleNamespace(outcome="win" if win else "loss",score=float(win))
            with patch("draft_advisor.play_match",side_effect=outcome):
                options=a.recommend(Draft((*BASE,"神启荒",None),ENEMY),samples=2,depth=12)
            self.assertEqual(len(set(x.species for x in options)),len(options))
            self.assertEqual(options[0].instance,"id-4")
            self.assertIn("火灵263.0",options[0].label)
            self.assertEqual(list(p.iterdir()),[])

    def test_fifth_pick_and_master_match_full_80_turn_benchmark(self):
        with TemporaryDirectory() as td:
            p=Path(td);book=p/"table.json"
            pool=[Worn(str(i),n,"散件",P) for i,n in enumerate((*ALLY,"封阳君"))]
            a=Advisor(pool,private=p/"inventory",catalog=p/"catalog",table=book,memory=p/"memory")
            definition=roster("standard",ENEMY);definition["memory_weight"]=1
            a.definitions=[definition];a.templates=[("standard",ENEMY)];a.guides=[KnownEnemy()]
            for tokens in ((*ALLY[:4],None),ALLY):
                d=Draft(ally=tokens,enemy=ENEMY)
                facts={}
                for choice,team,master,_ in a.lineups(d):
                    cp=a.public_panel(master);units=tuple(w.unit(i) for i,w in enumerate(team))+(combatant(master,cp,"ally","AC"),)
                    result=matchup_winrate(lambda:units,a.guides[0],n=100,seed=seed_for(SEED,"standard"),max_turns=80)
                    key=signature(team,master,cp,definition,"duel_2400",a.guides[0].bases+(a.base_panel("神乐"),))
                    a.book.rows[key]=result;facts[master if isinstance(choice,str) else choice.species]=result["win_rate"]
                a.book.flush()
                with patch("draft_advisor.play_match",side_effect=AssertionError("cached cell should not resimulate")):
                    choices=a.recommend(d)
                self.assertTrue(choices)
                self.assertAlmostEqual(choices[0].score,max(facts.values()))
                for option in choices:
                    self.assertEqual(option.samples,100)
                    self.assertAlmostEqual(option.score,facts[option.species])
