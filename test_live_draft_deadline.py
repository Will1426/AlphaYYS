"""Regression coverage for a late reveal inside a ten-second draft clock."""
from dataclasses import replace
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from coach_session import Session
from decision_draft_rounds import DraftRounds
from draft_advisor import Advisor, BASE, Draft
from draft_live import prepare, refine
from draft_nameplates import Nameplates
from draft_plate_geometry import Plate
from draft_roster import live_roster
from draft_species import PUBLIC_SPECIES
from match_loadouts import Worn
from match_tracker import MatchTracker
from soul_inference import Panel

A = ("龙珏","平将门","神无月")
B = ("思金神","祸津神","不知火")
FLEX = ("天剑韧心鬼切","神启荒","封阳君","荒骷髅","龙珏","阎魔")


def fixture(folder,extra=()):
    names=(*BASE,*FLEX,*extra)
    pool=tuple(Worn(f"public-{i}",n,"散件",Panel(14000,3900,470,180+i,.55,1.6),
                    planned_seat=i if i<5 else None) for i,n in enumerate(names))
    return Advisor(pool,catalog=folder/"absent.sqlite",memory=folder/"memory.sqlite",table=folder/"bench.json")


def board(enemy,ally=BASE):
    return Draft(ally=tuple(ally)+(None,)*(5-len(ally)),enemy=tuple(enemy)+(None,)*(5-len(enemy)))


class LiveDraftDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.folder=Path(self.enterContext(TemporaryDirectory()))
        self.a=fixture(self.folder)

    def test_burst_reveal_prioritizes_an_available_shield_or_counter_on_both_picks(self):
        reveal=("葛叶","封阳君","平将门")
        threat=dict(reveals=reveal,first_speed=(272,282),tag="防开局群攻")
        guide=dict(name="速攻测试",id="pressure",opening_threat=threat,memory_weight=1)
        self.a.definitions=[guide]
        self.a.templates=[(guide["name"],reveal+("因幡辉夜姬","妖琴师"))]
        for allies in (BASE,(*BASE,"天剑韧心鬼切")):
            draft=board(reveal,allies)
            start=monotonic()
            screen=prepare(self.a,draft,use_cache=False)
            self.assertLess(monotonic()-start,1.5)
            self.assertEqual(screen.cards[0].species,"荒骷髅")
            self.assertIn("护持减伤",screen.cards[0].tag)
            self.assertTrue(all("近似位[平将门]" not in card.tag for card in screen.cards))
        # A slower 阎魔 in this public fixture cannot claim to outspeed a 272-speed opener.
        self.assertFalse(any(c.species=="阎魔" and "抢速先控" in c.tag for c,_ in screen.entries))

    def test_roles_keep_revealed_positions_both_sides(self):
        draft=Draft(ally=(*BASE,"石长姬",None),enemy=("思金神",None,"祸津神","平将门",None))
        title,enemy=self.a.enemy_sample(draft,Random(11))
        self.assertTrue(title)
        for i in (0,2,3):
            self.assertEqual(enemy[i].species,self.a.model_for(draft.enemy[i]))
        self.assertTrue(all(u for u in enemy))
        screen=prepare(self.a,draft)
        self.assertEqual(len(screen.cards),3)
        for card,(_,team,comm,_) in screen.entries:
            self.assertEqual(self.a.allies(team,comm)[3].species,self.a.model_for("石长姬"))
            self.assertNotIn("含近似位",card.tag)
            self.assertEqual(enemy[0].species, "思金神")
            self.assertEqual(enemy[2].species, "祸津神")
            self.assertEqual(self.a.model_for("平将门"),"平将门")
        self.assertEqual(self.a.approximations(board(("笼梦祸津神","祸津神"))), ())
        self.assertEqual(self.a.approximations(board(("苍风一目连","祸津神"))), ("苍风一目连",))

    def test_roster_limits_default_not_explicit_fixtures(self):
        a=fixture(self.folder,("三尾狐","铁鼠","鬼王酒吞童子"))
        weak=a.pool[-1]
        selected=live_roster(a.pool,BASE,{weak.key:8,a.pool[0].key:0})
        self.assertNotIn(weak,selected)
        self.assertNotIn("铁鼠",{w.species for w in selected})
        self.assertNotIn("三尾狐",{w.species for w in selected})
        self.assertIn(weak,a.live_pool)
        self.assertIn("铁鼠",{w.species for w in a.live_pool})
        self.assertLessEqual(len(selected),16)

    def test_tie_break_pace_then_seat_then_tier_then_speed(self):
        draft=board(B)
        def play(ally,enemy,rng,**opts):
            turns=12 if ally[3].species=="龙珏" else 22
            return SimpleNamespace(outcome="win",score=1.,turns=turns)
        with patch("draft_live.play_match",side_effect=play):
            results=refine(self.a,draft,prepare(self.a,draft),monotonic()+1.)
        self.assertEqual([c.species for c in results],["龙珏","天剑韧心鬼切","神启荒"])
        self.assertEqual({c.score for c in results},{1.})
        with patch("draft_advisor.play_match",side_effect=play):
            self.assertEqual([c.species for c in self.a.recommend(draft,samples=2,depth=80,use_cache=False)],
                             [c.species for c in results])
        slow=replace(self.a.pool[-1],key="one",planned_seat=None)
        fast=replace(slow,key="two",panel=replace(slow.panel,speed=slow.panel.speed+7))
        a=Advisor((slow,fast),catalog=self.folder/"absent",table=self.folder/"empty",memory=self.folder/"memory")
        self.assertLess(a.preference("two"),a.preference("one"))

    def test_timeout_returns_only_common_finished_worlds(self):
        draft=board(A)
        screen=prepare(self.a,draft)
        calls=[]
        def play(ally,enemy,rng,**opts):
            calls.append((rng.random(),opts["max_turns"]))
            if len(calls)==len(screen.entries)+2:raise TimeoutError()
            return SimpleNamespace(outcome="win",score=1.,turns=20)
        with patch("draft_live.play_match",side_effect=play):
            result=refine(self.a,draft,screen,monotonic()+1.)
        self.assertEqual(len(result),3)
        self.assertEqual({c.samples for c in result},{1})
        self.assertEqual(len(set(calls[:len(screen.entries)])),1)
        self.assertTrue(all(depth==80 for _,depth in calls))
        self.assertEqual(refine(self.a,draft,screen,monotonic()-1),screen.cards)

    def test_wide_screen_compares_full_roster_and_uses_only_deep_games_for_estimates(self):
        extra=("神无月","百羽凤凰火","禅心云外镜","因幡辉夜姬","鬼王酒吞童子","流光追月神",
               "千姬","不知火","帝释天","彼岸花","雪御前","言灵","月读","思金神","石长姬")
        advisor=fixture(self.folder,extra)
        draft=board(B)
        screen=prepare(advisor,draft,use_cache=False,wide=True)
        self.assertGreater(len(screen.entries),16)
        challenger=screen.entries[-1][0].species
        self.assertNotIn(challenger,{card.species for card in screen.cards})
        openings=[]
        games=[]
        def play(ally,enemy,rng,**opts):
            name=ally[3].species
            if opts['max_turns']==16:
                openings.append((name,rng.random()))
                return SimpleNamespace(score=float(name==challenger))
            games.append(name)
            return SimpleNamespace(outcome='win',terminal=True,score=1.,turns=15 if name==challenger else 24)
        with patch('draft_live.play_match',side_effect=play):
            result=refine(advisor,draft,screen,monotonic()+5.)
        self.assertEqual(len(openings),len(screen.entries))
        self.assertEqual(len(set(draw for _,draw in openings)),1)
        self.assertEqual(result[0].species,challenger)
        self.assertIn('平均获胜更快',result[0].tag)
        self.assertEqual({card.samples for card in result},{64})
        self.assertEqual(len(games),6*64)

    def test_ban_before_first_pick_replans_all_unlocked_positions(self):
        advisor=fixture(self.folder,("流光追月神","因幡辉夜姬","百羽凤凰火"))
        for banned in BASE:
            picked=[]
            for hand in range(3):
                draft=Draft(ally=tuple(picked)+(None,)*(5-len(picked)),bans=("葛叶",banned))
                screen=prepare(advisor,draft,use_cache=False,wide=True)
                self.assertTrue(screen.entries)
                # A later pick in the build plan can now open. No legal piece
                # is reserved for the old second or third position.
                eligible={w.species for w in advisor.live_pool}-draft.excluded-set(picked)
                self.assertEqual({c.species for c,_ in screen.entries},eligible)
                for card,(_,team,_,fixed) in screen.entries:
                    self.assertTrue(draft.excluded.isdisjoint(item.species for item in team))
                    self.assertFalse(fixed)
                    self.assertEqual([w.species for w in team[:hand]],picked)
                    self.assertEqual(team[hand].key,card.instance)
                    self.assertEqual(len({w.key for w in team}),5)
                    if hand==0 and banned=="神无月":
                        self.assertTrue({"流光追月神","因幡辉夜姬"}.intersection(w.species for w in team))
                first=screen.cards[0].species
                if hand==0:
                    self.assertNotIn(first,("龙珏","百羽凤凰火","神启荒"))
                picked.append(first)

    def test_two_real_processes_fourth_fifth_deadlines_and_jitter(self):
        s=Session(self.a)
        self.addCleanup(s.close)
        self.assertNotEqual(s.compute.process.pid,s.battle_compute.process.pid)
        for game,enemy in enumerate((A,B)):
            for ally in (BASE,(*BASE,"石长姬")):
                row=dict(scene="draft",match_stage="draft",match_id=game,timestamp=2.,
                         picks=dict(ally=dict(enumerate(ally,1)),enemy=dict(enumerate(enemy,1))))
                start=monotonic()
                s.ingest(row)
                initial=s.view()
                self.assertEqual(len(initial["cards"]),3)
                self.assertLess(monotonic()-start,.6)
                token=s.token
                for i in range(8):
                    s.ingest(dict(row,timestamp=2+i/5,frame=i,draft_count=i%2,countdown=9-i))
                    self.assertEqual(token,s.token)
                    self.assertEqual(len(s.view()["cards"]),3)
                with s.condition:
                    self.assertTrue(s.condition.wait_for(lambda:not s.refining,1.8-(monotonic()-start)))
                self.assertLess(monotonic()-start,1.8)
                view=s.view()
                self.assertFalse(view["error"])
                self.assertEqual(view["draft"].ally[:len(ally)],ally)
                self.assertEqual(len(view["cards"]),3)
                self.assertTrue(all(c["samples"]>=1 and "80手配对" in c["tag"] for c in view["cards"]))

    def test_late_fourth_reveal_supersedes_running_result(self):
        s=Session(self.a)
        self.addCleanup(s.close)
        row=dict(scene="draft",match_stage="draft",match_id=1,
                 picks=dict(ally=dict(enumerate(BASE,1)),enemy=dict(enumerate(B,1))))
        s.ingest(row)
        key=s.work_key
        s.ingest(dict(row,picks=dict(ally={4:"石长姬"})))
        self.assertNotEqual(s.work_key,key)
        self.assertTrue(s.view()["cards"])
        with s.condition:self.assertTrue(s.condition.wait_for(lambda:not s.refining,1.8))
        self.assertEqual(s.view()["draft"].ally[3], "石长姬")
        self.assertTrue(all("含近似位" not in c["tag"] for c in s.view()["cards"]))


class RecentPlaqueTests(unittest.TestCase):
    def test_inventory_import_and_ocr_agree_on_supplement(self):
        import sqlite3
        from contextlib import closing
        from import_inventory import public_lookup
        with TemporaryDirectory() as directory:
            catalog=Path(directory)/"catalog.sqlite"
            with closing(sqlite3.connect(catalog)) as db:
                db.executescript("CREATE TABLE shikigami(id INTEGER,name TEXT); CREATE TABLE soul(id INTEGER,name TEXT);"
                                 "CREATE TABLE active(sha TEXT); INSERT INTO active VALUES('public');"
                                 "INSERT INTO shikigami VALUES(570,'祸津神'),(608,'石长姬');")
            _,names,_=public_lookup(catalog)
        self.assertEqual({key:names[key] for key in PUBLIC_SPECIES},PUBLIC_SPECIES)
        self.assertEqual(names["570"],"祸津神")

    def test_public_ids_standalone_ocr_both_sides_and_registry(self):
        self.assertEqual(tuple(PUBLIC_SPECIES[n] for n in ("608","612","613")),("石长姬","笼梦祸津神","刻世命"))
        frame=np.zeros((120,100,3),dtype=np.uint8)
        for side,name in (("left","石长姬"),("right","刻世命"),("left","笼梦祸津神")):
            rec=lambda crops:([(name,.97)]*len(crops),0)
            reader=Nameplates(rec,db="missing-public-catalog.sqlite")
            result=reader._read(frame,Plate(side,(15,5,45,115),1.,24.,8.,len(name)))
            self.assertEqual(result["name"],name)
            self.assertNotIn("神乐",reader.known)
            self.assertIn("神无月",reader.known)

    def test_ally_only_plaque_requires_confirmed_card_advance(self):
        catalog=SimpleNamespace(units={})
        rounds=DraftRounds(catalog,None)
        with patch("match_tracker.IconIndex"),patch("match_tracker.keypoints",return_value=None):
            tracker=MatchTracker(catalog=catalog)
        frame=np.zeros((48,80,3),dtype=np.uint8)
        rounds.read_frame=lambda image:{"ally":{"name":"阎魔"},"enemy":{"name":"千姬"}}
        for t in (0.,.25,.5):
            rounds.step(tracker,t,frame,"draft",count=3)
        rounds.read_frame=lambda image:{"ally":{"name":"石长姬"}}
        for t in (.65,.85):rounds.step(tracker,t,frame,"draft",count=3)
        self.assertNotIn(4,tracker.locked_picks["ally"])
        for t in (1.,1.25):rounds.step(tracker,t,frame,"draft",count=4)
        self.assertEqual(tracker.locked_picks["ally"][4],"石长姬")
        self.assertEqual(tracker.locked_picks["enemy"][4],"千姬")
        rounds.read_frame=lambda image:{"ally":{"name":"刻世命"},"enemy":{"name":"笼梦祸津神"}}
        for t,count in ((1.5,4),(1.75,4),(2.,5),(2.25,5)):
            rounds.step(tracker,t,frame,"draft",count=count)
        self.assertEqual(tracker.locked_picks["ally"][5],"刻世命")
        self.assertEqual(tracker.locked_picks["enemy"][5],"笼梦祸津神")
