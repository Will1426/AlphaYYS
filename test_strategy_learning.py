from collections import deque
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from draft_advisor import Advisor, BASE, Draft
from draft_benchmarks import draft_contexts
from live_match_memory import LiveMatchArchive
from match_actions import confirmed_action, released_actions
from match_learner import Experience, MatchMemory, replay_records
from policy_checks import execution_position
from policy_examples import decision_pairs, margin_direction, margin_loss
from policy_learner import evolve, make_worlds, train_strategy
from policy_weights import DEFAULT_WEIGHTS, FEATURES, PolicyWeights, serialize
from recording_ingest import scan_recordings
from replay_version import video_dates

def command(turn,**extra):
    return dict(turn=turn,actor="阎魔",skill="怨魂重压",side="ally",**extra)

def paper(memory):
    return Advisor(private=memory.parent/"no-inventory",catalog=memory.parent/"no-catalog",
                   table=memory.parent/"cache.json",memory=memory)

class IncrementalMemory(unittest.TestCase):
    def test_rolling_27_turns_late_confirmation_manual_bans_and_legacy_record(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"memory.sqlite"
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE matches(source,game,played,personal,result,manual,observation,PRIMARY KEY(source,game))")
                old=dict(picks={"ally":[None]*5,"enemy":["神启荒"]+[None]*4},masters={},seats={})
                db.execute("INSERT INTO matches VALUES(?,?,?,?,?,?,?)",("local","1",2000,1,None,0,json.dumps(old)))
            memory=MatchMemory(path)
            self.assertEqual(memory.rows()[0]["actions"],[])
            arc=LiveMatchArchive(memory,source="local",clock=lambda:2000.)
            row=dict(scene="draft",match_id=1,bans={"ally":"旧名","enemy":"阎魔"},picks={"enemy":["神启荒"]})
            draft=Draft(mode="ban",bans=("封阳君",None))
            arc.observe(row,draft)
            queue=deque(maxlen=12)
            for i in range(1,28):
                live=dict(row,scene="battle",turn=i,actions=list(queue),phase="waiting",orbs={"ally":5})
                arc.observe(live,draft)
                queue.append(dict(command(i),skill=None))
                arc.observe(dict(live,phase="cast_animation",actions=list(queue)),draft)
                queue[-1]["skill"]="怨魂重压"
                queue[-1]["target"]={"unit":"神启荒","slot_id":"enemy-2"}
                arc.observe(dict(live,phase="post_turn",actions=list(queue)),draft)
            self.assertTrue(arc.manual_result("win"))
            arc.close()
            stored=memory.rows()[0]
            self.assertEqual(stored["bans"],{"ally":"封阳君","enemy":"阎魔"})
            self.assertEqual([a["turn"] for a in stored["actions"]],list(range(1,28)))
            self.assertTrue(all(a["before"]["orbs"]==5 and a["target"]["unit"]=="神启荒" for a in stored["actions"]))
            memory.store(dict(source="local",game="1",played=2001,actions=[command(4,effect_scope="enemy")]))
            again=memory.rows()[0]
            self.assertEqual((len(again["actions"]),again["actions"][3]["effect_scope"],again["result"]),(27,"enemy","win"))

    def test_only_released_tier_A_and_precast_state(self):
        e=dict(match={"match_id":2},tier="A",training_action=dict(actor="阎魔",actor_side="ally",skill="怨魂重压",
                command_target={"mode":"select_unit","unit":"封阳君"},effect_scope="enemy"),
                attention_proof={"clock":{"turn_id":"2/900"}},state={"before":{"orbs":{"current":4}},"after":{"orbs":1}})
        rows=released_actions([e,dict(e,tier="B",visual_tier="A"),dict(e,training_action=None),dict(e,match={"match_id":3})],2)
        self.assertEqual(len(rows),1)
        self.assertEqual((rows[0]["turn"],rows[0]["before"],rows[0]["command_target"]["unit"]),(900,{"orbs":4},"封阳君"))

    def test_published_event_side_and_explicit_zero_match_summary(self):
        event = dict(match_id=1, turn=1, tier="A", acting_side="enemy",
                     training_action={"actor": "阎魔", "skill": "怨魂重压"})
        self.assertEqual(released_actions([event], 1)[0]["side"], "enemy")
        self.assertEqual(released_actions([dict(event, acting_side=None)], 1), [])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "decisions.json"
            path.write_text(json.dumps({"sha256": "synthetic", "matches": []}), encoding="utf8")
            self.assertEqual(list(replay_records(path, played=2000)), [])

    def test_low_confidence_live_banner_requires_corroboration_for_memory(self):
        from live_pipeline import LiveTurns
        from test_live_vision import observe
        clock = LiveTurns(4)
        for n in range(10):
            observe(clock, n, panel=True)
        low = dict(kind="skill", name="技能甲", side="ally", active_title=True,
                   localized_to_bar=True, ocr_score=.6, frames=[10])
        observe(clock, 10, read=low)
        observe(clock, 11)
        self.assertEqual(clock.events[-1]["skill"], "技能甲")
        self.assertIsNone(confirmed_action(clock.events[-1]))
        observe(clock, 12, read=dict(low, frames=[12], ocr_score=.98))
        self.assertEqual(confirmed_action(clock.events[-1])["skill"], "技能甲")

    def test_bare_mp4_real_decode_incremental_rename_busy_corrupt_and_rollback(self):
        import cv2
        import numpy as np
        with TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/"录像.mp4";db=MatchMemory(root/"private"/"matches.sqlite")
            w=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),5,(64,48))
            for i in range(5):w.write(np.full((48,64,3),i*40,dtype=np.uint8))
            w.release();moment=1_800_000_000
            os.utime(video,(moment,moment))
            self.assertEqual(video_dates(video)["date_basis"],"unknown")
            self.assertEqual(video_dates(video,personal_mtime=True)["date_basis"],"file_mtime")
            calls=[]
            def extract(p,dest):
                calls.append(p.name)
                data=dict(sha256=sha256(p.read_bytes()).hexdigest(),version={"recorded_at":moment},
                          matches=[dict(match_id=1,confirmed_picks={"enemy":["神启荒"]},confirmed_bans={"enemy":"阎魔"})],
                          events=[dict(tier="A",turn=1,match={"match_id":1},training_action=command(1))])
                (dest/"decisions.json").write_text(json.dumps(data))
                return dest
            settings=root/"settings.json";settings.write_text(json.dumps(dict(recording_directory=str(root))))
            args=dict(settings=settings,memory=db,extract=extract,now=lambda:moment+60)
            self.assertEqual(scan_recordings(**args)["matches_found"],1)
            self.assertEqual(db.rows()[0]["played"],moment)
            self.assertTrue(db.rows()[0]["personal"])
            self.assertEqual(db.rows()[0]["actions"][0]["skill"],"怨魂重压")
            video.rename(root/"改名.mp4")
            with patch("recording_ingest.decodable",side_effect=AssertionError):
                self.assertEqual(scan_recordings(**args,probe=lambda p:self.fail("duplicate decoded"))["already_ingested"],1)
            bad=root/"unfinished.mp4";bad.write_bytes(b"not complete");os.utime(bad,(moment+59,moment+59))
            self.assertEqual(scan_recordings(**args)["pending"],1)
            os.utime(bad,(moment,moment))
            self.assertEqual(scan_recordings(**args)["pending"],1)
            self.assertEqual(len(calls),1)
            with self.assertRaises(ValueError):
                db.store_video("wrong",bad,bad.stat(),[dict(source="video:wrong",game="2",played=moment),dict(source="other")])
            self.assertFalse(db.processed("wrong"))
            self.assertEqual(len(db.rows()),1)

    def test_changed_during_extraction_and_blind_sidecar_never_committed(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);vid=root/"a.mp4";vid.write_bytes(b"fixture");db=MatchMemory(root/"db")
            moment=1_800_000_000;os.utime(vid,(moment,moment))
            def changing(path,dest):
                digest=sha256(path.read_bytes()).hexdigest()
                path.write_bytes(b"longer fixture")
                (dest/"decisions.json").write_text(json.dumps(dict(sha256=digest,matches=[])))
                return dest
            args=dict(memory=db,extract=changing,probe=lambda p:True,now=lambda:moment+60)
            self.assertEqual(scan_recordings(root,**args)["pending"],1)
            vid.with_suffix(".json").write_text(json.dumps(dict(recorded_at=moment,usage="calibration_only")))
            os.utime(vid,(moment,moment))
            self.assertEqual(len(scan_recordings(root,**args)["errors"]),1)
            self.assertFalse(db.rows())

class StrategyTests(unittest.TestCase):
    def test_ban_memory_substitute_and_offline_contexts(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"m"
            memory=MatchMemory(path)
            memory.store(dict(source="local",game="a",played=2000,bans={"enemy":BASE[1]},picks={"enemy":["阎魔"]}))
            advisor=paper(path);counts=advisor.experience.ban_counts()
            self.assertIn(BASE[1],counts)
            draft=Draft(mode="ban",bans=(None,BASE[1]),ally=(BASE[0],None,None,None,None))
            suggestions=advisor.recommend(draft,samples=1,seed=11)
            self.assertTrue(suggestions)
            self.assertTrue(all(c.species not in (BASE[1],BASE[2]) for c in suggestions))
            for _,team,_,_ in advisor.lineups(draft):self.assertIn(BASE[2],{w.species for w in team})
            bans=advisor.recommend_ban(Draft(mode="ban"),samples=1)
            self.assertEqual(len({b.species for b in bans}),3)
            self.assertTrue(all(0<=b.score<=1 for b in bans))
            self.assertFalse(advisor.recommend_ban(Draft(mode="ordinary")))
            self.assertTrue(any(tuple(advisor.name(k) for k in c.ally)==draft.ally and c.bans==draft.bans for c in draft_contexts(advisor,"duel_celebrity")))
            self.assertEqual(make_worlds(advisor,4,5,"search"),make_worlds(advisor,4,5,"search"))
            self.assertTrue(set(w[2] for w in make_worlds(advisor,4,5,"search")).isdisjoint(w[2] for w in make_worlds(advisor,4,5,"holdout")))

    def test_pairwise_learning_on_real_action_and_independent_rejection(self):
        b=execution_position()
        event=dict(turn=1,actor="三尾狐",side="我",skill="红颜怒发",target="阎魔",before={"orbs":6})
        pairs=decision_pairs(b,event)
        self.assertGreater(len(pairs),0)
        weak=PolicyWeights(tuple(0. for _ in FEATURES))
        self.assertGreater(margin_loss(pairs,weak),margin_loss(pairs,DEFAULT_WEIGHTS))
        self.assertTrue(any(margin_direction(pairs,weak)))
        def trials(worlds,policy,incumbent,mapper):
            from action_evaluator import _policy,legal_actions
            wins=[]
            for _ in worlds:
                battle=execution_position()
                action=_policy(battle,legal_actions(battle),policy)
                win=float((action.skill_name,action.target_key)==("红颜怒发","阎魔"))
                wins.append((win,win))
            return wins
        ok=lambda w:dict.fromkeys(range(4),True)
        args=dict(seed=5,population=1,generations=1,measure_fn=trials,sanity=ok)
        candidate,report=evolve(weak,pairs,[0,1],[2,3],**args)
        self.assertTrue(report["eligible"])
        self.assertGreater(report["validation_after"],report["validation_before"])
        def regression(worlds,policy,incumbent,mapper):
            if worlds[0]==2:return [(float(policy==weak),.5) for _ in worlds]
            return trials(worlds,policy,incumbent,mapper)
        self.assertFalse(evolve(weak,pairs,[0,1],[2,3],**(args|dict(measure_fn=regression)))[1]["eligible"])
        self.assertFalse(evolve(weak,pairs,[0,1],[2,3],**(args|dict(sanity=lambda _:dict(enumerate([True]*3+[False])))))[1]["eligible"])

    def test_cache_failure_preserves_old_policy_and_disallowed_policy_never_published(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/"policy.json";db=root/"memory";advisor=paper(db)
            source=json.dumps(serialize(DEFAULT_WEIGHTS));path.write_text(source)
            candidate=PolicyWeights(tuple(0. for _ in FEATURES))
            args=dict(advisor=advisor,policy_path=path,memory=db,workers=1,samples=2,validation_samples=2)
            def broken(*args):raise OSError("cache write failed")
            with patch("policy_learner.evolve",return_value=(candidate,dict(eligible=True))):
                with self.assertRaises(OSError):train_strategy(**args,cache_refresh=broken)
            self.assertEqual(path.read_text(),source)
            with patch("policy_learner.evolve",return_value=(candidate,dict(eligible=False))),patch.object(advisor,"recommend_ban",return_value=()),patch.object(advisor,"recommend",return_value=()):
                self.assertFalse(train_strategy(**args,cache_refresh=broken)["published"])
            self.assertEqual(path.read_text(),source)

    def test_every_option_shares_replacement_seeds_and_no_fabricated_score(self):
        from draft_pairing import paired_results
        attempted=[]
        def run(indices):
            attempted.extend(indices)
            return [[j for j in indices],[None if j==1 else j*2 for j in indices],[100+j for j in indices]]
        result,rejected=paired_results(4,3,run)
        self.assertEqual((result,rejected),([[0,2,3,4],[0,4,6,8],[100,102,103,104]],1))
        self.assertEqual(attempted,list(range(5)))
        with self.assertRaisesRegex(ValueError,"共同可结算"):
            paired_results(3,1,lambda js:[[None for _ in js]])

    def test_full_benchmark_leaves_incomplete_cell_for_paired_retest(self):
        from draft_benchmarks import resolved_cell
        from match_sim import UnmodeledDecision
        job = ("team", "opponent")
        stats = {"n": 100, "win_rate": .81, "expected_score": .77}
        with patch("draft_benchmarks._cell", return_value=(*job, stats, [], [], .1)):
            self.assertEqual(resolved_cell(job), (*job, stats))
        with patch("draft_benchmarks._cell", side_effect=UnmodeledDecision("no legal action")):
            self.assertEqual(resolved_cell(job), (*job, None))
        with patch("draft_benchmarks._cell", side_effect=ValueError("invalid input")):
            with self.assertRaises(ValueError):
                resolved_cell(job)

    def test_policy_bound_cache_hits_across_manual_and_automatic_ban_ui(self):
        from dataclasses import asdict
        from draft_advisor import Suggestion
        with TemporaryDirectory() as tmp:
            a=paper(Path(tmp)/"memory")
            draft=Draft(mode="ban")
            key=a.advice_key(draft,"ban",DEFAULT_WEIGHTS)
            pick=Suggestion("妖琴师","妖琴师","妖琴师",.62,"百局复测",100)
            a.book.advice[key]=[asdict(pick)]
            a.book.flush()
            self.assertEqual(a.recommend_ban(Draft(mode="auto",ban_seen=True),weights=DEFAULT_WEIGHTS),(pick,))
            self.assertFalse(a.cached_advice(draft,"ban",PolicyWeights(tuple(0. for _ in FEATURES))))

    def test_cache_ready_before_atomic_publish(self):
        from policy_weights import load_weights
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/"policy.json";advisor=paper(root/"db")
            winner=PolicyWeights(tuple(v*.9 for v in DEFAULT_WEIGHTS.values))
            def refresh(a,w,mapper):
                self.assertIs(a,advisor)
                self.assertEqual(w,winner)
                self.assertFalse(path.exists())
                return {"tables":2,"paired_worlds_replaced":1}
            with patch("policy_learner.evolve",return_value=(winner,dict(eligible=True))),patch.object(advisor,"recommend_ban",return_value=()),patch.object(advisor,"recommend",return_value=()):
                report=train_strategy(advisor=advisor,policy_path=path,workers=1,samples=2,validation_samples=2,cache_refresh=refresh)
            self.assertTrue(report["published"])
            self.assertEqual((report["refreshed_decision_tables"],report["cache_paired_worlds_replaced"]),(2,1))
            self.assertEqual(load_weights(path),winner)


