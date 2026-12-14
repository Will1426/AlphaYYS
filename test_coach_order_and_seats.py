"""Local regressions for simultaneous picks and a wide-camera battle."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from action_evaluator import legal_actions
from coach_capsules import LAYOUTS, associate, four_ko_ref
from coach_casts import read_dream, dream_icons
from coach_field import FriendlyLife
from coach_session import Session
from coach_state import BattleAdvisor
from coach_ui import Sidebar
from draft_advisor import BASE, Draft
from draft_live import prepare, refine, live_bans
from draft_strategy import PickPlan, continuations
from match_tracker import PICK_SEAT
from test_live_draft_deadline import fixture
from test_live_reliability import encounter


class DraftOrderTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.advisor=fixture(Path(tmp.name),("因幡辉夜姬","百羽凤凰火","流光追月神"))

    def test_lines_match_both_sides_and_available_copies_with_ban_fallback(self):
        def line(ban,names):
            return dict(bans={"enemy":ban},result="win",picks=dict(ally=names,enemy=["石长姬","阎魔"]))
        rows=[line(None,["甲","乙","丙","丁","戊"]),line("葛叶",["丙","乙","甲","甲","戊"])]
        d=Draft(enemy=("阎魔",None,None,None,None),bans=("封阳君","葛叶"))
        pool=Counter("甲甲丙丁戊")
        self.assertEqual(continuations(rows*3,d,["乙"],pool),{"丙"})
        self.assertEqual(continuations(rows,d,["乙"],Counter("甲丙丁戊")),{"甲"})
        self.assertEqual(continuations(rows,replace(d,mode="ordinary"),["乙"],pool),{"甲"})
        self.assertFalse(continuations(rows,replace(d,enemy=("阎魔","阎魔",None,None,None)),["乙"],pool))
        self.assertFalse(continuations(rows,replace(d,bans=("甲","葛叶")),["乙"],pool))

    def test_disclosure_penalty_and_later_replies_change_with_mode(self):
        d=Draft(bans=("葛叶","阎魔"),mode="ordinary")
        normal=PickPlan(self.advisor,d)
        banned=PickPlan(self.advisor,replace(d,mode="ban"))
        dragon=next(w for w in normal.pool if w.species=="龙珏")
        self.assertLess(banned.policy(dragon)[0],normal.policy(dragon)[0])
        self.assertNotIn("阎魔",banned.cover["龙珏"])
        self.assertEqual(normal.branch("龙珏",0),d)
        reply=banned.branch("龙珏",1)
        self.assertIsNone(reply.enemy[0])
        self.assertIsNotNone(reply.enemy[1])
        self.assertEqual(banned.complete(dragon,reply)[:2],banned.complete(dragon,banned.draft)[:2])
        fifth=Draft((*BASE,"封阳君",None))
        self.assertEqual(PickPlan(self.advisor,fifth).branch("龙珏",1),fifth)

    def test_high_team_estimate_does_not_force_a_damage_opener_or_rewrite_scores(self):
        d=Draft(mode="ban",bans=("葛叶","神无月"))
        screen=prepare(self.advisor,d,wide=True)
        def play(ally,enemy,rng,**kw):
            dragon=ally[0].species=="龙珏"
            return SimpleNamespace(outcome="win",terminal=False,score=1. if dragon else .89,turns=20)
        with patch("draft_live.play_match",side_effect=play):
            cards=refine(self.advisor,d,screen,monotonic()+3.)
        self.assertNotEqual(cards[0].species,"龙珏")
        self.assertAlmostEqual(cards[0].score,.89)
        self.assertEqual(cards[0].samples,64)
        self.assertFalse(any("固定底盘" in c.tag for c in cards))

    def test_ban_phase_cannot_cover_the_first_pick_after_timeout(self):
        s=Session(self.advisor,simulate=Mock())
        self.addCleanup(s.close)
        with patch.object(s,"queue") as queue:
            row=dict(scene="draft",match_stage="draft",match_id=1,timestamp=1.,draft_count=0)
            s.ingest(dict(row,ban_phase=True))
            self.assertTrue(queue.call_args.args[0][-1])
            s.ingest(dict(row,ban_phase=False))
            self.assertFalse(queue.call_args.args[0][-1])
            self.assertTrue(s.draft.has_ban)
        self.assertFalse(live_bans(self.advisor,Draft(),monotonic()+1))
        self.assertFalse(live_bans(self.advisor,Draft(mode="ban"),monotonic()-1))

    def test_live_bans_replan_the_trial_opener_and_compare_complete_rounds(self):
        d=Draft(mode="ban",bans=(None,BASE[1]))
        def play(ally,enemy,rng,**kw):
            self.assertEqual(kw["rank"],"duel_celebrity")
            self.assertNotIn(BASE[1],{u.species for u in (*ally,*enemy)})
            return SimpleNamespace(outcome="win",terminal=True,score=1.)
        with patch("draft_live.play_match",side_effect=play):
            cards=live_bans(self.advisor,d,monotonic()+3.)
        self.assertEqual(len(cards),3)
        for card in cards:
            self.assertEqual(card.samples,32)
            self.assertNotEqual(card.tag.split("·")[-1],card.species)

    def test_same_percent_heading_names_the_selected_hero(self):
        ui=Sidebar.__new__(Sidebar)
        ui.editor=ui.archive=None
        ui.dock=Mock()
        ui.last_revision=-1
        ui.stage="draft"
        ui.title,ui.master,ui.next=Mock(),Mock(),Mock()
        ui.buttons={}
        ui.suggestions=[Mock() for _ in range(3)]
        cards=[dict(species=n,label=n,score=.98,samples=24,tag="保留变阵空间") for n in BASE]
        for i in (1,2,5):
            ui.render(dict(stage="draft",match=1,revision=i,draft=Draft(),public=False,next_pick=i,cards=cards))
            header=ui.next.configure.call_args.kwargs["text"]
            self.assertIn("首选 "+BASE[0],header)
            self.assertIn("98%",header)


class LaneTests(unittest.TestCase):
    def setUp(self):
        # Deterministic textures stand in for non-distributed image assets.
        rng = np.random.default_rng(171)
        banner = rng.integers(0, 256, (22, 87), dtype=np.uint8)
        tiles = tuple(rng.integers(0, 256, (14, 14, 3), dtype=np.uint8) for _ in range(2))
        self.enterContext(patch("coach_capsules.four_ko_ref", return_value=banner))
        self.enterContext(patch("coach_casts.dream_icons", return_value=tiles))
        self.banner, self.tiles = banner, tiles
        self.reader=FriendlyLife()
        self.t=0.

    def step(self,missing=(),*,phase="waiting",four=False,fragment=False,layout=1,pan=False):
        frame=np.zeros((480,852,3),np.uint8)
        slots=[]
        for side,color in (("ally",(29,144,215)),("enemy",(20,33,185))):
            for i,(x,y) in enumerate(LAYOUTS[layout][side],1):
                key=f"{side}-{i}"
                slots.append(dict(slot=key))
                if key not in missing:
                    frame[y-2:y+3,x:x+66]=color
                elif fragment:
                    frame[y-2:y+3,x+8:x+20]=color
        if four:
            frame[106:128,381:468]=self.banner[:,:,None]
        row=dict(timestamp=self.t,slots=slots,camera="enemy_near",phase=phase,
                 scene_motion=dict(kind="camera_pan" if pan else "stable"))
        self.reader.update(frame,row,[])
        self.t+=.25
        return row["camera"],{s["slot"] for s in slots if s.get("life")=="dead"}

    def test_wide_and_close_views_do_not_shift_a_missing_centre_to_the_flank(self):
        for layout in (0,1):
            self.reader=FriendlyLife()
            for _ in range(6):
                view,dead=self.step(layout=layout)
            self.assertEqual(view,"ally_near")
            self.assertFalse(dead)
            centre="enemy-"+str(PICK_SEAT[2])
            for _ in range(20):
                _,dead=self.step([centre],layout=layout)
            self.assertEqual(dead,{centre})
            for _ in range(3):
                _,dead=self.step(layout=layout)
            self.assertFalse(dead)

    def test_close_centre_rows_calibrate_together_across_different_camera_heights(self):
        for back,front in ((110,148),(122,154),(145,177)):
            bars=[(402,back,.9,180),(398,front,.5,171)]
            seats=associate(bars,LAYOUTS[0],"enemy")
            self.assertEqual((seats[4][1],seats[3][1]),(back,front))
            anchors={i:bar[:2] for i,bar in seats.items()}
            self.assertEqual(set(associate(bars[1:],LAYOUTS[0],"enemy",anchors)),{3})
            self.assertEqual(set(associate(bars[:1],LAYOUTS[0],"enemy",anchors)),{4})

    def test_occlusion_and_motion_do_not_kill_a_visible_ally(self):
        for _ in range(5):
            self.step()
        for _ in range(22):
            self.assertFalse(self.step(["ally-1","enemy-1"],fragment=True)[1])
            self.assertFalse(self.step(["ally-1","enemy-1"],pan=True)[1])
        for _ in range(20):
            self.assertFalse(self.step(["ally-1","enemy-1"],fragment=True)[1])

    def test_four_ko_requires_an_exact_set_of_disappearing_lanes(self):
        lost={"enemy-1","enemy-4","enemy-5","enemy-6"}
        for _ in range(6):
            self.step()
        for _ in range(4):
            _,dead=self.step(lost,phase="cast_animation")
        self.assertFalse(dead)
        for _ in range(5):
            self.step()
        self.step(lost,phase="cast_animation",four=True)
        for _ in range(3):
            _,dead=self.step(lost)
        self.assertEqual(dead,lost)

    def test_dream_discount_needs_a_unique_visible_icon_and_respects_a_locked_button(self):
        a,d,row,seats=encounter()
        source=next(k for k,s in seats.items() if k.startswith("ally-") and s["unit"]=="神无月")
        frame=np.zeros((480,852,3),np.uint8)
        ref=self.tiles[1]
        frame[150:150+ref.shape[0],178:178+ref.shape[1]]=ref
        read_dream(frame,row,{1:(176,203,.6,1)})
        self.assertEqual(seats["ally-1"]["dream_source"],source)
        ai=BattleAdvisor(a)
        for locks,ok in (((),True),((3,),False)):
            b,_,_=ai.snapshot(dict(row,orbs={"ally":0},disabled_buttons=locks),d,seats,"ally-1",{})
            self.assertEqual("飞龙行道" in {o.skill_name for o in legal_actions(b)},ok)
        for s in seats.values():
            s.pop("dream_source",None)
            s.pop("dream_charges",None)
        frame[150:150+ref.shape[0],305:305+ref.shape[1]]=ref
        read_dream(frame,row,{1:(176,203,.6,1),2:(302,190,.5,1)})
        self.assertFalse(any("dream_source" in s for s in seats.values()))

    def test_late_mark_is_captured_before_a_single_request(self):
        a,d,row,seats=encounter()
        s=Session(a,simulate=Mock())
        self.addCleanup(s.close)
        with patch.object(s,"queue") as queue:
            row.update(countdown=20,match_stage="battle")
            s.ingest(dict(row,lane_pending=True))
            self.assertTrue(s.view()["settling"])
            seats["ally-1"].update(dream_charges=1,dream_source="ally-5")
            for t in (1.2,1.4,1.6,1.8,2.):
                s.ingest(dict(row,timestamp=t))
            self.assertEqual(queue.call_count,1)
            self.assertEqual(s.decision_slots["ally-1"]["dream_charges"],1)
            self.assertFalse(s.view()["settling"])
