"""Synthetic player HUD and continuous attrition regressions, with no personal imagery."""
from random import Random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from attention_clock import side_of
from coach_skills import SkillMenu
from coach_state import BattleAdvisor, highlight, observed_slots
from coach_ui import board
from decision_evidence import BUTTON_X
from decision_public_icons import _vector
from draft_advisor import Draft
from live_life import SeatLife
from live_manual import player_menu
from live_pipeline import LiveTurns
from match_tracker import MatchTracker
from test_live_coach import advisor


class PlayerMenuCases(unittest.TestCase):
    def test_gold_theme_enemy_rim_and_missing_face_share_one_player_input(self):
        turns=LiveTurns(4)
        face=dict(x=821,y=335,radius=22,y_norm=.7,colour="red",unit=None,vector=np.array([1.,0.]))
        for n in range(7):
            hud=dict(frame=n,panel=True,countdown=14-n//4,toggle="手动")
            sample=dict(frame=n,seats=[],scene_motion={})
            current=face.copy() if n>=2 else None
            turns.step(n,current,[current] if current else [],hud,sample,[],1)
            self.assertEqual((turns.turn,turns.side,turns.phase),(1,"ally","waiting"))
        self.assertEqual(side_of(turns.active),"enemy")
        turns.player_actor="神无月"
        red=face|dict(unit="葛叶")
        for n in range(7,12):
            turns.step(n,red,[red],hud|dict(frame=n),dict(frame=n,seats=[]),[],1)
        self.assertEqual((turns.side,turns.actor),("ally","神无月"))
        for change in (dict(toggle="自动"),dict(auto_cards=["妖术"]),dict(exit_dialog=True),dict(controlled_enemy=True)):
            self.assertFalse(player_menu(hud|change))

    def test_stable_fast_menu_without_timer(self):
        turns=LiveTurns(4)
        for n in (0,1):
            turns.step(n,None,[],dict(frame=n,panel=True,toggle="手动"),dict(frame=n,seats=[]),[],1)
        self.assertEqual((turns.side,turns.turn),("ally",1))

    def test_three_unknown_skin_buttons_resolve_closed_seat_and_highlight(self):
        frame=np.random.default_rng(4).integers(0,256,(480,852,3),dtype=np.uint8)
        names=("捕梦","织梦曲","美梦赐予")
        refs=[dict(owner="神无月",name=n) for n in names]
        vecs=[_vector(cv.cvtColor(frame[433:464,x-15:x+16],cv.COLOR_BGR2GRAY)) for x in BUTTON_X[-3:]]
        menu=SkillMenu()
        menu.tried=True
        menu.art=SimpleNamespace(rows=refs,references=np.array(vecs)[:,None,:])
        skills=[dict(name=n,slot=i,kind="被动" if i==2 else "技能") for i,n in enumerate(names,1)]
        vision=SimpleNamespace(catalog=SimpleNamespace(skills={"神无月":skills}),rec=None)
        seats={"ally-5":"神无月","ally-1":"封阳君","ally-4":"神乐"}
        with patch("coach_skills.measure",return_value=(813,65,446,27)), patch("coach_skills.normalize_buttons",return_value=frame):
            self.assertEqual(menu.identify(vision,frame,seats),("ally-5","神无月"))
            self.assertIsNone(menu.identify(vision,frame,dict(seats,**{"ally-2":"神无月"})))
            self.assertIsNone(menu.identify(vision,frame,{"ally-1":"封阳君"}))
        self.assertEqual(menu.paths["ally-5","神无月"]["美梦赐予"],"3")
        bank=MatchTracker.__new__(MatchTracker)
        bank.menu_refs={};bank.remember_actor=Mock()
        face={"vector":np.array([0.,1.])}
        bank.remember_menu(("ally-5","神无月"),face,frame)
        self.assertEqual(bank.menu_actor(face,seats),("ally-5","神无月"))
        self.assertIsNone(bank.menu_actor(face,{"ally-5":"阎魔"}))
        a=advisor()
        draft=Draft(ally=("封阳君","阎魔","神无月",None,None),commander="神乐")
        row=dict(slots=[],match_id=1,turn=1,orbs={"ally":8},skill_paths=menu.paths["ally-5","神无月"])
        slots=observed_slots(row,draft,a)
        # Prime the floor from an earlier clear view, as a real draft-to-battle track does.
        for key,v in slots.items():
            v.update(unit=v.get("unit") or ("神乐" if key.endswith("-4") else "阎魔"),registered=True,identity=True,hp=1.)
        report=BattleAdvisor(a).advise(row,draft,slots,"ally-5",{},seed=1)
        self.assertIn(2,report["locked"])
        choice=report["choices"][0]
        self.assertIn(choice["path"],("1","3"))
        self.assertEqual(highlight(choice,slots)["name"],slots[choice["target_key"]]["unit"])


    def test_short_labels_and_matching_gear_confirm_but_a_single_generic_label_cannot(self):
        frame=np.zeros((480,852,3),np.uint8)
        seats={"ally-5":"神无月","ally-3":"封阳君","ally-4":"神乐"}
        menu=SkillMenu()
        menu.tried=True
        reads=[("",0),("伤害",.95),("减伤",.96),("鬼火",.97),("",0),("",0),("被动",.97),("",0)]
        vision=SimpleNamespace(catalog=None,rec=True,hud=Mock())
        vision.hud.recognize.return_value=(reads,0)
        with patch("coach_skills.measure",return_value=(813,65,446,27)), patch("coach_skills.normalize_buttons",return_value=frame):
            self.assertIsNone(menu.identify(vision,frame,seats))
            self.assertEqual(menu.identify(vision,frame,seats,"共潜",{"神无月":{"共潜"}}),("ally-5","神无月"))
            reads[2]=("",0)
            self.assertIsNone(menu.identify(vision,frame,seats,"共潜",{"神无月":{"共潜"}}))


    def test_header_keeps_full_name_at_minimum_and_default_width(self):
        import tkinter as tk
        from coach_ui import Sidebar
        try:
            root=tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        self.addCleanup(root.destroy)
        with patch("coach_ui.Desktop"):
            ui=Sidebar(root,Mock(),SimpleNamespace(mode="auto",no_dock=True,simulate_video=False),reset_match=Mock())
        ui.title.configure(text="敌方·天剑韧心鬼切")
        for width in (245,352):
            root.geometry(f"{width}x605+16000+16000")
            root.update()
            self.assertGreaterEqual(ui.title.winfo_width(),ui.title.winfo_reqwidth())
            self.assertLessEqual(ui.title.winfo_rooty()+ui.title.winfo_height(),ui.reset_button.winfo_rooty()+1)


class LifeCases(unittest.TestCase):
    def test_a_hidden_camera_keeps_the_confirmed_death_until_revive_or_next_match(self):
        with patch("match_tracker.IconIndex"):
            tracker=MatchTracker()
        slot=dict(slot_id="ally-1",side="ally",unit="神无月",status="unseen",kind="shikigami")
        tracker.logical_seats["ally:1"]=slot
        tracker.observe_occupant("ally","ally-1","defeated")
        tracker.slots=[]
        self.assertEqual(tracker.snapshot()["declared_life"],{"ally-1":"defeated"})
        tracker.observe_occupant("ally","ally-1","revived")
        self.assertEqual(tracker.snapshot()["declared_life"],{"ally-1":"alive"})
        tracker.reset_match()
        self.assertEqual(tracker.snapshot()["declared_life"],{})

    def test_contiguous_independent_absence_death_display_sim_and_revival(self):
        frame=np.indices((480,852))[1].astype(np.uint8)
        frame=cv.cvtColor(frame,cv.COLOR_GRAY2BGR)
        tracker=MatchTracker.__new__(MatchTracker)
        tracker.logical_seats={}
        for key,name in (("ally-1","阎魔"),("ally-2","神无月"),("enemy-2","葛叶"),("enemy-3","封阳君")):
            side=key.split("-")[0]
            tracker.logical_seats[key]=dict(slot_id=key,side=side,unit=name,generation=1,kind="shikigami",status="unseen")
        tracker.snapshot=lambda:dict(slots=[tracker._public(s) for s in tracker.logical_seats.values()],camera_view="ally_near")
        life=SeatLife(4)
        all_keys=list(tracker.logical_seats)
        missing=("ally-1","enemy-2")
        def sample(n,kind="stable",*,all_present=False,queue=True,held=False,reads=()):
            present=all_keys if all_present else [k for k in all_keys if k not in missing]
            bars=[dict(slot_id=k,registered=True,hp_px=38) for k in present]
            points=[dict(unit=tracker.logical_seats[k]["unit"]) for k in present]
            if held:points.append(dict(unit=None))
            life.update(tracker,n*.25,frame,bars,points,points[-1] if queue else None,dict(kind=kind),{},reads)
        def state(k):return tracker._public(tracker.logical_seats[k])["life_state"]
        sample(0,all_present=True)
        for n in range(1,7):sample(n)
        self.assertNotEqual(state("ally-1"),"defeated")
        sample(7,"camera_pan")
        for n in range(8,15):sample(n,held=True)
        sample(15,queue=False)
        tracker.logical_seats["ally-1"]["occupant_state"]="feigned"
        for n in range(16,23):sample(n)
        self.assertNotEqual(state("ally-1"),"defeated")
        tracker.logical_seats["ally-1"].pop("occupant_state")
        sample(23,all_present=True)
        for n in range(24,31):sample(n)
        self.assertEqual([state(k) for k in missing],["defeated","defeated"])
        a=advisor();draft=Draft(commander="神乐")
        row=dict(match_id=1,orbs={"ally":5},slots=[dict(slot=k,unit=s["unit"],registered=True,
                 identity=True,hp=1.,shield=.5,life="dead" if state(k)=="defeated" else "alive")
                 for k,s in tracker.logical_seats.items()])
        slots=observed_slots(row,draft,a)
        battle,_,_=BattleAdvisor(a).snapshot(row,draft,slots,"ally-2",{})
        for k in missing:
            self.assertNotIn(k,battle._gauges)
            self.assertEqual((battle.hp_of(k),battle.shield_of(k)),(0.,0.))
        canvas=Mock();canvas.winfo_width.return_value=352;canvas.winfo_height.return_value=500
        board(canvas,dict(slots=slots,mark={},result={},side="ally"))
        self.assertEqual(sum(c.kwargs.get("text")=="✕" for c in canvas.create_text.call_args_list),2)
        sample(31,all_present=True,reads=[dict(name="归源术",target_slot="ally-1")])
        self.assertEqual([state(k) for k in missing],["alive","alive"])
        for n in range(32,43):sample(n)
        self.assertEqual([state(k) for k in missing],["alive","defeated"])
        sample(43,all_present=True)
        for n in range(44,51):sample(n)
        self.assertEqual(state("ally-1"),"defeated")
