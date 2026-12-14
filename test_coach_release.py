"""Deterministic fixtures for release evidence. No player files, SDK or GPU required."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from coach_queue import QueueFaces, disk, unique
from coach_release import (ManualRelease, choice, impact, landing, point_target,
                           pointer, ring_fade, selected_skill, stable_changes)
from match_actions import confirmed_action


def canvas(value=65):
    return np.full((480, 852, 3), value, np.uint8)


def seat(key="ally-2", name="测试", **extra):
    base = dict(slot=key, unit=name, identity=bool(name), registered=True, position=(300,215),
                conflict=False, life="alive", hp=.91)
    return {**base, **extra}


class MarkerTests(unittest.TestCase):
    def test_mouse_needs_bright_wedge_dark_border_and_coloured_dot(self):
        for dot in [(235,148,15), (14,135,221)]:
            im = canvas(30)
            cv.circle(im,(305,311),2,dot,-1)
            self.assertIsNone(pointer(im))
            cv.fillPoly(im,[np.array([(300,300),(300,311),(303,307),(308,307)])],(250,)*3)
            self.assertLessEqual(np.linalg.norm(np.array(pointer(im)) - (300,300)), 1.)
            im[291:320,501:520] = im[291:320,291:310]
            self.assertIsNone(pointer(im))

    def test_hover_and_one_frame_pass_are_not_a_landing(self):
        frames = [{"t":.0,"tip":(150,340)}, {"t":.25,"tip":(153,341)}, {"t":.5,"tip":(570,109)}]
        self.assertIs(landing(frames,.75),frames[1])
        self.assertIsNone(landing(frames,1.25))
        self.assertIsNone(landing(frames[1:],.75))

    def test_glare_disabled_button_and_inconsistent_hover(self):
        last = dict(row={}, t=.5, lights=[0,4,37], tip=(300,240))
        samples = [dict(last, lights=[0,4,10]),last]
        self.assertIsNone(choice(samples, last))
        samples[0]["lights"][-1] = 31
        self.assertEqual(choice(samples,last), (3, True, False))
        self.assertIsNone(choice(samples,dict(last,tip=(683,447))))
        last["row"]["disabled_buttons"] = [3]
        self.assertIsNone(choice(samples,last))

    def test_ring_must_change_and_have_expected_colour(self):
        before, post = canvas(), canvas()
        cv.circle(before,(300,268),11,(217,225,56),-1)
        self.assertIsNone(ring_fade(before,before,(302,277),"ally"))
        self.assertIsNone(ring_fade(before,post,(302,277),"enemy"))
        self.assertIsNotNone(ring_fade(before,post,(302,277),"ally"))
        before[423:464,15:57] = before[96:382,808:833] = (10,90,210)
        self.assertIsNotNone(ring_fade(before[:,:,::-1],post,(302,277),"ally"))

    def test_overlap_or_dead_never_resolves_to_a_neighbour(self):
        for bad in [dict(life="dead"), dict(conflict=True), dict(registered=False)]:
            self.assertIsNone(point_target({"slots":[seat(**bad)]},"ally",(301,277),(302,264),QueueFaces()))
        row = {"slots":[seat("enemy-3"), seat("enemy-4",position=(301,203))]}
        self.assertIsNone(point_target(row,"enemy",(301,277),(302,264),QueueFaces()))
        row["slots"][1]["position"] = None
        self.assertIsNone(point_target(row,"enemy",(301,277),(302,264),QueueFaces()))

    def test_deltas_need_same_unit_and_two_consistent_observations(self):
        before = {"slots":[seat()]}
        self.assertEqual(impact(before,{"slots":[seat(name="别的",hp=.2)]}),{})
        a = impact(before,{"slots":[seat(hp=.5, icon_keys=["x","y"])]})
        b = impact(before,{"slots":[seat(hp=.97, icon_keys=["x","z"])]})
        self.assertEqual(stable_changes(a,b), {"ally-2":{"icons":["x"]}})

    def test_obscured_edge_needs_two_coincident_ally_bars(self):
        from coach_release import flank_target
        frame = canvas()
        entry = dict(row=dict(slots=[seat("ally-1",position=None)]), frame=frame, tip=(150,345))
        bars = {1:(110,253,61,0), 2:(264,220,50,11), 5:(528,213,40,21)}
        with patch("coach_field.friendly_bars",side_effect=[bars,{},bars,bars]):
            self.assertIsNone(flank_target(entry, entry, (153,322), QueueFaces()))
            point = flank_target(entry, entry, (153,322), QueueFaces())
        self.assertEqual(point["slot_id"],"ally-1")
        self.assertEqual(point["unit"],"测试")

    def test_stance_requires_previous_cast_not_just_disabled_button(self):
        actor = "鬼王酒吞童子"
        row = dict(actor=actor,disabled_buttons=[3])
        skills = [dict(name=name,scope="enemy",slot=1) for name in ("焚天","烈焰焚天")]
        catalog = SimpleNamespace(skills={actor:skills})
        action = dict(actor=actor, side="ally",frame=2,skill="天火怒焱",confirmed=True)
        self.assertIsNone(selected_skill(row,1,catalog,[],5))
        self.assertIsNone(selected_skill(row,1,catalog,[dict(action,confirmed=False)],5))
        self.assertEqual(selected_skill(row,1,catalog,[action],5)["name"],"烈焰焚天")
        self.assertIsNone(selected_skill(dict(row,skill_paths={"子技":"1-1"}),1,catalog,[action],5))


class PipelineTests(unittest.TestCase):
    def play(self, *, actor="测试", automatic=False, side="ally", offer=True,
             has_cursor=True, scope="ally", name="施法", **extra):
        reader, faces = ManualRelease(), QueueFaces()
        turns = SimpleNamespace(hz=4,events=[])
        catalog = SimpleNamespace(skills={"测试":[dict(slot=3,name="施法",cost=3,scope=scope)]})
        before, after = canvas(80), canvas(120)
        cv.circle(before,(300,265),12,(215,225,45),-1)
        row = dict(scene="battle",turn=3,side="ally",actor="测试",panel=True,panel_owner=True,
                   skill_paths={name:"3"},auto=automatic, slots=[seat()],orbs={"ally":6})
        event = dict(turn=4,frame=4,side=side,actor=actor,basis="manual_panel_closed",
                     confirmed=False,skill=None)
        event.update(extra)
        with patch("coach_release.pointer",return_value=(301,275) if has_cursor else None), \
                patch("coach_release._flare",side_effect=lambda light,x: 34 if x>800 and offer else -20):
            for j in (1,2,3):
                reader.observe(before,dict(row,timestamp=j/4),turns,catalog,faces)
            turns.events.append(event)
            for j in (4,5,6):
                out = dict(row,timestamp=j/4,panel=False,panel_owner=False,slots=[seat(hp=.3)],
                           actions=[dict(event)],orbs={"ally":3})
                reader.observe(after,out,turns,catalog,faces)
                if j==4:
                    self.assertNotIn("release_check",event)
        self.assertEqual(out["actions"][0],event)
        return event

    def test_same_actor_across_clock_edge_requires_actual_close_and_preserves_effect(self):
        event = self.play(effect_scope="all_enemies")
        self.assertEqual(confirmed_action(event)["command_target"]["unit"],"测试")
        self.assertEqual(event["release_check"]["orb_drop"],3)
        self.assertEqual(event["release_check"]["changes"]["ally-2"]["hp"],-.61)
        self.assertNotIn("target",event)
        e = self.play(target=dict(side="enemy",unit="溅射"))
        self.assertEqual(e["target"]["unit"],"溅射")
        self.assertEqual(e["command_target"]["unit"],"测试")

    def test_no_foreign_actor_auto_enemy_spend_or_only_hp_change(self):
        for kw in (dict(actor="其他"),dict(automatic=True),dict(side="enemy"),dict(offer=False)):
            self.assertIsNone(confirmed_action(self.play(**kw)))
        self.assertNotIn("command_target",self.play(has_cursor=False))
        self.assertNotIn("command_target",self.play(scope="all_enemies"))
        self.assertNotIn("command_target",self.play(confirmed=True,skill="已有可靠标题"))


class PublicReaderTests(unittest.TestCase):
    def test_auto_viewport_without_template_keeps_original_frame(self):
        from live_pipeline import Viewport
        image = canvas()
        circles = np.array([[[40., 30., 20.]]])
        with patch("decision_viewport._counter_eight", side_effect=FileNotFoundError), \
                patch("decision_viewport.cv.HoughCircles", return_value=circles):
            viewport = Viewport()
            viewport.models = []
            self.assertTrue(np.array_equal(viewport.frame(image, 0.), image))
            self.assertTrue(np.array_equal(viewport.frame(image, 1.), image))

    def test_standard_fire_needs_consistent_bounded_counter_not_a_bare_digit(self):
        from decision_state import hud_balance
        def counter(*values):
            def recognize(crops):
                self.assertEqual(len(crops), 3)
                return ([(value, .97 if value != "6/8" else .52) for value in values], 0.)
            return hud_balance(canvas(), recognize)
        self.assertEqual(counter("0/8", "0／8", "6/8"),
                         dict(current=0, maximum=8, progress=None))
        self.assertEqual(counter("8/8", "8 / 8", "")["current"], 8)
        for marks in (("5/8", "5/8", "3/8"), ("9/8", "9/8", "1/8"),
                      ("6/8", "6/8", ""), ("7", "7", "7/8"), ("3/3", "3/3", "3/3")):
            self.assertIsNone(counter(*marks))

    def test_confirm_counter_on_distinct_frames_without_carrying_between_turns(self):
        from coach_vision import CoachReads
        probe = CoachReads().stable_balance
        first, next_value = dict(current=3), dict(current=5)
        self.assertIsNone(probe(1, 1., first))
        self.assertIsNone(probe(1, 1.2, first))
        self.assertIsNone(probe(1, 1.5, next_value))
        self.assertEqual(probe(1, 2., next_value), next_value)
        self.assertIsNone(probe(2, 2.5, next_value))
        self.assertIsNone(probe(2, 4., next_value))
        self.assertIsNone(probe(2, 4.5, None))
        self.assertIsNone(probe(2, 5., next_value))

    def test_first_stable_fire_sample_already_includes_confirmed_wishes(self):
        from coach_vision import CoachReads
        reader = CoachReads()
        vision = SimpleNamespace(templates={}, rec=True, hud=SimpleNamespace(recognize=None))
        def sample(stamp, turn=2, **extra):
            row = dict(orbs={}, slots=[seat(name="因幡辉夜姬", **extra)])
            reader.read_resources(vision, canvas(), row, turn, stamp, True)
            return row
        with patch("coach_vision.hud_balance", return_value=dict(current=0, progress=None)), \
                patch("coach_vision.wish_crescents", return_value=4):
            first = sample(3.)
            self.assertFalse(first["orbs"])
            self.assertNotIn("wish_orbs", first)
            second = sample(3.5)
            self.assertEqual((second["orbs"], second["wish_orbs"]), ({"ally": 0}, 4))
            self.assertNotIn("wish_orbs", sample(4., life="dead"))
            self.assertNotIn("wish_orbs", sample(4.5, turn=3))

    def test_current_ally_can_use_draft_cards_only_in_a_manual_turn(self):
        q = QueueFaces()
        q.cards = {"ally-2": None, "ally-3": None, "enemy-2": None}
        sample = dict(side="ally", panel=True, slots=[seat()])
        roster = {"ally-2": "测试"}
        scores = {"ally-2": .93, "ally-3": .68, "enemy-2": .93}
        with patch.object(q, "holder_scores", return_value=scores):
            self.assertEqual(q.draft_holder(canvas(), sample, roster), ("ally-2", "测试"))
            for change in (dict(auto=True), dict(panel=False), dict(side="enemy"),
                           dict(nonstandard=True), dict(skill_conflict=True), dict(actor="另一个"),
                           dict(slots=[seat(life="dead")]), dict(slots=[seat(conflict=True)])):
                self.assertIsNone(q.draft_holder(canvas(), {**sample, **change}, roster))
            self.assertIsNone(q.draft_holder(canvas(), sample, {}))
            scores["ally-3"] = .91
            self.assertIsNone(q.draft_holder(canvas(), sample, roster))
            scores.update({"ally-3": .7, "enemy-2": .99})
            self.assertIsNone(q.draft_holder(canvas(), sample, roster))

    def test_missing_evidence_explains_waiting_state(self):
        from coach_session import input_hint
        active = dict(side="ally", phase="waiting", panel=True)
        self.assertIn("自检", input_hint(dict(ocr_backend="未启用"), {}))
        self.assertIn("自动", input_hint(dict(auto=True), {}))
        self.assertIn("敌方", input_hint(dict(side="enemy"), {}))
        self.assertIn("技能栏", input_hint({}, {}))
        self.assertIn("翻牌", input_hint(active, {}))
        self.assertIn("行动者", input_hint(active, {"ally-2": seat()}))


class QueueTests(unittest.TestCase):
    def test_two_frames_nearest_disk_even_if_bar_is_disputed(self):
        q = QueueFaces()
        self.assertIsNone(unique({"a":.89,"b":.87},.80,.08))
        im = canvas()
        a = np.random.default_rng(57).integers(10,242,(22,22,3),dtype=np.uint8)
        im[280:302,809:831] = a
        q.cards["ally-2"] = disk(im,820,291,11)[None,:]
        row = dict(timestamp=1.,scene="battle",actor="其他",panel=True,panel_owner=True,
                   slots=[seat(conflict=True)],picks={"ally":{1:"测试"}},side="ally")
        self.assertIsNone(q.identity(row,"ally-2"))
        q.observe(im,row)
        self.assertNotIn("rail_front",row)
        row["timestamp"] += .25
        q.observe(im,row)
        self.assertEqual(row["rail_front"],("ally","测试"))
        self.assertTrue(row["slots"][0]["conflict"])
        im[252:274,809:831] = a
        im[280:302,809:831] = 0
        with patch("coach_queue.local_faces",return_value={}):
            self.assertIsNone(q.first(im,row))

    def test_flash_needs_current_confirmation_and_cannot_bridge_a_new_actor(self):
        good = ("enemy", "对手", "enemy-2")
        reader = QueueFaces()
        im = canvas()
        def observe(t, actor="甲"):
            row = dict(timestamp=t,scene="battle",side="ally",actor=actor,panel=True,panel_owner=True)
            reader.observe(im, row)
            return row.get("rail_front")
        with patch.object(reader,"first",side_effect=[good,None,good,good,None,good]):
            self.assertIsNone(observe(1.))
            self.assertIsNone(observe(1.25))
            self.assertEqual(observe(1.5),good[:2])
            self.assertIsNone(observe(1.75,"乙"))
            self.assertIsNone(observe(2.,"乙"))
            self.assertIsNone(observe(2.5,"乙"))

    def test_delayed_name_does_not_rewrite_prior_snapshot(self):
        q = QueueFaces()
        q.learned["ally-2"] = "后见"
        event = dict(turn=2, frame=30, confirmed=True,release_check={"button":3},
                     command_target=dict(side="ally",slot_id="ally-2"))
        frozen = dict(event)
        row = dict(timestamp=12,slots=[seat(name=None)],actions=[dict(event)])
        q.backfill(row,[event])
        self.assertEqual(event["command_target"]["unit"],"后见")
        self.assertEqual(row["actions"][0]["release_check"]["named_at"],12)
        self.assertNotIn("unit",frozen["command_target"])
        self.assertNotIn("named_at",frozen["release_check"])
        self.assertIsNone(QueueFaces().identity(row,"ally-2"))


if __name__ == "__main__":
    unittest.main()
