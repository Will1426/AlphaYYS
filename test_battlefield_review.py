"""Synthetic cues for camera motion and the last selected button on native frames."""
import unittest
from collections import defaultdict
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

import arena_motion
from decision_match_appearance import MatchAppearance
from decision_preclick_panel import last_border_candidate
from match_tracker import MatchTracker, keypoints
from panel_profile import BUTTON_X
from replay_viewport import FULL


class CameraMotion(unittest.TestCase):
    def setUp(self):
        self.first=np.random.default_rng(41).integers(0,256,(240,426),dtype=np.uint8)
        self.shifted=cv.warpAffine(self.first,np.float32([[1,0,5],[0,1,3]]),(426,240))

    def test_whole_field_can_move_under_still_hud(self):
        self.shifted[:24]=self.first[:24]
        self.shifted[:,-32:]=self.first[:,-32:]
        self.assertEqual(arena_motion.measure(self.first,self.shifted)["kind"],"field_motion")

    def test_static_or_local_animation_and_insufficient_texture(self):
        self.assertEqual(arena_motion.measure(self.first,self.first)["kind"],"stable")
        field=self.first.copy()
        field[72:177,68:164]=self.shifted[72:177,68:164]
        self.assertNotEqual(arena_motion.measure(self.first,field)["kind"],"field_motion")
        blank=np.zeros_like(field)
        self.assertEqual(arena_motion.measure(blank,blank)["kind"],"unresolved")

    def test_pan_preserves_named_bar_or_caption_evidence(self):
        signals=[{"type":"hp","registered":True,"normalized_bar":True},{"type":"number","registered":True},
                 {"type":"new_status","registered":True},{"type":"shield","registered":True},
                 {"type":"resist","registered":False}]
        before=[{"bound":True,"unit":"甲","signals":signals},{"bound":False,"unit":None,"signals":signals}]
        self.assertEqual(arena_motion.target_evidence(before,False),before)
        kept=arena_motion.target_evidence(before,True)
        self.assertEqual([s["type"] for s in kept[0]["signals"]],["hp","number"])
        self.assertEqual(len(kept),1)
        self.assertEqual(len(before[0]["signals"]),5)


class RecolouredSeat(unittest.TestCase):
    def test_locked_seat_retains_name_and_source_even_if_blue_body_matches_someone_else(self):
        tracker=MatchTracker.__new__(MatchTracker)
        tracker._roster=lambda side:["甲","乙"]
        seat={"slot_id":"enemy-2","logical_id":"enemy:2","side":"enemy","status":"visible",
              "unit":"甲","generation":1,"name_source":"unique_active_caption_at_hp_track"}
        tracker.slots=[seat]
        self.assertFalse(tracker.bind_appearance("enemy","enemy-2","乙",.9,.1))
        self.assertTrue(tracker.bind_appearance("enemy","enemy-2","甲",.9,.1))
        self.assertEqual((seat["unit"],seat["name_source"]),("甲","unique_active_caption_at_hp_track"))

    def test_achromatic_draft_geometry_survives_a_synthetic_ice_tint(self):
        rng=np.random.default_rng(79)
        def pattern():
            image=np.full((120,120,3),35,np.uint8)
            for _ in range(30):
                center=tuple(map(int,rng.integers(8,112,2)))
                cv.circle(image,center,int(rng.integers(2,9)),tuple(map(int,rng.integers(70,250,3))),-1)
            return image
        first,other=pattern(),pattern()
        tinted=cv.addWeighted(first,.58,np.full_like(first,(248,195,100)),.42,0)
        tracker=MatchTracker.__new__(MatchTracker)
        tracker._roster=lambda side:["甲","乙"]
        tracker.draft_shapes={("enemy","甲"):[(0,keypoints(first))],("enemy","乙"):[(0,keypoints(other))]}
        self.assertEqual(tracker._shape_name(tinted,"enemy"),"甲")

    def test_conflicting_appearance_cannot_veto_or_name_a_seat_by_majority(self):
        reader=MatchAppearance.__new__(MatchAppearance)
        reader.match=1
        reader.model=True
        reader.refs={("enemy","甲"):[(0,"甲")],("enemy","乙"):[(0,"乙")]}
        reader.history=defaultdict(list)
        reader.last_read=-100
        reader.fit=lambda q,r:float(q==r)
        tracker=Mock(match_id=1)
        slots=[{"side":"enemy","slot_id":"enemy-"+str(i),"generation":1,"xy":[100*i,170],
                "hp_anchor_observed":True,"status":"visible"} for i in (1,2)]
        tracker.snapshot.return_value={"roster":{"enemy":["甲","乙"]},"slots":slots}
        frame=np.zeros((480,852,3),np.uint8)
        for t,names in [(0,["甲","乙"]),(3,["乙","甲"]),(6,["乙","甲"]),(9,["乙","甲"])]:
            reader.encode=lambda images:names
            reader.field(tracker,t,frame)
        tracker.bind_appearance.assert_not_called()


class LastButton(unittest.TestCase):
    def read(self,votes,gap=None):
        rows=[{"x":x,"slot":i,"appearance":"visible"} for i,x in enumerate(BUTTON_X[-3:],1)]
        # Three artificial icon rims. 0 denotes closed, -1 denotes ambiguous light on both skills.
        native={(i-4)/30:np.full((1,1),i,dtype=np.uint8) for i in range(len(votes)) if i!=gap}
        def rim(image,x):return (1.,1.) if votes[int(image[0,0])]!=0 else (0.,0.)
        def contrast(image,x):
            vote=votes[int(image[0,0])]
            return 40. if (vote==-1 or vote==BUTTON_X.index(x)) else -4.
        with patch("decision_preclick_panel._read_button",side_effect=rim), \
             patch("decision_preclick_panel._flank_light",side_effect=lambda f:f), \
             patch("decision_preclick_panel._flare",side_effect=contrast):
            return last_border_candidate(native,1.,30,rows,FULL,None,{})

    def test_late_change_before_witnessed_close_wins_as_candidate_only(self):
        hit=self.read([1,1,3,3,0,0])
        self.assertEqual((hit["slot"],hit["last_visible_frame"],hit["first_closed_frame"],hit["status"]),(3,29,30,"uncertainty"))

    def test_ambiguous_cut_reappearing_row_or_gap_abstains(self):
        for votes,gap in [([1,1,1,-1,0,0],None),([1,1,1,3,0,0],None),([1,1,1,3,3,3],None),
                          ([1,1,0,0,1,1,0,0],None),([1,1,3,3,0,0],2),([1,1,1,1,0],None)]:
            with self.subTest(votes=votes,gap=gap):
                self.assertIsNone(self.read(votes,gap))
