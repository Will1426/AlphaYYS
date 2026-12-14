"""Causal next-disk tests. No recordings, private templates or clocks required."""
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from coach_queue import QueueFaces, disk, _RIM
from coach_field import FriendlyLife


def rail(seed=1):
    rng = np.random.default_rng(seed)
    frame = np.full((480,852,3),75,np.uint8)
    for y in (126,154,236,264,291):
        frame[y-11:y+11,809:831] = rng.integers(5,245,(22,22,3),dtype=np.uint8)
    frame[276:306,805:835][_RIM] = (20,36,170)
    return frame


def scan(q, f, t, **kwargs):
    row = dict(timestamp=t, match_id=8, turn=4, scene="battle", panel=True, panel_owner=True,
               countdown=14, actor="我方", side="ally", slots=[], rail=[])
    row.update(kwargs)
    q.observe(f, row)
    return row


class Front(unittest.TestCase):
    def setUp(self):
        self.f = rail()
        self.v = disk(self.f,820,291,11)
        local = patch("coach_queue.local_faces", return_value={})
        client = patch("coach_queue.client_faces", return_value=None)
        self.local = local.start()
        self.client = client.start()
        self.addCleanup(local.stop)
        self.addCleanup(client.stop)

    def test_no_draft_enemy_portrait_without_floor_is_order_only(self):
        self.client.return_value = np.array(["鬼王酒吞童子",""]),np.stack([self.v,-self.v])
        q = QueueFaces()
        slots = [dict(slot="ally-2",unit="鬼王酒吞童子",identity=True,life="alive")]
        self.assertNotIn("rail_front",scan(q,self.f,0.,slots=slots))
        out = scan(q,self.f,.25,slots=slots)
        self.assertEqual(out["rail_front"],("enemy","鬼王酒吞童子"))
        self.assertIsNone(out["rail_front_slot"])
        self.assertEqual(out["rail"],[])
        self.assertEqual(len(out["slots"]),1)

    def test_ambiguous_or_unmapped_reference_vetoes_a_guess(self):
        for names in (["甲","乙"],["甲",""],["","乙"]):
            self.client.return_value = np.array(names),np.stack([self.v,self.v])
            self.assertIsNone(QueueFaces().first(self.f,{}))
        self.client.return_value = np.array(["","甲"]),np.stack([self.v,-self.v])
        self.assertIsNone(QueueFaces().first(self.f,{}))
        self.client.return_value = np.array(["甲","甲"]),np.stack([self.v,self.v])
        self.assertEqual(QueueFaces().first(self.f,{}),("enemy","甲",None))
        self.f[276:306,805:835][_RIM] = 75
        self.assertIsNone(QueueFaces().first(self.f,{}))

    def test_floor_proof_is_independent_of_the_two_portrait_votes(self):
        self.local.return_value = {"甲":self.v}
        seat = dict(slot="enemy-1",unit="甲",identity=True,life="alive")
        q = QueueFaces()
        scan(q,self.f,0.)
        self.assertIsNone(scan(q,self.f,.25,slots=[seat])["rail_front_slot"])
        self.assertEqual(scan(q,self.f,.5,slots=[seat])["rail_front_slot"],"enemy-1")
        for update in (dict(life="dead"),dict(life_proof="rail_conflict"),dict(conflict=True)):
            self.assertEqual(q.first(self.f,dict(slots=[dict(seat,**update)])),("enemy","甲",None))

    def test_no_reuse_of_name_already_locked_to_another_pick(self):
        q = QueueFaces()
        q.cards["enemy-2"] = self.v[None]
        self.client.return_value = np.array(["甲",""]),np.stack([self.v,-self.v])
        self.assertEqual(q.first(self.f,dict(picks={"enemy":{2:"甲"}})),("enemy",None,"enemy-2"))
        self.assertEqual(q.first(self.f,dict(picks={"enemy":{1:"乙"}})),("enemy","乙","enemy-2"))

    def confirmed(self):
        q = QueueFaces()
        q.cards["enemy-3"] = self.v[None]
        q.inferred["enemy-3"] = "八岐大蛇"
        self.args = dict(picks={"enemy":{2:"八岐大蛇"}})
        scan(q,self.f,0.,**self.args)
        self.assertEqual(scan(q,self.f,.25,**self.args)["rail_front"],("enemy","八岐大蛇"))
        self.gap = self.f.copy()
        self.gap[276:306,805:835] = 70
        return q

    def test_confirmed_disappearance_and_zoom_never_extend_ttl(self):
        q = self.confirmed()
        held = scan(q,self.gap,.5,**self.args)
        self.assertEqual(held["rail_front_slot"],"enemy-3")
        self.assertTrue(held["rail_front_held"])
        self.assertNotIn("rail_front",scan(q,self.gap,.75,**self.args))
        q = self.confirmed()
        zoom = self.gap.copy()
        zoom[277:305,806:834] = cv.resize(self.f[280:302,809:831],(28,28))
        self.assertTrue(scan(q,zoom,.5,**self.args).get("rail_front_held"))
        self.assertEqual(scan(q,self.f,.75,**self.args)["rail_front"],("enemy","八岐大蛇"))

    def test_gate_rejects_movement_different_portrait_and_untextured_rail(self):
        for mode in ("movement","different","blank_neighbours"):
            with self.subTest(mode=mode):
                q = self.confirmed()
                if mode == "movement":
                    self.gap[90:275] = rail(5)[90:275]
                elif mode == "different":
                    self.gap[280:302] = rail(6)[280:302]
                else:
                    self.f[90:275] = 75
                    q = self.confirmed()
                self.assertNotIn("rail_front",scan(q,self.gap,.5,**self.args))

    def test_same_actor_new_turn_countdown_reset_or_conflict_cancels_hold(self):
        for diff in (dict(actor="换人"),dict(turn=5),dict(match_id=9),dict(panel=False),
                     dict(auto=True),dict(countdown=20),dict(skill_conflict=True),
                     dict(rail=[dict(y=.608,unit="乙",side="enemy")])):
            q = self.confirmed()
            self.assertNotIn("rail_front",scan(q,self.gap,.5,**self.args,**diff))
        q = self.confirmed()
        self.assertNotIn("rail_front",scan(q,self.gap,.1,**self.args))

    def test_timer_ocr_jump_keeps_a_visible_independently_matched_disk(self):
        q = self.confirmed()
        row = scan(q,self.f,.5,countdown=15,**self.args)
        self.assertEqual(row["rail_front"],("enemy","八岐大蛇"))
        scan(q,self.f,.75,countdown=5,**self.args)
        row = scan(q,self.f,1.,countdown=15,**self.args)
        self.assertEqual(row["rail_front"],("enemy","八岐大蛇"))
        self.assertNotIn("rail_front_held",row)

    def test_missing_ally_six_and_disputed_identity_stay_unknown(self):
        life = FriendlyLife()
        life.state["ally-6"] = dict(seen=True,dead=True,return_view=(0,),hits=0)
        seat = dict(slot="ally-6",unit="神无月",identity=True,life="dead",life_proof="lane")
        row = dict(panel_owner=True,panel=True,actor_slot="ally-6",actor="神无月",slots=[seat],
                   rail_witness=["ally-6"],rail_front=("ally","神无月"),rail_front_slot="ally-6",
                   rail=[dict(y=.608,side="ally",unit="神无月"),dict(y=.5,side="ally",unit="乙")])
        life.verify_rail(row)
        life.actor(row)
        self.assertEqual(seat["life"],"unknown")
        self.assertIsNone(row["actor_slot"])
        self.assertIsNone(row["rail_front_slot"])
        self.assertEqual(row["rail_front"],("ally","神无月"))
        self.assertEqual([p["unit"] for p in row["rail"]],["乙"])
        self.assertIsNone(seat["hp"])
        self.assertTrue(life.state["ally-6"]["rail_dispute"])
