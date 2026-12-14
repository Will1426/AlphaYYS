"""Deterministic checks for portable recognition (no recordings or user profile)."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import vision_reference as refs


class BundledCalibration(unittest.TestCase):
    def test_diagnostics_distinguish_missing_resource(self):
        import json
        import alpha_desktop
        with TemporaryDirectory() as folder, patch.object(alpha_desktop, "ROOT", Path(folder)), \
                patch("alpha_desktop.subprocess.run"):
            path = Path(folder) / "results" / "runtime-check.json"
            path.parent.mkdir()
            data = dict(selected="CPU", digits_ms=4, references=False)
            path.write_text(json.dumps(data),encoding="utf8")
            self.assertIn("未加载", alpha_desktop.check_recognition())
            data.update(references=True, skills=824, portraits=1342, soul_vectors=6225, anchors=13)
            path.write_text(json.dumps(data),encoding="utf8")
            self.assertIn("技能 824", alpha_desktop.check_recognition())

    def test_exact_pack_only(self):
        from check_opensource_clean import inspect
        path = Path(refs.__file__).with_name(refs.FILE)
        blob = path.read_bytes()
        self.assertIsNone(inspect(refs.FILE, blob))
        self.assertIsNotNone(inspect("test.py", blob))
        with TemporaryDirectory() as root:
            bad = Path(root) / refs.FILE
            self.assertEqual(refs.load(bad), {})
            bad.write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
            self.assertIsNotNone(inspect(refs.FILE, bad.read_bytes()))
            self.assertEqual(refs.load(bad), {})

    def test_centred_features(self):
        for kind, expected in (("rail",(1382,936)), ("states",(604,588)),
                               ("soul",(6225,336)), ("card",(1342,444)), ("skill",(824*45,144))):
            x = refs.vectors(kind)
            self.assertEqual(x.shape, expected)
            self.assertFalse(x.flags.writeable)
            self.assertTrue(np.isfinite(x).all())
            self.assertLessEqual(np.linalg.norm(x,axis=1).max(),1.00001)
        self.assertEqual(len(refs.anchors()), 13)
        self.assertNotIn("costume", refs.anchors())

    def test_rivals_and_positive_allowlists(self):
        from coach_queue import client_faces
        from coach_client_index import client_index
        from coach_state_icons import atlas, WANTED
        names, x = client_faces()
        self.assertEqual(len(names),len(x))
        self.assertEqual(sum(bool(n) for n in names),29)
        names, x, allowed = atlas()
        self.assertEqual({names[i] for i in allowed}, WANTED)
        self.assertEqual(len(x),604)
        self.assertEqual(len(allowed),15)
        self.assertEqual([len(d) for d in client_index()],[301,869])

    def test_menu_does_not_need_source_files(self):
        from coach_skills import SkillMenu, icon_levels
        menu = SkillMenu()
        menu.prepare(object())
        self.assertEqual(len(menu.art.rows),824)
        self.assertEqual(menu.art.references.shape,(824,45,144))
        for row in menu.art.rows:
            self.assertNotIn("luma_grid_b64",row)
            self.assertNotIn("image_url",row)
            self.assertTrue(0 <= icon_levels(row)[0] <= 255)
        self.assertIsNone(menu.read_panel(np.zeros((480,852,3),np.uint8),1.,{}))

    def test_shifted_four_button_balance(self):
        from decision_state import read_orbs
        frame = np.zeros((480,852,3),np.uint8)
        ref = refs.anchors()["battle_orbs"]
        def ocr(_):
            return [[("4/8",.99)]]
        for x in (308,378):
            frame[:] = 0
            frame[461:461+ref.shape[0],x:x+ref.shape[1]]=ref[:,:,None]
            result = read_orbs(frame,ocr)
            self.assertEqual(result["current"],4)
            self.assertEqual(result["anchor_xy"],[x,461])
        self.assertIsNone(read_orbs(frame,lambda _: [[("4/8",.70)]])["current"])

    def test_blank_card_never_supplies_a_seat(self):
        from coach_queue import QueueFaces
        cards = QueueFaces()
        row = dict(side="ally",panel=True,slots=[])
        self.assertIsNone(cards.draft_holder(np.zeros((480,852,3),np.uint8),row,{}))
