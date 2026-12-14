import sqlite3
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
from attention_readouts import LocalReads
from equipment_icons import beam_seat, circular_badge, clear_background, development_crops, equipment_result, inner_vector


class EquipmentSignalsTest(unittest.TestCase):
    def test_square_status_tile_with_round_art_is_not_a_floating_icon(self):
        from equipment_icons import popup_rim
        img=np.full((90,140,3),85,dtype=np.uint8)
        cv.circle(img,(60,42),11,(255,175,75),2,cv.LINE_AA)
        cv.circle(img,(60,42),5,(120,80,200),-1)
        self.assertTrue(popup_rim(img,(49,31,72,54)))
        cv.rectangle(img,(47,29),(73,55),(10,10,10),2)
        cv.rectangle(img,(74,29),(99,55),(12,12,12),2)
        self.assertFalse(popup_rim(img,(49,31,72,54)))

    def test_adjacent_large_red_rim_cannot_fill_the_empty_equipment_slot(self):
        image = np.full((480,852,3), (95,164,188), np.uint8)
        face = {"x":826, "y":320, "radius":24}
        cv.circle(image,(826,320),25,(44,62,173),5,cv.LINE_AA)
        cv.fillConvexPoly(image,np.array([(804,308),(786,298),(803,325)]),(71,94,213),cv.LINE_AA)
        self.assertEqual(circular_badge(image,face,{})["status"],"background")
        cv.circle(image,(777,320),15,(238,150,59),3,cv.LINE_AA)
        cv.circle(image,(777,320),10,(58,74,152),-1)
        circle = circular_badge(image,face,{})
        self.assertEqual(circle["status"],"circle")
        self.assertLess(abs((circle["box"][0]+circle["box"][2])/2-777),4)

    def test_native_thumbnail_features_tolerate_extra_border(self):
        from equipment_icons import native_inner_views
        random = np.random.default_rng(74)
        icon = cv.resize(random.integers(0,255,(10,10,3),dtype=np.uint8),(28,28),interpolation=cv.INTER_CUBIC)
        archived = cv.copyMakeBorder(icon,5,0,0,10,cv.BORDER_REPLICATE)
        direct = float(inner_vector(archived) @ inner_vector(icon))
        registered = max(float(v @ inner_vector(icon)) for v in native_inner_views(archived))
        self.assertGreater(registered,direct+.15)
        self.assertGreater(registered,.78)

    def test_enemy_hp_portrait_excluded_before_matching_even_from_a_neighbouring_seat(self):
        from unittest.mock import Mock, patch
        from attention_readouts import visible_enemy_avatars
        from arena_seats import in_player_avatar
        img=np.zeros((480,852,3),np.uint8)
        seats=[dict(side="enemy",xy=[333,152],registered=False),
               dict(side="ally",xy=[293,152],registered=True)]
        regions=visible_enemy_avatars(seats)
        self.assertTrue(in_player_avatar([273,139,296,162],regions))
        self.assertFalse(in_player_avatar([298,119,318,139],regions))
        self.assertFalse(in_player_avatar([755,304,776,325],regions))
        self.assertFalse(visible_enemy_avatars([{**seats[0],"projected":True}]))
        reader=LocalReads.__new__(LocalReads)
        reader.scans=[];reader.seen={};reader.observations=[];reader.art=Mock()
        reader.art.read.return_value=("破势",.98)
        circles=np.array([[[36,55,11],[63,36,9]]],dtype=float)
        with patch("attention_readouts.cv.HoughCircles",return_value=circles),patch("attention_readouts.popup_rim",return_value=True):
            reader.sample(4,img,seats,False,30)
        reader.art.read.assert_not_called()
        self.assertEqual(reader.observations,[])

    def test_status_grid_at_rail_is_neither_a_set_nor_clear_background(self):
        from equipment_icons import hud_icon_obstruction, status_tile_at
        from unittest.mock import patch
        image=np.full((480,852,3),150,np.uint8)
        for x in (714,738,762):
            cv.rectangle(image,(x,311),(x+21,332),(25,21,17),-1)
            cv.circle(image,(x+11,322),7,(242,162,94),-1,cv.LINE_AA)
        box=[760,310,785,335]
        bands={"ally":[(714,335,60)],"enemy":[]}
        self.assertEqual(hud_icon_obstruction(image,box,bands,rail=True),"角色头顶状态图标")
        self.assertIsNone(hud_icon_obstruction(image,box,bands,status_allowed=True))
        self.assertFalse(status_tile_at(image,[785,310,809,334],rail=True))
        face=dict(x=816,y=322,radius=20)
        with patch("equipment_icons.cv.HoughCircles",return_value=None):
            self.assertEqual(circular_badge(image,face,bands)["status"],"obscured")
        cv.circle(image,(793,322),10,(250,145,49),2,cv.LINE_AA)
        self.assertEqual(hud_icon_obstruction(image,[783,312,804,333],bands,rail=True),"角色头顶状态图标")

    def test_hard_regions_stickers_and_cross_turn_state(self):
        from rail_equipment import OverlayMap,EquipmentHistory
        from equipment_icons import soul_exclusion
        self.assertTrue(soul_exclusion((18,91,45,123),{}))
        self.assertTrue(soul_exclusion((729,288,755,308),{"ally":[(654,313,12)]}))
        frames=[np.full((80,100),31+i*18,np.uint8) for i in range(10)]
        for f in frames:f[25:48,45:71]=132
        overlay=OverlayMap(frames)
        self.assertEqual(overlay.coverage((2,3,26,30)),"clear")
        self.assertEqual(overlay.coverage((46,25,70,47)),"obscured")
        book=EquipmentHistory();k=(1,"enemy","甲")
        def update(name,actor=k):
            row={"set":name,"status":"confirmed"};emit=book.update(actor,row,None)
            return emit,row
        self.assertTrue(update("破势")[0])
        self.assertFalse(update("破势")[0])
        changed=update("散件")[1]
        self.assertEqual((changed["set"],changed["previous_set"]),("无生效套装","破势"))
        self.assertEqual(update("鸣屋")[1]["state_origin"],"soul_state_change")
        self.assertTrue(update("散件",(1,"ally","甲"))[0])
        self.assertTrue(update("破势",(2,"enemy","甲"))[0])

    def test_reappearing_unknown_badge_never_inherits_empty_or_stale_name(self):
        from rail_equipment import EquipmentHistory
        book = EquipmentHistory()
        key = (1, "ally", "甲")
        a, b = np.eye(2)
        def observe(name, vector):
            row = {"set": name, "status": "confirmed" if name else "uncertainty"}
            emitted = book.update(key, row, vector)
            return emitted, row
        observe("散件", None)
        self.assertEqual(observe(None, a)[1]["state_origin"], "soul_state_change")
        emit, repeat = observe(None, a)
        self.assertFalse(emit)
        self.assertIsNone(repeat["set"])
        self.assertNotIn(key, book.confirmed)
        self.assertEqual(observe("薙魂", a)[1]["state_origin"], "resolved_appearance")
        self.assertEqual(observe(None, a)[1]["set"], "薙魂")
        self.assertEqual(observe(None, b)[1]["state_origin"], "soul_state_change")
        self.assertNotIn(key, book.confirmed)
        self.assertIsNone(observe(None, b)[1]["set"])
        self.assertEqual(observe("散件", None)[1]["set"], "无生效套装")
        self.assertFalse(observe("散件", None)[0])

    def test_text_does_not_name_equipment(self):
        reader=LocalReads.__new__(LocalReads)
        reader.words={"火灵":[("x",1,"御魂")],"天火怒焱":[("x",1,"技能")]}
        for txt in ["火灵","火您"]:
            self.assertEqual(reader.classify(txt,.999,"banner"),[])
        self.assertEqual(reader.classify("天火怒焱",.999,"banner")[0][0],"skill")

    def test_broken_requires_four_distinct_clear_frames_and_eligible_holder(self):
        rows=[dict(status="background",frame=i,background_visible=True) for i in range(4)]
        for role in ("master","summon","hero"):
            self.assertIsNone(equipment_result(rows,"甲",role,True,1))
        self.assertIsNone(equipment_result(rows[:1]*5,"甲","shikigami",True,1))
        self.assertIsNone(equipment_result(rows,"甲","shikigami",False,1))
        self.assertEqual(equipment_result(rows,"甲","shikigami",True,1)["set"],"散件")
        rows[1]["status"]="obscured"
        self.assertIsNone(equipment_result(rows,"甲","shikigami",True,1))
        rows[1]["status"]="circle"
        self.assertIsNone(equipment_result(rows,"甲","shikigami",True,1)["set"])

    def test_rail_question_uses_native_box_and_is_idempotent(self):
        from unittest.mock import MagicMock,patch
        from rail_equipment import rail_questions
        frame=np.random.default_rng(991).integers(20,211,(480,852,3),dtype=np.uint8)
        cap=MagicMock();cap.isOpened.return_value=True;cap.read.return_value=True,frame
        actor="帝释天";proof=dict(actor=actor,actor_side="ally",actor_confirmed=True)
        turn=dict(start_frame=10,end_frame=25,turn_id="1/10",phase="cast",proof=proof,face_box=[780,295,820,335])
        ev=dict(fps=30,turns=[turn],ask_me=[])
        report=dict(sha256="synthetic",viewport={},source_size=[852,480])
        from test_public_catalog import catalog_path
        with patch("rail_equipment.ROOT", catalog_path().parent.parent), patch("rail_equipment.cv.VideoCapture",return_value=cap),patch("rail_equipment.normalized",return_value=frame),patch("rail_equipment.rail_sample",return_value=(dict(x=800,y=315,radius=20,colour="gold"),[])),patch("rail_equipment.circular_badge",side_effect=lambda *a:dict(status="circle",box=[755,304,776,325])),patch("rail_equipment.EquipmentArt") as art:
            art.return_value.nearest.return_value=[("破势",.52)]
            art.return_value.read.return_value=None
            rail_questions("synthetic",report,ev);rail_questions("synthetic",report,ev)
        self.assertEqual(len(ev["ask_me"]),1)
        q=ev["ask_me"][0]
        self.assertEqual((q["bbox_game"],q["asset"]["bbox"],q["status"]),([755,304,776,325],q["bbox"],"uncertainty"))
        self.assertIsNone(q["ocr_raw"])

    def test_fixed_sticker_or_flash_cannot_prove_empty(self):
        img=np.random.default_rng(123).integers(25,211,(80,100,3),dtype=np.uint8)
        moved=np.roll(img,4,axis=1)
        self.assertTrue(clear_background(img,moved,[30,20,60,50],[4,0]))
        self.assertFalse(clear_background(img,img,[30,20,60,50],[4,0]))
        self.assertEqual(circular_badge(np.full_like(img,255),dict(x=80,y=42,radius=18))["status"],"obscured")

    def test_only_inner_face_matters_and_beam_is_seat_specific(self):
        rng=np.random.default_rng(8)
        x=rng.integers(0,255,(16,16,3),dtype=np.uint8)
        y=x.copy()
        y[0:2]=255
        np.testing.assert_allclose(inner_vector(x),inner_vector(y))
        img=np.zeros((480,852,3),np.uint8)
        new=img.copy()
        new[80:160,300:306]=255
        seats=[dict(slot_id="enemy-6",unit="甲",side="enemy",xy=[306,149],registered=True)]
        self.assertEqual(beam_seat(img,new,seats)["slot_id"],"enemy-6")
        self.assertIsNone(beam_seat(new,new,seats))

    def test_crops_double_gate_and_leave_source_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/"ledger.sqlite"
            with sqlite3.connect(db) as cx:
                cx.executescript("CREATE TABLE answers(qid,video_sha,usage,kind); CREATE TABLE crops(qid,video_sha,kind,label,png);")
                blob=cv.imencode(".png",np.ones((16,16,3),np.uint8))[1].tobytes()
                for name,sha,usage,file_sha in [("ok","A","development","A"),("self","B","development","B"),("blind","C","development","C"),("bad","A","calibration_only","A"),("x","A","development","C")]:
                    cx.execute("INSERT INTO answers VALUES(?,?,?,'value')",(name,sha,usage))
                    cx.execute("INSERT INTO crops VALUES(?,?,'portrait',?,?)",(name,file_sha,name,blob))
            cx.close()
            policy={s:{"usage":u} for s,u in [("A","development"),("B","development"),("C","calibration_only")]}
            self.assertEqual([n for n,_ in development_crops("portrait","B",db,policy)],["ok"])
