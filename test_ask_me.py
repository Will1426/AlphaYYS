"""Isolated pixel, ledger and browser checks. All votes use synthetic local movies."""
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2 as cv
import numpy as np

from ask_me_data import DEFAULT_QUEUE, ReviewDesk, encode, sha_file
from ask_me_server import create_server
from test_public_catalog import catalog_path

DEFAULT_DB = catalog_path()
from soul_review import read_corrections


def dump(path,data,jsonl=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(encode(r)+"\n" for r in data) if jsonl else encode(data),encoding="utf8")


def question(field,values,n,raw=None,probe=False):
    return {"field_type":field,"match_id":1,"turn_id":"1/1","candidates":[{"value":v,"score":.65} for v in values],
            "frame_numbers":[n],"keyframes":{"before":3,"highlight":n,"settlement":16},
            "bbox":[28,19,69,44],"bbox_space":"source_video_pixels","bbox_source":"observed_overlay",
            "confidence":.96 if probe else .62,"calibration_probe":probe,"ocr_raw":raw,"reason":"synthetic",
            "status":"high-confidence" if probe else "uncertainty"}


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.out=self.root/"results/scope-review"
        self.souls=["火灵","蚌精","破势","针女","狂骨"]
        rows=[]
        self.digests={}
        sources=[]
        for clip in ("dev","blind"):
            movie=self.root/(clip+".mp4")
            writer=cv.VideoWriter(str(movie),cv.VideoWriter_fourcc(*"mp4v"),20,(160,96))
            self.assertTrue(writer.isOpened())
            for i in range(20):
                frame=np.full((96,160,3),(33+i*3,90,30 if clip=="dev" else 170),np.uint8)
                cv.circle(frame,(25+i,35),10,(180,32,70),-1)
                writer.write(frame)
            writer.release()
            sha=sha_file(movie)
            self.digests[clip]=sha
            sources.append(dict(clip=clip,sha256=sha,usage="development" if clip=="dev" else "calibration_only",
                                video=movie.name,quality="160x96"))
            picks={"ally":["因幡辉夜姬"],"enemy":["泷"]}
            match={"match_id":1,"confirmed_picks":picks,"confirmed_masters":{}}
            clock=dict(turn_id="1/1",start_frame=1,end_frame=19,release_frame=7,state_frame=4,
                       fps=20,manual_panel_count=1,release_basis="observed_panel",unseen_intervals=[])
            event={"match":{"match_id":1,"slots":[],"identity_conflicts":[]},"actor":"因幡辉夜姬","skill":"愿满夜",
                   "acting_side":"ally","input_origin":"manual_panel","target_scope":"field","version":{"balance":{"eligible":True}},
                   "buttons":[],"state":{"before":{"time_s":.2}},"gate_reasons":["scope_not_confirmed"],
                   "attention_proof":{"clock":clock,"actor":"因幡辉夜姬","actor_confirmed":True,"skill":"愿满夜","skill_confirmed":True,"skill_frames":[8,9]},
                   "decision_evidence":{}}
            report={"video":movie.name,"source_size":[160,96],"sha256":sha,"matches":[match],"events":[event],"version":{}}
            qs=[question("御魂",self.souls,8+i,"火您" if i==0 else "字样"+str(i),probe=i==0) for i in range(5)]
            qs+= [question("御魂",["反枕"],13,"反击"),question("御魂",["薙魂"],14,"安魂"),
                  question("目标",["field"],12),question("技能",["愿满夜"],15,"愿满夜",probe=True),
                  question("御魂",["薙魂"],15,"愿满")]
            qs[0]["asset"]={"kind":"soul_icon","bbox":[12,18,26,39],"frame":8}
            dump(self.out/clip/"decisions.json",report)
            dump(self.out/clip/"ask-me.jsonl",qs,True)
            rows.extend({**q,"clip":clip,"video_sha256":sha,"allow_unknown":True} for q in qs)
        dump(self.root/"data/review-sources.json",sources)
        self.queue=self.out/"ask-me-calibration.jsonl"
        dump(self.queue,rows,True)
        self.desk=ReviewDesk(self.queue,root=self.root,catalog=DEFAULT_DB)
        self.dev=self.desk.questions[:10]
        self.blind=self.desk.questions[10:]

    def add_actor_question(self,clip="dev"):
        row=question("施法者",["因幡辉夜姬"],11,probe=True)
        row["asset"]={"kind":"portrait","bbox":[12,18,26,39],"frame":11}
        canonical=self.out/clip/"ask-me.jsonl"
        dump(canonical,[*lines_for(canonical),row],True)
        dump(self.queue,[*lines_for(self.queue),{**row,"clip":clip,"video_sha256":self.digests[clip]}],True)
        self.desk=ReviewDesk(self.queue,root=self.root,catalog=DEFAULT_DB)
        return self.desk.questions[-1]

    def vote(self,q,kind="value",value=None,**extra):
        return self.desk.save(dict(id=q["id"],kind=kind,value=value or q["candidates"][0]["value"],**extra))

    def table(self,name):
        with closing(self.desk.connect()) as cx:
            return [dict(r) for r in cx.execute("SELECT * FROM "+name)]

    def test_archived_player_avatar_is_bypassed_without_reindexing_or_overwriting_votes(self):
        rows=lines_for(self.queue)
        rows[0]["reason"]="popup_circle"
        dump(self.queue,rows,True)
        with patch.object(ReviewDesk,"_hud_crop_reason",return_value="敌方血条左侧的玩家头像"):
            desk=ReviewDesk(self.queue,root=self.root,catalog=DEFAULT_DB)
        self.assertTrue(desk.item(0)["withdrawn"])
        self.assertEqual((desk.progress()["next"],desk.progress()["auto_skipped"]),(1,1))
        self.assertEqual(desk.item(1)["id"],self.dev[1]["id"])
        with self.assertRaisesRegex(ValueError,"已自动略过"):
            desk.save({"id":desk.item(0)["id"],"kind":"value","value":"火灵"})
        self.assertEqual(self.table("answers"),[])

    def test_status_tile_in_a_wearers_question_cannot_be_archived_as_soul_art(self):
        rows=lines_for(self.queue)
        rows[0]["reason"]="rail_equipment_circle"
        dump(self.queue,rows,True)
        with patch.object(ReviewDesk,"_hud_crop_reason",return_value="角色头顶状态图标"):
            desk=ReviewDesk(self.queue,root=self.root,catalog=DEFAULT_DB)
            self.assertEqual(desk.item(0)["withdrawn"],"角色头顶状态图标")
            self.assertNotIn("withdrawn",desk.item(1))
            with self.assertRaisesRegex(ValueError,"角色头顶状态图标"):
                self.vote(self.dev[0],crop={"observed":True})
        self.assertFalse(self.table("crops"))

    def test_mixed_set_is_a_reviewed_equipment_value_without_a_crop(self):
        q=self.dev[0]
        q["reason"]="rail_equipment_circle"
        self.assertTrue(self.desk.item(q["index"])["allows_mixed_set"])
        self.assertNotIn("散件",self.desk.souls)
        self.vote(q,crop={"observed":True})
        self.vote(q,value="散件",crop={"observed":True})
        self.assertEqual(self.desk.item(q["index"])["saved"],{"kind":"value","value":"散件"})
        self.assertEqual(self.table("crops"),[])
        self.assertEqual(self.table("ocr_votes"),[])
        self.assertEqual(self.table("answers")[0]["top1"],"火灵")
        blind=self.blind[0]
        blind["reason"]="rail_equipment_circle"
        self.vote(blind,value="散件")
        self.assertEqual(self.table("human_actions"),[])
        with self.assertRaises(ValueError):self.vote(self.dev[1],value="散件")

    def test_targetable_summon_in_frozen_queue_and_ledger(self):
        owner,unit="雪御前","龙胆蓝璃"
        raw=self.dev[7]
        raw["candidates"]=[{"value":owner,"score":.65}]
        options=self.desk.item(raw["index"])["candidates"]
        self.assertEqual([c["value"] for c in options],[owner,unit])
        self.assertEqual(self.desk.summon_target_owners[unit],owner)
        self.assertIn(unit,self.desk.words["目标"])
        self.assertNotIn(unit,self.desk.words["施法者"])
        self.assertNotIn("巫灵雪刃",self.desk.words["目标"])
        self.assertNotIn(unit,[c["value"] for c in self.desk.item(self.blind[7]["index"])["candidates"]])
        self.vote(raw,value=unit,crop={"observed":True},observation=dict(reason="selection_context",target_side="ally",note="点选召唤物"))
        row=self.table("answers")[0]
        self.assertEqual((row["value"],row["top1"],row["usage"]),(unit,owner,"development"))
        evidence=json.loads(row["evidence"])
        self.assertEqual(evidence["command_target"],dict(mode="select_unit",kind="summon",unit=unit,owner=owner,side="ally"))
        self.assertEqual(evidence["candidates"],[{"value":owner,"score":.65}])
        self.assertEqual(self.table("crops"),[])
        self.assertEqual(self.table("human_actions"),[])
        raw["candidates"]=options
        self.assertEqual(self.desk.item(raw["index"])["candidates"],options)

    def test_frames_mark_original_coordinates_and_archive_losslessly(self):
        q=self.dev[0];sha=self.digests["dev"]
        native=self.desk.frame(sha,8)
        decode=lambda data:cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR)
        im=decode(self.desk.image(q,"highlight"))
        self.assertEqual(im[19,28].tolist(),[0,0,255])
        np.testing.assert_array_equal(im[50:],native[50:])
        np.testing.assert_array_equal(decode(self.desk.image(q,"before")),self.desk.frame(sha,3))
        self.assertLess(decode(self.desk.image(q,"zoom")).shape[1],160)
        self.vote(q,crop={"observed":True})
        saved=self.table("crops")[0]
        np.testing.assert_array_equal(decode(saved["png"]),native[18:39,12:26])
        self.vote(q,crop={"bbox":[1,2,13,9]})
        self.assertEqual(len(self.table("crops")),1)
        np.testing.assert_array_equal(decode(self.table("crops")[0]["png"]),native[2:9,1:13])
        with self.assertRaises(ValueError):self.vote(q,crop={"bbox":[-1,0,30,40]})
        self.assertEqual(len(self.table("answers")),1)

    def test_explicit_status_or_portrait_crop_has_its_own_catalog_label(self):
        status=self.desk.words["状态"][0]
        crop={"bbox":[5,6,21,23],"kind":"status","label":status}
        self.vote(self.dev[7],crop=crop)
        self.assertEqual((self.table("crops")[0]["kind"],self.table("crops")[0]["label"]),("status",status))
        with self.assertRaises(ValueError):self.vote(self.dev[7],crop={**crop,"label":"不存在的状态名称"})
        self.vote(self.dev[7],crop={**crop,"kind":"portrait","label":"泷"})
        self.assertEqual(self.table("crops")[0]["label"],"泷")
        with self.assertRaises(ValueError):self.vote(self.blind[7],crop=crop)

    def test_corrections_revisions_blacklist_source_and_quality_isolation(self):
        q=self.dev[0];digest=q["video_sha256"];policy=self.desk.policy
        read=lambda sha,quality:read_corrections(sha,quality,self.desk.ledger,policy)
        self.vote(q);self.vote(q)
        self.assertEqual(read(digest,"160x96"),{"火您":"火灵"})
        self.assertEqual(read(digest,"852x480"),{})
        self.assertEqual(read(self.digests["blind"],"160x96"),{})
        self.vote(q,"false_positive");self.assertEqual(read(digest,"160x96"),{"火您":""})
        self.vote(self.dev[5],"false_positive");self.vote(self.dev[9],"false_positive")
        self.assertEqual(read(digest,"160x96"),{"火您":""})
        self.vote(q,"skip");self.assertEqual(read(digest,"160x96"),{})

    def test_holdout_and_custom_queue_cannot_create_derivatives(self):
        for q in (self.blind[0],self.blind[7],self.blind[8]):
            self.vote(q)
        with self.assertRaises(ValueError):self.vote(self.blind[0],crop={"observed":True})
        for name in ("ocr_votes","crops","human_actions"):
            self.assertEqual(self.table(name),[])
        foreign=self.root/"external.jsonl"
        raw={**lines_for(self.out/"blind/ask-me.jsonl")[0],"clip":"dev","usage":"development",
             "video_sha256":self.digests["blind"]}
        dump(foreign,[raw],True)
        desk=ReviewDesk(foreign,root=self.root,catalog=DEFAULT_DB)
        self.assertEqual(desk.questions[0]["usage"],"calibration_only")
        with self.assertRaisesRegex(ValueError,"SHA-256"):
            ReviewDesk(foreign,video=self.root/"dev.mp4",root=self.root,catalog=DEFAULT_DB)
        dump(foreign,[{**raw,"video_sha256":self.digests["dev"],"ocr_raw":"伪造"}],True)
        self.assertEqual(ReviewDesk(foreign,root=self.root,catalog=DEFAULT_DB).questions[0]["usage"],"calibration_only")

    def test_human_action_same_turn_gate_recheck_and_resume(self):
        self.vote(self.dev[0])
        self.assertEqual(self.table("human_actions"),[])
        self.vote(self.dev[7])
        record=json.loads(self.table("human_actions")[0]["record"])
        self.assertEqual(record["tier"],"A_human_verified")
        self.assertEqual((record["label"]["actor"],record["label"]["target"]["scope"]),("因幡辉夜姬","field"))
        self.assertEqual(record["annotation_ids"],[self.dev[7]["id"]])
        self.vote(self.dev[8]);self.assertEqual(len(self.table("human_actions")),1)
        self.vote(self.dev[7],"false_positive");self.assertEqual(self.table("human_actions"),[])
        key=(self.digests["dev"],"1","1/1")
        self.desk.events[key]["gate_reasons"]=["automatic_followup_lacks_independent_selection_cue"]
        self.vote(self.dev[7]);self.assertEqual(self.table("human_actions"),[])
        again=ReviewDesk(self.queue,root=self.root,catalog=DEFAULT_DB)
        self.assertEqual(again.progress()["answered"],3)
        self.assertEqual(again.item(7)["saved"]["kind"],"value")

    def test_named_enemy_answer_rechecks_soul_names_after_camera_reversal(self):
        q = self.dev[7]
        digest = self.digests["dev"]
        event = self.desk.events[digest, "1", "1/1"]
        actor, skill, target = "大夜摩天阎魔", "安魂鬼域", "平将门"
        event.update(actor=actor, skill=skill, target_scope="enemy")
        event["attention_proof"].update(actor=actor, skill=skill)
        event["match"].update(camera_view="enemy_near", slots=[
            {"unit":target, "side":side, "slot_id":slot, "name_source":"draft", "status":"visible"}
            for side, slot in (("ally", "ally-2"), ("enemy", "enemy-5"))
        ])
        self.desk.reports[digest]["version"]["recorded_at"] = "2026-07-14"
        note = {"reason":"selection_context", "target_side":"enemy", "note":"切镜后选中了对面的平将门"}
        cases = [
            ({"souls_observed":False, "subjects":{"souls":[]}}, []),
            ({"souls_observed":True, "subjects":{"souls":["火灵"]}}, ["火灵"]),
            ({"souls_observed":["蚌精"]}, ["蚌精"]),
            ({"souls_observed":True}, None),
        ]
        for fields, expected_souls in cases:
            with self.subTest(fields=fields), patch("replay_balance.assess_balance", return_value={"eligible":True}) as assess:
                event["version"]["balance"] = {"eligible":True, **fields}
                self.vote(q, value=target, observation=note)
                saved = self.desk.item(q["index"])
                self.assertEqual(saved["saved"], {"kind":"value", "value":target})
                self.assertEqual(saved["observation"]["target_side"], "enemy")
                actions = self.table("human_actions")
                if expected_souls is None:
                    assess.assert_not_called()
                    self.assertEqual(actions, [])
                else:
                    assess.assert_called_once()
                    self.assertEqual(assess.call_args.kwargs["souls"], expected_souls)
                    self.assertEqual(assess.call_args.kwargs["targets"], [target])
                    command = json.loads(actions[0]["record"])["label"]["command_target"]
                    self.assertEqual(command, {"mode":"select_unit", "side":"enemy", "slot_id":"enemy-5", "unit":target})

    def test_unaligned_evidence_and_unverified_versions_cannot_form_actions(self):
        key=(self.digests["dev"],"1","1/1")
        event=self.desk.events[key]
        event["attention_proof"]["skill_frames"]=[20]
        self.vote(self.dev[7])
        self.assertEqual(self.table("human_actions"),[])
        event["attention_proof"]["skill_frames"]=[8,9]
        event["version"]["balance"]["eligible"]=False
        self.vote(self.dev[7])
        self.assertEqual(self.table("human_actions"),[])
        event["version"]["balance"]["eligible"]=True
        event["state"]["before"]["time_s"]=.95
        self.vote(self.dev[7])
        self.assertEqual(self.table("human_actions"),[])

    def test_unregistered_video_can_be_reviewed_with_explicit_media(self):
        path=self.root/"own-review.jsonl"
        raw=question("御魂",["火灵"],8,"火您")
        raw.pop("keyframes");raw.pop("bbox")
        dump(path,[raw],True)
        desk=ReviewDesk(path,video=self.root/"blind.mp4",root=self.root,catalog=DEFAULT_DB)
        q=desk.questions[0]
        self.assertEqual(q["usage"],"calibration_only")
        self.assertEqual(q["keyframes"],dict(before=7,highlight=8,settlement=9))
        self.assertTrue(desk.image(q,"highlight").startswith(b"\x89PNG"))

    def test_existing_server_is_matched_to_queue_and_ledger(self):
        from ask_me_server import already_serving
        url=self.serve()
        port=int(url.rsplit(":",1)[1])
        self.assertTrue(already_serving(port,self.desk.instance))
        self.assertFalse(already_serving(port,"other-queue-or-ledger"))

    def test_progress_compares_top_one_only_and_excludes_skip(self):
        self.vote(self.dev[0]);self.vote(self.blind[0],value="蚌精");self.vote(self.dev[8],"skip")
        stat=self.desk.progress()
        self.assertEqual((stat["answered"],stat["probes"],stat["correct"],stat["skipped"]),(3,2,1,1))
        self.assertAlmostEqual(stat["accuracy"],.5)
        self.assertAlmostEqual(stat["confidence"],.96)
        self.assertEqual(stat["calibration_by_usage"]["calibration_only"]["correct"],0)
        self.assertEqual(stat["calibration_by_usage"]["development"]["probes"],1)
        self.assertEqual(len(self.desk.words["御魂"]),70)
        self.assertIn("愿满夜",self.desk.words["技能"])
        self.assertIn("泷",self.desk.words["目标"])
        self.assertEqual(DEFAULT_QUEUE.parts[-3:],("results","cast-review","ask-me-calibration.jsonl"))

    def serve(self):
        http=create_server(self.desk,0)
        runner=Thread(target=http.serve_forever,daemon=True)
        runner.start()
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        return f"http://127.0.0.1:{http.server_port}"

    def test_partial_observation_survives_skip_and_later_answer(self):
        q=self.blind[7]
        q["calibration_probe"]=True
        obs={"actor":"阎魔","skill":"怨魂重压","target_side":"ally","note":"只看得出打向我方"}
        self.vote(q,"skip")
        self.desk.save({"id":q["id"],"kind":"partial","observation":obs,"keep_existing_answer":True})
        self.assertEqual(self.desk.item(q["index"])["saved"],{"kind":"skip","value":None})
        self.assertEqual(self.desk.item(q["index"])["observation"]["note"],obs["note"])
        self.assertEqual(self.desk.progress()["probes"],0)
        self.assertIn(q["index"],self.desk.progress()["pending_review"])
        self.vote(q,kind="partial",observation=obs)
        self.assertIsNone(self.desk.item(q["index"])["saved"]["value"])
        self.vote(q,"partial",observation={"reason":"mechanism_unresolved","note":"与时之隙有关"})
        self.assertEqual(self.desk.item(q["index"])["observation"]["reason"],"mechanism_unresolved")
        self.vote(q,"partial",observation=obs)
        self.assertEqual(self.desk.progress()["probes"],0)
        self.vote(q,value="泷")
        self.assertEqual(self.desk.progress()["probes"],1)
        self.assertNotIn(q["index"],self.desk.progress()["pending_review"])
        self.assertEqual(self.desk.item(q["index"])["observation"]["skill"],"怨魂重压")
        self.assertTrue(all(not self.table(n) for n in ("human_actions","ocr_votes","crops")))

    def test_skill_effect_note_preserves_existing_answer_and_frame_history(self):
        q=self.dev[8]
        self.vote(q,value="音之舞曲·中幕",reviewed_until_frame=18)
        obs={"reason":"effect_evidence","skill":"音之舞曲·中幕","note":"同侧多席位同时显示行动提前"}
        self.vote(q,value="音之舞曲·中幕",observation=obs,keep_existing_answer=True)
        self.assertEqual(self.desk.item(q["index"])["observation"]["note"],obs["note"])
        row=next(r for r in self.table("answers") if r["qid"]==q["id"])
        self.assertEqual(json.loads(row["evidence"])["reviewed_until_frame"],18)
        with self.assertRaises(ValueError):
            self.vote(q,value="愿满夜",observation=obs,keep_existing_answer=True)
        self.vote(q,value="愿满夜")
        self.assertIsNone(self.desk.item(q["index"])["observation"])

    def test_skipped_variant_is_a_holdout_note_without_confirmed_skill(self):
        q=self.blind[8]
        note={"reason":"unresolved_skill_reading","note":"疑似分身出手，横幅后缀待核"}
        self.vote(q,"skip",reviewed_until_frame=18)
        self.vote(q,"skip",observation=note,keep_existing_answer=True)
        item=self.desk.item(q["index"])
        self.assertEqual(item["saved"],{"kind":"skip","value":None})
        self.assertEqual(item["observation"]["note"],note["note"])
        self.assertIsNone(item["observation"]["skill"])
        self.assertIn(q["index"],self.desk.progress()["pending_review"])
        self.assertTrue(all(not self.table(t) for t in ("human_actions","ocr_votes","crops")))
        with self.assertRaises(ValueError):
            self.vote(q,"value","天剑·断恶斩",observation=note)
        self.vote(q,value="愿满夜")
        self.assertIsNone(self.desk.item(q["index"])["observation"])

    def test_partial_no_guess_and_cross_turn_observation_blocks_training(self):
        q=self.dev[7]
        self.vote(self.dev[8])
        self.vote(q,"partial",observation={"note":"三帧无法确认","target_side":"ally"})
        self.assertEqual(self.table("human_actions"),[])
        self.vote(q,"skip"); self.assertEqual(self.table("human_actions"),[])
        self.vote(q,reviewed_until_frame=19); self.assertEqual(self.table("human_actions"),[])
        self.vote(q,reviewed_until_frame=18); self.assertEqual(len(self.table("human_actions")),1)
        with self.assertRaises(ValueError):
            self.vote(q,"partial",observation={"actor":"阎魔","skill":"愿满夜"})
        with self.assertRaises(ValueError):
            self.vote(q,reviewed_until_frame=20000)

    def test_skill_in_a_soul_box_records_only_this_instance(self):
        mark={"category":"技能","name":"天火怒焱"}
        q=self.dev[0]
        self.vote(q,crop={"observed":True})
        self.vote(q,"false_positive",classification=mark)
        self.vote(q,"false_positive")  # A second press of 9 leaves the explanation in place.
        self.assertEqual(self.desk.item(q["index"])["saved"],{"kind":"false_positive","value":None})
        self.assertEqual(self.desk.item(q["index"])["classification"],mark)
        self.assertEqual((self.desk.progress()["correct"],self.desk.progress()["probes"]),(0,1))
        self.vote(self.blind[0],"false_positive",classification=mark)
        self.assertEqual(self.desk.item(self.blind[0]["index"])["classification"],mark)
        self.assertTrue(all(not self.table(t) for t in ("human_actions","ocr_votes","crops")))
        for bad in ({"category":"技能","name":"目录外技能-测试"},{"category":"召唤物"}):
            with self.assertRaises(ValueError):
                self.vote(q,"false_positive",classification=bad)
        with self.assertRaises(ValueError):
            self.vote(self.dev[8],"false_positive",classification=mark)
        self.vote(q,"skip")
        self.vote(q,"false_positive",classification=mark,keep_existing_answer=True)
        self.assertEqual(self.desk.item(q["index"])["saved"]["kind"],"skip")
        self.assertEqual(self.desk.item(q["index"])["classification"],mark)
        self.vote(q,value="火灵")
        self.assertIsNone(self.desk.item(q["index"])["classification"])
        self.assertEqual(self.table("ocr_votes")[0]["answer"],"火灵")

    def test_summon_identity_is_optional_and_blocks_hero_actions(self):
        q=self.add_actor_question()
        self.vote(self.dev[7])
        self.assertEqual(len(self.table("human_actions")),1)
        self.vote(q,"skip")
        self.vote(q,"summon",keep_existing_answer=True)
        unknown={"category":"召唤物","name":None}
        self.assertEqual(self.desk.item(q["index"])["classification"],unknown)
        self.assertEqual(self.desk.item(q["index"])["saved"],{"kind":"skip","value":None})
        self.assertFalse(self.table("human_actions"))
        self.vote(q,"summon")
        self.assertEqual((self.desk.progress()["correct"],self.desk.progress()["probes"]),(0,1))
        with self.assertRaises(ValueError):
            self.vote(q,"summon",crop={"observed":True})
        with self.assertRaises(ValueError):
            self.vote(q,"summon",classification={"category":"召唤物","name":"名称\n跨行"})
        with self.assertRaises(ValueError):
            self.vote(self.dev[0],"summon")
        self.vote(q,"summon",classification={"category":"召唤物","name":"样例召唤物"})
        again=ReviewDesk(self.queue,root=self.root,catalog=DEFAULT_DB)
        self.assertEqual(again.item(q["index"])["classification"]["name"],"样例召唤物")
        self.vote(q,"skip")
        self.vote(self.dev[7])
        self.assertFalse(self.table("human_actions"))
        b=self.add_actor_question("blind")
        self.vote(b,"summon")
        self.assertEqual(self.desk.item(b["index"])["classification"],unknown)
        self.assertTrue(all(not self.table(t) for t in ("human_actions","ocr_votes","crops")))
        self.vote(q,value="因幡辉夜姬")
        self.assertIsNone(self.desk.item(q["index"])["classification"])
        self.assertEqual(len(self.table("human_actions")),1)

    def test_referee_answer_records_a_neutral_turn_and_stays_out_of_training(self):
        from battle_hud import REFEREE_NAME
        actor=self.add_actor_question()
        self.vote(self.dev[7])
        self.assertEqual(len(self.table("human_actions")),1)
        self.assertNotIn(REFEREE_NAME,self.desk.words["施法者"])
        self.assertEqual(self.desk.item(actor["index"])["system_actor"],REFEREE_NAME)
        self.assertIsNone(self.desk.item(self.dev[7]["index"])["system_actor"])
        self.vote(actor,"value",REFEREE_NAME)
        self.assertFalse(self.table("human_actions"))
        blind=self.add_actor_question("blind")
        self.vote(blind,"false_positive",classification={"category":"尚未出招","reason":"awaiting_input"})
        self.vote(blind,"system_turn",REFEREE_NAME)
        item=self.desk.item(blind["index"])
        self.assertEqual(item["saved"],{"kind":"system_turn","value":REFEREE_NAME})
        self.assertIsNone(item["classification"])
        self.assertEqual(item["candidates"][0]["value"],"因幡辉夜姬")
        answer=next(r for r in self.table("answers") if r["qid"]==blind["id"])
        self.assertEqual(answer["usage"],"calibration_only")
        self.assertEqual(json.loads(answer["evidence"])["system_event"],
                         {"action_class":"duel_referee","executor":REFEREE_NAME,"side":None})
        result=self.desk.progress()["calibration_by_usage"]["calibration_only"]
        self.assertEqual((result["probes"],result["correct"]),(1,0))
        self.assertTrue(all(not self.table(t) for t in ("human_actions","ocr_votes","crops")))
        for q,name in [(self.dev[7],REFEREE_NAME),(actor,"因幡辉夜姬")]:
            with self.assertRaises(ValueError):
                self.vote(q,"system_turn",name)
        with self.assertRaises(ValueError):
            self.vote(actor,"system_turn",REFEREE_NAME,crop={"observed":True})

    def test_dragging_can_precede_a_later_witnessed_cast(self):
        q=self.dev[7]
        q["keyframes"]={"before":3,"highlight":4,"settlement":6}
        self.vote(q,"false_positive")
        self.vote(q,"partial",keep_existing_answer=True,observation={"reason":"camera_motion","note":"移动视角"})
        self.vote(self.dev[8])
        self.assertEqual(len(self.table("human_actions")),1)
        q["keyframes"]["settlement"]=8
        self.vote(q,"false_positive")
        self.assertFalse(self.table("human_actions"))

    def test_camera_transition_is_local_to_the_reviewed_frames(self):
        mark={"category":"尚未出招","reason":"camera_transition","countdown":20}
        q=self.dev[7]
        q["keyframes"]={"before":3,"highlight":4,"settlement":6}
        self.vote(q,"false_positive",classification=mark)
        self.vote(q,"false_positive")
        item=self.desk.item(q["index"])
        self.assertEqual(item["classification"],{**mark,"name":None})
        self.assertEqual((item["motion"]["release_frame"],item["saved"]["value"]),(7,None))
        self.assertFalse(self.table("human_actions"))
        # A separately reviewed title at frame 15 can confirm the later release at 7.
        self.vote(self.dev[8])
        self.assertEqual(len(self.table("human_actions")),1)
        q["keyframes"]["settlement"]=8
        self.vote(q,"false_positive",classification=mark)
        self.assertFalse(self.table("human_actions"))
        for bad in (-1,"20",True,1.5):
            with self.assertRaises(ValueError):
                self.vote(q,"false_positive",classification={**mark,"countdown":bad})
        with self.assertRaises(ValueError):
            self.vote(self.dev[0],"false_positive",classification=mark)
        self.vote(self.blind[7],"false_positive",classification=mark)
        self.assertEqual(self.desk.item(self.blind[7]["index"])["classification"]["countdown"],20)
        self.assertTrue(all(not self.table(n) for n in ("ocr_votes","crops","human_actions")))

    def test_waiting_side_is_separate_from_target_and_survives_old_clients(self):
        q=self.dev[7]
        q["keyframes"]={"before":3,"highlight":4,"settlement":6}
        mark={"category":"尚未出招","reason":"awaiting_input"}
        self.vote(q,"false_positive",classification={**mark,"turn_side":"enemy"})
        self.vote(q,"false_positive",classification=mark)
        self.vote(self.dev[8])
        item=self.desk.item(q["index"])
        self.assertEqual(item["classification"]["turn_side"],"enemy")
        self.assertEqual(item["saved"],{"kind":"false_positive","value":None})
        self.assertIsNone(item["observation"])
        self.assertFalse(self.table("human_actions"))
        for extra in ({"turn_side":"red"},{"turn_side":"enemy","reason":"before_first_turn"}):
            with self.assertRaises(ValueError):
                self.vote(q,"false_positive",classification={**mark,**extra})
        self.vote(q,"false_positive",classification={**mark,"turn_side":"ally"})
        self.assertEqual(len(self.table("human_actions")),1)
        self.vote(q,"false_positive",classification={**mark,"turn_side":None})
        self.assertNotIn("turn_side",self.desk.item(q["index"])["classification"])
        self.vote(q,"false_positive",classification={**mark,"turn_side":"enemy"})
        self.vote(q,"false_positive",classification={"category":"尚未出招","reason":"before_first_turn"})
        self.assertNotIn("turn_side",self.desk.item(q["index"])["classification"])

    def test_old_no_cast_records_migrate_without_inventing_a_side(self):
        q=self.blind[7]
        self.vote(q,"false_positive",classification={"category":"尚未出招","reason":"awaiting_input"})
        with closing(self.desk.connect()) as cx, cx:
            cx.execute("ALTER TABLE review_classifications DROP COLUMN turn_side")
        reopened=ReviewDesk(self.queue,root=self.root,catalog=DEFAULT_DB)
        item=reopened.item(q["index"])
        self.assertNotIn("turn_side",item["classification"])
        self.assertEqual(item["saved"]["kind"],"false_positive")
        reopened.save({"id":q["id"],"kind":"false_positive","classification":{**item["classification"],"turn_side":"enemy"}})
        self.assertEqual(reopened.item(q["index"])["classification"]["turn_side"],"enemy")
        self.assertTrue(all(not self.table(t) for t in ("human_actions","ocr_votes","crops")))

    def test_motion_original_bytes_and_later_frames_available_on_holdout(self):
        q=self.blind[7]
        url=self.serve()
        movie=url+"/video/"+q["id"]
        meta=self.desk.item(q["index"])["motion"]
        self.assertEqual((meta["first"],meta["settlement"],meta["turn_end_exclusive"],meta["last"]),(3,16,19,19))
        self.assertNotIn(q["video_sha256"],self.desk.canonical)
        with urlopen(Request(movie,method="HEAD")) as r:
            self.assertEqual(r.headers["Accept-Ranges"],"bytes")
        data=(self.root/"blind.mp4").read_bytes()
        for header,expected in (("bytes=30-70",data[30:71]),("bytes=-10",data[-10:]),("bytes=10-",data[10:])):
            with urlopen(Request(movie,headers={"Range":header})) as r:
                self.assertEqual(r.status,206); self.assertEqual(r.read(),expected)
        with self.assertRaises(HTTPError) as ex:
            urlopen(Request(movie,headers={"Range":"bytes=999999999999-"}))
        self.assertEqual(ex.exception.code,416)
        with urlopen(url+"/frame/"+q["id"]+"/native?n=19") as r:
            self.assertEqual(r.headers["Content-Type"],"image/jpeg")
        self.assertFalse(self.table("answers"))

    def test_http_startup_frames_and_mutation_token(self):
        url=self.serve();start=json.load(urlopen(url+"/api/start"))
        self.assertEqual(start["progress"]["total"],20)
        item=json.load(urlopen(url+"/api/question?index=0"))
        self.assertTrue(urlopen(url+"/frame/"+item["id"]+"/highlight").read().startswith(b"\x89PNG"))
        payload=encode({"id":item["id"],"kind":"skip"}).encode()
        with self.assertRaises(HTTPError) as fail:
            urlopen(Request(url+"/api/answer",data=payload,headers={"Content-Type":"application/json"}))
        self.assertEqual(fail.exception.code,403)
        head={"Content-Type":"application/json","X-Review-Token":start["token"]}
        with self.assertRaises(HTTPError):
            urlopen(Request(url+"/api/answer",data=payload,headers={**head,"Origin":"https://elsewhere.invalid"}))
        self.assertEqual(json.load(urlopen(Request(url+"/api/answer",data=payload,headers=head)))["answered"],1)

    def test_browser_mouse_keys_search_and_saved_answers(self):
        node=shutil.which("node")
        modules=Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
        env=dict(os.environ)
        if modules.is_dir():
            env["NODE_PATH"]=os.pathsep.join([str(modules),env.get("NODE_PATH","")])
        if not node or subprocess.run([node,"-e","require.resolve('playwright')"],env=env,capture_output=True).returncode:
            self.skipTest("Browser integration requires Node and Playwright")
        self.add_actor_question()
        self.desk.by_id[self.blind[7]["id"]]["keyframes"]={"before":3,"highlight":4,"settlement":6}
        self.desk.by_id[self.dev[9]["id"]]["reason"]="rail_equipment_circle"
        self.desk.by_id[self.dev[7]["id"]]["candidates"].append({"value":"雪御前","score":0.})
        self.desk.by_id[self.dev[9]["id"]]["asset"]={"kind":"soul_icon","bbox":[12,18,26,39],"frame":15}
        self.desk.by_id[self.blind[9]["id"]]["candidates"]=[{"value":v,"score":0.} for v in self.souls+["薙魂","轮入道","返魂香"]]
        run=subprocess.run([node,str(Path(__file__).with_name("test_ask_me_browser.cjs")),self.serve()],
                           env=env,capture_output=True,text=True,encoding="utf8",timeout=75)
        self.assertEqual(run.returncode,0,run.stderr+run.stdout)
        saved=self.table("answers")
        byid={a["qid"]:a for a in saved}
        self.assertEqual([byid[q["id"]]["value"] for q in self.dev[:5]],self.souls)
        self.assertEqual(byid[self.dev[5]["id"]]["kind"],"false_positive")
        self.assertEqual(byid[self.dev[6]["id"]]["kind"],"skip")
        self.assertEqual(byid[self.dev[8]["id"]]["value"],"愿满夜")


def lines_for(path):
    return [json.loads(s) for s in path.read_text("utf8").splitlines()]


if __name__=="__main__":
    unittest.main()
