import sqlite3
import unittest
from score_turn_regression import aligned, commander_score, false_alarm, field_value, fixed_self_reference, ledger_class


class LedgerTest(unittest.TestCase):
    def test_three_classes(self):
        self.assertEqual(ledger_class("false_positive","火灵"),"negative")
        self.assertEqual(ledger_class("skip",None),"excluded")
        self.assertEqual(ledger_class("system_turn","裁决鬼王"),"positive")
        self.assertEqual(ledger_class("value","self"),"positive")
        with self.assertRaises(ValueError):ledger_class("value",None)

    def test_fixed_scope_supplement_needs_two_independent_sources(self):
        with sqlite3.connect(":memory:") as db:
            db.execute("create table skill_version(rev,character_id,name,effect)")
            db.execute("create table character_version(rev,id,name)")
            db.execute("insert into character_version values (1,1,'甲')")
            db.execute("insert into skill_version values (1,1,'技能甲','【施放】提升自身行动条。')")
            events = [{"time_s":1,"actor":"甲","skill":"技能甲","target_scope":"self"},
                      {"time_s":2,"actor":"甲","skill":"技能甲"}]
            truth = {"actions":events}
            repaired, proof = fixed_self_reference(truth,db)
            self.assertEqual(repaired["actions"][1]["target_scope"],"self")
            self.assertNotIn("target_scope", events[1])
            self.assertEqual(proof[0]["independent_self_examples"],[1])
            db.execute("update skill_version set effect='【施放】提升自身行动条，并攻击敌方目标。'")
            self.assertFalse(fixed_self_reference(truth,db)[1])

    def test_commander_audit_keeps_other_events_in_temporal_matching(self):
        def active(seconds, target):
            return {"time_s": seconds, "match": {"match_id": 1}, "acting_side": "ally",
                    "target": {"side": "enemy", "unit": target}}
        report = {"sha256": "abc", "events": [active(1, "晴明"), active(1.4, "平将门"), active(3, "神乐")]}
        truth = {"video_sha256": "abc", "actions": [
            {"time_s": 1, "side": "enemy", "target_name": "平将门"},
            {"time_s": 1.4, "side": "enemy", "target_name": "晴明"},
            {"time_s": 3, "side": "enemy", "target_name": "神乐"}]}
        metric = commander_score(report, {"turns": [], "soul_triggers": []}, truth, {"晴明", "神乐"})
        self.assertEqual(metric, {"correct": 1, "nonempty": 2, "reference": 2})

    def test_negative_window_and_unconfirmed_options(self):
        q={"keyframes":{"before":18,"highlight":20,"settlement":24},"field_type":"目标","match_id":1}
        t={"phase":"cast","start_frame":8,"end_frame":39,"release_frame":31,"fields":[{"field_type":"目标",
           "status":"uncertainty","candidates":[{"value":"平将门","score":.8}]}]}
        self.assertFalse(false_alarm(q,[t],{}))
        self.assertIsNone(field_value(q,t,{}))
        self.assertIsNone(aligned(q,{"start_frame":10,"end_frame":25},[t]))
        self.assertTrue(false_alarm(q,[{**t,"release_frame":20}],{}))

    def test_equipped_is_not_a_proc_and_primary_is_not_splash(self):
        q={"keyframes":{"before":18,"highlight":20,"settlement":24},"field_type":"御魂","match_id":1}
        t={"phase":"cast","start_frame":8,"end_frame":39,"release_frame":20,"proof":{"equipment":{
           "status":"high-confidence","basis":"inner_circle_art","set":"薙魂","bbox_game":[700,300,722,322]}}}
        self.assertIsNone(field_value(q,t,{}))
        q.update(reason="rail_equipment_circle",bbox_game=[200,175,215,191])
        self.assertEqual(field_value(q,t,{}),"薙魂")
        self.assertFalse(false_alarm(q,[t],{}))
        t.update(target={"unit":"平将门"},command_target={"mode":"select_unit"},effect_scope="all_enemies")
        self.assertEqual(field_value({**q,"field_type":"目标"},t,{}),"平将门")
