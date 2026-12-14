"""Regression cases at the boundary between diagnostic output and policy training data."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from decision_tiers import MatchResults, grade


class TrainingGateTest(unittest.TestCase):
    def setUp(self):
        self.catalog=SimpleNamespace(skills={"甲":[{"name":"示例攻击","scope":"enemy","availability":"base"}]},
                                     units={"友方主角":{"role":"onmyoji"},"敌方主角":{"role":"onmyoji"}})
        self.version={"catalog_sha":"pinned","patch_transition":False,"version_interval":{"from":"2026-01-01"},
                      "catalog_upstream_time":"2026-01-02","effective_utc":"2026-01-03","date_basis":"recorded_at"}
        self.match={"match_id":1,"identity_conflicts":[],"roster_evidence":{"ally":{"友方主角":"observed"},
                    "enemy":{"敌方主角":"observed"}},"locked_picks":{"ally":dict(enumerate("甲乙丙丁戊",1)),
                                                                  "enemy":dict(enumerate("己庚辛壬癸",1))}}
        # Isolate visual grading from the historical source index. The integration checks
        # exercise the real per-subject balance evidence and patch-day boundaries.
        self.version["recorded_at"] = self.version["effective_utc"]
        def scoped(ver, **subjects):
            eligible = bool(ver.get("catalog_sha")) and not ver.get("patch_transition")
            return {"eligible":eligible,"reason":"ok" if eligible else "affected_or_unknown",
                    "patch_id":"fixture-patch","patch_transition":bool(ver.get("patch_transition"))}
        balance=patch("replay_balance.assess_balance",side_effect=scoped)
        balance.start()
        self.addCleanup(balance.stop)
        self.result=MatchResults()
        self.result.snapshots[1]=self.match
        self.event={"actor":"甲","actor_before":{"unit":"甲"},"skill":"示例攻击","match":self.match,
                    "target":{"side":"enemy","unit":"己","slot_id":"enemy-1","position_evidence":"measured_ring",
                              "name_source":"confirmed_draft_round_floor_layout","method":"moving_pointer_and_target"},
                    "decision_evidence":{"selected_slot":1,"matched_title":{"text":"示例攻击"},"ring_side":"enemy"},
                    "buttons":[{"slot":1,"name":"示例攻击","appearance":"visible"}]}

        self.event["time_s"]=10.
        self.event["decision_evidence"]["preclick_controls"]={"selected_skill":{
            "source":"unique_catalog_display_slot","unit":"甲","skill":"示例攻击","slot":1}}

    def test_missing_or_future_slot_confirmation_abstains(self):
        controls=self.event["decision_evidence"]["preclick_controls"]
        proof=controls.pop("selected_skill")
        self.grade()
        self.assertIsNone(self.event["training_action"])
        controls["selected_skill"]={**proof,"source":"prior_selected_slot_and_repeated_native_title",
                                    "source_time_s":8., "available_s":10.1}
        self.grade()
        self.assertIsNone(self.event["training_action"])

    def grade(self):
        return grade([self.event],self.result,self.catalog,self.version)[0]


    def set_basic(self):
        self.catalog.skills["甲"][0].update(kind="普攻",slot=1)
        self.event["actor_before"].update(evidence={"draft_to_cut_in":{"unit":"甲"},"catalog_rail":{"unit":"甲"}})
        self.event["target"]["xy"]=[100,100]
        self.event["decision_evidence"].update(matched_title=None,button_geometry=[
            {"selected":True,"slot":1,"appearance":"visible","support_frames":3}])

    def test_basic_without_title_needs_independent_actor_slot_and_camp(self):
        self.set_basic()
        self.assertEqual(self.grade()["tier"],"A")
        self.assertTrue(self.event["training_action"]["is_basic"])
        self.event["decision_evidence"]["button_geometry"][0]["selected"]=False
        self.assertIsNone(self.grade()["training_lineup"])
        self.assertIsNone(self.event["training_action"])

    def test_basic_without_title_rejects_conflicting_identity_and_title(self):
        self.set_basic()
        self.event["actor_before"]["evidence"]["catalog_rail"]={"unit":"乙"}
        self.grade()
        self.assertIsNone(self.event["training_action"])
        self.event["actor_before"]["evidence"]["catalog_rail"]={"unit":"甲"}
        self.catalog.skills["甲"].append({"name":"另一个技能"})
        self.event["decision_evidence"]["native_titles"]=[{"text":"另一个技能"}]
        self.grade()
        self.assertIsNone(self.event["training_action"])

    def test_group_cast_preserves_hover_only_as_input_evidence(self):
        self.catalog.skills["甲"][0]["scope"]="all_enemies"
        self.grade()
        self.assertIsNone(self.event["target"])
        self.assertEqual(self.event["training_action"]["target"],{"scope":"all_enemies","unit":None})
        self.assertEqual(self.event["decision_evidence"]["activation_click"]["unit"],"己")

    def test_independent_action_without_settlement(self):
        self.assertEqual(self.grade()["tier"],"A")
        self.assertEqual(self.event["training_action"]["target"]["unit"],"己")
        self.assertIsNone(self.event["training_lineup"])

    def test_field_cast_keeps_hover_out_of_action_label(self):
        self.catalog.skills["甲"][0]["scope"]="field"
        self.grade()
        self.assertEqual(self.event["training_action"]["target"],{"scope":"field","unit":None})
        self.assertEqual(self.event["decision_evidence"]["activation_click"]["unit"],"己")

    def test_no_unit_choice_and_two_conditional_effect_groups(self):
        self.catalog.skills["甲"][0]["scope"]="none"
        groups=[{"side":"enemy","condition":"marked","effect":"damage"},
                {"side":"ally","condition":"marked","effect":"advance"}]
        self.version["manual_choice_sources"]={"甲/示例攻击":{"scope":"none","primary_effect_scope":"all_enemies",
            "effect_groups":groups,"effects":["damage","advance"],"source":"fixture"}}
        self.grade()
        label=self.event["training_action"]
        self.assertEqual(label["command_target"],{"mode":"no_unit_choice"})
        self.assertEqual(label["target"],{"scope":"all_enemies","unit":None})
        self.assertEqual(label["effect_groups"],groups)
        self.assertIsNone(self.event["target"])

    def test_two_local_panel_fits_need_an_independent_input(self):
        self.catalog.skills["甲"][0]["scope"]="all_enemies"
        self.event["target"]=None
        self.event["decision_evidence"]["panel_closure"]={"row_evidence":{"source":"two_local_preclick_fits"}}
        self.grade()
        self.assertIn("local_panel_fit_without_independent_manual_input",self.event["gate_reasons"])
        self.event["decision_evidence"]["activation_click"]={"method":"moving_pointer_and_target",
            "input_support":"coincident_ring_changes"}
        self.grade()
        self.assertIsNotNone(self.event["training_action"])
    
    def test_automatic_followup_needs_independent_preclick_selection(self):
        self.version["manual_choice_sources"]={"甲/示例攻击":{"scope":"enemy",
            "same_title_can_trigger_automatically":True,"effects":["damage"],"source":"fixture"}}
        self.grade()
        self.assertIsNone(self.event["training_action"])
        self.assertIn("automatic_followup_lacks_independent_selection_cue",self.event["gate_reasons"])
        self.event["decision_evidence"]["preclick_controls"]["paired_selected_flares"]={"slot":1,"support_frames":3}
        self.grade()
        self.assertEqual(self.event["training_action"]["command_target"]["unit"],"己")

    def test_conflicting_target_or_weak_cursor_alone_abstains(self):
        self.event["target"]["input_support"]="prior_ring_geometry_at_moving_pointer"
        self.assertEqual(self.grade()["tier"],"C")
        self.assertIsNone(self.event["training_action"])
        self.event["target"].pop("input_support")
        self.match["identity_conflicts"]=[{"slot_id":"enemy-1"}]
        self.assertEqual(self.grade()["tier"],"C")

    def test_confirmed_draft_and_result_can_stand_without_an_action(self):
        self.event["actor_before"]["unit"]=None
        self.result.reads[1]=[{"time_s":5,"result":"win"},{"time_s":6,"result":"win"}]
        self.assertEqual(self.grade()["tier"],"B")
        self.assertIsNone(self.event["training_action"])
        self.assertEqual(self.event["training_lineup"]["result"],"win")
        self.result.reads[1][1]["result"]="loss"
        self.assertEqual(self.grade()["tier"],"C")

    def test_settlement_evidence_survives_missing_draft_pick(self):
        snap=self.result.snapshots[1]
        del snap["locked_picks"]["ally"][5]
        self.catalog.units["戊"]={"role":"shikigami"}
        snap["roster_evidence"]["ally"]["戊"]="independently_named_player_cast"
        snap["draft_reads"]={"ally":{"戊":2}}
        self.result.reads[1]=[{"time_s":5,"result":"win"},{"time_s":6,"result":"win"}]
        match=self.grade()
        self.assertEqual(match["result_evidence"],self.result.reads[1])
        self.assertEqual(match["inferred_picks"]["ally"]["draft_reads"],2)

    def test_compatibility_clip_cannot_export(self):
        self.version.update(recorded_at="2024-10-18",dataset_scope="compatibility_only")
        self.result.reads[1]=[{"time_s":5,"result":"win"},{"time_s":6,"result":"win"}]
        self.assertEqual(self.grade()["tier"],"C")
        self.assertIsNone(self.event["training_action"])
        self.assertIsNone(self.event["training_lineup"])

    def test_transition_and_unknown_snapshot_cannot_train(self):
        self.version["patch_transition"]=True
        self.assertEqual(self.grade()["tier"],"C")
        self.assertEqual(self.event["visual_tier"],"A")
        self.assertIsNone(self.event["training_action"])
        self.version.update(catalog_sha=None,patch_transition=False)
        self.assertEqual(self.grade()["tier"],"C")


class CollectionPolicyTest(unittest.TestCase):
    def test_notice_review_covers_index_without_dropping_mechanism_gates(self):
        from replay_balance import history, reviewed_mentions
        from test_public_catalog import catalog_path
        history.cache_clear()
        reviewed_mentions.cache_clear()
        self.addCleanup(history.cache_clear)
        self.addCleanup(reviewed_mentions.cache_clear)
        with patch('replay_balance.HISTORY', catalog_path().with_name('balance-history.json')):
            doc,_=history()
            reviews,_=reviewed_mentions()
        inputs={(kind, subject, date) for kind, groups in doc["unresolved_mentions"].items()
                for subject, days in groups.items() for date in days}
        self.assertTrue(inputs.issubset(reviews))
        for key in inputs:
            self.assertIn(reviews[key]["classification"], {"已建模","明确无关","需建模"})
            self.assertTrue(reviews[key]["evidence"])
        old=reviews["unit","帝释天","2026-04-29"]
        self.assertEqual(old["classification"], "需建模")
        self.assertNotIn("action",old["reviewed_scopes"])

    def test_dated_skill_kit_preserves_numbers_and_only_explicit_selection(self):
        from historical_skill_kits import norm, explicit_single_scope
        self.assertNotEqual(norm("造成攻击100%伤害。"),norm("造成攻击110%伤害。"))
        self.assertEqual(explicit_single_scope("对指定敌方目标造成伤害。"),"enemy")
        self.assertIsNone(explicit_single_scope("对敌方全体造成伤害。"))
        self.assertIsNone(explicit_single_scope("自动攻击指定敌方目标。"))

    def test_replay_finish_selection_contract(self):
        from replay_actions import SelectionReader
        from unittest.mock import Mock
        reader=object.__new__(SelectionReader)
        cap=Mock()
        for scope in ("all_enemies","all_allies","self","none"):
            self.assertIsNone(reader.select(cap,1.,[0,0,852,480],selection_scope=scope))
        cap.read.assert_not_called()

    def test_local_day_boundary_and_existing_public_date(self):
        from replay_scope import admission
        self.assertEqual(admission({"pubdate":"2025-05-31T16:00:00Z"}), "modern")
        self.assertEqual(admission({"pubdate":"2025-05-31T15:59:59Z"}), "published_before_modern_period")
        self.assertEqual(admission({"recorded_at":"2026-02-12"}), "modern")
        self.assertEqual(admission({"pubdate":"2026-01-01","recorded_at":"2022-01-01"}),
                         "recorded_before_modern_period")
        self.assertEqual(admission({"source_bvid":"example","recorded_at":"2026-01-01"}),
                         "missing_publication_date")

    def test_reject_old_metadata_before_requesting_playback(self):
        from replay_fetch import fetch
        from pathlib import Path
        with patch("replay_fetch.metadata", return_value=({}, {}, None, {"pubdate": 1500000000})):
            with self.assertRaisesRegex(ValueError,"published_before_modern_period"):
                fetch("opaque", Path("."))

    def test_sidecar_date_conflict(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from replay_version import video_dates
        with TemporaryDirectory() as path:
            video=Path(path)/"recording.mp4"
            video.with_suffix(".json").write_text('{"pubdate": 1500000000}', encoding="utf8")
            with self.assertRaises(ValueError):
                video_dates(video, pubdate=1800000000)


if __name__=="__main__":
    unittest.main()

