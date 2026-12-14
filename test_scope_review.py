import hashlib
import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import sqlite3
import unittest

from action_semantics import SCOPED, apply_effect_scope
from combat_sim import Battle, SCOPES, SupportSkill
from test_public_catalog import catalog_path, decision_catalog

DEFAULT_DB = catalog_path()
from soul_review import rank_souls, clean_read, read_corrections
from test_combat_sim import OUR_FROG, THEIR_TONGUE


class ScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = decision_catalog()

    def test_reviewed_scopes_apply_to_the_exact_catalog_effect(self):
        patch = json.loads((DEFAULT_DB.parent/"decision-catalog-patch.json").read_bytes())
        rows = [r for r in patch["reviewed_scope"] if r.get("rationale") and r.get("source")]
        with closing(sqlite3.connect(DEFAULT_DB.as_uri()+"?mode=ro",uri=True)) as db:
            for row in rows:
                with self.subTest(skill=row["name"]):
                    actual,evidence,fx = db.execute("""SELECT d.scope,d.scope_evidence,s.effect FROM decision_skill d
                        JOIN decision_unit u ON d.owner=u.name JOIN skill s ON u.id=s.character_id AND s.name=d.name
                        WHERE d.owner=? AND d.name=?""",(row["owner"],row["name"])).fetchone()
                    self.assertEqual((actual,evidence),(row["scope"],"reviewed_snapshot_effect"))
                    self.assertEqual(hashlib.sha256(fx.encode()).hexdigest(),row["effect_sha256"])
        for actor,name,scope in (("因幡辉夜姬","愿满夜","field"),("白藏主","梦山狐影","field"),
                         ("神无月","美梦赐予","ally"),("绘世花鸟卷","绘梦浮生","enemy"),
                         ("帝释天","无垢莲华","enemy"),("荒","星辰之境","enemy"),
                         ("八岐大蛇","神念之影","all_enemies")):
            self.assertEqual(next(s["scope"] for s in self.catalog.skills[actor] if s["name"]==name),scope)

    def test_field_cast_spends_once_and_has_no_unit_recipients(self):
        self.assertIn("field",SCOPED & SCOPES)
        skill = SupportSkill("结界测试","field",cost=2)
        for click in (None, THEIR_TONGUE.key):
            battle = Battle((replace(OUR_FROG,skills=(skill,)),THEIR_TONGUE))
            turn = battle.act(skill.name,click)
            self.assertEqual((turn.scope,turn.selected_target,turn.target,turn.affected_targets),("field",None,None,()))
            self.assertTrue(turn.natural)
            self.assertEqual((turn.orbs_before,turn.orbs_after,turn.damage),(4,2,0))
            self.assertEqual(battle.next_actor,THEIR_TONGUE.key)
        event={"actor":"甲","target":{"unit":"乙"},"decision_evidence":{}}
        apply_effect_scope(event,"field")
        self.assertIsNone(event["target"])
        self.assertEqual(event["effect_target"],{"scope":"field","unit":None})
        self.assertEqual(event["decision_evidence"]["activation_click"],{"unit":"乙"})

    def test_manual_selection_alternatives_and_tier_follow_field(self):
        from action_semantics import refresh_reviewed_options
        from decision_tiers import candidate_action
        from replay_actions import SelectionReader
        from replay_decisions import DecisionReader
        self.assertIsNone(SelectionReader.select(None,None,None,None,"field"))
        actor="因幡辉夜姬"
        skill=next(s for s in self.catalog.skills[actor] if s["name"]=="愿满夜")
        btn={"slot":2,"appearance":"visible"}
        buttons=DecisionReader.alternatives(None,[btn],{2:[skill]},actor,{"slots":[]},4,[("",0)])
        self.assertEqual(buttons[0]["possible_units_from_bars"],[{"scope":"field"}])
        event={"actor":actor,"actor_before":{"unit":actor},"skill":skill["name"],"time_s":9.,
               "match":{"identity_conflicts":[]},"target":{"unit":"乙","side":"ally"},
               "decision_evidence":{"selected_slot":2,"matched_title":{"text":skill["name"]},"preclick_controls":{
                   "selected_skill":{"source":"unique_catalog_display_slot","unit":actor,"skill":skill["name"],"slot":2}}},
               "buttons":[{**buttons[0],"scope":"ally","possible_units_from_bars":[{"unit":"乙"}]}]}
        refresh_reviewed_options(event,self.catalog)
        self.assertEqual(event["buttons"][0]["possible_units_from_bars"],[{"scope":"field"}])
        apply_effect_scope(event,"field")
        label,reasons=candidate_action(event,self.catalog,{})
        self.assertEqual(reasons,[])
        self.assertEqual(label["command_target"],{"mode":"no_unit_choice"})
        self.assertEqual(label["target"]["scope"],"field")


class OCRTests(unittest.TestCase):
    def test_exact_system_and_local_partial_skill(self):
        souls={"火灵","薙魂","反枕","被服"}
        for raw in ("反击","协战","抵抗","免疫","追击","暴击","安魂"):
            self.assertEqual(rank_souls(raw,souls,["安魂鬼域"]),[])
        from soul_review import skill_fragment
        self.assertFalse(skill_fragment("安X魂",["安魂鬼域"]))
        self.assertFalse(skill_fragment("安魂",["安·魂鬼域"]))
        self.assertTrue(rank_souls("安魂",souls,["安鬼魂域"]))
        self.assertEqual(rank_souls("火灵",souls,["火灵降临"]),[("火灵",1.)])

    def test_icon_and_glyph_rank_remains_uncertain(self):
        names={"火灵","火甲","被服","薙魂"}
        self.assertEqual(rank_souls("火?",names,icon_scores={"火灵":.9})[0][0],"火灵")
        self.assertEqual(rank_souls("?服",names)[0][0],"被服")
        read=clean_read({"raw":"火您","kind":"soul","left_icon_scores":{"火灵":.99}},
                        names,[],{})
        self.assertEqual(read["name"],"火灵")
        self.assertTrue(0<read["score"]<.85)
        self.assertEqual(clean_read({"kind":"soul","raw":"安魂"},names,["安魂鬼域"],{}),None)

    def test_unknown_and_control_never_load_corrections(self):
        self.assertEqual(read_corrections("unknown","480p",Path(__file__),{}),{})
        self.assertEqual(read_corrections("holdout","480p",Path(__file__),{
            "holdout":{"usage":"calibration_only","quality":"480p"}}),{})
