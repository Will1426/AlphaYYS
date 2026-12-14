from pathlib import Path
from types import SimpleNamespace
import unittest
from catalog_time_rift import observed_identity
from test_public_catalog import decision_catalog
from decision_tiers import candidate_action


class SpecialTurnTest(unittest.TestCase):
    def setUp(self):
        self.catalog=SimpleNamespace(summons=[dict(owner="八岐大蛇",name="毒液",form="蛇魔")])

    def test_summon_guardian_and_rift(self):
        for title,kind,participants,expected in [
                ("毒液","skill",["八岐大蛇"],("summon","蛇魔")),
                ("天狐神火","skill",["神乐"],("guardian","白藏主")),
                ("时之隙","system",["卑弥呼"],("time_rift",None))]:
            read=[dict(name=title,kind=kind,status="high-confidence")]
            self.assertEqual(observed_identity(read,self.catalog,participants),expected)
            read[0]["status"]="uncertainty"
            self.assertEqual(observed_identity(read,self.catalog,participants),(None,None))
            self.assertIsNone(candidate_action({"attention_proof":{"clock":{"action_class":expected[0]}}},self.catalog,{})[0])
        self.assertEqual(observed_identity([],self.catalog,["卑弥呼"]),(None,None))

    def test_waiting_and_unpaired_panels_only_survive_in_diagnostics(self):
        from attention_pipeline import accepted_casts
        r={"events":[{"time_s":1,"match":{"match_id":1},"attention_proof":{"clock":{"phase":"awaiting_input","turn_id":"1/0"}}},
                     {"time_s":2,"match":{"match_id":1},"attention_proof":{}}]}
        e={"turns":[{"turn_id":"1/0","phase":"awaiting_input","skill":"提案","fields":["目标"]}]}
        accepted_casts(r,e)
        self.assertFalse(r["events"])
        self.assertEqual([d["reason"] for d in r["rejected_panel_proposals"]],["awaiting_input","unpaired_panel"])
        self.assertFalse(e["turns"][0]["counted_turn"])
        accepted_casts(r,e)
        self.assertEqual(len(r["rejected_panel_proposals"]),2)

    def test_group_damage_without_a_primary_stays_unresolved(self):
        from attention_pipeline import confirm_group_command
        event=dict(target_scope="enemy",effect_scope="all_enemies",acting_side="ally",target=dict(slot_id="enemy-3"),
                   match=dict(roster={"enemy":["甲","乙"]}),attention_proof={})
        q={"field_type":"目标","status":"high-confidence","candidates":[]}
        def hit(unit,slot,n,m):
            return dict(unit=unit,side="enemy",slot_id=slot,bound=True,name_source="draft",
                        signals=[dict(type="hp",frame=n,registered=True,magnitude=m)])
        t={"fields":[q],"seat_responses":[hit("甲","enemy-1",12,8),hit("乙","enemy-2",12,30)]}
        confirm_group_command(event,t,[])
        self.assertIsNone(event["target"])
        self.assertEqual(q["status"],"uncertainty")
        t["seat_responses"][0]["signals"][0]["frame"]=11
        confirm_group_command(event,t,[])
        self.assertEqual(event["command_target"]["unit"],"甲")

    def test_actor_from_final_fusion_supplies_buttons_without_promoting_the_skill(self):
        from attention_pipeline import complete_skill_questions
        choices=[dict(name="甲一",scope="enemy"),dict(name="甲二",scope="enemy"),dict(name="不可点",scope="passive")]
        choices.extend(dict(name=f"形态{i}",base_name="甲一",availability="conditional") for i in range(6))
        c=SimpleNamespace(skills={"甲":choices})
        field=dict(field_type="技能",turn_id="1/0",status="uncertainty",candidates=[])
        t=dict(phase="cast",turn_id="1/0",side="ally",actor="甲",fields=[field.copy()])
        e=dict(events=[dict(attention_proof={"clock":{"turn_id":"1/0"}},match={"roster":{"ally":["甲"]}})])
        evidence={"turns":[t],"ask_me":[field]}
        complete_skill_questions(e,evidence,c)
        self.assertEqual([x["value"] for x in field["candidates"]],["甲一","甲二"])
        self.assertEqual(len(field["other_skill_forms"]),6)
        self.assertEqual(field["status"],"uncertainty")
        self.assertEqual(field["candidates"],t["fields"][0]["candidates"])

    def test_enemy_clock_rejects_evidence_from_opposing_manual_panel(self):
        from attention_pipeline import accepted_casts
        clock=dict(turn_id="1/0",phase="cast",control_mode="enemy",release_frame=14,fps=30,release_basis="first_visible_impact")
        t=dict(phase="cast",turn_id="1/0",fields=[],actor="甲",skill="甲技")
        e=dict(attention_proof=dict(clock=clock,target_source="confirmed_input_and_seat"),time_s=.5,actor="甲",
               actor_before={"side":"ally","unit":"甲"},target={"unit":"乙"},skill="甲技",input_origin="manual_panel",
               match={"match_id":1,"roster":{"ally":["甲"],"enemy":["乙"]}},tier="C")
        accepted_casts({"events":[e]},{"turns":[t],"ask_me":[]})
        self.assertEqual(e["input_origin"],"rail")
        self.assertIsNone(e["actor"]);self.assertIsNone(e["skill"]);self.assertIsNone(e["target"])

    def test_mountain_cast_scopes(self):
        skills={r["name"]:r for r in decision_catalog().skills["云间不见岳"]}
        self.assertEqual(skills["归山之路"]["scope"],"all_allies")
        self.assertEqual(skills["炎崖"]["scope"],"field")
