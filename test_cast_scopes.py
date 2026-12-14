from dataclasses import replace
import unittest
from types import SimpleNamespace
from combat_sim import Battle, SingleHit
from test_combat_sim import LINEUP,OUR_FROG,THEIR_FROG,THEIR_TONGUE
from action_semantics import apply_effect_scope, selectable_skills

class CastScopesTest(unittest.TestCase):
    def test_command_and_effect_roundtrip(self):
        selected={"side":"enemy","slot_id":"enemy-2","unit":"蛙"}
        e={"actor":"甲","skill":"复合","target":selected,"decision_evidence":{}}
        apply_effect_scope(e,"enemy",{},{"selection_scope":"enemy","effect_scope":"all_enemies"})
        self.assertEqual(e["target"],selected)
        self.assertEqual(e["effect_target"]["scope"],"all_enemies")
        group=SingleHit("复合",.2,1,"all_enemies",selection_scope="enemy")
        battle=Battle([replace(u,skills=(group,)) if u==OUR_FROG else u for u in LINEUP])
        with self.assertRaises(ValueError):battle.act("复合")
        turn=battle.act_observed(e,{("enemy","enemy-2"):THEIR_FROG.key})
        self.assertEqual(turn.selected_target,THEIR_FROG.key)
        self.assertEqual(set(turn.affected_targets),{THEIR_FROG.key,THEIR_TONGUE.key})

    def test_select_self_then_affect_enemies(self):
        from test_public_catalog import decision_catalog
        from action_semantics import refresh_reviewed_options
        owner="鬼王酒吞童子";name="天火怒焱"
        catalog=decision_catalog()
        row=next(s for s in catalog.skills[owner] if s["name"]==name)
        self.assertEqual((row["selection_scope"],row["effect_scope"]),("self","all_enemies"))
        e=dict(actor=owner,acting_side="ally",skill=name,decision_evidence={},actor_before={"unit":owner},
               buttons=[{"name":name}],target={"side":"enemy","unit":"乙"})
        refresh_reviewed_options(e,catalog)
        self.assertEqual(e["buttons"][0]["possible_units_from_bars"],[{"scope":"self","unit":owner}])
        apply_effect_scope(e,"self",row=row)
        self.assertEqual(e["target"],{"scope":"self","unit":owner})
        self.assertEqual(e["effect_target"]["scope"],"all_enemies")
        skill=SingleHit(name,.2,0,"all_enemies",selection_scope="self")
        battle=Battle([replace(u,skills=(skill,)) if u==OUR_FROG else u for u in LINEUP])
        for wrong in (None,THEIR_FROG.key):
            with self.assertRaises(ValueError):battle.act(name,wrong)
        turn=battle.act_observed(e,{})
        self.assertEqual(turn.selected_target,OUR_FROG.key)
        self.assertEqual(set(turn.affected_targets),{THEIR_FROG.key,THEIR_TONGUE.key})

    def test_delayed_group_effect_replays_only_the_cast_and_rejects_an_unresolved_seat(self):
        skill=SingleHit("延后群效",.2,0,"enemy")
        battle=Battle([replace(u,skills=(skill,)) if u==OUR_FROG else u for u in LINEUP])
        event=dict(skill=skill.name,effect_scope="all_enemies",effect_timing="status_trigger",
                   command_target={"mode":"select_unit","side":"enemy","slot_id":"enemy-2"})
        with self.assertRaisesRegex(ValueError,"registered battle seat"):
            battle.act_observed(event,{})
        other_hp=battle.hp_of(THEIR_TONGUE.key)
        turn=battle.act_observed(event,{("enemy","enemy-2"):THEIR_FROG.key})
        self.assertEqual(turn.affected_targets,(THEIR_FROG.key,))
        self.assertEqual(battle.hp_of(THEIR_TONGUE.key),other_hp)

    def test_closed_owners_exclude_passive(self):
        catalog=SimpleNamespace(skills={"甲":[{"name":"普攻"},{"name":"被动","scope":"passive"}],"乙":[{"name":"甲技"}]})
        self.assertEqual(selectable_skills(catalog,["甲","乙"]),["普攻","甲技"])
