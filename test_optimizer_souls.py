"""Synthetic hand checks for three catalog-backed four-piece effects."""
from dataclasses import replace
import unittest

from action_evaluator import legal_actions
from combat_effects import Status
from combat_sim import Battle, OrbRules, SingleHit
from test_combat_mechanics import character, fighter, Scripted


class CurrentFourPieceTests(unittest.TestCase):
    def test_wheel_roll_grants_one_extra_turn_without_natural_gauge_reset(self):
        b = Battle((fighter("a", "A", speed=120, soul="轮入道"), fighter("b", "B", speed=115)),
                   rng=Scripted(.1999, .20))
        b._souls.rng = Scripted(.1999, .20)  # isolate the two proc draws from damage rolls
        first = b.act("普攻", "b")
        pos = b.gauge_of("a")
        self.assertTrue(first.natural)
        self.assertEqual(b.next_actor, "a")
        extra = b.act("普攻", "b")
        self.assertFalse(extra.natural)
        self.assertEqual(b.gauge_of("a"), pos)
        self.assertEqual(b.next_actor, "b")

    def test_wheel_cannot_grant_while_sealed(self):
        b = Battle((fighter("a", "A", speed=120, soul="轮入道"), fighter("b", "B", speed=115)), rng=Scripted(.01))
        b.apply_status("b", "a", Status("测试封印", "debuff", 1, seals_soul=True))
        b.act("普攻", "b")
        self.assertEqual(b.next_actor, "b")

    def test_wheel_native_dream_guarantee(self):
        b = Battle((character("神无月", speed=200, soul="轮入道"), fighter("b", "B", speed=180)), rng=Scripted(.99))
        b.act(next(s.name for s in b._units["神无月"].skills if s.kind=="basic"), "b")
        self.assertEqual(b.next_actor, "神无月")
        self.assertNotIn("神无月", b._field.ready_dream)

    def test_oil_unique_two_then_one_charge_and_clone_independence(self):
        actor = replace(fighter("cast", "A", speed=220, defense=100), skills=(SingleHit("妖术", 1, 2),))
        a, c = (fighter(k, "A", soul="油赤子", defense=100) for k in ("a","c"))
        target = fighter("x", "B", defense=100, soul="油赤子")
        b = Battle((actor, a, c, target), OrbRules(initial=1), rng=Scripted(.99))
        self.assertEqual(b.reserve_for("a", "灵元"), 2)
        self.assertEqual(b.reserve_for("c", "灵元"), 0)
        self.assertAlmostEqual(b._field.effective_defense(actor), 116.)
        self.assertTrue(any(o.skill_name == "妖术" for o in legal_actions(b)))
        clone = b.clone(seed=1)
        clone.act("妖术", "x")
        self.assertEqual(clone.orbs_for("A"), 0)
        self.assertEqual(clone.reserve_for("a", "灵元"), 1)
        self.assertAlmostEqual(clone._field.effective_defense(actor), 108.)
        self.assertAlmostEqual(clone._field.effective_defense(target), 116.)
        self.assertEqual(b.reserve_for("a", "灵元"), 2)

    def test_oil_leaves_layers_at_full_funding_and_rejects_unfunded_cast(self):
        actor = replace(fighter("a","A", speed=220, soul="油赤子"),
                        skills=(SingleHit("一火", 1, 1), SingleHit("四火", 1, 4)))
        b = Battle((actor, fighter("e","B")), OrbRules(initial=1))
        self.assertNotIn("四火", [o.skill_name for o in legal_actions(b)])
        b.act("一火","e")
        self.assertEqual(b.reserve_for("a","灵元"), 2)
        self.assertEqual(b.orbs_for("A"), 0)

    def test_bell_checks_living_enemy_stun_each_hit_and_uses_hit_resist(self):
        rates = []
        def policy(chance, hit, resist):
            rates.append((chance, hit, resist))
            return 1.
        b = Battle((fighter("a","A",speed=200,soul="钟灵",effect_hit=.5), fighter("b","B",effect_resist=.25),
                    fighter("c","B",effect_resist=.4)), effect_policy=policy)
        b.act("普攻","b")
        self.assertTrue(b._field.blocked("b"))
        self.assertFalse(b._field.states["b"]["眩晕"].effect.dispellable)
        b.grant_turn("a")
        b.act("普攻","c")
        self.assertEqual(rates,[(.20,.5,.25),(.10,.5,.4)])

    def test_bell_ignores_stunned_ally_and_does_not_proc_on_absorbed_hit(self):
        b = Battle((fighter("a","A",speed=200,soul="钟灵"),fighter("b","B")))
        b._field.add_shield("b", 500)
        b.act("普攻","b")
        self.assertNotIn("眩晕", b._field.states["b"])
        b.apply_status("b","a",Status("眩晕","control",1,blocks_action=True))
        self.assertEqual(b._souls.control_hit(b._units["a"])[1], .2)


if __name__ == "__main__":
    unittest.main()
