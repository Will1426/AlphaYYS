"""Deterministic accounting fixtures. All HP values use a 1,000-point bar."""
from random import Random
import unittest

import action_evaluator as ae
from combat_effects import DuelModifiers, Status
from combat_sim import Battle, OrbRules
from test_combat_mechanics import character, fighter, grant

BREATH = "龙息之力"
MIRROR = "万法皆空"


def mirror_battle(*, healing=1., enemy_attack=100., defense=0.):
    return Battle([character("禅心云外镜", key="M", speed=300),
                   character("龙珏", key="D", defense=defense), fighter("E", "B", hp=10000, attack=enemy_attack)],
                  OrbRules(initial=8), rank="fixture", rank_profiles={"fixture": DuelModifiers(healing=healing)},
                  rng=Random(3))


class BlackLifeTests(unittest.TestCase):
    def test_direct_payment_spends_black_without_turning_it_into_damage(self):
        b = mirror_battle()
        b.observe_input_phase("M", {"D": {"hp": .7532}}, {"A": 6})
        f = b._field
        f.black_hp["D"] = 522.9
        b.act(MIRROR)
        self.assertAlmostEqual(b.hp_of("D"), 376.6)
        self.assertAlmostEqual(f.black_amount("D"), 146.3)
        self.assertAlmostEqual(b.shield_of("D"), 500.)
        self.assertNotIn(("D", BREATH), b._kit.cooldowns)
        self.assertAlmostEqual(f.restore("D", 200), 53.7)
        self.assertAlmostEqual(b.hp_of("D"), 430.3)
        self.assertEqual(f.black_amount("D"), 0.)

    def test_mirror_replay_includes_the_redistribution_before_payment(self):
        b = mirror_battle()
        f = b._field
        f.hp["M"] = 506.4
        f.black_hp["D"] = 522.9
        b.begin_turn()
        self.assertAlmostEqual(b.hp_of("D"), 753.2)
        self.assertAlmostEqual(f.black_amount("D"), 276.1)
        b.act(MIRROR)
        self.assertAlmostEqual(b.hp_of("D"), 376.6)
        self.assertEqual(f.black_hp["D"], 0.)
        self.assertEqual(b.shield_of("D"), 500.)

    def test_old_snapshot_does_not_charge_overflow_twice_or_mutate_on_preview(self):
        b = mirror_battle(defense=300.)
        f = b._field
        f.hp["D"], f.black_hp["D"] = 376.6, 522.9
        before = ae._position_value(b, "A")
        offset, gain = f.restore_parts("D", 500.)
        self.assertAlmostEqual(offset, 376.6)
        self.assertAlmostEqual(gain, 123.4)
        self.assertEqual(f.black_hp["D"], 522.9)
        other = b.clone()
        other._field.black_hp["D"] = 376.6
        self.assertEqual(ae._position_value(other, "A"), before)
        for op in ("heal", "restore"):
            copy = b.clone()._field
            self.assertEqual(getattr(copy, op)("D", 100.), 0.)
            self.assertAlmostEqual(copy.black_hp["D"], 276.6)
            self.assertAlmostEqual(getattr(copy, op)("D", 400.), gain)
            self.assertEqual(copy.black_hp["D"], 0.)
            self.assertAlmostEqual(copy.hp["D"], 500.)

    def test_demon_king_burn_does_not_leave_an_oversized_black_bar(self):
        b = Battle([character("鬼王酒吞童子", key="G", speed=300),
                    character("龙珏", key="D"), fighter("E", "B")],
                   OrbRules(initial=8), rng=Random(7))
        b.act("天火怒焱", "G")
        b._field.black_hp["D"] = 900
        b.grant_turn("D")
        b.begin_turn()
        self.assertEqual(b.hp_of("D"), 760.)
        self.assertEqual(b._field.black_hp["D"], 660.)

    def test_roundoff_when_iron_and_shield_absorb_everything_cannot_create_negative_black(self):
        b = mirror_battle(enemy_attack=.29)
        b._field.iron["D"] = .03
        b._field.add_shield("D", 1.)
        grant(b, "E", "普攻", "D")
        self.assertEqual(b._field.black_hp.get("D", 0.), 0.)
        self.assertEqual(b.hp_of("D"), 1000.)

    def test_resampling_preserves_both_health_ratios(self):
        b = mirror_battle()
        f = b._field
        f.hp["D"], f.black_hp["D"] = 600., 550.
        b.replace_loadout("D", hp=500., attack=100., defense=100., speed=100.,
                          crit=0., crit_damage=1.5, effect_hit=0., effect_resist=0., soul=None)
        self.assertEqual((f.hp["D"], f.black_hp["D"]), (300., 275.))

    def test_restoring_cannot_add_life_until_black_is_offset(self):
        b = mirror_battle()
        f = b._field
        f.hp["D"], f.black_hp["D"] = 300., 250.
        b.begin_turn()
        self.assertEqual(f.hp["D"], 400.)
        self.assertEqual(f.black_hp["D"], 0.)
        self.assertEqual(f.hp["M"], 650.)


class DragonClockTests(unittest.TestCase):
    def test_auto_restores_first_then_dispels_and_uses_the_owner_clock(self):
        b = mirror_battle(enemy_attack=1200.)
        f = b._field
        f.hp["D"] = 400.
        f.put_status("D", Status("减益", "debuff", 2), 1.)
        grant(b, "E", "普攻", "D")
        self.assertEqual(b.hp_of("D"), 500.)
        self.assertNotIn("D", f.black_hp)
        self.assertNotIn("减益", f.states["D"])
        self.assertEqual(b.gauge_of("D"), .5)
        self.assertEqual(b._kit.cooldowns["D", BREATH].turns, 2)
        grant(b, "E", "普攻", "D")
        self.assertEqual(f.black_amount("D"), 500.)
        self.assertEqual(b.gauge_of("D"), .5)
        for n in (2, 1):
            b.grant_turn("D")
            self.assertNotIn(BREATH, {a.skill_name for a in ae.legal_actions(b)})
            self.assertEqual(b._kit.cooldowns["D", BREATH].turns, n)
            b.act("龙叱", "E")
        b.grant_turn("D")
        self.assertIn(BREATH, {a.skill_name for a in ae.legal_actions(b)})

    def test_manual_cast_blocks_auto_and_followup_breaks_full_black(self):
        b = Battle([character("龙珏", key="D", speed=300),
                    character("龙珏", "B", key="R", attack=500)], rng=Random(1))
        b.act(BREATH, "D")
        t = grant(b, "R", "龙叱", "D")
        self.assertEqual([h.hp_loss for h in t.hits], [0., 0., 150.])
        self.assertEqual(b._field.black_hp["D"], 850.)
        self.assertEqual(b.hp_of("D"), 850.)
        self.assertEqual(b._kit.cooldowns["D", BREATH].turns, 2)

    def test_two_dragons_can_finish_with_ordinary_multi_hits(self):
        b = Battle([character("龙珏", key="D", speed=300, attack=1000),
                    character("龙珏", "B", key="R", attack=1000)], rng=Random(2))
        b.act("龙叱", "R")
        # Black at hit one, two 300-point hits, then the queued 500 recovery
        # clears 400 black and restores the remaining 100 to displayed HP.
        self.assertEqual(b.hp_of("R"), 500.)
        grant(b, "D", "龙叱", "R")
        self.assertEqual(b.terminal_score("A"), 1.)
        self.assertNotIn("R", b._field.black_hp)


class MirrorWardTests(unittest.TestCase):
    def test_expiry_restores_only_unspent_ward_after_flip_and_ignores_heal_penalty(self):
        b = mirror_battle(healing=0., enemy_attack=200.)
        b.act(MIRROR)
        grant(b, "E", "普攻", "D")
        self.assertEqual(b.shield_of("D"), 300.)
        b._field.black_hp["D"] = 100.
        grant(b, "M", "水无垠", "E")
        self.assertEqual((b.hp_of("D"), b.shield_of("D")), (500., 300.))
        grant(b, "M", "水无垠", "E")
        # Equal flip contributes one point before restoring 75% of 300.
        self.assertEqual(b.hp_of("D"), 626.)
        self.assertEqual(b._field.black_hp["D"], 0.)
        self.assertEqual(b.shield_of("D"), 0.)
        self.assertEqual(b.hp_of("M"), 876.)
        self.assertEqual(b._field.states["M"]["神镜·加速"].turns, 1)

    def test_break_gives_speed_immediately_and_cannot_refund_again(self):
        b = mirror_battle(enemy_attack=500.)
        b.act(MIRROR)
        grant(b, "E", "普攻", "D")
        self.assertEqual(b.shield_of("D"), 0.)
        self.assertEqual(b.hp_of("D"), 500.)
        self.assertIn("神镜·加速", b._field.states["M"])
        grant(b, "M", "水无垠", "E")
        self.assertNotIn("神镜·加速", b._field.states["M"])
        grant(b, "M", "水无垠", "E")
        self.assertEqual(b.hp_of("D"), 501.)

    def test_flip_floor_applies_before_recovery_and_leaves_other_shields(self):
        b = mirror_battle()
        b.act(MIRROR)
        grant(b, "M", "水无垠", "E")
        f = b._field
        f.hp["M"] = f.hp["D"] = 950.
        f.black_hp["D"] = 800.
        f.add_shield("D", 42., name="外来盾")
        grant(b, "M", "水无垠", "E")
        self.assertEqual(b.hp_of("D"), 525.)
        self.assertEqual(b.hp_of("M"), 575.)
        self.assertEqual(f.black_hp["D"], 0.)
        self.assertEqual(b.shield_of("D"), 42.)


if __name__ == "__main__":
    unittest.main()
