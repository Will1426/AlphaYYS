"""Hand-calculated player-mode fixtures. No client, OCR or external data needed."""
from random import Random
import unittest

from action_evaluator import legal_actions
from combat_effects import Status
from combat_sim import Battle, OrbRules
from shikigami_registry import registry
from test_combat_mechanics import Scripted, character, fighter, grant
from test_life_calibration import BREATH, MIRROR, mirror_battle


def scenario(owner, **stats):
    return Battle([character(owner, key="S", speed=300, **stats),
                   fighter("F", "A"), fighter("X", "B", hp=10000)],
                  OrbRules(initial=8), rng=Random(12))


def choices(b, name):
    return [a.target_key for a in legal_actions(b) if a.skill_name == name]


class CastClockTests(unittest.TestCase):
    def test_fixed_clocks_exclude_cast_and_other_actors(self):
        for owner, name, target, wait, basic in (
                ("修罗鬼童丸", "骨锁拥魂", "X", 1, "蚀骸"),
                ("般若", "鬼袭", None, 2, "鬼之爪"),
                ("神乐", "通灵·冥蝶", None, 1, "伞击")):
            with self.subTest(owner=owner):
                for level in (1, "max"):
                    row = next(s for s in registry.skills_of(owner, skill_level=level) if s["name"] == name)
                    self.assertEqual(row["cooldown"], wait)
                b = scenario(owner)
                b.act(name, target)
                grant(b, "F", "普攻", "X")
                for left in range(wait, 0, -1):
                    self.assertEqual(b._kit.cooldowns["S", name].turns, left)
                    b.grant_turn("S")
                    self.assertEqual(choices(b, name), [])
                    b.act(basic, "X")
                b.grant_turn("S")
                self.assertEqual(choices(b, name), [target])

    def test_sealed_auto_cast_does_not_fire_on_unlock(self):
        for lock in (dict(silences=True), dict(blocks_action=True), dict(confuses=True)):
            with self.subTest(lock=lock):
                b = mirror_battle(enemy_attack=1100)
                f = b._field
                f.put_status("D", Status("限制", "control", 2, **lock), 1.)
                grant(b, "E", "普攻", "D")
                self.assertEqual(f.black_amount("D"), 1000.)
                b.dispel("D", "限制")
                grant(b, "M", "水无垠", "E")
                self.assertNotIn(("D", BREATH), b._kit.cooldowns)
                self.assertFalse(b._life.pending_breath)

    def test_only_outgoing_dragon_hit_has_reduced_coefficient(self):
        b = mirror_battle(enemy_attack=200., defense=300.)
        grant(b, "D", BREATH, "D")
        b._field.black_hp["D"] = 1000.
        t = grant(b, "E", "普攻", "D")
        self.assertAlmostEqual(t.hits[0].hp_loss, 200.)
        self.assertEqual(b._field.black_amount("D"), 800.)

    def test_lethal_follow_up_cancels_queued_breath(self):
        b = Battle([character("龙珏", key="L", attack=2000, speed=300),
                    character("龙珏", "B", key="R")], rng=Random(42))
        t = b.act("龙叱", "R")
        self.assertEqual([h.hp_loss for h in t.hits], [0, 600, 400])
        self.assertNotIn(("R", BREATH), b._kit.cooldowns)
        self.assertFalse(b._life.pending_breath)

    def test_serious_injury_coefficient_applies_before_absorption_per_segment(self):
        b = scenario("龙珏")
        b._field.black_hp["X"] = b.hp_of("X")
        b._field.add_shield("X", 50.)
        t = b.act("龙叱","X")
        self.assertEqual([h.multiplier for h in t.hits], [.30]*3)
        self.assertEqual([h.absorbed for h in t.hits], [30.,20.,0.])
        self.assertEqual([h.hp_loss for h in t.hits], [0.,10.,30.])
        self.assertEqual(b._field.black_amount("X"),9960.)


class ZenTests(unittest.TestCase):
    def test_mean_of_ratios_not_weighted_by_max_life(self):
        b = Battle([character("禅心云外镜", key="M", speed=300),
                    fighter("F", "A", hp=3000), fighter("X", "B")])
        b._field.hp["F"] = 600.
        b.begin_turn()
        self.assertEqual((b.hp_of("M"), b.hp_of("F")), (600., 1800.))

    def test_spell_uses_original_resist_and_recipient_clock(self):
        b = scenario("禅心云外镜", effect_resist=.8)
        f = b._field
        f.put_status("F", Status("弱化", "debuff", 2), 1.)
        b.act("心净明", "F")
        self.assertAlmostEqual(f.effective_resist("F"), .25 + .8*.3)
        self.assertEqual(f.states["F"]["弱化"].turns, 1)
        grant(b, "S", "水无垠", "X")
        grant(b, "F", "普攻", "X")
        self.assertAlmostEqual(f.effective_resist("F"), .49)
        grant(b, "F", "普攻", "X")
        self.assertAlmostEqual(f.effective_resist("F"), .25)

    def test_basic_shortens_own_negative_only(self):
        b = scenario("禅心云外镜")
        for k in ("S","F","X"):
            b._field.put_status(k, Status("弱化", "debuff", 3), 1.)
        b.act("水无垠", "X")
        self.assertEqual([b._field.states[k]["弱化"].turns for k in ("S","F","X")], [1, 3, 3])

    def test_break_stack_cap_no_recollection(self):
        b = Battle([character("禅心云外镜", key="M", speed=300),
                    *(fighter(str(k), "A") for k in range(6)), fighter("X","B")], OrbRules(initial=8))
        b.act(MIRROR)
        for k in ("M", *(str(i) for i in range(6))):
            b._field.absorb(k, 500., on_break=b._turns.shield_ended)
        buff = b._field.states["M"]["神镜·加速"].effect
        self.assertFalse(buff.dispellable)
        self.assertEqual(buff.speed_delta, 60)
        grant(b, "M", "水无垠", "X")
        self.assertNotIn("神镜·加速", b._field.states["M"])
        grant(b, "M", "水无垠", "X")
        self.assertEqual(b.hp_of("M"), 501.)  # equal flip +1, no ward left

    def test_flip_uses_original_recipients_even_if_cooldown_is_reset(self):
        b = scenario("禅心云外镜")
        b._field.untargetable.add("F")
        b.act(MIRROR)
        b._field.untargetable.remove("F")
        b._kit.cooldowns.pop(("S", MIRROR))
        b._field.put_status("S", Status("封被动","debuff",3,seals_passive=True), 1.)
        b.grant_turn("S")
        self.assertEqual(choices(b, MIRROR), [])
        b.act("水无垠","X")
        grant(b, "S", "水无垠","X")
        self.assertEqual(b.hp_of("F"), 1000.)
        self.assertEqual(b.hp_of("S"), 876.)
        self.assertFalse(b._turns.mirror_targets)

    def test_caster_death_returns_unspent_shield_without_flip(self):
        b = scenario("禅心云外镜")
        b.act(MIRROR)
        b._field.hp["F"] = 200.
        b._take_damage("S", 1200., 1, False, 1, False, 1., source="X")
        self.assertEqual(b.hp_of("S"), 0.)
        self.assertEqual(b.hp_of("F"), 575.)
        self.assertEqual(b.shield_of("F"), 0.)
        self.assertFalse(b._turns.mirror_bouts)


class OtherKitTests(unittest.TestCase):
    def test_correct_level_and_segment_count(self):
        for owner, name, level, expected in (
                ("三尾狐","尾袭","max",[1.2]), ("三尾狐","红颜怒发","max",[1.06]*3),
                ("神乐","召唤·炼狱",1,[.36]*3), ("神乐","召唤·炼狱","max",[.468]*3),
                ("不知火","终舞",1,[.62]*2), ("不知火","终舞","max",[.72]*2)):
            row = next(s for s in registry.skills_of(owner, skill_level=level) if s["name"] == name)
            self.assertEqual(row["effects"][0]["multipliers"], expected)

    def test_field_opener_and_cast_cost(self):
        b = scenario("寻香行")
        self.assertEqual(b._kit.fields["S","明香境"].turns, 3)
        t = b.act("缚梦明香")
        self.assertEqual(t.orbs_before - t.orbs_after_cost, 2)

    def test_sword_unlock_only_affects_next_cast(self):
        b = scenario("市加美")
        kit = b._classic.by_key["S"]
        kit.phantoms = 3
        self.assertEqual(choices(b, "寂灭现前"), [None])
        first = b.act("寂灭现前")
        self.assertEqual(first.orbs_before - first.orbs_after_cost, 2)
        self.assertEqual((kit.phantoms, kit.flowers), (5, 4))
        self.assertFalse(first.hits)
        b.grant_turn("S")
        self.assertEqual(choices(b, "寂灭现前"), ["X"])
        second = b.act("寂灭现前", "X")
        self.assertEqual(second.orbs_before - second.orbs_after_cost, 3)
        self.assertEqual([h.multiplier for h in second.hits], [3.39]*3)

    def test_locked_enemy_takes_two_extra_capped_segments_then_lock_refreshes(self):
        b = Battle([character("刻世命", key="S", speed=300, hp=15000),
                    fighter("X","B",hp=10000), fighter("Y","B",hp=10000)],
                   OrbRules(initial=8), rng=Scripted())
        b.act("心界","X")
        b._field.states["X"]["心锁"].turns = 1
        b._field.hp["S"] = 8000.
        t = grant(b,"S","无界拓印")
        # 8% of 15000 = 1200, capped at 8 * 100 for each individual strike.
        for key, count in (("X",5), ("Y",3)):
            self.assertEqual([h.hp_loss for h in t.hits if h.target == key], [800.]*count)
        self.assertEqual(b.hp_of("S"), 9800.)
        self.assertEqual(b._field.states["X"]["心锁"].turns, 2)
        plain = scenario("刻世命", hp=2000)
        self.assertEqual([h.damage for h in plain.act("无界拓印").hits], [160.]*3)

    def test_bodhi_counts_lost_enemies_and_extends_incense(self):
        b = Battle([character("寻香行", key="S", speed=300), fighter("X","B"),
                    fighter("Y","B",hp=50)], OrbRules(initial=8), rng=Scripted())
        b.act("御香引","Y")
        self.assertEqual(b.hp_of("Y"),0.)
        before = b._kit.fields["S","明香境"].turns
        t = grant(b,"S","菩提愿")
        self.assertEqual([(h.target,h.multiplier) for h in t.hits], [("X",1.12)])
        self.assertEqual(b._kit.fields["S","明香境"].turns, before)

    def test_seimei_consumes_only_present_marks_and_uses_shared_barrier(self):
        b = scenario("晴明")
        self.assertEqual(choices(b, "言灵·一式"), [])
        b._field.hp["F"] = 300.
        b.act("符咒·生")
        grant(b,"S","符咒·灭")
        grant(b,"S","基础术式","X")
        t = grant(b,"S","言灵·一式")
        self.assertEqual([h.hp_loss for h in t.hits],[20.])
        self.assertEqual(b.hp_of("F"),400.)
        for k in ("F","S","X"):
            self.assertFalse({"符咒·乱","符咒·生","符咒·灭"}.intersection(b._field.states[k]))
        grant(b,"S","言灵·守")
        self.assertAlmostEqual(b._field.barriers["S","言灵·守"],140.)

    def test_fox_lifesteal_and_full_hp_bonus(self):
        b = scenario("三尾狐")
        self.assertAlmostEqual(b.act("尾袭","X").hits[0].damage,138.)
        b._field.hp["S"] = 400.
        self.assertAlmostEqual(grant(b,"S","尾袭","X").hits[0].damage,120.)
        self.assertAlmostEqual(b.hp_of("S"),448.)

    def test_iron_rat_attack_debuff_and_second_segment_vulnerability(self):
        b = Battle([character("铁鼠",key="S",speed=300), fighter("X","B")],
                   OrbRules(initial=8), rng=Scripted(), effect_policy=lambda *_: 1.)
        t = b.act("钱即正义")
        self.assertEqual(len(t.hits),2)
        self.assertAlmostEqual(t.hits[0].damage,52.)
        self.assertAlmostEqual(t.hits[1].damage,52.*1.4)
        grant(b,"X","普攻","S")
        self.assertAlmostEqual(b._field.effective_attack(b._units["X"]),80.)

    def test_one_eye_resistance_expires_on_owners_next_turn(self):
        b = scenario("独眼小僧")
        grant(b,"X","普攻","S")
        self.assertAlmostEqual(b._field.effective_resist("F"),.20)
        b.grant_turn("S")
        b.begin_turn()
        self.assertAlmostEqual(b._field.effective_resist("F"),0.)

    def test_one_eye_rebounds_next_hit_even_if_ward_absorbs_all(self):
        b = scenario("独眼小僧")
        grant(b,"X","普攻","S")
        self.assertEqual(b.hp_of("X"),10000.)
        b._field.add_shield("F",200.)
        grant(b,"X","普攻","F")
        self.assertEqual((b.shield_of("F"),b.hp_of("X")), (100.,9980.))
        grant(b,"S","投石","X")
        old_hp = b.hp_of("X")
        grant(b,"X","普攻","F")
        self.assertEqual(b.hp_of("X"),old_hp)

    def test_converted_dragon_hit_cancels_rebound(self):
        b = Battle([character("独眼小僧",key="S"),fighter("F","A"),
                    fighter("X","B"),character("龙珏","B",key="L")], rng=Scripted())
        grant(b,"X","普攻","S")
        grant(b,"L","龙叱","F")
        self.assertEqual(b._field.black_amount("F"),300.)
        self.assertEqual(b._field.black_amount("L"),0.)

    def test_black_bar_uses_unmitigated_strike_against_shield(self):
        b = scenario("龙珏", defense=300.)
        b._field.black_hp["S"] = 1000.
        b._field.add_shield("S",75.)
        hit = grant(b, "X", "普攻", "S").hits[0]
        self.assertEqual((hit.absorbed,hit.hp_loss), (75.,25.))

    def test_lamp_handles_plain_hits_on_both_sides(self):
        b = scenario("浮世青行灯")
        lamp = b._classic.by_key["S"]
        start = lamp.fire
        grant(b,"F","普攻","X")
        grant(b,"X","普攻","F")
        self.assertEqual(lamp.fire,start)

    def test_flower_speed_is_undispellable_for_one_turn(self):
        b = scenario("夜溟彼岸花")
        b.act("殛尽黄泉")
        self.assertEqual(b._speed("S"),350.)
        self.assertFalse(b.dispel("S","殛尽黄泉·加速"))
        self.assertAlmostEqual(b._field.effective_attack(b._units["X"]),70.)
        grant(b,"S","落溟","X")
        self.assertEqual(b._speed("S"),300.)

    def test_demon_king_rounding_and_recovery_by_stance(self):
        b = scenario("鬼王酒吞童子")
        b.act("天火怒焱","S")
        b._field.hp["F"] = 999.
        grant(b,"F","普攻","X")
        self.assertEqual(b.hp_of("F"),760.)  # floor(999 * .24)
        b._field.hp["F"] = 755.
        self.assertAlmostEqual(b._field.aura_factor("F","damage"),1.24)
        grant(b,"S","烈焰焚天","X")
        b._teams.burn_damage["S"] = 101.
        b.grant_turn("S")
        b.begin_turn()
        b._field.put_status("S", Status("晕", "control", 1, blocks_action=True),1.)
        b.skip_turn()
        self.assertEqual(b.hp_of("F"),776.)  # ceil(101 * .20)
