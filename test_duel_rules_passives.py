"""Deterministic event probes for the 30 previous passive no-delta cases.

Fixtures use neutral stats and extra turns to
keep gauge travel and natural orb payouts out of the measurements.
"""
import unittest
from dataclasses import replace
from fractions import Fraction

from combat_effects import Status
from combat_sim import SingleHit
from test_duel_rules_branches import duel
from test_combat_mechanics import Scripted, character, fighter, grant


def caster(key, side):
    return replace(fighter(key, side), skills=(SingleHit("耗火", 1, 3), SingleHit("普攻", 1, 0)))


def game(owner, *others, enemy=None, rng=None, **stats):
    return duel(character(owner, key="C", **stats), *others,
                enemy or fighter("X", "B", hp=10000), rng=rng)


def kit(b):
    return b._classic.by_key["C"]


def ally(**kwargs):
    return fighter("A", "A", **kwargs)


def basic(b, actor="C", target="X"):
    name = next(s.name for s in b._units[actor].skills if b._basic(s))
    return grant(b, actor, name, target)


def shield(b, key, name):
    return sum(x.amount for x in b._field.shields[key] if x.name == name)


class PassiveTriggers(unittest.TestCase):
    def test_debuff_intent(self):
        b = game("源赖光")
        speed = b._speed("C")
        b.apply_status("C", "X", Status("减益", "debuff", 2))
        self.assertEqual(b._fate.intent["C"], [3])
        self.assertAlmostEqual(float(b._speed("C") / speed), 1.02)

    def test_armor_counter(self):
        b = game("源赖光", enemy=fighter("X", "B", attack=20))
        grant(b, "X", "普攻", "C")
        self.assertEqual(b.hp_of("C"), 1000)
        self.assertEqual(b.hp_of("X"), 850)
        self.assertEqual(b._forms.counter_count["C"], 1)

    def test_no_spend_and_enemy_orbs(self):
        b = game("小鹿男", enemy=caster("X", "B"))
        basic(b)
        self.assertEqual(b._rail.deer["C"], 1)
        grant(b, "X", "耗火", "C")
        self.assertEqual(b.gauge_of("C"), Fraction(1, 5))

    def test_extra_turn_threshold(self):
        for roll, expected in ((.29, True), (.30, False)):
            b = game("镰鼬", rng=Scripted(roll))
            grant(b, "C", "兄弟之绊")
            self.assertEqual("C" in b._granted, expected)

    def test_shadow_absorption(self):
        b = game("白藏主", ally())
        basic(b)
        self.assertEqual(kit(b).shadows["A"], 100)
        self.assertEqual(b._field.effective_attack(b._units["X"]), 90)  # 残炎
        grant(b, "X", "普攻", "A")
        self.assertEqual(b.hp_of("A"), 946)
        self.assertEqual(kit(b).shadows["A"], 64)

    def test_fire_threshold(self):
        b = game("浮世青行灯", caster("A", "A"))
        kit(b).fire = 29
        grant(b, "A", "耗火", "X")
        self.assertEqual(kit(b).fire, 30)
        self.assertAlmostEqual(b.hp_of("X"), 10000 - 100 - 231)

    def test_falcon_and_ally_critical(self):
        b = game("初翎山风", ally(), enemy=fighter("X", "B", crit=1))
        self.assertEqual(b.gauge_of("C"), Fraction(1, 5))
        grant(b, "X", "普攻", "A")
        self.assertEqual(b.gauge_of("C"), Fraction(3, 10))

    def test_spring_after_revival(self):
        b = game("蝉冰雪女", ally(), enemy=fighter("X", "B", attack=2000))
        grant(b, "X", "普攻", "A")
        self.assertIn("A", kit(b).corpses)
        grant(b, "C", "息吹", "A")
        self.assertGreater(b.hp_of("A"), 0)
        self.assertEqual(b._speed("A"), 120)
        self.assertAlmostEqual(grant(b, "A", "普攻", "X").damage, 120)

    def test_ink_life_resist_and_paint_removal(self):
        b = game("绘世花鸟卷", ally())
        self.assertEqual(b._field.body_life("A"), (1100, 1100, 0))
        self.assertAlmostEqual(b._field.effective_resist("A"), .20)
        grant(b, "C", "绘梦浮生", "X")
        obj = b.summon_for("B")
        b._summons.release(obj)
        b._summons.release(obj)
        self.assertEqual(b.gauge_of("C"), Fraction(3, 10))

    def test_crit_damage_leader_assist(self):
        b = game("食灵", ally(crit_damage=2))
        grant(b, "A", "普攻", "X")
        self.assertTrue(any(t[2] == "热浪助战" for t in b._kit.log))
        self.assertLess(b.hp_of("X"), 9900)

    def test_ridge_spend_and_repeat(self):
        b = game("不见岳", caster("A", "A"), defense=50)
        self.assertEqual((kit(b).cloud, kit(b).rock), (1, 1))
        self.assertAlmostEqual(grant(b, "A", "普攻", "X").damage, 160)
        self.assertEqual(kit(b).cloud, 2)
        grant(b, "A", "耗火", "X")
        self.assertEqual(shield(b, "A", "峦纹·山色"), 175)
        self.assertAlmostEqual(b._field.effective_resist("A"), .30)
        b._field.shift_life("A", -300)
        b.apply_status("X", "A", Status("减益", "debuff", 2))
        basic(b)
        self.assertEqual((kit(b).cloud, kit(b).rock), (0, 0))
        self.assertEqual(b.hp_of("A"), 850)
        self.assertNotIn("减益", b._field.states["A"])
        self.assertAlmostEqual(grant(b, "A", "耗火", "X").damage, 160 * 1.09)

    def test_book_counter(self):
        b = game("大夜摩天阎魔", ally(), enemy=fighter("X", "B", attack=600))
        basic(b)
        self.assertEqual(kit(b).book, 600)
        grant(b, "X", "普攻", "A")
        self.assertEqual(kit(b).used, 1)
        self.assertTrue(any(t[2] == "安魂鬼域" for t in b._kit.log))

    def test_advance_threshold(self):
        b = game("心狩鬼女红叶")
        b.advance_gauge("X", .29)
        self.assertFalse(kit(b).ashes["X"])
        b.advance_gauge("X", .30)
        self.assertEqual(kit(b).ashes["X"], 1)
        self.assertIn("叶烬", b._field.states["X"])

    def test_heavenly_command(self):
        b = game("须佐之男", ally(speed=200))
        b.use_heavenly_might("X")
        self.assertEqual(b._forms.heavenly_blades["C"], 5)
        self.assertAlmostEqual(b.hp_of("X"), 9769)
        self.assertEqual(shield(b, "C", "雷盾"), 49)

    def test_orb_track(self):
        b = game("流光追月神", ally())
        b._orbs["A"].progress = 0
        basic(b)
        self.assertEqual(b._orbs["A"].progress, 3)

    def test_silence_immunity(self):
        b = game("言灵")
        self.assertEqual(b.apply_status("X", "C", Status("沉默", "control", 1, silences=True)), "immune")
        self.assertAlmostEqual(b._field.effective_resist("C"), .24)

    def test_overheal_storage(self):
        b = game("渺念萤草", ally())
        self.assertEqual(kit(b).seeds["A"], 2)
        b._field.heal("A", 70)
        self.assertEqual(kit(b).power, 70)

    def test_ally_followup(self):
        b = game("天照", ally())
        grant(b, "C", "神圣裁决", "X")
        self.assertIn("天晖", b._field.states["A"])
        grant(b, "A", "普攻", "X")
        hits = next(t[4] for t in b._kit.log if t[2] == "无灭")
        self.assertAlmostEqual(hits[0].damage, 70)

    def test_guard_control_break(self):
        b = game("本真三尾狐", enemy=fighter("X","B",attack=250))
        stun = Status("眩晕","control",1,blocks_action=True)
        self.assertEqual(shield(b, "C", "灵狐守护"), 140)
        self.assertEqual(b.apply_status("X","C",stun), "immune")
        grant(b, "X", "普攻", "C")
        self.assertEqual(b.apply_status("X","C",stun), "applied")

    def test_ally_spend(self):
        b = game("福悦座敷童子", caster("A","A"))
        grant(b, "A", "耗火", "X")
        self.assertEqual(kit(b).luck, 3)

    def test_orbs_and_delay(self):
        b = game("晨晖惠比寿")
        b._orbs["A"].balance = 2
        b.advance_gauge("X", .50)
        basic(b)
        self.assertEqual(b.orbs_for("A"), 4)
        self.assertEqual(b.gauge_of("X"), Fraction(35,100))

    def test_soul_charges(self):
        b = game("龙吟铃鹿御前", ally())
        self.assertEqual(kit(b).charges["A"], 3)
        self.assertAlmostEqual(grant(b,"A","普攻","X").damage, 155)
        self.assertEqual(kit(b).charges["A"], 2)

    def test_bath_crossing(self):
        b = game("猫川", ally())
        b._field.shift_life("A",-300)
        b.apply_status("X","A",Status("减益","debuff",2))
        b.advance_gauge("A", .71)
        self.assertAlmostEqual(b.hp_of("A"), 798)
        self.assertNotIn("减益", b._field.states["A"])

    def test_mark_transfer_and_assist(self):
        b = game("心友犬神", character("晴明",key="Y"), fighter("Z","B",hp=5000))
        basic(b)
        basic(b)
        self.assertEqual((kit(b).carrier, kit(b).stacks), ("X", 2))
        self.assertEqual(b.gauge_of("Y"), Fraction(1,10))
        self.assertAlmostEqual(b._field.effective_hit("Y"), .20)
        basic(b,target="Z")
        self.assertEqual((kit(b).carrier, kit(b).stacks), ("Z", 2))
        self.assertNotIn("雀之印", b._field.states["X"])
        basic(b, "Y", "Z")
        self.assertEqual(kit(b).stacks, 4)
        basic(b, target="Z")
        self.assertIsNone(kit(b).carrier)
        hits = next(t[4] for t in b._kit.log if t[2] == "雀灵·天心斩")
        self.assertEqual([h.damage for h in hits], [80] * 5)

    def test_instrument(self):
        b = game("瑶音紧那罗", ally())
        self.assertEqual(b._field.effective_defense(b._units["A"]),160)
        self.assertEqual(b._field.effective_resist("C"),1)

    def test_rainbow_storage(self):
        b = game("晴思日和坊", ally())
        previous = kit(b).energy
        grant(b, "A", "普攻", "X")
        self.assertAlmostEqual(kit(b).energy - previous, 30)

    def test_karuta(self):
        b = game("歌留多")
        grant(b, "C", "五光斩", "X")
        self.assertIn("猪鹿蝶", b._field.states["X"])
        self.assertEqual(kit(b).memory["X"], 3)
        self.assertEqual(b.orbs_for("B"), 7)

    def test_faith_threshold(self):
        b = game("思金神", ally(attack=180))
        kit(b).faith = 11
        grant(b, "X", "普攻", "A")
        self.assertEqual(shield(b, "A", "信仰"), 160)
        self.assertEqual(kit(b).faith, 0)
        self.assertIn("A", b._granted)

    def test_dragon(self):
        b = game("晴明", rng=Scripted(*([.01]*12)))
        grant(b, "X", "普攻", "C")
        self.assertAlmostEqual(b.hp_of("X"), 9880)
        self.assertIn("眩晕", b._field.states["X"])

    def test_fox(self):
        b = game("神乐", enemy=fighter("X", "B", attack=150))
        grant(b, "X", "普攻", "C")
        self.assertEqual(b._guardians.fox_used["C"], 1)
        self.assertAlmostEqual(b.hp_of("X"), 880)
        self.assertIn("天狐神火·破防", b._field.states["X"])
