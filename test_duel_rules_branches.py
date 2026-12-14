"""Boundary checks for the duel clock and temporary skill commands."""
import unittest
from fractions import Fraction

from action_evaluator import legal_actions, _TurnPolicy
from combat_effects import Status
from combat_sim import Battle, OrbRules
from duel_ranks import RANK_PROFILES
from test_combat_mechanics import Scripted, character, fighter, grant


def choices(b):
    opts = legal_actions(b)
    policy = _TurnPolicy(b, b._units[b.next_actor])
    for o in opts:
        list(policy.components(o))
    return {(o.skill_name, o.target_key) for o in opts}


def duel(*units, rng=None, rank=None):
    return Battle(units, rng=rng or Scripted(), rank=rank, rank_profiles=RANK_PROFILES,
                  orbs=OrbRules(initial=8))


class ClientRankTests(unittest.TestCase):
    def test_rank_table_shields_and_summons(self):
        for i, scale in enumerate((2.07,2.12,2.17,2.22,2.27,2.32,2.37,2.42,2.42), 1):
            profile = RANK_PROFILES[f"duel_rank_{i}"]
            self.assertEqual((profile.max_hp,profile.referee_speed), (scale, 50 + 10*i))
            self.assertEqual((profile.healing,profile.shield,profile.damage_taken),(1,1,1))
        b = duel(character("月读",key="C",soul="蚌精",speed=201),fighter("X","B"),
                 fighter("S","A",unit_kind="summon"),rank="duel_2400")
        self.assertEqual(b.max_hp_of("S"),1000)
        self.assertAlmostEqual(b._field.shields["C"][0].amount,242)
        b.act("虚诞月落")
        moon = b.summon_for("A")
        self.assertAlmostEqual(b.max_hp_of(moon.key),2420*.45)
        b = duel(character("猫川",key="C"),fighter("X","B"),rank="duel_2400")
        self.assertEqual(b.max_hp_of(b.summon_for("A").key),550)

    def test_direct_harvest_target_without_legal_actions_preview(self):
        b = duel(character("夜溟彼岸花",key="C",speed=200), fighter("X","B",hp=10000))
        turn = b.act("殛尽黄泉","X")
        self.assertEqual(turn.selected_target, "X")
        self.assertTrue(any(t[2]=="火照之路" for t in b.trigger_log))

    def test_harvest_implicit_target_only_with_one_enemy(self):
        c = character("夜溟彼岸花", key="C", speed=200)
        x = fighter("X", "B", hp=10000)
        self.assertEqual(duel(c, x).act("殛尽黄泉").selected_target, "X")
        b = duel(c, x, fighter("Y", "B", hp=10000))
        with self.assertRaises(ValueError):
            b.act("殛尽黄泉")
        self.assertIsNone(b._open)
        self.assertEqual(b.act("殛尽黄泉", "Y").selected_target, "Y")

    def test_referee_independent_from_commands_and_remaining_heal_cap(self):
        for rank, laps in (("duel_2400", 0), ("duel_celebrity", 1)):
            b = duel(fighter("a","A",speed=140,hp=100000),
                     fighter("x","B",speed=80,hp=100000), rank=rank)
            self.assertEqual(b.max_hp_of("a"), 242000)
            turn = b.act("普攻","x")
            self.assertEqual(b._field.referee_laps, laps)
            self.assertAlmostEqual(turn.damage, 100 + 15*laps)
            for _ in range(3):
                grant(b,"a","普攻","x")
            self.assertEqual(b._field.referee_laps, laps)
            while b._field.referee_laps < 10:
                b.act("普攻","x" if b.next_actor == "a" else "a")
            self.assertAlmostEqual(b._field.healing_multiplier, .2)
            self.assertGreaterEqual(b._field.referee_damage, 2.5)
            b._field.shift_life("a",-500)
            self.assertAlmostEqual(b._field.restore("a",100), 100)
            self.assertAlmostEqual(b._field.heal("a",100), 20)
            self.assertAlmostEqual(b._field.add_shield("a",100), 100)

    def test_control_net_probability_and_defense(self):
        b = duel(fighter("a","A",effect_hit=.5), fighter("x","B",defense=300,effect_resist=1.))
        self.assertAlmostEqual(b._field.application_chance("a","x",Status("晕","control",1),.60),.45)
        self.assertAlmostEqual(b.act("普攻","x").damage,50)


class BranchTests(unittest.TestCase):
    def test_bind_break_without_hitting_unit_and_group_replacement(self):
        b=duel(character("晴明"),fighter("x","B"),rng=Scripted(0.))
        b.act("言灵·缚","x")
        self.assertEqual(b._field.cages["x"],100)
        self.assertEqual(choices(b),{("普攻",None)})
        with self.assertRaises(ValueError):
            b.act("普攻","晴明")
        b.act("普攻")
        self.assertNotIn("言灵·缚·束缚", b._field.states["x"])
        self.assertEqual(b.hp_of("晴明"),1000)
        self.assertNotIn(("言灵·缚","x"), choices(b))
        b.act("符咒·灭")
        self.assertNotIn("符咒·灭",b._field.states["x"])
        self.assertAlmostEqual(b._field.states["x"]["言灵·缚"].effect.taken_factor,1.4)

    def test_bind_miss_keeps_vulnerability_and_two_turn_expiry(self):
        for draw in (.49,.50):
            b=duel(character("晴明",hp=10000),fighter("x","B"),rng=Scripted(draw))
            b.act("言灵·缚","x")
            self.assertEqual("言灵·缚·束缚" in b._field.states["x"],draw<.5)
            for _ in range(2):
                grant(b,"x","普攻",None if draw<.5 else "晴明")
            self.assertNotIn("言灵·缚", b._field.states["x"])
            self.assertNotIn("x",b._field.cages)

    def test_sleep_harvest_and_bloom(self):
        b=duel(character("夜溟彼岸花",key="c",speed=80), fighter("x","B",hp=9000,speed=110),
               fighter("y","B",hp=9000),fighter("z","B",hp=9000))
        kit=b._classic.by_key["c"]
        self.assertEqual(kit.seeds,{"x":2,"y":2,"z":2})
        self.assertEqual(b.hp_of("c"),600)
        self.assertEqual(b.apply_status("x","c",Status("试","debuff",1)),"immune")
        self.assertEqual(b.act("普攻","c").damage,0)
        self.assertEqual(b.hp_of("x"),8800)
        b.act("普攻","c")
        b.act("普攻","c")
        legal=choices(b)
        self.assertEqual(kit.flowers,3)
        self.assertEqual(b.hp_of("c"),900)
        self.assertNotIn(("赤色凋零","c"),legal)
        self.assertIn(("殛尽黄泉","x"),legal)
        b.act("落溟","x")
        self.assertEqual((kit.flowers,kit.limit),(0,4))
        self.assertEqual(b.gauge_of("c"),Fraction(1,4))
        self.assertEqual(sum(row[2]=="火照之路" for row in b._kit.log),6)
        self.assertEqual(b._field.effective_attack(b._units["c"]),110)
        grant(b,"c","赤色凋零")
        self.assertAlmostEqual(b.hp_of("c"),540)

    def test_seed_fully_absorbed_and_temporary_dispel_command(self):
        b=duel(character("夜溟彼岸花",key="c",speed=20),fighter("x","B",shield=2000),fighter("y","B"))
        k=b._classic.by_key["c"]
        self.assertIn(("花烬","y"),choices(b))
        self.assertEqual(b.act("花烬","y").orbs_after_cost,7)
        self.assertEqual(k.flowers,2)
        self.assertEqual(k.seeds,{"x":2,"y":2})
        b.act("花烬","y")
        self.assertNotIn("y",k.seeds)
        self.assertNotIn(("花烬","y"),choices(b))
        b.act("花烬","x")
        self.assertFalse(k.asleep)
        self.assertFalse(k.seeds)

    def test_bond_gauge_directions_limits_and_unlink(self):
        b=duel(character("纺愿缘结神",key="c"),fighter("a","A"),fighter("x","B"))
        grant(b,"c","守缘刃","a")
        self.assertEqual(b.gauge_of("a"), Fraction(3,10))
        b.delay_gauge("a",1)
        b.advance_gauge("c",1)
        self.assertEqual((b.gauge_of("a"),b.gauge_of("c")),(Fraction(3,10),0))
        grant(b,"c","纺缘","x")
        self.assertEqual(b.gauge_of("a"), Fraction(3,10))
        grant(b,"a","普攻","x")
        self.assertEqual(b.gauge_of("c"),Fraction(3,10))
        b.apply_status("x","a",Status("混乱","control",2))
        b.grant_turn("c")
        self.assertIn(("再结尘缘",None),choices(b))
        self.assertNotIn(("守缘刃·青","a"),choices(b))
        b.act("再结尘缘")
        self.assertNotIn("混乱",b._field.states["a"])
        self.assertAlmostEqual(b._field.effective_resist("c"),.80)
        b.delay_gauge("a",1)
        self.assertEqual(b.gauge_of("a"),0)

    def test_critical_bond_bonus_is_recipient_only_and_expires(self):
        b = duel(character("纺愿缘结神", key="c", crit=1), fighter("a", "A", crit=1),
                 fighter("f", "A", crit=1), fighter("x", "B", hp=5000))
        grant(b, "c", "守缘刃·青", "a")
        grant(b, "c", "与世结缘", "a")
        self.assertIn("尘缘·暴伤", b._field.states["a"])
        self.assertAlmostEqual(grant(b, "f", "普攻", "x").damage, 150)
        self.assertAlmostEqual(grant(b, "a", "普攻", "x").damage, 210)
        self.assertAlmostEqual(grant(b, "a", "普攻", "x").damage, 150)

    def test_red_blue_dust_and_caster_hp_basis(self):
        for command, colour in (("守缘刃","赤"),("守缘刃·青","青")):
            b=duel(character("纺愿缘结神",key="c",hp=2000),character("鬼王酒吞童子",key="a"),
                   fighter("f","A"),fighter("x","B"))
            b._field.shift_life("a",-400)
            b._field.shift_life("f",-400)
            grant(b,"c",command,"a")
            grant(b,"c","与世结缘","a")
            # 红莲 on the recipient multiplies healing by .70 at max level.
            self.assertEqual(b.hp_of("a"),712)
            self.assertEqual(b.hp_of("f"),760)
            self.assertIn("尘缘·"+colour,b._field.states["a"])
            b.apply_status("x","f",Status("破防","debuff",2))
            b.grant_turn("a")
            b.begin_turn()
            self.assertEqual("破防" in b._field.states["f"],colour=="赤")
            b.act("焚天","x")
            if colour=="赤":
                self.assertEqual(b.next_actor,"a")
                turn=b.act("天火怒焱","a")
                self.assertEqual(turn.orbs_before-turn.orbs_after_cost,1)
