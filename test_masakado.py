"""Hand calculations for the live opening threat, with public synthetic panels."""
from dataclasses import replace
from random import Random
import unittest

from combat_effects import Status
from combat_sim import Battle, MultiHit, OrbRules
from test_combat_mechanics import character, fighter, grant


class MasakadoCases(unittest.TestCase):
    def test_selected_fixed_hit_includes_shield_and_ignores_second_crit_and_vulnerability(self):
        for crit, vulnerability in ((0,1.), (1,1.5)):
            with self.subTest(crit=crit):
                b = Battle([character("平将门", hp=30000, attack=1000, defense=100, speed=300, crit=crit),
                            fighter("甲","B", hp=30000), fighter("乙","B", hp=30000)], rng=Random(4))
                b._field.add_shield("甲",1000)
                b.apply_status("平将门","甲",Status("测试易伤","debuff",3,taken_factor=vulnerability))
                turn = b.act("骄阳长明","甲")
                self.assertEqual((turn.selected_target,turn.affected_targets),("甲",("甲","乙")))
                primary = 3 * 850 * (1.5 if crit else 1.) * vulnerability
                secondary = 3 * 850 * (1.5 if crit else 1.)
                fixed = (primary+secondary)*.18
                self.assertEqual(len(turn.hits),7)
                self.assertAlmostEqual(sum(h.absorbed for h in turn.hits),1000)
                self.assertEqual((turn.hits[-1].segment,turn.hits[-1].target,turn.hits[-1].critical),(4,"甲",False))
                self.assertAlmostEqual(turn.hits[-1].damage,fixed)
                self.assertAlmostEqual(b.hp_of("甲"),30000-primary-fixed+1000)
                self.assertAlmostEqual(b.hp_of("乙"),30000-secondary)

    def test_defensive_heal_per_hit_one_charge_per_turn_and_switch(self):
        enemy = fighter("攻方","B",speed=300)
        enemy = replace(enemy,skills=(MultiHit("二段",(1.,1.),0,"enemy"),))
        b = Battle([character("平将门",hp=10000,attack=700,defense=100),fighter("友","A",hp=10000),enemy])
        self.assertEqual(b.stance_of("平将门"),"防守架势")  # equality is defensive
        b._field.hp.update({"平将门":5000,"友":4000})
        turn = b.act("二段","平将门")
        self.assertAlmostEqual(b.hp_of("平将门"),5000-turn.damage+2*490)
        self.assertAlmostEqual(b.hp_of("友"),4000+2*343)
        self.assertEqual(b._kit.counters["平将门","布都御魂"],1)
        previous = b.gauge_of("平将门")
        grant(b,"平将门","时隙轮转","平将门")
        self.assertEqual(b.stance_of("平将门"),"攻击架势")
        self.assertAlmostEqual(float(b.gauge_of("平将门")),min(1.,float(previous)+.5))

    def test_third_charge_is_a_rift_with_discount_and_negative_duration_tick(self):
        b = Battle([character("平将门",speed=300,attack=1000),fighter("靶","B",hp=100000)],
                   orbs=OrbRules(initial=8))
        for i in range(3):
            b._orbs["A"].balance=8
            grant(b,"平将门","骄阳长明","靶")
            self.assertEqual(b._kit.counters["平将门","布都御魂"],i+1)
        b.apply_status("靶","平将门",Status("易伤标记","debuff",2))
        self.assertEqual(b.begin_turn(),"平将门")
        self.assertTrue(b._open.rift)
        balance=b.orbs_for("A")
        turn=b.act("骄阳长明","靶")
        self.assertAlmostEqual(turn.hits[0].damage,950.)
        self.assertEqual((b.orbs_for("A"),b._kit.counters["平将门","布都御魂"]),(balance-1,3))
        self.assertEqual(b._field.states["平将门"]["易伤标记"].turns,1)

    def test_enemy_death_refunds_orbs_and_amplifies_only_followup(self):
        b=Battle([character("平将门",speed=300,attack=1000),fighter("残","B",hp=500),
                  fighter("存","B",hp=30000)],orbs=OrbRules(initial=4))
        turn=b.act("骄阳长明","存")
        self.assertEqual((b.orbs_for("A"),b._kit.counters["平将门","布都御魂"]),(4,2))
        self.assertEqual(b._masakado.defeats["平将门"],1)
        self.assertAlmostEqual(turn.hits[-1].damage,(500+3*850)*.23)
        incoming=grant(b,"存","普攻","平将门")
        self.assertAlmostEqual(incoming.damage,93.)

    def test_fox_mark_and_yorimitsu_pursuit_obey_their_own_triggers(self):
        b=Battle([character("葛叶",speed=300),character("封阳君"),character("源赖光"),
                  character("平将门",attack=1000),fighter("甲","B",hp=12000),fighter("乙","B",hp=12000)],
                 orbs=OrbRules(initial=8))
        b.begin_turn()
        gauge=float(b.gauge_of("封阳君"))
        b.act("渡灵","封阳君")
        self.assertAlmostEqual(float(b.gauge_of("封阳君")),gauge+.30)
        grant(b,"封阳君","望月星河","甲")
        self.assertEqual(b._field.states["甲"]["通缉"].effect.taken_factor,1.5)
        self.assertNotIn("通缉",b._field.states["乙"])
        self.assertFalse(any(e[2]=="天下布武·追击" for e in b.trigger_log))
        b._field.hp["甲"]=3500
        grant(b,"平将门","凌空一击","甲")
        self.assertEqual(sum(e[2]=="天下布武·追击" for e in b.trigger_log),1)
