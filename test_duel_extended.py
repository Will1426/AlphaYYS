"""CN duel rules exercised with deterministic, public, hand-calculable panels."""
from fractions import Fraction
import unittest

from action_evaluator import legal_actions
from combat_effects import Status
from combat_sim import Battle, OrbRules
from test_combat_mechanics import character, fighter, grant, Scripted


def duel(*units):
    return Battle(units, rng=Scripted(), orbs=OrbRules(initial=8))


class RailRuleTests(unittest.TestCase):
    def test_ssr_deer_pushes_only_with_a_charge_and_stuns_only_at_bottom(self):
        for start, stunned in ((.3, True), (.7, False)):
            with self.subTest(start=start):
                b = duel(character("小鹿男"), fighter("enemy","B"))
                grant(b,"小鹿男","森之力","enemy")
                self.assertEqual(b._rail.deer["小鹿男"], 1)
                b._gauges["enemy"].position = Fraction(str(start))
                grant(b,"小鹿男","鹿角冲撞","enemy")
                self.assertAlmostEqual(float(b.gauge_of("enemy")), max(0,start-.4))
                self.assertEqual("眩晕" in b._field.states["enemy"], stunned)
                if stunned:
                    self.assertEqual(b._rail.deer["小鹿男"],0)
                self.assertAlmostEqual(b._field.states["enemy"]["森之力"].effect.resist_delta,-.2)

    def test_sp_deer_entangle_allows_action_modifies_pull_and_prevents_damage(self):
        b=duel(character("寻森小鹿男"),fighter("enemy","B",hp=5000))
        grant(b,"寻森小鹿男","林间息","enemy")
        b._gauges["enemy"].position=Fraction(3,10)
        grant(b,"寻森小鹿男","森之契","enemy")
        self.assertAlmostEqual(b._field.effective_resist("寻森小鹿男"),.20)
        self.assertIn("牵缠",b._field.states["enemy"])
        self.assertFalse(b._field.blocked("enemy"))
        b.advance_gauge("enemy",.25)
        self.assertEqual(b.gauge_of("enemy"),Fraction(1,10))
        self.assertEqual(grant(b,"enemy","普攻","寻森小鹿男").damage,0)

    def test_sp_spirit_borrows_attack_only_until_end_of_marked_turn(self):
        b=duel(character("寻森小鹿男"),fighter("enemy","B",attack=200))
        grant(b,"寻森小鹿男","林间息","enemy")
        t=grant(b,"enemy","普攻","寻森小鹿男")
        self.assertAlmostEqual(t.damage,160)
        self.assertAlmostEqual(b._field.effective_attack(b._units["enemy"]),200)
        self.assertIn("森之灵·加速", b._field.states["寻森小鹿男"])

    def test_three_hearts_entangle_even_at_zero_base_hit_policy(self):
        b=duel(character("寻森小鹿男"),fighter("enemy","B",hp=5000))
        b._rail.hearts["寻森小鹿男"]=[2,2,2]
        b._field.effect_policy=lambda *args:0.
        grant(b,"寻森小鹿男","森之契","enemy")
        self.assertIn("牵缠",b._field.states["enemy"])

    def test_shan_feng_after_control_recovers_and_pulls_35_or_60_percent(self):
        for controlled, step in ((False,.35),(True,.60)):
            with self.subTest(controlled=controlled):
                b=duel(character("山风"),fighter("ally","A"),fighter("enemy","B"))
                stun=Status("暂控","control",2,blocks_action=True)
                b.apply_status("enemy","山风",stun)
                if controlled: b.apply_status("enemy","ally",stun)
                b._field.hp["山风"]=500
                self.assertTrue(b.dispel("山风","暂控"))
                self.assertEqual(b.hp_of("山风"),675)
                self.assertAlmostEqual(float(b.gauge_of("山风")),step)
                self.assertAlmostEqual(grant(b,"enemy","普攻","山风").damage,60)

    def test_shan_feng_full_health_target_already_critical_and_healing_reduced(self):
        b=duel(character("山风"),fighter("enemy","B"))
        hits=grant(b,"山风","风","enemy").hits
        self.assertTrue(all(h.critical for h in hits))
        self.assertAlmostEqual(hits[0].damage,76*1.5)
        self.assertAlmostEqual(hits[1].damage,76*1.5*(1+.5*.114))
        self.assertAlmostEqual(b._field.restore("enemy",100),10)
        self.assertAlmostEqual(b._field.heal("enemy",100),10)

    def test_sword_shadow_stops_both_external_displacements_then_marked_basic_unlocks(self):
        b=duel(character("天剑韧心鬼切"),fighter("marked","B"),fighter("ally","A"))
        grant(b,"天剑韧心鬼切","真剑·韧心","marked")
        b._gauges["marked"].position=Fraction(1,2)
        b.advance_gauge("marked",.2)
        b.delay_gauge("marked",.3)
        self.assertEqual(b.gauge_of("marked"),Fraction(1,2))
        grant(b,"marked","普攻","ally")
        self.assertTrue(any(event[2]=="影切·断恶斩" for event in b.trigger_log))
        grant(b,"marked","普攻","天剑韧心鬼切")
        self.assertNotIn("影切",b._field.states["marked"])
        b.advance_gauge("marked",.2)
        self.assertEqual(b.gauge_of("marked"),Fraction(7,10))


class LifeRuleTests(unittest.TestCase):
    def test_dragon_black_hp_preserves_bar_and_heal_offsets_black_first(self):
        b=duel(character("龙珏"),fighter("enemy","B",defense=300),fighter("ally","A"))
        grant(b,"龙珏","龙叱","enemy")
        self.assertEqual(b.hp_of("enemy"),1000)
        self.assertEqual(b._field.black_hp["enemy"],150)
        self.assertEqual(b._field.heal("enemy",60),0)
        self.assertEqual(b._field.black_hp["enemy"],90)
        self.assertAlmostEqual(grant(b,"ally","普攻","enemy").damage,90+10*.5)
        self.assertEqual(b._field.effective_defense(b._units["enemy"]),300)

    def test_dragon_auto_purifies_on_full_conversion_and_extended_pure_damage(self):
        b=duel(character("龙珏"),fighter("enemy","B",attack=1200))
        grant(b,"enemy","普攻","龙珏")
        self.assertEqual(b.hp_of("龙珏"),1000)
        self.assertEqual(b._field.black_hp.get("龙珏",0),0)
        self.assertEqual(b.gauge_of("龙珏"),Fraction(1,2))
        b._field.black_hp["enemy"]=b.hp_of("enemy")
        t=grant(b,"龙珏","龙叱","enemy")
        self.assertAlmostEqual(t.damage,3*100*.30)

    def test_aragashadokuro_share_is_own_hp_loss_and_not_attack_on_guard(self):
        b=duel(character("荒骷髅",soul="地藏像"),fighter("ally","A",attack=101),
               fighter("enemy","B",crit=1))
        t=grant(b,"enemy","普攻","ally")
        self.assertEqual([h.target for h in t.hits],["ally"])
        self.assertEqual((b.hp_of("ally"),b.hp_of("荒骷髅")),(925,925))
        self.assertEqual(b._field.iron["荒骷髅"],75)
        self.assertEqual(b.shield_of("荒骷髅"),0)

    def test_flag_price_and_two_true_damage_segments_ignore_defense(self):
        b=duel(character("荒骷髅"),fighter("enemy","B",defense=950))
        hits=grant(b,"荒骷髅","黄泉战旗","enemy").hits
        self.assertEqual(b.hp_of("荒骷髅"),700)
        self.assertEqual([h.damage for h in hits],[24.,90.])
        self.assertIsNone(b.summon_for("B"))

    def test_blood_flower_prevents_first_lethal_and_rift_after_bearer_acts(self):
        b=duel(character("荒骷髅"),fighter("ally","A",attack=101),fighter("enemy","B",attack=3000))
        grant(b,"enemy","普攻","ally")
        self.assertEqual(b.hp_of("ally"),1)
        self.assertFalse(b._life.flowers["荒骷髅"].rescue_available)
        grant(b,"ally","普攻","enemy")
        self.assertEqual(b.begin_turn(),"荒骷髅")
        self.assertTrue(b._open.rift)


class FrequentKitTests(unittest.TestCase):
    def test_fox_ward_cap_layers_then_two_separate_health_pools(self):
        b=duel(character("葛叶"),fighter("ally","A"),fighter("enemy","B",attack=250))
        grant(b,"葛叶","渡灵","ally")
        self.assertEqual(b._teams.fox_guards["ally"][1:],(3,225.))
        self.assertEqual(grant(b,"enemy","普攻","ally").hits[0].hp_loss,25.)
        before=b.hp_of("葛叶")
        grant(b,"葛叶","归源术","ally")
        self.assertAlmostEqual(b.max_hp_of("葛叶"),100*2.25*1.2)
        self.assertIn("ally",b._field.untargetable)
        self.assertEqual(b.next_actor,"葛叶")
        self.assertEqual(b.apply_status("enemy","葛叶",Status("睡","control",1,blocks_action=True)),"immune")
        b.act("归源术","ally")
        self.assertEqual(b.hp_of("葛叶"),before)
        self.assertNotIn("ally",b._field.untargetable)

    def test_fengyang_thaw_stacks_from_multiple_ice_sources_at_most_80(self):
        b=duel(character("封阳君"),fighter("enemy","B"))
        for _ in range(3):
            b.apply_status("封阳君","enemy",Status("冰冻","control",1,blocks_action=True))
            self.assertTrue(b.dispel("enemy","冰冻"))
        self.assertEqual(b._speed("封阳君"),180)

    def test_enemy_ghost_blocks_revive_until_ghosts_own_attack(self):
        b=duel(character("阎魔"),fighter("corpse","B",hp=30),fighter("survivor","B"))
        grant(b,"阎魔","鬼面","corpse")
        self.assertFalse(b.can_revive("corpse"))
        ghost=next(iter(b._teams.ghosts))
        self.assertEqual((b.max_hp_of(ghost),b._units[ghost].attack),(100,50))
        b.apply_status("survivor", ghost, Status("混乱","control",1,confuses=True))
        b.apply_status("survivor", ghost, Status("沉默","control",1,silences=True))
        b.grant_turn(ghost)
        self.assertEqual([a.skill_name for a in legal_actions(b)],["鬼火·牺牲"])
        self.assertEqual(b.act("鬼火·牺牲").damage,50)
        self.assertTrue(b.can_revive("corpse"))

    def test_wish_threshold_adds_moon_baptism_and_ignores_reactive_equip(self):
        b=duel(character("因幡辉夜姬",crit=1),fighter("enemy","B",soul="地藏像"))
        b._teams.wish_use("因幡辉夜姬",24)
        t=grant(b,"因幡辉夜姬","寂光映月")
        self.assertEqual(len(t.hits),2)
        self.assertAlmostEqual(t.hits[0].damage,138*2.7)
        self.assertAlmostEqual(t.hits[1].damage,153*2.7)
        self.assertEqual(b.shield_of("enemy"),0)

    def test_lock_seals_equipment_reduces_damage_and_releases_last_seat(self):
        b=duel(character("刻世命"),fighter("ally","A"),fighter("locked","B",soul="招财猫"),fighter("other","B",hp=20))
        grant(b,"刻世命","心界","locked")
        self.assertIsNone(b.active_soul("locked"))
        self.assertNotIn("locked",b._field.targets(b._units["ally"],"all_enemies",None))
        self.assertAlmostEqual(grant(b,"locked","普攻","刻世命").damage,60)
        grant(b,"ally","普攻","other")
        self.assertEqual(b.active_soul("locked"),"招财猫")
