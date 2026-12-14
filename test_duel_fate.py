"""Deterministic cases for units that survive lethal damage, change form or act off-turn."""
from fractions import Fraction
import unittest

from action_evaluator import legal_actions
from combat_effects import Status
from combat_sim import Battle, OrbRules
from test_combat_mechanics import character, fighter, grant, Scripted


def battle(*units):
    return Battle(units, orbs=OrbRules(initial=8), rng=Scripted())


class FateTests(unittest.TestCase):
    def test_destruction_survives_once_between_bearer_turns(self):
        b=battle(character("伊邪那美"),fighter("bearer","A",attack=200),fighter("enemy","B",attack=2000,hp=5000))
        self.assertIn("毁灭", b._field.states["bearer"])
        grant(b,"enemy","普攻","bearer")
        self.assertEqual(b.hp_of("bearer"),1)
        self.assertEqual((b._fate.destroy["伊邪那美"].saves,b._speed("bearer")),(2,150))
        grant(b,"enemy","普攻","bearer")
        self.assertEqual(b.hp_of("bearer"),0)
        self.assertIsNone(b.terminal_score("A"))

    def test_bearers_turn_resets_cooldown_and_recast_cannot_kill(self):
        b=battle(character("伊邪那美"),fighter("bearer","A"),fighter("enemy","B",attack=2000,hp=6000))
        grant(b,"伊邪那美","神赐之吻","bearer")
        self.assertEqual(b.hp_of("bearer"),500)
        grant(b,"enemy","普攻","bearer")
        grant(b,"bearer","普攻","enemy")
        grant(b,"enemy","普攻","bearer")
        self.assertEqual(b.hp_of("bearer"),1)
        self.assertEqual(b._fate.destroy["伊邪那美"].saves,1)
        self.assertEqual(b._fate.ignore_defense("bearer"),140)

    def test_illusion_preserves_gauge_and_wither_ticks_at_end(self):
        b=battle(character("伊邪那美"),fighter("enemy","B",hp=6000))
        b._field.effect_policy=lambda *args:1.
        b._gauges["enemy"].position=Fraction(1,4)
        grant(b,"伊邪那美","灭世之舞","enemy")
        self.assertEqual(b.next_actor,"enemy")
        self.assertEqual([a.skill_name for a in legal_actions(b)],["skip_turn"])
        before=b.hp_of("enemy")
        b.skip_turn()
        self.assertEqual(b.gauge_of("enemy"),Fraction(1,4))
        self.assertAlmostEqual(before-b.hp_of("enemy"),180)
        self.assertNotIn("沉沦",b._field.states["enemy"])

    def test_shell_has_separate_life_and_judgement_retains_ally_target(self):
        b=battle(character("神堕八岐大蛇"),fighter("ally","A"),fighter("enemy","B",hp=5000))
        self.assertEqual((b.hp_of("神堕八岐大蛇"),b._field.effective_attack(b._units["ally"])),(380,94))
        turn=grant(b,"神堕八岐大蛇","审判仪式","ally")
        self.assertEqual((turn.selected_target,turn.affected_targets),("ally",("enemy",)))
        self.assertAlmostEqual(turn.damage,106*3.13)
        self.assertEqual((b.hp_of("神堕八岐大蛇"),b._speed("ally")),(1000,140))
        grant(b,"ally","普攻","enemy")
        self.assertEqual(b.hp_of("ally"),760)

    def test_broken_shell_returns_body_and_usurped_swords_cannot_win_alone(self):
        b=battle(character("神堕八岐大蛇"),fighter("ally","A"),fighter("enemy","B",hp=10000,attack=2500))
        grant(b,"enemy","普攻","神堕八岐大蛇")
        self.assertEqual((b.hp_of("神堕八岐大蛇"),b._speed("神堕八岐大蛇")),(1000,200))
        b._fate.sword_blades["神堕八岐大蛇"]=5
        grant(b,"神堕八岐大蛇","蛇神之噬","神堕八岐大蛇")
        self.assertEqual(len(b._fate.swords),2)
        sword=next(iter(b._fate.swords))
        self.assertFalse(b.can_revive("ally"))
        self.assertEqual(b.max_hp_of(sword),310)
        b.act("灵魂惩戒","enemy")
        b._field.hp[sword]=100
        grant(b,sword,"堕落之剑·献祭",sword)
        self.assertEqual(b.hp_of(sword),162)
        self.assertGreater(b.gauge_of("神堕八岐大蛇"),0)
        grant(b,"enemy","普攻","神堕八岐大蛇")
        self.assertEqual(b.terminal_score("A"),0)
        self.assertIsNone(b.next_actor)

    def test_three_fallen_non_summons_unlock_unique_five_hit_action(self):
        b=battle(character("麓铭大岳丸"),fighter("killer","A",attack=400),fighter("a","B",hp=60),
                 fighter("b","B",hp=60),fighter("c","B",hp=60),fighter("last","B",hp=5000))
        self.assertEqual(b._field.effective_resist("麓铭大岳丸"),1)
        for key in ("a","b","c"):
            grant(b,"killer","普攻",key)
        self.assertEqual((b.stance_of("麓铭大岳丸"),b._speed("麓铭大岳丸")),("归骸",200))
        b.grant_turn("麓铭大岳丸")
        self.assertEqual([a.skill_name for a in legal_actions(b)],["逆魂尽断"])
        turn=b.act("逆魂尽断")
        self.assertEqual([h.damage for h in turn.hits],[240]*5)

    def test_ally_can_use_heavenly_once_without_spending_its_normal_action(self):
        b=battle(character("须佐之男"),fighter("ally","A",attack=50),fighter("enemy","B",hp=2000))
        b.grant_turn("ally")
        hits=b.use_heavenly_might("enemy")
        self.assertEqual([hit.damage for hit in hits],[200])
        self.assertEqual(b.shield_of("须佐之男"),49)
        self.assertFalse(b.dispel("须佐之男","雷盾"))
        with self.assertRaises(ValueError):
            b.use_heavenly_might("enemy")
        self.assertEqual(b._forms.heavenly_blades["须佐之男"],5)
        self.assertEqual(b.act("普攻","enemy").damage,0)
        grant(b,"须佐之男","雷霆式","enemy")
        self.assertEqual(b._forms.heavenly_blades["须佐之男"],6)

    def test_swallow_max_basic_splashes_forty_percent_of_actual_primary_hp_loss(self):
        b=battle(character("鬼王酒吞童子"),fighter("main","B",hp=2000),fighter("secondary","B",hp=2000))
        grant(b,"鬼王酒吞童子","天火怒焱","鬼王酒吞童子")
        b._field.add_shield("main",30)
        turn=grant(b,"鬼王酒吞童子","烈焰焚天","main")
        main,other=turn.hits
        self.assertAlmostEqual(main.hp_loss,100*2.45*(1+2*.24)-30)
        self.assertEqual(other.hp_loss,133.)  # 3414 truncates 332.6 * .40

    def test_hannya_each_claw_rolls_for_seal_even_if_first_fails(self):
        b=battle(character("般若"),fighter("enemy","B",soul="招财猫",hp=4000))
        grant(b,"般若","鬼袭")
        chances=iter((0.,1.))
        b._field.effect_policy=lambda *args:next(chances)
        claw=grant(b,"般若","鬼之爪","enemy")
        self.assertEqual([h.damage for h in claw.hits],[108,108])
        self.assertIsNone(b.active_soul("enemy"))

    def test_music_grants_turn_and_full_team_speed(self):
        b=battle(character("妖琴师"),fighter("other","A"),fighter("enemy","B"))
        grant(b,"妖琴师","余音","other")
        self.assertEqual((b.next_actor,b._speed("妖琴师"),b._speed("other")),("other",120,120))

    def test_pursuit_once_per_own_clock_and_sword_intent(self):
        b=battle(character("源赖光"),fighter("ally","A",attack=100),fighter("enemy","B",hp=10000))
        b._field.hp["enemy"]=2990
        b.apply_status("ally","enemy",Status("破防","debuff",3))
        self.assertEqual(b._speed("源赖光"),102)
        grant(b,"ally","普攻","enemy")
        first=b.hp_of("enemy")
        self.assertLess(first, 2890)
        grant(b,"ally","普攻","enemy")
        self.assertAlmostEqual(first-b.hp_of("enemy"),100)
        self.assertEqual(sum(e[2]=="天下布武·追击" for e in b.trigger_log),1)

    def test_area_push_stops_if_counter_kills_source(self):
        b=battle(character("鬼王酒吞童子",hp=50),character("封阳君","B",attack=2000),fighter("next","B"))
        b._gauges["next"].position=Fraction(4,5)
        grant(b,"鬼王酒吞童子","天火怒焱","鬼王酒吞童子")
        self.assertEqual(b.hp_of("鬼王酒吞童子"),0)
        self.assertEqual(b.gauge_of("next"),Fraction(4,5))
