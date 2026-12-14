"""CN rules hand checks. Panels below are public synthetic fixtures."""
import unittest
from random import Random
from dataclasses import replace

from action_evaluator import legal_actions, _position_value
from combat_effects import DuelModifiers, Status
from combat_sim import Battle, MultiHit, OrbRules
from duel_ranks import rank_profiles
from test_combat_mechanics import character, fighter, grant, Scripted


class EntryAndSoulTests(unittest.TestCase):
    def test_fixture_and_rank_apply_hp_heal_and_shield_once(self):
        party = [fighter("a","A"),fighter("b","B")]
        fixture = Battle(party)
        self.assertEqual(fixture.modifiers, DuelModifiers())
        b = Battle(party,rank="duel_2400",rank_profiles=rank_profiles("duel_2400"))
        self.assertEqual(b.max_hp_of("a"), 2420)
        b._field.hp["a"] -= 600
        self.assertAlmostEqual(b._field.heal("a",b.max_hp_of("a")*.1),242)
        self.assertAlmostEqual(b._field.add_shield("a",b.max_hp_of("a")*.1),242)

    def test_confusion_has_one_forced_command_and_cannot_select_target(self):
        b = Battle([fighter("a","A",speed=300,soul="魅妖"),fighter("b","B"),fighter("c","B")],
                   effect_policy=lambda *args:1.,rng=Random(3))
        b.act("普攻","b")
        self.assertTrue(b._field.flag("b","confuses"))
        b.grant_turn("b")
        options = legal_actions(b)
        self.assertEqual([(x.skill_name,x.target_key) for x in options],[("普攻",None)])
        with self.assertRaises(ValueError):
            b.act("普攻","c")
        self.assertIn(b.act("普攻").target,("a","c"))
        self.assertFalse(b._field.flag("b","confuses"))

    def test_critical_ward_does_not_stack_and_can_roll_a_teammate(self):
        b = Battle([fighter("a","A",speed=300,crit=1),fighter("b","B",soul="地藏像"),fighter("c","B")],
                   rng=Scripted(*([.05]*12)))
        b.act("普攻","b")
        self.assertEqual((b.shield_of("b"),b.shield_of("c")),(100,100))
        grant(b,"a","普攻","b")
        self.assertEqual((b.shield_of("b"),b.shield_of("c")),(100,100))

    def test_hidden_cycle_per_target_and_reset_for_the_next_attack(self):
        attack=MultiHit("四段",(1.,)*4,0,"all_enemies")
        b=Battle([replace(fighter("a","A",speed=300,soul="隐念"),skills=(attack,)),
                  fighter("b","B",hp=3000),fighter("c","B",hp=3000)])
        turn=b.act("四段")
        for key in ("b","c"):
            self.assertEqual([round(h.hp_loss) for h in turn.hits if h.target==key],[120,140,160,120])
        self.assertEqual(round(grant(b,"a","四段").hits[0].hp_loss),120)

    def test_bird_counts_real_death_only_caps_at_six(self):
        b=Battle([fighter("a","A",soul="伤魂鸟",speed=300),fighter("b","B",hp=10),
                  fighter("c","B"),fighter("sp","B",hp=10,unit_kind="summon")])
        b._field.hp["a"]=500
        b.act("普攻","sp")
        self.assertEqual(b.hp_of("a"),500)
        grant(b,"a","普攻","b")
        self.assertEqual(b.hp_of("a"),700)
        self.assertAlmostEqual(grant(b,"a","普攻","c").hits[0].hp_loss,120)
        for _ in range(10):
            b._souls.death("b")
        self.assertAlmostEqual(b._souls.hit_factor("a","c"),2.2)


class TurnKitTests(unittest.TestCase):
    def test_time_rift_ally_target_actions_do_not_tick_orbs_status_or_gauge(self):
        b=Battle([character("卑弥呼",speed=300,attack=100), character("时曜泷夜叉姬",attack=300),
                  fighter("x","B",hp=30000)],OrbRules(initial=8))
        key="时曜泷夜叉姬"
        opts=legal_actions(b)
        self.assertIn(("溯回时隙",key,"ally"),[(x.skill_name,x.target_key,x.effect_scope) for x in opts])
        b.act("溯回时隙",key)
        self.assertEqual(b.next_actor,key)
        b.begin_turn()
        self.assertTrue(b._open.rift)
        self.assertFalse(b._open.natural)
        pos=b.gauge_of(key)
        b.apply_status("x",key,Status("标记","debuff",1))
        shot=b.act("烬时之斩","x")
        self.assertFalse(shot.natural)
        self.assertEqual(pos,b.gauge_of(key))
        self.assertIn("标记",b._field.states[key])
        self.assertAlmostEqual(shot.hits[0].hp_loss,300*.82*1.40*1.45)

    def test_stasis_excludes_cook_aura_but_ordinary_rifts_allow_it(self):
        def first_hit(caster):
            b = Battle([character("卑弥呼",speed=300,attack=20), character("时曜泷夜叉姬",attack=200),
                        character("食灵",attack=30), fighter("x","B",hp=10000)],
                       OrbRules(initial=8), rng=Random(12))
            b.act("溯回时隙",caster)
            skill = "烬时之斩" if caster == "时曜泷夜叉姬" else "开锅"
            return b.act(skill,"x").hits[0].hp_loss
        self.assertAlmostEqual(first_hit("时曜泷夜叉姬"), 200 * .82 * 1.4 * 1.45)
        self.assertAlmostEqual(first_hit("食灵"), 30 * 1.25 * 1.4 * 1.5)

    def test_mirror_two_owner_turns_flip_and_heal_unspent_ward(self):
        owner = "禅心云外镜"
        b = Battle([character(owner,speed=300),fighter("friend","A",speed=100),
                    fighter("enemy","B",hp=10000)],OrbRules(initial=8))
        b.act("万法皆空")
        self.assertEqual((b.hp_of("friend"), b.shield_of("friend")), (500,500))
        self.assertEqual(b._speed("friend"),125)
        self.assertAlmostEqual(b._field.effective_resist("friend"),.85)
        grant(b,owner,"水无垠","enemy")
        self.assertEqual(b.hp_of("friend"),500)
        grant(b,owner,"水无垠","enemy")
        self.assertEqual((b.hp_of("friend"),b.shield_of("friend"),b._speed("friend")), (876,0,100))
        self.assertEqual(b._field.effective_resist("friend"),.25)

    def test_himiko_defers_only_hp_damage_and_debt_cannot_kill(self):
        b=Battle([character("卑弥呼","B",attack=1), fighter("a","A",speed=300)])
        b.act("普攻","卑弥呼")
        self.assertEqual(b.hp_of("卑弥呼"),940)
        b._field.hp["卑弥呼"]=20
        b.grant_turn("卑弥呼")
        b.begin_turn()
        self.assertEqual(b.hp_of("卑弥呼"),1)

    def test_cooking_to_third_turn_counts_both_sides(self):
        b=Battle([character("食灵",speed=300),fighter("d","A",crit_damage=2),fighter("x","B",hp=5000)],rng=Random(6))
        b.act("梦想料理","d")
        grant(b,"d","普攻","x")
        self.assertEqual(b._turns.meals["d"].remaining,3)
        for actor,target in (("x","d"),("食灵","x")):
            grant(b,actor,"开锅" if actor=="食灵" else "普攻",target)
        self.assertEqual(b._turns.meals["d"].remaining,1)
        grant(b,"x","普攻","d")
        hits=[row[4][0] for row in b.trigger_log if row[2]=="飨食"]
        self.assertEqual(len(hits),1)
        self.assertAlmostEqual(hits[0].hp_loss,(70*1.58+130*.66)*1.5)

    def test_zen_equalizes_alive_percentage_and_branches_on_actual_shortening(self):
        b=Battle([character("禅心云外镜",speed=300),fighter("y","A",hp=2000),fighter("x","B")],OrbRules(initial=8))
        b._field.hp["y"]=500
        b.begin_turn()
        # The turn-start split gives both allies (100% + 25%) / 2 of their own cap.
        self.assertEqual((b.hp_of("禅心云外镜"),b.hp_of("y")),(625,1250))
        before=b.gauge_of("y")
        b.act("心净明","y")
        self.assertEqual(b.gauge_of("y")-before,1)
        b.apply_status("x","y",Status("短","debuff",1))
        before=b.gauge_of("y")
        grant(b,"禅心云外镜","心净明","y")
        self.assertAlmostEqual(float(b.gauge_of("y")-before),.3)

    def test_shiranui_first_lethal_replaces_death_and_clears_starfire(self):
        b=Battle([fighter("a","A",speed=300,attack=5000),character("不知火","B")])
        b.act("普攻","不知火")
        self.assertEqual(b.stance_of("不知火"),"离殇")
        self.assertEqual(b.hp_of("不知火"),1000)
        self.assertNotIn("星火",b.fields_for("不知火"))
        b.grant_turn("不知火")
        self.assertIn("终舞",{a.skill_name for a in legal_actions(b)})

    def test_raiko_active_mark_and_guardian_absorption(self):
        b=Battle([character("源赖光",speed=300),fighter("y","A"),fighter("x","B",defense=200)])
        b.act("鬼神之策")
        self.assertEqual(b._field.effective_defense(b._units["x"]),30)
        t=grant(b,"y","普攻","x")
        self.assertAlmostEqual(1000-b.hp_of("x"),t.hits[0].hp_loss+90)
        grant(b,"源赖光","血之契","y")
        t=grant(b,"x","普攻","y")
        self.assertEqual(t.hits[0].absorbed,50)

    def test_susanoo_replacement_break_and_terminal_are_side_relative(self):
        b=Battle([character("须佐之男",speed=300,attack=100),fighter("y","B",hp=5),
                  fighter("z","B",attack=300,hp=5)])
        b.act("雷霆式","y")
        self.assertEqual(b.max_hp_of("y"),150)
        self.assertIsNone(b.terminal_score("A"))
        self.assertEqual(b._field.target_side("y"),"A")
        grant(b,"z","普攻","y")
        self.assertEqual((b.hp_of("y"),b.max_hp_of("y")),(1,5))
        grant(b,"须佐之男","雷霆式","y")
        self.assertEqual(b.hp_of("y"),0)
        grant(b,"须佐之男","雷霆式","z")
        self.assertGreater(b.hp_of("z"),0)
        self.assertIsNone(b.next_actor)
        self.assertEqual((b.terminal_score("A"),_position_value(b,"B")),(1.,0.))
