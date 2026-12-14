"""Public hand-calculated fixtures for the current duel summons and guardians."""
from dataclasses import replace
from fractions import Fraction
from random import Random
import unittest

from action_evaluator import legal_actions
from combat_effects import Status
from combat_sim import Battle, OrbRules, SingleHit, Unit
from combat_summons import BATH, BATH_POSITION, FLOWER, LANCE, PAINT
from shikigami_registry import registry


PANEL = dict(hp=1000., attack=100., defense=0., speed=100, crit=0., crit_damage=1.5)


def character(name, side="A", *, loadout=None, key=None, **stats):
    unit = registry.build_unit(name, key=key or name, side=side, skill_level="max", **{**PANEL, **stats})
    if loadout is None:
        return unit
    return replace(unit, skills=tuple(s for s in unit.skills if s.name in loadout))


def fighter(key, side, **stats):
    return Unit(key, side, skills=(SingleHit("普攻", 1, 0),), **{**PANEL, **stats})


def grant(b, actor, skill, target=None):
    b.grant_turn(actor)
    return b.act(skill, target)


class Scripted(Random):
    def __init__(self, *draws):
        super().__init__(0)
        self.draws = iter(draws)

    def random(self):
        return next(self.draws, .99)


class IceTests(unittest.TestCase):
    def test_cold_hits_have_separate_hit_resist_checks_and_one_flat_slow(self):
        checks = []
        def resist(base, hit, resist):
            checks.append((base, hit, resist))
            return 1.
        b = Battle([character("封阳君", speed=200, effect_hit=.5), fighter("副", "B"),
                    fighter("主", "B", effect_resist=.25)], effect_policy=resist)
        b.act("封阳刀法", "副")
        t = grant(b, "封阳君", "封阳刀法·寒雪", "主")
        self.assertEqual([(h.segment,h.damage) for h in t.hits], [(1,50.),(2,50.)])
        self.assertEqual(checks, [(.30, .5, .25)]*2)
        self.assertEqual((b._speed("主"), b._field.blocked("主")), (80, True))
        self.assertFalse(b.dispel("主","深度冰冻"))
        b.grant_turn("主")
        self.assertTrue(b.skip_turn().skipped)
        self.assertEqual((b._speed("主"), b._field.blocked("主")), (100, False))

    def test_snow_shadow_stuns_each_recipient_per_segment_without_changing_primary(self):
        checks = []
        def count(base, hit, resist):
            checks.append(base)
            return 1
        b = Battle([character("封阳君", speed=200),fighter("甲","B"),fighter("乙","B")], effect_policy=count)
        b.act("封阳刀法", "甲")
        turn = grant(b, "封阳君", "望月星河·雪影", "乙")
        self.assertEqual((turn.target,turn.affected_targets),("乙",("甲","乙")))
        self.assertEqual(checks, [.12]*6)
        self.assertTrue(all(b._speed(k) == 80 for k in ("甲","乙")))


class SummonTests(unittest.TestCase):
    def test_cat_crosses_at_seventy_and_bath_never_has_a_turn(self):
        cat = character("猫川", speed=100)
        b = Battle([fighter("敌", "B", speed=120), cat, fighter("友", "A", speed=80)])
        tub = b.summon_for("A")
        self.assertEqual((tub.name, b.gauge_of(tub.key), b.max_hp_of(tub.key)), (BATH, BATH_POSITION, 550))
        self.assertNotIn(tub.key, b._gauges)
        b._field.hp[cat.key] = 500
        self.assertEqual(b.begin_turn(), cat.key)
        self.assertEqual((b._time, b.gauge_of(cat.key)), (Fraction(7,1000),1))
        self.assertEqual(b.hp_of(cat.key), 696)
        self.assertIn("洗筋伐髓",{a.skill_name for a in legal_actions(b)})
        turn = b.act("探温","敌")
        self.assertEqual([h.damage for h in turn.hits], [186,186])

    def test_destroyed_bath_restores_regular_arrival_without_pull_or_damage_reduction(self):
        b = Battle([character("猫川"),fighter("快", "B", attack=800, speed=200)])
        tub = b.summon_for("A")
        b.act("普攻", tub.key)
        self.assertIsNone(b.summon_for("A"))
        self.assertEqual(b.gauge_of("猫川"), Fraction(1,2))
        b.grant_turn("快")
        self.assertEqual(b.act("普攻","猫川").damage,800)
        self.assertEqual(b._travel("猫川"),Fraction(1,200))

    def test_crossing_arrives_even_if_enemy_breaks_bath_before_next_turn(self):
        b = Battle([character("猫川"), fighter("快", "B", attack=800)])
        tub = b.summon_for("A")
        b.advance_gauge("猫川", .72)
        self.assertEqual(b.gauge_of("猫川"), 1)
        grant(b, "快", "普攻", tub.key)
        self.assertEqual((b.next_actor, b._travel("猫川")), ("猫川", 0))

    def test_bath_cleanses_once_per_crossing_and_recast_restores_allied_health(self):
        b = Battle([character("猫川"),fighter("友","A"),fighter("敌","B")])
        tub = b.summon_for("A")
        b._field.hp["友"] = 300
        b.apply_status("敌","友",Status("沉默","control",2,silences=True))
        b.advance_gauge("友",.71)
        self.assertEqual((b.hp_of("友"), b.statuses_for("友")), (398, ()))
        b.advance_gauge("友",.1)
        self.assertEqual(b.hp_of("友"),398)
        b._field.hp[tub.key] = 100
        grant(b,"猫川","洗筋伐髓")
        self.assertEqual((b.hp_of(tub.key), b.hp_of("友")), (550,496))

    def test_six_basics_count_commands_not_segments(self):
        b = Battle([character("猫川"),fighter("友","A"),fighter("敌","B",hp=10000)], rng=Random(1))
        grant(b,"猫川","探温","敌")
        for _ in range(4):
            grant(b,"友","普攻","敌")
        self.assertFalse(any(r[2]=="泉水化猫" for r in b.trigger_log))
        grant(b,"友","普攻","敌")
        shots = [r for r in b.trigger_log if r[2]=="泉水化猫"]
        self.assertEqual([r[4][0].damage for r in shots], [125]*6)

    def test_spring_cat_attacks_the_curse_doll_while_it_survives(self):
        doll = replace(fighter("草人", "B", hp=300), species="诅咒草人", unit_kind="summon")
        b = Battle([character("猫川"), fighter("友", "A"), fighter("敌", "B", hp=10000), doll],
                   rng=Random(5))
        for _ in range(6):
            grant(b, "友", "普攻", "敌")
        shots = [row[3][0] for row in b.trigger_log if row[2] == "泉水化猫"]
        self.assertEqual(shots, ["草人"] * 3 + ["敌"] * 3)

    def test_flower_independent_rail_lowest_absolute_hp_and_owner_immunity(self):
        b = Battle([character("雪御前", speed=100),fighter("小","B",hp=200,speed=10),
                    fighter("大","B",hp=2000,speed=10)])
        flower = b.summon_for("A")
        self.assertEqual((flower.name,b.max_hp_of(flower.key),b._gauges[flower.key].speed),(FLOWER,360,95))
        self.assertEqual(grant(b,"小","普攻","雪御前").damage,0)
        b._field.hp["大"] = 250
        b.grant_turn(flower.key)
        self.assertEqual([a.target_key for a in legal_actions(b)], ["小"])
        self.assertEqual(b.act("璃刃","小").damage,180)
        for _ in range(4):
            grant(b,"大","普攻",flower.key)
        self.assertIsNone(b.summon_for("A"))
        self.assertEqual(grant(b,"大","普攻","雪御前").damage, 100)

    def test_flower_refresh_caps_and_uses_current_max_hp(self):
        b = Battle([character("雪御前"),fighter("敌","B",hp=10000)])
        flower = b.summon_for("A")
        for value in (399,438,477,477):
            b._field.hp[flower.key] = 20
            grant(b,"雪御前","龙胆·绽")
            self.assertEqual((b.max_hp_of(flower.key),b.hp_of(flower.key)),(value,value))
        self.assertEqual(grant(b,flower.key,"璃刃","敌").damage,238.5)

    def test_flower_transfers_on_kill_and_nine_blades_retarget(self):
        b = Battle([character("雪御前"),fighter("首","B",hp=15),fighter("次","B",hp=5000)])
        b.advance_gauge("首",.42)
        turn = grant(b,"雪御前","千雪·斩","首")
        flower = b.summon_for("A")
        self.assertEqual(b.gauge_of(flower.key), Fraction(42,100))
        self.assertEqual(turn.selected_target,"首")
        self.assertEqual(len({h.segment for h in turn.hits}),9)
        self.assertTrue(any(h.target=="次" and h.multiplier>1 for h in turn.hits))

    def test_lance_slot_can_be_attacked_but_does_not_run_or_generate_natural_fire(self):
        b = Battle([character("千姬",speed=160),fighter("敌","B")])
        self.assertEqual(b.apply_status("敌","千姬",Status("控","control",1,blocks_action=True)), "immune")
        b.act("海潮入梦")
        obj=b.summon_for("A")
        self.assertEqual((obj.name,obj.tides,b.max_hp_of(obj.key)),(LANCE,3,550))
        self.assertNotIn(obj.key,b._gauges)
        self.assertEqual(grant(b,"敌","普攻","千姬").damage,70)
        self.assertEqual(b.hp_of("千姬"),951)  # Damage 70, recovery 21.
        self.assertEqual(b.apply_status("敌",obj.key,Status("控","control",1,blocks_action=True)), "immune")
        self.assertEqual(b.apply_status("敌","千姬",Status("控","control",1,blocks_action=True)), "applied")

    def test_tide_payout_and_sorrow_recall(self):
        b = Battle([character("千姬"),fighter("敌","B",hp=5000)],orbs=OrbRules(8))
        grant(b,"千姬","海潮入梦")
        for _ in range(4):
            grant(b,"千姬","千汐","敌")
        self.assertEqual(b.summon_for("A").tides,0)
        self.assertEqual(b._summons.tide_boost["A"],1)
        t=grant(b,"千姬","永生之汐")
        self.assertAlmostEqual(t.damage,620*1.15)
        self.assertIsNone(b.summon_for("A"))
        self.assertAlmostEqual(grant(b,"千姬","千汐","敌").damage,125*1.15)

    def test_real_orb_spend_credits_lance_and_dream_freezes_after_enemy_action(self):
        b = Battle([character("千姬"),fighter("敌","B",hp=5000)],orbs=OrbRules(2))
        grant(b,"千姬","海潮入梦")
        grant(b,"千姬","汐梦","敌")
        self.assertEqual(b.summon_for("A").tides,5)
        self.assertIn("汐梦",[s.name for s in b.statuses_for("敌")])
        grant(b,"敌","普攻","千姬")
        self.assertEqual(b.orbs_for("B"),0)
        self.assertEqual([(s.name,s.speed_delta) for s in b.statuses_for("敌")],[("深度冰冻",-20)])

    def test_paint_and_lance_coexist_by_placement_not_owner(self):
        b=Battle([character("千姬"),character("绘世花鸟卷"),character("千姬","B",key="敌千"),
                  fighter("敌","B")],orbs=OrbRules(8))
        grant(b,"千姬","海潮入梦")
        spell=grant(b,"绘世花鸟卷","绘梦浮生","敌")
        self.assertEqual(spell.selected_target,"敌")
        self.assertEqual((b.summon_for("A").name,b.summon_for("B").name),(LANCE,PAINT))
        b.grant_turn("敌千")
        self.assertNotIn("海潮入梦", {x.skill_name for x in legal_actions(b)})
        b.act("千汐","绘世花鸟卷")
        before=b.hp_of("敌")
        grant(b,"千姬","千汐","敌千")
        self.assertEqual(before-b.hp_of("敌"),25)
        for n in (3,2,1):
            grant(b,"绘世花鸟卷","寒梅裁雪","敌千")
            self.assertEqual(b.summon_for("B").remaining,n)
        grant(b,"绘世花鸟卷","寒梅裁雪","敌千")
        self.assertIsNone(b.summon_for("B"))
        self.assertEqual(b.summon_for("A").name,LANCE)

    def test_summon_collision_keeps_old_unit_and_clones_are_isolated(self):
        b=Battle([character("猫川"),character("雪御前"),fighter("敌","B",attack=800)])
        old=b.summon_for("A")
        self.assertEqual(old.name,BATH)
        copy=b.clone(seed=2)
        grant(copy,"敌","普攻",old.key)
        grant(copy,"雪御前","龙胆·绽")
        self.assertEqual((copy.summon_for("A").name,b.summon_for("A").name),(FLOWER,BATH))
        self.assertEqual(b.hp_of(old.key),550)


class GuardianTests(unittest.TestCase):
    def test_full_kagura_loadout_cds_and_pve_pvp_gale(self):
        u=character("神乐",speed=200)
        skills={s.name:s for s in u.skills}
        self.assertEqual(len(skills),8)
        self.assertEqual([skills[k].cooldown for k in ("伞击","通灵·疾风","召唤·鱼","通灵·冥蝶",
                                   "召唤·炼狱","召唤·续命","召唤·伞")],[0,1,3,1,1,2,2])
        for mode in ("duel","pve"):
            b=Battle([u,fighter("友","A",speed=70),fighter("敌","B",speed=80)],mode=mode)
            b.act("通灵·疾风","友")
            self.assertEqual(b.next_actor,"友")
            turn=b.act("普攻","敌")
            self.assertEqual((turn.damage,turn.natural),(130,mode=="duel"))
            self.assertEqual(b.statuses_for("友"),())
            self.assertEqual(b._gauges["神乐"].speed,230)

    def test_butterflies_healing_and_sleep_wakes_at_hit(self):
        b=Battle([character("神乐"),fighter("友","A"),fighter("敌","B")],effect_policy=lambda *_:1)
        b._field.hp["敌"]=400
        grant(b,"神乐","通灵·冥蝶")
        self.assertEqual([(s.name,s.turns) for s in b.statuses_for("敌")],[("冥蝶·减疗",3),("沉睡",1)])
        self.assertEqual(b._field.heal("敌",100),50)
        grant(b,"友","普攻","敌")
        self.assertFalse(b._field.blocked("敌"))

    def test_fox_uses_accumulated_lost_hp_not_shields_or_healing(self):
        kagura=character("神乐",shield=120,loadout=("伞击","天狐神火"))
        b=Battle([kagura,fighter("打手","B",attack=100),fighter("旁","B")])
        for hp in (1000,920):
            grant(b,"打手","普攻","神乐")
            self.assertEqual(b.hp_of("神乐"),hp)
        self.assertFalse(b.trigger_log)
        b._field.heal("神乐",80)
        grant(b,"打手","普攻","神乐")
        self.assertEqual([(r[1],r[2],r[3]) for r in b.trigger_log],[("神乐","天狐神火",("打手","旁"))])
        self.assertEqual(b.hp_of("旁"),880)
        self.assertEqual([(s.defense_factor,s.turns) for s in b.statuses_for("旁")],[(.6,2)])

    def test_fox_four_between_own_starts_and_speed_cap(self):
        b=Battle([character("神乐",loadout=("伞击","通灵·冥蝶","召唤·炼狱","天狐神火")),
                  fighter("敌","B",attack=800,hp=20000)])
        grant(b,"敌","普攻","神乐")
        self.assertEqual(len(b.trigger_log),4)
        b._field.heal("神乐",800)
        grant(b,"敌","普攻","神乐")
        self.assertEqual(len(b.trigger_log),4)
        b._field.heal("神乐",800)
        for skill in ("通灵·冥蝶","召唤·炼狱","伞击","通灵·冥蝶","召唤·炼狱"):
            grant(b,"神乐",skill,"敌" if skill=="伞击" else None)
        self.assertEqual(b._gauges["神乐"].speed,190)
        b._field.states["敌"].pop("沉睡",None)
        grant(b,"敌","普攻","神乐")
        self.assertEqual(len([r for r in b.trigger_log if r[2]=="天狐神火"]),8)

    def test_umbrella_crossing_then_team_reduction_and_cooldown(self):
        b=Battle([character("神乐",loadout=("伞击","召唤·伞")),fighter("友","A"),
                  fighter("敌","B",attack=450,hp=4000)])
        grant(b,"敌","普攻","友")
        self.assertEqual(b.hp_of("友"),550)
        self.assertAlmostEqual(grant(b,"敌","普攻","神乐").damage,292.5)
        self.assertEqual([(s.name,s.turns) for s in b.statuses_for("友")],[("召唤·伞",2)])
        self.assertEqual(sum(r[2]=="召唤·伞" for r in b.trigger_log),1)

    def test_dragon_trigger_and_stun_use_two_different_draws(self):
        seimei=character("晴明",loadout=("基础术式","雷帝召来"))
        for draws,damage,stunned in [([.99,.11],0,False),([.99,.05,.99,.25],120,False),
                                     ([.99,.05,.99,.19],120,True)]:
            with self.subTest(draws=draws):
                b=Battle([seimei,fighter("打手","B")],rng=Scripted(*draws))
                grant(b,"打手","普攻","晴明")
                self.assertEqual(b.hp_of("打手"),1000-damage)
                self.assertEqual(b._field.blocked("打手"),stunned)
                self.assertIsNone(b.summon_for("A"))

    def test_ghost_can_act_and_does_not_keep_an_eliminated_side_alive(self):
        kagura=character("神乐",loadout=("伞击","召唤·续命"))
        b=Battle([kagura,fighter("友","A"),fighter("敌","B",attack=2000,hp=5000)])
        grant(b,"神乐","召唤·续命","友")
        grant(b,"敌","普攻","友")
        self.assertEqual(b.hp_of("友"),0)
        self.assertEqual(b.gauge_of("友"),0)
        self.assertIn("友",b._field.apparitions)
        grant(b,"友","普攻","敌")
        self.assertEqual(b.hp_of("敌"),4900)
        b.grant_turn("敌")
        self.assertEqual([o.target_key for o in legal_actions(b)],["神乐"])
        b.act("普攻","神乐")
        self.assertIsNone(b.next_actor)

    def test_ghost_expires_after_two_spirit_turns(self):
        b=Battle([character("神乐",loadout=("伞击","召唤·续命")),fighter("友","A"),
                  fighter("敌","B",attack=2000,hp=5000)])
        grant(b,"神乐","召唤·续命","友")
        grant(b,"敌","普攻","友")
        for _ in range(2):
            grant(b,"友","普攻","敌")
        self.assertNotIn("友",b._gauges)
        self.assertNotIn("友",b._field.apparitions)

    def test_purgatory_three_segments_shields_and_target_soul_bypass(self):
        b=Battle([character("神乐",loadout=("伞击","召唤·炼狱")),
                  fighter("盾","B",shield=90),fighter("脆","B",hp=20,soul="青女房")])
        t=grant(b,"神乐","召唤·炼狱")
        hits=[h for h in t.hits if h.target=="盾"]
        self.assertEqual([h.absorbed for h in hits],[90,0,0])
        self.assertAlmostEqual(b.hp_of("盾"),1000 - (.468*100*3 - 90/2))
        self.assertEqual(b.hp_of("脆"),0)

    def test_goldfish_inherits_defense_and_true_damage_still_applies(self):
        enemy = fighter("敌", "B", attack=400)
        enemy = replace(enemy, skills=(*enemy.skills, SingleHit("真伤", 1, 0, true_damage=True)))
        b = Battle([character("神乐", loadout=("伞击","召唤·鱼"), defense=300), enemy])
        grant(b, "神乐", "召唤·鱼")
        fish = b.summon_for("A").key
        self.assertEqual(grant(b, "敌", "普攻", fish).hits[0].hp_loss, 200)
        self.assertEqual(b.hp_of(fish), 100)
        grant(b, "敌", "真伤", fish)
        self.assertIsNone(b.summon_for("A"))

    def test_goldfish_is_an_independent_target_with_documented_inheritance(self):
        b=Battle([character("神乐",loadout=("伞击","召唤·鱼")),fighter("敌","B")])
        grant(b,"神乐","召唤·鱼")
        fish=b.summon_for("A").key
        self.assertEqual((b.hp_of(fish), b._units[fish].attack, b._gauges[fish].speed),(300,120,100))
        self.assertIn("待核验:",b._units[fish].skills[0].unmodeled_notes)
        for _ in range(3):
            turn=grant(b,fish,"胖金普攻")
            self.assertEqual(turn.damage,120)
            self.assertEqual((turn.selected_target,turn.affected_targets),(None,("敌",)))
        self.assertIsNone(b.summon_for("A"))


if __name__ == "__main__":
    unittest.main()
