"""Fixed board regressions for cooldowns, life accounting and policy coverage."""
import unittest
from random import Random

import action_evaluator as ae
from combat_effects import Status
from combat_sim import Battle, OrbRules
from shikigami_registry import registry
from test_combat_mechanics import character, fighter, PANEL


def duel(owner, **stats):
    b = Battle([character(owner, key="S", speed=300, **stats), fighter("A", "A"),
                fighter("B", "A"), fighter("X", "B"), fighter("Y", "B")],
               OrbRules(initial=8), rng=Random(9))
    b.observe_input_phase("S", {}, {"A": 8, "B": 4})
    return b


def features(b, name, key):
    cmd = next(o for o in ae.legal_actions(b) if (o.skill_name, o.target_key) == (name,key))
    return ae._TurnPolicy(b, b._units["S"]).features(cmd)


def hit(b, key, amount):
    return b._take_damage(key, amount, 1., False, 1, False, 1., source="X")


class ClockTests(unittest.TestCase):
    def test_revival_blocks_next_turn_even_for_another_corpse(self):
        for level in (1, "max"):
            with self.subTest(level=level):
                unit = registry.build_unit("灼华桃花妖", key="S", side="A", skill_level=level,
                                           **{**PANEL, "speed":300})
                b = Battle([unit, fighter("A","A"), fighter("B","A"), fighter("X","B")],
                           OrbRules(initial=8), rng=Random(3))
                hit(b, "A", 2000.)
                hit(b, "B", 2000.)
                b.act("醒时花","A")
                self.assertTrue(b._field.living("A"))
                self.assertTrue(b.can_revive("B"))
                self.assertEqual(b._kit.cooldowns["S","醒时花"].turns, 1)
                b.grant_turn("S")
                self.assertFalse(any(o.skill_name=="醒时花" for o in ae.legal_actions(b)))
                with self.assertRaisesRegex(ValueError, "cooldown"):
                    b.act("醒时花","B")
                b.act("回春舞","X")
                b.grant_turn("S")
                self.assertIn(("醒时花","B"), [(o.skill_name,o.target_key) for o in ae.legal_actions(b)])

    def test_rift_only_starts_clock_when_cast_on_self(self):
        for target in ("S","A","X"):
            with self.subTest(target=target):
                b = duel("卑弥呼")
                b.act("溯回时隙",target)
                self.assertEqual(("S","溯回时隙") in b._kit.cooldowns, target == "S")

    def test_bind_metadata_and_castable_spell(self):
        b = duel("晴明")
        bind = next(s for s in b._units["S"].skills if s.name=="言灵·缚")
        self.assertEqual(bind.cooldown, 2)
        self.assertIn(bind.name, {o.skill_name for o in ae.legal_actions(b)})

    def test_pending_rules_survive_both_projections(self):
        for level in (1,"max"):
            for owner, name, text in (("龙珏","龙息之力","共用"),("禅心云外镜","万法皆空","玄血"),
                                      ("时曜泷夜叉姬","曜时之旅","冷却")):
                r = next(s for s in registry.skills_of(owner,skill_level=level) if s["name"]==name)
                self.assertIn(text, r["unmodeled_notes"])


class LifeTests(unittest.TestCase):
    def test_delayed_damage_debits_black_only_when_paid(self):
        b = duel("卑弥呼")
        f = b._field
        f.black_hp["S"] = 300.
        hit(b,"S",100.)
        self.assertEqual(f.body_life("S"), (1000.,940.,240.))
        self.assertEqual(b._turns.delayed["S"],40.)
        b._turns.before("S")
        self.assertEqual(f.body_life("S"), (1000.,900.,200.))
        b._turns.before("S")
        self.assertEqual(f.black_hp["S"],200.)

    def test_onsen_restores_through_black_despite_heal_block(self):
        b = duel("猫川")
        f = b._field
        f.hp["A"],f.black_hp["A"] = 700.,150.
        b.apply_status("X","A", Status("禁疗","debuff",2,healing_received=0.))
        b._summons.recover("A",100.)
        self.assertEqual(f.body_life("A"),(1000.,700.,50.))
        b._summons.recover("A",100.)
        self.assertEqual(f.body_life("A"),(1000.,750.,0.))

    def test_mirror_flip_both_directions(self):
        for hp,black,expected in ((800.,650.,(1000.,200.,50.)),(200.,100.,(1000.,700.,0.))):
            with self.subTest(hp=hp):
                b = duel("云外镜")
                b._field.hp["S"],b._field.black_hp["S"] = hp,black
                b.act("斗转","S")
                self.assertEqual(b._field.body_life("S"),expected)

    def test_cap_pays_only_the_clipped_part(self):
        b = duel("入内雀", defense=50.)
        f = b._field
        f.hp["A"],f.black_hp["A"] = 800.,700.
        b.act("腐化","A")
        self.assertEqual(f.body_life("A"), (500.,500.,400.))
        f.cap_life("A",650.)
        self.assertEqual(f.body_life("A"), (650.,500.,400.))
        f.cap_life("A",550.)
        self.assertEqual(f.body_life("A"), (550.,500.,400.))

    def test_shell_does_not_borrow_or_overwrite_native_black(self):
        b = duel("神堕八岐大蛇")
        f = b._field
        b._fate.leave_shell("S")  # 满级先机已经化蛇，先回到原身。
        f.hp["S"],f.black_hp["S"] = 850.,710.
        self.assertEqual(features(b,"神堕之力","S")["stance_change"],1.)
        b.act("神堕之力","S")
        self.assertEqual(f.body_life("S"), (380.,380.,0.))
        f.black_hp["S"] = 100.
        b._fate.leave_shell("S")
        self.assertEqual(f.body_life("S"), (1000.,850.,710.))

    def test_fox_scales_two_bars_and_preserves_native_life(self):
        b = duel("葛叶")
        f = b._field
        f.black_hp["S"] = 800.
        b._teams.merge("S","A")
        self.assertEqual(f.black_amount("S"),0.)
        f.black_hp["S"] = f.max_hp["S"]*.6
        b._teams.merge("S","B")
        self.assertAlmostEqual(f.black_amount("S"), .6*f.max_hp["S"])
        b._teams.unmerge_all("S")
        self.assertEqual(f.body_life("S"), (1000.,1000.,800.))

    def test_rewind_recovery_pays_off_black(self):
        b = duel("时曜泷夜叉姬")
        f = b._field
        f.hp["S"], f.black_hp["S"] = 650.,600.
        for _ in range(3):
            b._turns.spend_rewind("S")
        self.assertEqual(f.body_life("S"),(1000.,1000.,0.))

    def test_fox_forced_return_cannot_leave_more_black_than_life(self):
        b = duel("葛叶")
        f = b._field
        f.set_body_life("A",15000.,15000.,6873.75)
        b._teams.merge("S","A")
        b._teams.unmerge_all("S")
        self.assertEqual(f.body_life("A"), (15000.,1500.,0.))
        self.assertLessEqual(f.black_hp.get("A",0.), f.hp["A"])
        f.set_body_life("B",1000.,650.,620.)
        b._teams.merge("S","B")
        b._teams.unmerge_all("S")
        self.assertEqual(f.body_life("B"), (1000.,100.,70.))

    def test_shiranui_recovery_and_life_cap_share_black_ledger(self):
        b = duel("不知火")
        b._forms.transform("S")
        f = b._field
        f.black_hp["S"] = 900.
        b._forms.after_turn("S")
        self.assertEqual(f.body_life("S"),(850.,850.,750.))
        b.apply_status("X","S", Status("禁疗","debuff",2,healing_received=0.))
        f.set_body_life("S",850.,600.,75.)
        b._forms.after_turn("X")
        self.assertEqual(f.body_life("S"),(850.,625.,0.))

class PreviewTests(unittest.TestCase):
    def test_heal_preview_respects_black_and_block_without_mutation(self):
        b = duel("灼华桃花妖")
        b._field.black_hp["A"] = 100.
        self.assertAlmostEqual(features(b,"携芳意","A")["heal_effective"],.10)
        self.assertEqual(b._field.black_hp["A"],100.)
        self.assertFalse(features(b,"携芳意","B").get("heal_effective"))
        b.apply_status("X","A", Status("禁疗","debuff",2,healing_received=0.))
        self.assertFalse(features(b,"携芳意","A").get("heal_effective"))

    def test_no_dispel_credit_for_ward_or_marks(self):
        b = duel("鬼王酒吞童子")
        f = b._field
        f.add_shield("X",500.,dispellable=False,name="神镜庇佑",clock_owner="X")
        b.apply_status("X","X", Status("印记","buff",1,mark=True))
        self.assertFalse(features(b,"天火怒焱","S").get("dispel_value"))
        f.add_shield("X",10.,name="普通盾")
        self.assertEqual(features(b,"天火怒焱","S")["dispel_value"],1.)
        b.act("天火怒焱","S")
        self.assertEqual(b.shield_of("X"),500.)

    def test_one_converting_hit_cannot_be_scored_as_lethal(self):
        b = duel("龙珏",attack=5000.)
        p = ae._TurnPolicy(b,b._units["S"])
        self.assertNotIn("lethal_kill",dict(p.damage_features(dict(multipliers=[1.]),"X","X")))
        b._field.black_hp["X"] = 1000.
        self.assertIn("lethal_kill",dict(p.damage_features(dict(multipliers=[1.]),"X","X")))

    def test_summon_slot_and_conditional_tide_mark(self):
        b = duel("千姬")
        self.assertEqual(features(b,"海潮入梦",None)["field_open"],1.)
        self.assertFalse(features(b,"汐梦","X").get("soft_status_ev"))
        b.act("海潮入梦")
        b.grant_turn("S")
        self.assertGreater(features(b,"汐梦","X")["soft_status_ev"],0.)
        self.assertNotIn("海潮入梦", {o.skill_name for o in ae.legal_actions(b)})

    def test_conditional_control_and_payment(self):
        b = duel("天火命铃彦姬")
        self.assertFalse(features(b,"焚心照夜","A").get("dispel_value"))
        b.apply_status("X","A",Status("控","control",2,blocks_action=True))
        self.assertGreater(features(b,"焚心照夜","A")["dispel_value"],0.)
        b = duel("百羽凤凰火")
        self.assertEqual(features(b,"未熄羽","S")["self_hp_cost"],-.25)
        b = duel("入内雀",defense=15.)
        self.assertGreater(features(b,"腐化","A")["shield_effective"],0.)

    def test_rewind_looks_at_target_side_and_actual_changes(self):
        b = duel("石长姬")
        self.assertFalse(features(b,"磐长纪","X").get("shield_effective"))
        for key in ("A","X"):
            b._field.add_shield(key,250.)
        self.assertEqual(features(b,"磐长纪","X")["shield_effective"],.25)
        self.assertEqual(features(b,"磐长纪","A")["shield_effective"],-.25)

    def test_paint_heal_preview_follows_bounces_without_rng_or_double_count(self):
        b = duel("绘世花鸟卷")
        b.act("绘梦浮生","X")
        b.grant_turn("S")
        b.begin_turn()
        f = b._field
        f.hp["A"], f.black_hp["A"] = 850.,100.
        seed = b._rng.getstate()
        self.assertAlmostEqual(features(b,"繁花坠露","A")["heal_effective"],350/1100)
        self.assertEqual(f.hp["A"],850.)
        self.assertEqual(b._rng.getstate(),seed)
        b.act("繁花坠露","A")
        self.assertEqual(f.body_life("A"), (1100.,1100.,0.))

    def test_counter_preview_never_exceeds_cap_and_does_not_mutate(self):
        b = duel("时曜泷夜叉姬")
        b._kit.counters["S","回溯"] = 1
        self.assertEqual(features(b,"曜时之旅","S")["reserve_gain"],2)
        self.assertEqual(b._kit.counters["S","回溯"],1)
        b._kit.counters["S","回溯"] = 3
        self.assertFalse(features(b,"曜时之旅","S").get("reserve_gain"))

    def test_other_active_effects_score_real_branches(self):
        for species,name,key,feature in [
            ("伊邪那美","神赐之吻","B","soft_status_ev"),
            ("天剑韧心鬼切","真剑·韧心","X","soft_status_ev"),
            ("毗沙门天","戒·定·慧",None,"orb_gain"),
            ("蝉冰雪女","永冬","X","hard_control_ev"),
            ("荒骷髅","花吻烈魂","A","soft_status_ev"),
            ("鬼金羊","宿影暗渡","S","soft_status_ev"),
        ]:
            with self.subTest(species=species):
                b = duel(species)
                self.assertGreater(features(b,name,key)[feature],0.)

    def test_peach_critical_preview_matches_both_real_heals(self):
        b = duel("灼华桃花妖",crit=1.)
        f = b._field
        f.hp["A"],f.hp["B"] = 600.,700.
        f.black_hp["A"] = 100.
        preview = features(b,"携芳意","A")
        self.assertAlmostEqual(preview["heal_effective"],.45)
        self.assertEqual(f.body_life("A"), (1000.,600.,100.))
        b.act("携芳意","A")
        self.assertEqual(f.body_life("A"), (1000.,725.,0.))
        self.assertEqual(f.hp["B"],925.)

    def test_hannya_count_and_extra_hit_require_active_field(self):
        b = duel("御怨般若")
        kit = b._classic.by_key["S"]
        base = features(b,"予愿必还","X")
        kit.masks = 5
        enhanced = features(b,"予愿必还","X")
        self.assertGreater(enhanced["damage_pressure"],base["damage_pressure"])
        self.assertEqual(enhanced["reserve_gain"],2.)
        self.assertEqual(kit.masks,5)
        kit.masks = 9
        self.assertFalse(features(b,"予愿必还","X").get("reserve_gain"))

    def test_usurp_and_blood_price_include_sacrifice(self):
        b = duel("神堕八岐大蛇")
        b._fate.leave_shell("S")
        b._fate.sword_blades["S"] = 5
        b._field.black_hp["A"] = 800.
        self.assertEqual(features(b,"蛇神之噬","S")["self_hp_cost"],-2.)
        b.act("蛇神之噬","S")
        self.assertEqual(b._field.hp["A"],0.)
        self.assertFalse(b._field.black_hp.get("A"))
        b = duel("荒骷髅")
        b._field.iron["S"] = 450.
        vals = features(b,"黄泉战旗","X")
        self.assertEqual(vals["self_hp_cost"],-.3)
        self.assertEqual(vals["shield_effective"],.05)

    def test_wither_preview_does_not_draw_or_ignore_debuff_immunity(self):
        b = duel("伊邪那美")
        rng = b._rng.getstate()
        normal = features(b,"灭世之舞","X")["soft_status_ev"]
        b._field.debuff_immune.add("X")
        blocked = features(b,"灭世之舞","X")["soft_status_ev"]
        self.assertAlmostEqual(normal, 2 * blocked)
        self.assertEqual(b._rng.getstate(),rng)


if __name__ == "__main__":
    unittest.main()
