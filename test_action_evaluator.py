"""Real registered duel kits with explicit, reproducible fixture panels. Run --benchmark for 6v6."""
from dataclasses import asdict, replace
from random import Random
from statistics import fmean
from time import perf_counter
import sys
import unittest

from action_evaluator import SKIP, _policy, evaluate_actions, legal_actions, sample_battle
from combat_effects import Status
from combat_sim import Battle, OrbRules
from combat_souls import ICE
from shikigami_registry import build_unit
from soul_inference import Build, Panel, SCATTER, SoulInference, equip, generate_particles, inventory_rolls


def unit(name, side="我", *, key=None, **changes):
    panel = dict(hp=6000, attack=850, defense=200, speed=120, crit=0., crit_damage=1.5)
    return build_unit(name, side=side, key=key or name, **(panel | changes))


def scores(report, skill):
    return {a.target_key: a.win_rate for a in report.options if a.skill_name == skill}


def execution_position():
    fox = unit("三尾狐", hp=1600, attack=750, defense=0, speed=230)
    core = unit("阎魔", "敌", hp=4000, attack=2200, defense=0, speed=215)
    tank = unit("铁鼠", "敌", hp=4200, attack=45, defense=450, speed=100)
    battle = Battle([fox, core, tank], rng=Random(3))
    battle._field.hp[core.key] = 1100  # Basic cannot kill. All three segments can.
    return battle


def control_position():
    enma = unit("阎魔", hp=3800, attack=180, defense=0, speed=240, effect_hit=1.)
    ally = unit("源赖光", hp=1700, attack=1700, defense=50, speed=190)
    fox = unit("三尾狐", "敌", hp=3500, attack=3300, defense=0, speed=228)  # Remains lethal through 鬼胄.
    frozen = unit("铁鼠", "敌", hp=5500, attack=200, speed=170)
    battle = Battle([enma, ally, fox, frozen], rng=Random(4))
    battle.apply_status(enma.key, frozen.key, Status("已有冰冻", "control", 2, blocks_action=True))
    return battle


def belief_position():
    """Same six physical pieces for both alternatives, only their set labels differ."""
    ruler = Panel(5000, 1100, 100, 100)
    bank = generate_particles(Panel(7800, 2600, 180, 125), draws=1, souls=(SCATTER, "青女房"),
                              builds=(Build(("speed", "attack_rate", "crit_rate")),),
                              profile=inventory_rolls(None), seed=12)
    core = unit("阎魔", "敌", **asdict(bank[0].panel))
    fox = unit("三尾狐", hp=16000, attack=3900, defense=160, speed=300)
    second = unit("铁鼠", "敌", hp=5500, attack=1600, defense=200, speed=140)
    battle = Battle([fox, core, second], rng=Random(2))
    battle._field.hp[core.key] *= .18
    battle._field.hp[second.key] = 2800
    belief = SoulInference({core.key: bank}, ruler, soul_priors={core.key: {SCATTER: .97, "青女房": .03}})
    return battle, belief


def ice_duel(*, with_leech=True):
    """Same panel and six substat allocations in both worlds. Only the four-piece proc differs."""
    base = Panel(8800, 2400, 220, 130, .01, 1.55)
    pieces = generate_particles(base, draws=1, souls=(SCATTER,),
                                builds=(Build(("speed","attack_rate","crit_rate")),),
                                profile=inventory_rolls(None), seed=13)[0].pieces
    labels = (("青女房","青女房","地藏像","薙魂","招财猫","共潜"), ("青女房",)*4 + ("招财猫","共潜"))
    bank = tuple(equip(base, pieces, sets) for sets in labels)
    root = unit("三尾狐", hp=13700, attack=6000, speed=260, defense=230, crit=.4, crit_damage=1.75)
    core = unit("三尾狐", "敌", key="敌三尾狐", **asdict(bank[0].panel))
    if not with_leech:
        # Preserve the original no-sustain control after adding the recovery passive.
        def strip_passive(u):
            return replace(u, skills=tuple(s for s in u.skills if s.name != "诱惑"))
        root, core = strip_passive(root), strip_passive(core)
    second = unit("铁鼠", "敌", hp=9000, attack=3900, defense=240, speed=155, crit=.5, crit_damage=2.)
    b = Battle([root, core, second], OrbRules(initial=6), rng=Random(2))
    b._field.hp[core.key] *= .27
    b._field.hp[second.key] = 4000
    f = SoulInference({core.key:bank}, base, soul_priors={core.key:{SCATTER:.97, "青女房":.03}})
    return b, f


def benchmark_position():
    allies = ("封阳君", "阎魔", "禅心云外镜", "因幡辉夜姬", "三尾狐", "晴明")
    enemies = ("鬼王酒吞童子", "彼岸花", "千姬", "神无月", "铁鼠", "神乐")
    stats = [(25000, 4600, 510, 214), (19500, 3200, 500, 208), (31800, 3000, 670, 196),
             (28300, 3300, 610, 184), (20800, 5000, 520, 178), (27140, 4300, 700, 136)]
    teams = []
    for side, names, offset in (("我", allies, 0), ("敌", enemies, -5)):
        for name, (hp, attack, defense, speed), soul in zip(names, stats, ("破势", "招财猫", "薙魂", "蚌精", "狂骨", None)):
            teams.append(unit(name, side, hp=hp, attack=attack, defense=defense, speed=speed+offset,
                              crit=.55, crit_damage=1.85, effect_hit=.45, effect_resist=.35, soul=soul))
    return Battle(teams, rng=Random(10))


class LegalActionTests(unittest.TestCase):
    def test_clicked_splash_self_and_stance(self):
        b = Battle([unit("封阳君", speed=220), unit("阎魔", "敌"), unit("神乐", "敌")])
        acts = legal_actions(b)
        moon = [a for a in acts if a.skill_name == "望月星河"]
        self.assertEqual({a.target_key for a in moon}, {"阎魔", "神乐"})
        self.assertTrue(all(a.effect_scope == "all_enemies" for a in moon))
        self.assertEqual([a.target_key for a in acts if a.skill_name == "龙韬豹略"], ["封阳君"])
        self.assertFalse(any("艳阳" in a.skill_name for a in acts))
        turn = b.act("望月星河", "神乐")
        self.assertEqual((turn.selected_target, turn.affected_targets), ("神乐", ("阎魔", "神乐")))
        b.grant_turn("封阳君")
        after = legal_actions(b)
        self.assertTrue(any(a.skill_name == "望月星河·艳阳" for a in after))
        self.assertFalse(any(a.skill_name == "望月星河" for a in after))

    def test_self_click_group_and_all_enemies_no_click(self):
        b = Battle([unit("鬼王酒吞童子", speed=210), unit("因幡辉夜姬", "敌")])
        fire = next(a for a in legal_actions(b) if a.skill_name == "天火怒焱")
        self.assertEqual((fire.target_key, fire.effect_scope), ("鬼王酒吞童子", "all_enemies"))
        b.act(fire.skill_name, fire.target_key)
        b.grant_turn("因幡辉夜姬")
        self.assertIsNone(next(a for a in legal_actions(b) if a.skill_name == "寂光映月").target_key)

    def test_wish_pays_field_has_no_target(self):
        b = Battle([unit("因幡辉夜姬", speed=220), unit("阎魔"), unit("铁鼠", "敌")], OrbRules(initial=2))
        self.assertEqual([a.target_key for a in legal_actions(b) if a.skill_name == "愿满夜"], [None])
        b.act("愿满夜")
        b.grant_turn("阎魔")
        self.assertEqual(b.orbs_for("我"), 0)
        self.assertIn("怨魂重压", [a.skill_name for a in legal_actions(b)])
        b.act("怨魂重压", "铁鼠")
        self.assertEqual(b.reserve_for("因幡辉夜姬", "愿力"), 0)
        b.grant_turn("阎魔")
        self.assertNotIn("怨魂重压", [a.skill_name for a in legal_actions(b)])

    def test_other_only_cooldown_silence_and_empty_skill(self):
        # This loadout isolates 疾风's targeting and cooldown. Keep a genuinely unmodeled row.
        kagura = unit("神乐", speed=230)
        empty = replace(kagura.skills[0], name="未建模夹具", effects=(), unmodeled_notes="待核验: 夹具")
        loadout = tuple(s for s in kagura.skills if s.name in {"伞击", "通灵·疾风"}) + (empty,)
        b = Battle([replace(kagura, skills=loadout), unit("封阳君"), unit("阎魔", "敌")])
        acts = legal_actions(b)
        self.assertEqual({a.skill_name for a in acts}, {"伞击", "通灵·疾风"})
        self.assertEqual([a.target_key for a in acts if a.skill_name == "通灵·疾风"], ["封阳君"])
        b.act("通灵·疾风", "封阳君")
        b.grant_turn("神乐")
        self.assertEqual({a.skill_name for a in legal_actions(b)}, {"伞击"})
        b.act("伞击", "阎魔")
        b.grant_turn("阎魔")
        b.apply_status("封阳君", "阎魔", Status("沉默", "control", 2, silences=True))
        self.assertEqual({a.skill_name for a in legal_actions(b)}, {"鬼面"})

    def test_excluded_unit_kind_does_not_enter_selection(self):
        summon = replace(unit("铁鼠", "敌", key="召唤物"), unit_kind="summon")
        b = Battle([unit("刻世命", speed=230), summon, unit("神乐", "敌")])
        skill = next(s for s in b._units["刻世命"].skills if s.exclude_selected_kinds)
        self.assertEqual([a.target_key for a in legal_actions(b) if a.skill_name == skill.name], ["神乐"])

    def test_pre_turn_death_control_and_income_precede_the_menu(self):
        b = Battle([unit("阎魔", speed=250, hp=1), unit("彼岸花", "敌", attack=2000)])
        self.assertEqual(legal_actions(b), (SKIP,))
        history = b.trigger_log
        self.assertEqual(legal_actions(b), (SKIP,))
        self.assertEqual(history, b.trigger_log)
        self.assertTrue(b.skip_turn().skipped)
        self.assertEqual(legal_actions(b), ())
        b = Battle([unit("阎魔", speed=240, soul="招财猫"), unit("铁鼠", "敌")], OrbRules(initial=1), rng=Random(1))
        self.assertIn("怨魂重压", {a.skill_name for a in legal_actions(b)})
        self.assertEqual(b.orbs_for("我"), 3)
        b.apply_status("铁鼠", "阎魔", Status("冰冻", "control", 2, blocks_action=True))
        self.assertEqual(legal_actions(b), (SKIP,))


class SnapshotTests(unittest.TestCase):
    def test_exact_clone_shields_clocks_ice_and_independent_random(self):
        b = Battle([unit("三尾狐", attack=16000, speed=220), unit("阎魔", "敌", hp=1600, soul="青女房")],
                   rng=Random(7))
        b.act("尾袭", "阎魔")
        self.assertIn("阎魔", b._souls.lethal_save_used)
        b._field.add_shield("阎魔", 23, turns=1)
        b.begin_turn()
        f = b.clone()
        self.assertIs(f._field.units, f._units)
        self.assertIs(f._kit.board, f._field)
        self.assertIs(f._rng, f._souls.rng)
        self.assertIsNot(f._rng, b._rng)
        self.assertIs(f._field.states["阎魔"][ICE.name].effect, ICE)
        f._field.hp["阎魔"] = 200
        f.skip_turn()
        self.assertEqual(f.hp_of("阎魔"), f.max_hp_of("阎魔"))
        self.assertEqual((f.shield_of("阎魔"), b.shield_of("阎魔")), (0, 23))
        self.assertTrue(b._field.blocked("阎魔"))
        self.assertEqual(b.clone()._rng.getstate(), b._rng.getstate())
        self.assertNotEqual(b.clone(seed=71)._rng.getstate(), b.clone(seed=72)._rng.getstate())

    def test_posterior_injection_preserves_observed_position_and_friendly_build(self):
        b, f = belief_position()
        b._field.add_shield("阎魔", 600, turns=2)
        b._field.barriers["阎魔", "测试结界"] = 300
        b.delay_gauge("铁鼠", .1)
        b.apply_status("三尾狐", "阎魔", Status("已封", "debuff", 3, seals_soul=True, seals_passive=True))
        b.set_effective_soul("阎魔", "火灵", turns=2)
        legal_actions(b)
        f.observe_equipped_soul("阎魔", "青女房", confidence=1)
        f.observe_soul_sealed("阎魔", True)
        world = sample_battle(b, f, Random(3), side="我", seed=2)
        self.assertIsNone(world.active_soul("阎魔"))
        self.assertEqual(world._units["阎魔"].soul, "青女房")
        self.assertEqual(world.statuses_for("阎魔")[0].turns, 3)
        self.assertEqual(world._units["三尾狐"], b._units["三尾狐"])
        self.assertEqual(world.next_actor, b.next_actor)
        self.assertEqual(world.orbs_for("我"), b.orbs_for("我"))
        for key in b._gauges:
            self.assertEqual(world.gauge_of(key), b.gauge_of(key))
        for read in (Battle.hp_of, Battle.shield_of):
            self.assertAlmostEqual(read(world, "阎魔") / world.max_hp_of("阎魔"), read(b, "阎魔") / b.max_hp_of("阎魔"))
        self.assertAlmostEqual(world._field.barriers["阎魔", "测试结界"] / world.max_hp_of("阎魔"),
                               300 / b.max_hp_of("阎魔"))
        f.observe_soul_sealed("阎魔", False)
        restored = sample_battle(b, f, Random(3), side="我", seed=2)
        self.assertEqual(restored.active_soul("阎魔"), "火灵")  # observed temporary set is still in force
        self.assertTrue(restored._field.flag("阎魔", "seals_passive"))
        self.assertIsNone(b.active_soul("阎魔"))
        with self.assertRaises(ValueError):
            sample_battle(b, f, Random(1), side="敌", seed=3)

    def test_passive_uses_the_sampled_panel_without_replaying_opening_souls(self):
        b = Battle([unit("阎魔", speed=250), unit("彼岸花", "敌", attack=1000)])
        u = b._units["彼岸花"]
        branch = b.clone()
        panel = Panel(u.hp, 2*u.attack, u.defense, u.speed, u.crit, u.crit_damage)
        branch.replace_loadout(u.key, **asdict(panel), soul="火灵")
        self.assertEqual(branch.orbs_for("敌"), b.orbs_for("敌"))
        legal_actions(b)
        legal_actions(branch)
        loss = lambda w: w.max_hp_of("阎魔") - w.hp_of("阎魔")
        self.assertAlmostEqual(loss(branch), 2 * loss(b))

    def test_hidden_team_is_bound_to_its_seats_on_either_side_of_the_turn(self):
        b, f = belief_position()
        b.grant_turn("阎魔")
        report = evaluate_actions(b, f, total_rollouts=16, max_turns=3, seed=20)
        self.assertEqual((report.actor_key, report.side, report.mode), ("阎魔", "敌", "belief"))
        self.assertIsNone(b._open)
        mixed = SoulInference({"阎魔":f.banks["阎魔"], "三尾狐":f.banks["阎魔"]}, f.ruler)
        with self.assertRaisesRegex(ValueError, "same opposing side"):
            sample_battle(b, mixed, Random(3), seed=4)

    def test_visible_seal_with_unknown_timer_and_dead_seat(self):
        b, f = belief_position()
        b.begin_turn()
        b.observe_soul_seal("三尾狐", True)
        self.assertTrue(b._field.flag("三尾狐", "seals_soul"))
        b.act("尾袭", "铁鼠")
        self.assertFalse(b._field.flag("三尾狐", "seals_soul"))
        b._take_damage("阎魔", 1e8, 1., False, 1, True, 1.)
        world = sample_battle(b, f, Random(2), side="我", seed=4)
        self.assertEqual(world.hp_of("阎魔"), 0.)
        self.assertNotIn("阎魔", world._gauges)


class EvaluatorTests(unittest.TestCase):
    def test_budget_reproducibility_uncertainty_and_unchanged_input(self):
        b = execution_position()
        state = b._rng.getstate()
        report = evaluate_actions(b, total_rollouts=19, max_turns=5, seed=42)
        self.assertEqual(report, evaluate_actions(b, total_rollouts=19, max_turns=5, seed=42))
        self.assertIsNone(b._open)
        self.assertEqual(b._rng.getstate(), state)
        self.assertEqual(sum(a.rollouts for a in report.options), 19)
        self.assertEqual(report.options[0].delta_vs_best, 0.)
        for a in report.options:
            self.assertGreaterEqual(a.std_error, 0.)
            self.assertAlmostEqual(a.delta_win_rate, a.win_rate-report.options[0].win_rate)
            self.assertEqual(a.terminal_rollouts+a.depth_cutoffs+a.unmodeled_cutoffs, a.rollouts)
            self.assertEqual(a.control_hit_rate, None)
        with self.assertRaises(ValueError):
            evaluate_actions(b, total_rollouts=1)

    def test_rollout_gale_prefers_a_healthy_damage_dealer_to_a_wounded_support(self):
        b = Battle([unit("神乐", speed=270, attack=200), unit("三尾狐", attack=4200, speed=110),
                    unit("禅心云外镜", attack=300, speed=108), unit("阎魔", "敌", hp=28000, defense=680)])
        b._field.hp["禅心云外镜"] = 200
        chosen = _policy(b, legal_actions(b))
        self.assertEqual((chosen.skill_name, chosen.target_key), ("通灵·疾风", "三尾狐"))

    def test_root_metrics_include_shield_from_after_magic_and_shared_barrier(self):
        b = Battle([unit("刻世命", speed=250), unit("阎魔","敌"), unit("铁鼠","敌")])
        report = evaluate_actions(b, total_rollouts=8, max_turns=1)
        lock = next(a for a in report.options if a.skill_name == "心界")
        self.assertAlmostEqual(lock.mean_first_shield, .12*b.max_hp_of("刻世命"))
        self.assertEqual(lock.mean_first_damage, 0.)
        b = Battle([unit("晴明", speed=250), unit("阎魔","敌")])
        report = evaluate_actions(b, total_rollouts=6, max_turns=1)
        ward = next(a for a in report.options if a.skill_name == "言灵·守")
        self.assertAlmostEqual(ward.mean_first_shield, .1*b.max_hp_of("晴明"))

    def test_finisher_kills_wounded_core_over_full_health_tank(self):
        report = evaluate_actions(execution_position(), total_rollouts=64, max_turns=40, seed=20)
        rates = scores(report, "红颜怒发")
        self.assertGreater(rates["阎魔"], rates["铁鼠"] + .4)
        self.assertEqual((report.options[0].skill_name, report.options[0].target_key), ("红颜怒发", "阎魔"))

    def test_enma_controls_the_unblocked_damage_dealer(self):
        report = evaluate_actions(control_position(), total_rollouts=64, max_turns=40, seed=30)
        rates = scores(report, "怨魂重压")
        self.assertGreater(rates["三尾狐"], rates["铁鼠"] + .1)
        result = next(a for a in report.options if a.skill_name == "怨魂重压" and a.target_key == "三尾狐")
        self.assertEqual(result.control_hit_rate, 1.)

    def test_ice_reveal_reverses_the_finisher_target(self):
        self._check_ice_reversal(with_leech=True)

    def test_ice_reveal_old_margin_in_no_sustain_control(self):
        before, after = self._check_ice_reversal(with_leech=False)
        ranks = [scores(report, "红颜怒发") for report in (before, after)]
        self.assertGreater(ranks[0]["敌三尾狐"], ranks[0]["铁鼠"] + .2)
        self.assertGreater(ranks[1]["铁鼠"], ranks[1]["敌三尾狐"] + .15)

    def _check_ice_reversal(self, *, with_leech):
        b, inference = ice_duel(with_leech=with_leech)
        normal, ice = inference.banks["敌三尾狐"]
        self.assertEqual(normal.panel, ice.panel)
        before = evaluate_actions(b, inference, total_rollouts=256, max_turns=40, seed=61)
        inference.observe_equipped_soul("敌三尾狐", "青女房", confidence=.9999)
        after = evaluate_actions(b, inference, total_rollouts=256, max_turns=40, seed=61)
        for report in (before, after):
            self.assertTrue(all(a.terminal_rollouts == a.rollouts for a in report.options))
        self.assertEqual((before.options[0].target_key, after.options[0].target_key), ("敌三尾狐", "铁鼠"))
        return before, after


def benchmark():
    battle = benchmark_position()
    banks = {}
    for i, u in enumerate(battle._units.values()):
        if u.side == "敌" and u.unit_kind == "shikigami":
            base = Panel(12800, 2700, 440, 116, .12, 1.5)
            banks[u.key] = generate_particles(base, draws=12, profile=inventory_rolls(None), seed=i)
    inference = SoulInference(banks, Panel(27140, 4300, 700, 136), use_role_priors=True)
    inference.observe_equipped_soul("千姬", "薙魂")
    for belief in (None, inference):
        elapsed, terminals = [], []
        for seed in (10, 11, 12):
            start = perf_counter()
            report = evaluate_actions(battle, belief, total_rollouts=64, max_turns=40, seed=seed)
            elapsed.append(1000 * (perf_counter()-start))
            terminals.append(sum(a.terminal_rollouts for a in report.options))
        print(report.mode, "6v6,", len(report.options), "root actions, 64 total rollouts, depth 40,",
              "ms =", [round(t, 1) for t in elapsed], "mean_ms =", round(fmean(elapsed), 1),
              "finished =", terminals)


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        benchmark()
    else:
        unittest.main()

