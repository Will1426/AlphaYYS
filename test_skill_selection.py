"""Deterministic selection and red-HP checks. No recordings or learned weights."""
from collections import defaultdict
from random import Random
import unittest
from unittest.mock import patch

import action_evaluator as ae
from combat_effects import Status
from combat_sim import Battle
from policy_weights import DEFAULT_WEIGHTS
from shikigami_registry import registry
from test_combat_mechanics import PANEL, fighter


def dragon_board(n=1, *, level="max", hp=1., black=0.):
    actor = registry.build_unit("龙珏", key="D", side="ally", skill_level=level, **PANEL)
    b = Battle([actor, fighter("A", "ally"), *(fighter(f"E{i}", "enemy") for i in range(n))],
               rng=Random(13))
    b.observe_input_phase("D", {"D": {"hp": hp}}, {"ally": 6})
    if black:
        b._field.black_hp["D"] = black
    return b


class DragonBreathTests(unittest.TestCase):
    def features(self, b):
        option = next(o for o in ae.legal_actions(b) if o.skill_name == "龙息之力")
        return ae.extract_features(b, "D", option)

    def test_red_hp_matches_real_cast_including_overflow_and_black_above_half(self):
        for hp, black, expected in ((.6, 200, .5), (.9, 350, .45), (.8, 650, .65),
                                    (1., 230, .23), (1., 0, 0)):
            with self.subTest(hp=hp, black=black):
                b = dragon_board(hp=hp, black=black)
                red = b.hp_of("D") - black
                result = self.features(b)
                self.assertAlmostEqual(result.get("heal_effective", 0.), expected)
                policy = ae._TurnPolicy(b, b._units["D"])
                if expected:
                    self.assertAlmostEqual(result["gauge_pull"], policy.tempo("D", .5, push=False))
                else:
                    self.assertGreater(result["gauge_pull"], 0.)
                b.act("龙息之力", "D")
                self.assertAlmostEqual(b.hp_of("D") - red, expected * b.max_hp_of("D"))
                self.assertNotIn("D", b._field.black_hp)
                self.assertAlmostEqual(float(b.gauge_of("D")), .5)

    def test_base_clears_black_without_max_level_restoration_or_pull(self):
        b = dragon_board(level=1, hp=.6, black=150)
        b._field.put_status("A", Status("可驱散", "debuff", 2), 1.)
        self.assertEqual(self.features(b), {"heal_effective": .15, "dispel_value": 1})
        b.act("龙息之力", "D")
        self.assertEqual(b.hp_of("D"), 600.)
        self.assertNotIn("D", b._field.black_hp)
        self.assertNotIn("可驱散", b._field.states["A"])
        self.assertEqual(float(b.gauge_of("D")), 0.)

    def test_restore_precedes_dispel_and_preview_does_not_mutate_or_draw(self):
        b = dragon_board(hp=.45, black=30)
        f = b._field
        for key, effect in (("D", Status("撕裂", "debuff", 2)),
                            ("D", Status("印", "debuff", 2, mark=True)),
                            ("A", Status("固有", "debuff", 2, dispellable=False)),
                            ("A", Status("增益", "buff", 2)),
                            ("E0", Status("敌方", "debuff", 2))):
            f.put_status(key, effect, 1.)
        rng = b._rng.getstate()
        result = self.features(b)
        self.assertEqual(result["dispel_value"], 1)
        self.assertAlmostEqual(result["heal_effective"], .05)
        self.assertEqual(b._rng.getstate(), rng)
        self.assertIn("撕裂", f.states["D"])
        self.assertEqual((b.hp_of("D"), f.black_hp["D"]), (450, 30))
        b.act("龙息之力", "D")
        self.assertEqual(b.hp_of("D"), 470)
        self.assertNotIn("撕裂", f.states["D"])

    def test_shared_dispel_cap_and_lock_probability_before_pull(self):
        b = dragon_board()
        f = b._field
        f.put_status("D", Status("锁", "debuff", 2, gauge_locked=True), 1.)
        for name in ("甲", "乙"):
            f.put_status("A", Status(name, "debuff", 2), 1.)
        baseline = self.features(dragon_board(hp=.5))["gauge_pull"]
        result = self.features(b)
        self.assertEqual(result["dispel_value"], 2)
        # Only missing D twice leaves the lock. A is still eligible after its first dispel.
        self.assertAlmostEqual(result["gauge_pull"], baseline * .75)
        f.put_status("D", Status("不可解", "debuff", 2, gauge_locked=True, dispellable=False), 1.)
        self.assertNotIn("gauge_pull", self.features(b))

    def test_pull_reduction_and_frozen_gauge(self):
        b = dragon_board()
        base = self.features(b)["gauge_pull"]
        for name in ("牵缠", "红蚀"):
            b._field.put_status("D", Status(name, "debuff", 2, dispellable=False), 1.)
        self.assertAlmostEqual(self.features(b)["gauge_pull"], base * .4 * .5)
        b._teams.held_gauges["D"] = b._gauges["D"]
        self.assertNotIn("gauge_pull", self.features(b))

    def test_empty_self_pull_is_worth_less_than_acting_now(self):
        b = dragon_board()
        options = [o for o in ae.legal_actions(b) if o.skill_name != "飞龙行道"]
        self.assertGreater(self.features(b)["gauge_pull"], 0.)
        self.assertEqual(ae._policy(b, options, DEFAULT_WEIGHTS).skill_name, "龙叱")
        hurt = dragon_board(hp=.2)
        self.assertEqual(ae._policy(hurt, options, DEFAULT_WEIGHTS).skill_name, "龙息之力")


class MatchedSkillTests(unittest.TestCase):
    def simulate(self, n, score, budget, **kwargs):
        draws = defaultdict(list)
        tactical = {"龙叱": .237, "龙息之力": 0., "飞龙行道": 7.5}

        def rollout(world, option, *args, **flags):
            key = option.skill_name, option.target_key
            index = len(draws[key])
            draws[key].append(world._rng.random())
            return score(*key, index), (0., 0., None), "depth"

        with patch.object(ae._TurnPolicy, "score", side_effect=lambda o: tactical[o.skill_name]), \
             patch.object(ae, "_rollout", side_effect=rollout):
            result = ae.evaluate_actions(dragon_board(n), weights=DEFAULT_WEIGHTS, total_rollouts=budget,
                                         live_targets=set(), seed=41, max_turns=16, **kwargs)
        self.assertLessEqual(sum(map(len, draws.values())), budget)
        return result, draws

    def test_first_complete_comparison_preserves_pilot_observations(self):
        def score(skill, target, i):
            if skill == "龙息之力":
                return float(i < 2)
            return .55

        clock = iter((False, False, True))
        report, _ = self.simulate(1, score, 18, selection_stop=lambda: next(clock))
        self.assertEqual(report.recommendation.skill_name, "龙息之力")
        self.assertEqual(report.total_rollouts, 18)

    def test_higher_mean_wins_despite_noisy_paired_difference(self):
        # Two pilot draws, then nine fresh draws. Means .886 vs .812.
        # The old confidence gate admitted both and then chose .237 over 0.
        def score(skill, target, i):
            if skill == "龙息之力":
                return .294 if i == 2 else .96
            return .812 if skill == "龙叱" else .3
        report, _ = self.simulate(1, score, 33)
        self.assertEqual(report.recommendation.skill_name, "龙息之力")
        self.assertEqual(report.recommendation.tactical_value, 0.)

    def test_exact_tie_only_and_no_recheck_budget(self):
        for gap, winner in ((0., "龙叱"), (1.e-8, "龙息之力")):
            def score(skill, target, i):
                return {"龙息之力": .8 + gap, "龙叱": .8, "飞龙行道": .2}[skill]
            for budget in (3, 60):
                with self.subTest(gap=gap, budget=budget):
                    report, _ = self.simulate(1, score, budget)
                    self.assertEqual(report.recommendation.skill_name, winner)
                    self.assertEqual(report.total_rollouts, budget)

    @staticmethod
    def runner_up(skill, target, i):
        if skill == "龙息之力":
            return .78
        if skill == "飞龙行道":
            return .30
        return ((.85, .80, .65, .20) if i < 2 else (.45, .95, .35, .20))[int(target[1:])]

    def test_runner_up_can_win_and_target_scores_reuse_the_same_hidden_draws(self):
        worlds = defaultdict(list)

        def sample(root, belief, rng, *, seed):
            worlds[seed].append(rng.getrandbits(64))
            return root.clone(seed=seed)

        with patch.object(ae, "sample_battle", side_effect=sample):
            report, draws = self.simulate(4, self.runner_up, 80, inference=object())
        self.assertEqual((report.recommendation.skill_name, report.recommendation.target_key), ("龙叱", "E1"))
        self.assertEqual(len(report.options), 4)
        self.assertEqual(report.total_rollouts, sum(map(len, draws.values())))
        self.assertTrue(any(len(x) == 2 for x in worlds.values()))
        self.assertTrue(all(len(set(x)) == 1 for x in worlds.values()))
        self.assertGreater(len(draws["龙息之力", "D"]), 2)
        # A shortlist can have extra draws. Only the common prefix may
        # contribute to displayed scores when the budget runs out.
        shared = set.intersection(*(set(draws["龙叱", o.target_key]) for o in report.options))
        self.assertGreater(len(shared), 2)
        for o in report.options:
            self.assertEqual(o.rollouts, len(shared))
            self.assertEqual(draws["龙叱", o.target_key][:o.rollouts], draws["龙叱", "E1"][:o.rollouts])
        self.assertAlmostEqual(report.recommendation.win_rate,
                               (.8 * 2 + .95 * (report.recommendation.rollouts - 2)) / report.recommendation.rollouts)

    def test_extended_budget_rechecks_third_target_before_selecting_skill(self):
        def score(skill, target, i):
            if skill == "龙叱" and i >= 3:
                return .98 if target == "E2" else .4
            return self.runner_up(skill, target, min(i, 1))
        report, draws = self.simulate(4, score, 256)
        self.assertEqual((report.recommendation.skill_name, report.recommendation.target_key), ("龙叱", "E2"))
        self.assertGreater(len(draws["龙息之力", "D"]), 3)
        self.assertEqual(report.total_rollouts, sum(map(len, draws.values())))

    def test_stop_mid_comparison_discards_every_partial_result(self):
        interrupted = False

        def score(skill, target, i):
            nonlocal interrupted
            if i == 2:
                interrupted = True
                return 0.
            return self.runner_up(skill, target, i)
        report, _ = self.simulate(4, score, 80, stop=lambda: interrupted)
        self.assertTrue(interrupted)
        self.assertEqual(report.total_rollouts, 2 * 9)
        self.assertEqual((report.recommendation.skill_name, report.recommendation.target_key), ("龙叱", "E0"))
        self.assertEqual({o.rollouts for o in report.options}, {2})

    def test_incomplete_backfill_is_never_included_in_target_scores(self):
        interrupted = False

        def score(skill, target, i):
            nonlocal interrupted
            if (skill, target, i) == ("龙叱", "E2", 2):
                interrupted = True
            return self.runner_up(skill, target, i)
        report, draws = self.simulate(4, score, 80, stop=lambda: interrupted)
        self.assertTrue(interrupted)
        self.assertEqual({o.rollouts for o in report.options}, {2})
        self.assertEqual(report.total_rollouts, sum(map(len, draws.values())) - 1)
        self.assertAlmostEqual(report.options[0].win_rate, .85)

    def test_selection_deadline_keeps_all_skills_on_one_common_pilot(self):
        report, draws = self.simulate(4, self.runner_up, 80, selection_stop=lambda: True)
        self.assertEqual(report.recommendation.skill_name, "龙叱")
        self.assertEqual(len(draws["龙息之力", "D"]), 1)
        self.assertEqual(len(draws["飞龙行道", "E2"]), 1)
        self.assertEqual(len({o.rollouts for o in report.options}), 1)


if __name__ == "__main__":
    unittest.main()
