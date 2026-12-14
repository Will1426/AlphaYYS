"""Synthetic fixtures for the two decision regressions. No video, model or desktop access."""
from dataclasses import replace
from random import Random
import unittest
from unittest.mock import patch

from action_evaluator import (ActionEstimate, EvaluationReport, _policy, evaluate_actions,
                              legal_actions, policy_candidates)
from coach_state import battle_choices, target_label
from coach_forecast import _command
from combat_sim import Battle
from duel_ranks import RANK_PROFILES
from match_loadouts import Panel, combatant
from policy_weights import DEFAULT_WEIGHTS, PolicyWeights
from shikigami_registry import registry
from target_observer import History, project
from test_combat_mechanics import PANEL, fighter


def duel(names):
    p = Panel(25000, 5000, 700, 180, 1., 1.5)
    roster = tuple(combatant(n, p, side, f"{prefix}{i}")
                   for side, prefix in (("ally", "A"), ("enemy", "E"))
                   for i, n in enumerate(names))
    rank = "duel_2400"
    b = Battle(roster, rng=Random(137), rank=rank, rank_profiles={rank: RANK_PROFILES[rank]})
    b.observe_input_phase("A0", {"A1": dict(hp=.10), "A2": dict(hp=.45)}, {"ally": 6})
    return b, roster


class FragranceTests(unittest.TestCase):
    def board(self, crit=1., level="max", primary=.50, second=.10):
        actor = registry.build_unit("灼华桃花妖", key="H", side="ally", skill_level=level,
                                    **{**PANEL, "crit": crit})
        units = [actor, fighter("P", "ally", hp=2000), fighter("S", "ally", hp=4000),
                 fighter("T", "ally", hp=1200), fighter("D", "ally"),
                 replace(fighter("U", "ally"), unit_kind="summon"), fighter("E", "enemy")]
        b = Battle(units, rng=Random(11))
        b.observe_input_phase("H", {"P": dict(hp=primary), "S": dict(hp=second),
                                    "T": dict(hp=.20), "D": dict(dead=True),
                                    "U": dict(hp=.01), "E": dict(hp=.01)}, {"ally": 6})
        return b

    def test_critical_heals_one_more_by_ratio_and_only_marks_primary(self):
        b = self.board()
        # S has 400 HP at 10%, T has 240 HP at 20%. Dead/summoned/hostile units cannot win.
        t = b.act("携芳意", "P")
        self.assertEqual([(r.target, r.healed) for r in t.support], [("P", 225), ("S", 225)])
        self.assertEqual(t.affected_targets, ("P", "S"))
        self.assertEqual([b.hp_of(k) for k in ("P", "S", "T", "D", "U", "E")],
                         [1225, 625, 240, 0, 10, 10])
        self.assertIn("新蕊", b._field.states["P"])
        self.assertNotIn("新蕊", b._field.states["S"])
        self.assertEqual(t.orbs_after_cost, 4)

    def test_no_bonus_for_noncritical_or_base_level(self):
        for level, crit, amount in (("max", 0., 150), (1, 1., 225)):
            with self.subTest(level=level):
                b = self.board(crit, level)
                t = b.act("携芳意", "P")
                self.assertEqual([(r.target, r.healed) for r in t.support], [("P", amount)])
                self.assertEqual(b.hp_of("S"), 400)

    def test_primary_cap_does_not_cap_bonus_and_black_hp_is_settled(self):
        b = self.board(primary=.99)
        b._field.black_hp["S"] = 75
        t = b.act("携芳意", "P")
        self.assertEqual([r.healed for r in t.support], [20, 150])
        self.assertEqual(b.hp_of("S"), 550)

    def test_second_recipient_is_selected_after_first_heal_without_recursion(self):
        b = self.board(primary=.05)
        t = b.act("携芳意", "P")
        self.assertEqual([r.target for r in t.support], ["P", "S"])
        # The text does not say "another". Even a repeated target receives at most two heals.
        b = self.board(primary=.01, second=.18)
        t = b.act("携芳意", "P")
        self.assertEqual([r.target for r in t.support], ["P", "P"])
        self.assertEqual(t.affected_targets, ("P",))

    def test_original_32_seed_regression_at_rank(self):
        b, _ = duel(("灼华桃花妖", "神启荒", "封阳君", "因幡辉夜姬", "神无月", "神乐"))
        for seed in range(32):
            with self.subTest(seed=seed):
                trial = b.clone(seed=seed)
                t = trial.act("携芳意", "A2")
                self.assertEqual([r.target for r in t.support], ["A2", "A1"])
                for k in ("A1", "A2"):
                    # 25,000 × 2.42 × 15% × crit 1.5 before the first referee turn.
                    self.assertAlmostEqual(trial.hp_of(k) - b.hp_of(k), 13612.5)


class DreamTests(unittest.TestCase):
    def setUp(self):
        self.b, self.roster = duel(("神无月", "神启荒", "封阳君", "因幡辉夜姬", "鬼王酒吞童子", "神乐"))
        self.options = legal_actions(self.b)

    def test_linear_and_projected_candidates_survive_order_reversal(self):
        for options in (self.options, self.options[::-1]):
            best = policy_candidates(self.b, options, DEFAULT_WEIGHTS)
            self.assertEqual([o.target_key for o in best], [f"A{i}" for i in range(6)])
            d = project(self.b, self.roster, History(), options, DEFAULT_WEIGHTS)
            self.assertIsNone(d.baseline)
            self.assertEqual(d.tied_targets, tuple(range(6)))

    def test_simulation_choice_is_seeded_and_does_not_advance_combat_rng(self):
        selected = set()
        for seed in range(24):
            b = self.b.clone(seed=seed)
            state = b._rng.getstate()
            o = _policy(b, self.options, DEFAULT_WEIGHTS)
            self.assertEqual(o, _policy(b, self.options[::-1], DEFAULT_WEIGHTS))
            self.assertEqual(state, b._rng.getstate())
            selected.add(o.target_key)
        self.assertGreater(len(selected), 1)

    def test_no_speculative_target_when_the_linear_policy_is_tied(self):
        self.assertIsNone(_command(self.b, self.options, DEFAULT_WEIGHTS))
        move = next(o for o in self.options if o.skill_name == "美梦赐予")
        self.assertEqual(_command(self.b, [move], DEFAULT_WEIGHTS), ("美梦赐予", move.target_key))

    def test_live_equality_does_not_name_one_target_or_confirm_forecast(self):
        weights = PolicyWeights.from_mapping({**DEFAULT_WEIGHTS.mapping(), "orb_gain": 0.})
        def equal(world, action, *args, **kwargs):
            return float(action.skill_name == "美梦赐予"), (0., 0., None), "terminal"
        with patch("action_evaluator._rollout", side_effect=equal):
            report = evaluate_actions(self.b, weights=weights, total_rollouts=256, max_turns=4,
                                      live_targets={"A4"}, forecast_moves={("美梦赐予", "A4")})
        self.assertFalse(report.forecast_confirmed)
        self.assertEqual(len(report.options), 6)
        self.assertIsNone(report.recommendation)
        self.assertEqual(report.tied_targets, tuple(f"A{i}" for i in range(6)))
        choices = battle_choices(report, {}, {"美梦赐予": "3"})
        self.assertEqual(len(choices), 1)
        self.assertIsNone(choices[0]["target_key"])
        self.assertEqual(choices[0]["tied_targets"], report.tied_targets)
        self.assertEqual(tuple(c["target_key"] for c in choices[0]["tied_candidates"]), report.tied_targets)
        self.assertEqual(choices[0]["target_status"], "uncertain")
        self.assertIn("并列", target_label(choices[0], {}))

    def test_partial_tie_and_equal_display_percent_are_distinct(self):
        def option(key, value):
            return ActionEstimate("美梦赐予", key, "ally", value, 0., 12, value-.61, 0., 0., None, 0, 12, 0)
        rows = (option("A3", .61), option("A1", .61), option("A2", .6099))
        report = EvaluationReport("A0", "ally", "belief", rows, 36, 4)
        self.assertEqual(report.tied_targets, ("A1", "A3"))
        group, other = battle_choices(report, {}, {})
        self.assertEqual((group["target_key"], other["target_key"]), (None, "A2"))
        for runner in (rows[2], replace(rows[1], tactical_value=-1.)):
            distinct = replace(report, options=(rows[0], runner))
            self.assertEqual(distinct.tied_targets, ())
            self.assertEqual(distinct.recommendation.target_key, "A3")
            self.assertEqual(battle_choices(distinct, {}, {})[0]["target_key"], "A3")


if __name__ == "__main__":
    unittest.main()
