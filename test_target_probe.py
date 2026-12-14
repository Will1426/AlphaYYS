"""Contract tests for the independent offline probe. No GUI, recordings or CUDA needed."""
from random import Random
from types import SimpleNamespace
import unittest
import numpy as np

from action_evaluator import _rollout, legal_actions
from combat_sim import Battle
from duel_ranks import RANK_PROFILES
from match_loadouts import combatant, Panel
from match_sim import DEFAULT_SPECIES
from policy_weights import DEFAULT_WEIGHTS
from target_numpy import clusters, evaluate_picks, paired_summary
from target_observer import Decision, FIELDS, History, project, visible_roster
from target_probe import rollout_score


def example(hidden=False, hp=.6, history=None, skill="伞击"):
    names = DEFAULT_SPECIES + ("神乐",)
    p = Panel(25000, 5800, 700, 190, .5, 1.6)
    other = Panel(42000, 7300, 1000, 280, .9, 2.1) if hidden else p
    ours = tuple(combatant(n, p, "ally", "A"+str(i)) for i, n in enumerate(names))
    theirs = tuple(combatant(n, other, "enemy", "E"+str(i),
                              "招财猫" if hidden and i < 5 else None) for i, n in enumerate(names))
    rank = "duel_2400"
    b = Battle(ours+theirs, rng=Random(99), rank=rank, rank_profiles={rank: RANK_PROFILES[rank]})
    rows = {u.key: dict(hp=hp if u.key == "E0" else .6, gauge=.22) for u in ours+theirs}
    b.observe_input_phase("A5", rows, {"ally": 4, "enemy": 1 if hidden else 6})
    roster = visible_roster(SimpleNamespace(public_panel=lambda n: p), ours, theirs)
    choices = tuple(o for o in legal_actions(b) if o.skill_name == skill)
    return b, project(b, roster, history or History(), choices, DEFAULT_WEIGHTS)


class TestTargetObservation(unittest.TestCase):
    def test_hidden_panels_soul_orbs_have_no_input_path(self):
        b, d = example()
        other, e = example(hidden=True)
        self.assertNotEqual(b._units["E0"].speed, other._units["E0"].speed)
        self.assertNotEqual(b.orbs_for("enemy"), other.orbs_for("enemy"))
        self.assertNotEqual(b.hp_of("E0"), other.hp_of("E0"))
        self.assertNotEqual(b._units["E0"].soul, other._units["E0"].soul)
        self.assertEqual(d.baseline, e.baseline)
        for key in d.inputs:
            np.testing.assert_array_equal(d.inputs[key], e.inputs[key], err_msg=key)
        _, hurt = example(hp=.15)
        self.assertNotEqual(d.inputs["seats"][7, 6], hurt.inputs["seats"][7, 6])

    def test_history_and_legal_masks(self):
        battle, attack = example()
        h = History()
        self.assertIsInstance(attack, Decision)
        self.assertEqual(set(attack.options), set(range(7, 13)))
        h.append(battle._units["A5"], attack.options[7])
        _, gust = example(skill="通灵·疾风", history=h)
        self.assertEqual(set(gust.options), set(range(5)))
        self.assertEqual(gust.inputs["tags"][5][2], "伞击")
        a = FIELDS.index("was_target")
        self.assertEqual(attack.inputs["seats"][7, a], 0)
        self.assertEqual(gust.inputs["seats"][7, a], 1)
        self.assertFalse(gust.inputs["valid"][5])
        self.assertTrue((gust.inputs["seats"][[6, 13]] == 0).all())

    def test_teacher_equals_original_score_and_no_root_mutation(self):
        b, d = example()
        root = b.hp_of("E0")
        for action in d.options.values():
            q, end = rollout_score(b.clone(seed=6), action, 4, DEFAULT_WEIGHTS)
            expected, _, stop = _rollout(b.clone(seed=6), action, "ally", 4, DEFAULT_WEIGHTS)
            self.assertAlmostEqual(q, expected)
            self.assertEqual(end, stop)
        self.assertEqual(b.hp_of("E0"), root)
        self.assertEqual(b.next_actor, "A5")


class TestScoring(unittest.TestCase):
    def test_flat_and_illegal(self):
        d = dict(q=np.array([[.5, .5, 99], [.3, .6, 99]]),
                 valid=np.array([[True, True, False]]*2), base=np.array([0, 0]), raw=np.array([0, 1]),
                 scope=np.array(["enemy", "enemy"]), skill=np.array(["a","a"]),
                 seats=np.zeros((2, 3, 7)), game=np.arange(2), team=np.array(["x","x"]))
        r = evaluate_picks(d, {"net": np.array([1, 1])})
        self.assertEqual(r["flat"], 1)
        self.assertEqual(r["informative"]["results"]["projected"]["top1"], 0)
        self.assertEqual(r["informative"]["results"]["random"]["top1"], .5)
        with self.assertRaises(ValueError):
            evaluate_picks(d, {"net": np.array([2, 1])})

    def test_censored_games_are_not_wins(self):
        def game(team, n, p):
            def play(y):
                return dict(terminal=y, score=y if y is not None else .95, stats={})
            return dict(team=team, outcomes={"net": play(n), "projected": play(p)})
        r = paired_summary([game("a", 1, 0), game("b", None, 1), {"dropped": "unmodeled"}])
        self.assertEqual(r["paired"], 2)
        self.assertEqual(r["branches"]["net"]["wins"], 1)
        self.assertEqual(r["versus"]["projected"]["resolved_pairs"], 1)
        self.assertEqual(r["versus"]["projected"]["censored_bounds"], [0., .5])
        self.assertIsNone(clusters([1., 2.], ["a", "a"])["ci95"])


if __name__ == "__main__":
    unittest.main()
