"""Hand-worked combat fixtures and catalog-backed direct-hit projections."""

from contextlib import closing
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from random import Random
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from functools import partial
from combat_catalog import load_direct_skill as read_direct_skill
from test_public_catalog import catalog_path

DEFAULT_DB = catalog_path()
load_direct_skill = partial(read_direct_skill, db_path=DEFAULT_DB)
from combat_sim import (Battle, DuelModifiers, MultiHit, OrbRules, SingleHit, Status,
                        SupportSkill, Unit, _TeamOrbs)
from combat_souls import SOUL_IDS


MASK = SingleHit("呱·鬼面", multiplier=1.00, cost=0)
PRESS = SingleHit("呱·怨魂重压", multiplier=1.05, cost=3)
TONGUE = SingleHit("海扁", multiplier=1.00, cost=0)
RULES = OrbRules()

# Deliberately unsorted. All panels are synthetic totals, both sides field the same two species.
OUR_FROG = Unit("我呱", "我方", hp=3000, attack=1000, defense=0, speed=180,
                crit=1, crit_damage=1.5, skills=(MASK, PRESS))
THEIR_TONGUE = Unit("敌舌", "敌方", hp=3000, attack=600, defense=300, speed=150,
                    crit=0, crit_damage=1.5, skills=(TONGUE,))
OUR_TONGUE = Unit("我舌", "我方", hp=2800, attack=900, defense=600, speed=130,
                  crit=0, crit_damage=1.5, skills=(TONGUE,))
THEIR_FROG = Unit("敌呱", "敌方", hp=2600, attack=450, defense=150, speed=120,
                  crit=0, crit_damage=1.5, skills=(MASK, PRESS))
LINEUP = (THEIR_FROG, OUR_TONGUE, THEIR_TONGUE, OUR_FROG)


class CombatSimTests(unittest.TestCase):
    def test_hand_calculated_first_cycle(self):
        battle = Battle(LINEUP, RULES)
        # Expected values were computed by hand in results/combat-sim/rules.md.
        cases = [
            ("我呱", PRESS, "敌舌", True, 787.5, 3000, 2212.5, (4, 1, 1), (1, 4), 180),
            ("敌舌", TONGUE, "我舌", False, 200, 2800, 2600, (4, 4, 4), (1, 4), 150),
            ("我舌", TONGUE, "敌呱", False, 600, 2600, 2000, (1, 1, 1), (1, 4), 130),
            ("敌呱", PRESS, "我呱", False, 472.5, 3000, 2527.5, (4, 1, 1), (1, 1), 120),
        ]
        for actor, skill, target, crit, damage, before, after, fire, balances, speed in cases:
            with self.subTest(actor=actor):
                self.assertEqual(battle.next_actor, actor)
                turn = battle.act(skill.name, target)
                self.assertTrue(turn.natural)
                self.assertEqual(turn.time, Fraction(1, speed))
                self.assertEqual((turn.actor, turn.skill, turn.target), (actor, skill.name, target))
                self.assertEqual(turn.critical, crit)
                self.assertAlmostEqual(turn.damage, damage)
                self.assertAlmostEqual(turn.hp_before, before)
                self.assertAlmostEqual(turn.hp_after, after)
                self.assertAlmostEqual(battle.hp_of(target), after)
                self.assertEqual((turn.orbs_before, turn.orbs_after_cost, turn.orbs_after), fire)
                self.assertEqual((battle.orbs_for("我方"), battle.orbs_for("敌方")), balances)
        self.assertEqual(battle.next_actor, "我呱")

    def test_examples_match_read_only_catalog(self):
        path = DEFAULT_DB
        sql = """
            SELECT d.scope, d.availability, d.resource, d.cost, s.orbs, s.effect
            FROM decision_skill AS d
            JOIN decision_unit AS u ON u.name = d.owner
            JOIN skill AS s ON s.character_id = u.id AND s.name = d.name
            WHERE d.owner = ? AND d.name = ?
        """
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            for owner, hit in (("阎魔呱", MASK), ("阎魔呱", PRESS), ("赤舌", TONGUE)):
                with self.subTest(owner=owner, skill=hit.name):
                    rows = db.execute(sql, (owner, hit.name)).fetchall()
                    self.assertEqual(len(rows), 1)
                    scope, availability, resource, cost, raw_cost, effect = rows[0]
                    self.assertEqual((scope, availability, resource), ("enemy", "base", None))
                    self.assertEqual((cost, raw_cost), (hit.cost, hit.cost))
                    ending = f"造成攻击{hit.multiplier * 100:g}%伤害。"
                    self.assertTrue(effect.endswith(ending), effect)

    def test_invalid_actions_preserve_turn_orbs_hp_and_rng(self):
        rng = Random(19)
        battle = Battle(LINEUP, OrbRules(initial=1), rng=rng)
        initial_rng = rng.getstate()
        for skill, target in ((PRESS, "敌舌"), (MASK, "我舌"), (MASK, "我呱"),
                              (MASK, "不存在"), (TONGUE, "敌舌")):
            with self.subTest(skill=skill.name, target=target):
                with self.assertRaises(ValueError):
                    battle.act(skill.name, target)
                self.assertEqual(battle.next_actor, "我呱")
                self.assertEqual([battle.hp_of(unit.key) for unit in LINEUP], [u.hp for u in LINEUP])
                self.assertEqual((battle.orbs_for("我方"), battle.orbs_for("敌方")), (1, 1))
                self.assertEqual(rng.getstate(), initial_rng)
        retry = battle.act(MASK.name, "敌舌")
        self.assertEqual((retry.orbs_before, retry.orbs_after_cost, retry.orbs_after), (1, 1, 1))
        self.assertEqual(retry.time, Fraction(1, 180))

    def test_fast_unit_laps_slow_unit(self):
        fast = replace(OUR_FROG, speed=250)
        slow = replace(THEIR_TONGUE, speed=100)
        battle = Battle((slow, fast))
        turns = [battle.act(MASK.name, slow.key), battle.act(MASK.name, slow.key),
                 battle.act(TONGUE.name, fast.key)]
        self.assertEqual([t.actor for t in turns], [fast.key, fast.key, slow.key])
        self.assertEqual([t.time for t in turns],
                         [Fraction("0.004"), Fraction("0.008"), Fraction("0.010")])

    def test_advance_reorders_preview_without_advancing_time(self):
        fast = replace(OUR_FROG, speed=250)
        slow = replace(THEIR_TONGUE, speed=100)
        battle = Battle((fast, slow))
        battle.act(MASK.name, slow.key)
        self.assertEqual(battle.next_actor, fast.key)
        # At t=.004 the slow unit has .4 gauge. Pulling .30 leaves .30 to run.
        battle.advance_gauge(slow.key, 0.30)
        self.assertEqual(battle.next_actor, slow.key)
        self.assertEqual(battle.act(TONGUE.name, fast.key).time, Fraction("0.007"))
        self.assertEqual(battle.act(MASK.name, slow.key).time, Fraction("0.008"))

    def test_delay_reorders_and_stops_at_the_start(self):
        fast, slow = OUR_FROG, THEIR_TONGUE
        battle = Battle((fast, slow))
        first = battle.act(MASK.name, slow.key)
        self.assertEqual(battle.next_actor, slow.key)
        battle.delay_gauge(slow.key, 1)
        self.assertEqual(battle.next_actor, fast.key)
        self.assertEqual(battle.act(MASK.name, slow.key).time, Fraction(2, 180))
        self.assertEqual(battle.act(TONGUE.name, fast.key).time, first.time + Fraction(1, 150))

    def test_sole_overfull_unit_is_ready_immediately_then_resets(self):
        battle = Battle((OUR_FROG, THEIR_TONGUE))
        first = battle.act(MASK.name, THEIR_TONGUE.key)
        # 5/6 + .30 - .10 still exceeds one, without any other unit ready.
        battle.advance_gauge(THEIR_TONGUE.key, 0.30)
        battle.delay_gauge(THEIR_TONGUE.key, 0.10)
        turn = battle.act(TONGUE.name, OUR_FROG.key)
        self.assertEqual(turn.time, first.time)
        self.assertEqual(battle.next_actor, OUR_FROG.key)

    def test_gauge_hooks_reject_invalid_input_without_moving_units(self):
        battle = Battle(LINEUP)
        for shift in (battle.advance_gauge, battle.delay_gauge):
            for q in (-0.1, float("nan"), float("inf"), -float("inf"), True, "0.3"):
                with self.subTest(shift=shift.__name__, q=q), self.assertRaises(ValueError):
                    shift(THEIR_FROG.key, q)
            for key in ("不存在", None, []):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    shift(key, 0.30)
            shift(THEIR_FROG.key, 0)
        self.assertEqual(battle.next_actor, OUR_FROG.key)
        self.assertEqual(battle.act(MASK.name, THEIR_TONGUE.key).time, Fraction(1, 180))

    def test_each_side_has_its_own_five_steps_payout_ladder_and_cap(self):
        ally, enemy = replace(OUR_FROG, attack=0), replace(THEIR_TONGUE, attack=0)
        battle = Battle((ally, enemy))
        allied_steps = enemy_steps = 0
        payouts = {5: 3, 10: 4, 15: 5, 20: 5, 25: 5}
        spend_on = {1, 6, 11, 16, 17, 21}   # Leave room to collect each full payout.
        while allied_steps < 25:
            if battle.next_actor == ally.key:
                allied_steps += 1
                enemy_before = battle.orbs_for(enemy.side)
                skill = PRESS if allied_steps in spend_on else MASK
                turn = battle.act(skill.name, enemy.key)
                self.assertEqual(turn.orbs_after - turn.orbs_after_cost, payouts.get(allied_steps, 0))
                self.assertEqual(battle.orbs_for(enemy.side), enemy_before)
            else:
                enemy_steps += 1
                ally_before = battle.orbs_for(ally.side)
                turn = battle.act(TONGUE.name, ally.key)
                # This side spends nothing: 4 -> 7 -> 8, all later income overflows.
                expected_balance = (4, 7, 8)[min(enemy_steps // 5, 2)]
                self.assertEqual(turn.orbs_after, expected_balance)
                self.assertEqual(battle.orbs_for(ally.side), ally_before)
            self.assertTrue(turn.natural)
            self.assertLessEqual(turn.orbs_after, 8)
        self.assertGreaterEqual(enemy_steps, 15)
        self.assertEqual((battle.orbs_for(ally.side), battle.orbs_for(enemy.side)), (8, 8))

    def test_allies_share_the_same_five_steps(self):
        first = replace(OUR_FROG, speed=250, attack=0)
        second = replace(OUR_TONGUE, speed=150, attack=0)
        enemy = replace(THEIR_TONGUE, speed=20)
        battle = Battle((first, second, enemy))
        cases = ((first, MASK, 4), (second, TONGUE, 4), (first, MASK, 4),
                 (first, MASK, 4), (second, TONGUE, 7))
        for actor, skill, expected_balance in cases:
            self.assertEqual(battle.next_actor, actor.key)
            turn = battle.act(skill.name, enemy.key)
            self.assertEqual(turn.orbs_after, expected_balance)
            self.assertEqual(battle.orbs_for(enemy.side), 4)

    def test_full_pool_still_advances_to_the_next_payout(self):
        ally = replace(OUR_FROG, speed=250, attack=0)
        enemy = replace(THEIR_TONGUE, speed=20)
        battle = Battle((ally, enemy), OrbRules(initial=8))
        for _ in range(5):
            self.assertEqual(battle.act(MASK.name, enemy.key).orbs_after, 8)
        # First payout overflowed. Spend six and the second payout still grants four.
        for skill in (PRESS, PRESS, MASK, MASK):
            battle.act(skill.name, enemy.key)
        tenth = battle.act(MASK.name, enemy.key)
        self.assertEqual((tenth.orbs_before, tenth.orbs_after), (2, 6))

    def test_fifth_turn_cannot_spend_its_pending_three_orbs(self):
        ally = replace(OUR_FROG, speed=250, attack=0)
        enemy = replace(THEIR_TONGUE, speed=20)
        rng = Random(19)
        battle = Battle((ally, enemy), OrbRules(initial=2), rng=rng)
        for _ in range(4):
            self.assertEqual(battle.act(MASK.name, enemy.key).orbs_after, 2)
        before_roll = rng.getstate()
        with self.assertRaisesRegex(ValueError, "Insufficient orbs"):
            battle.act(PRESS.name, enemy.key)
        self.assertEqual(battle.orbs_for(ally.side), 2)
        self.assertEqual(battle.next_actor, ally.key)
        self.assertEqual(rng.getstate(), before_roll)
        fifth = battle.act(MASK.name, enemy.key)
        self.assertEqual(fifth.time, Fraction(5, 250))
        self.assertEqual((fifth.orbs_before, fifth.orbs_after_cost, fifth.orbs_after), (2, 2, 5))
        sixth = battle.act(PRESS.name, enemy.key)
        self.assertEqual((sixth.orbs_before, sixth.orbs_after_cost, sixth.orbs_after), (5, 2, 2))
        self.assertEqual(battle.orbs_for(enemy.side), 2)

    def test_non_natural_turn_does_not_advance_or_cash_out_the_orb_gauge(self):
        # Resource boundary in isolation; a separate test exercises grants via Battle.
        pool = _TeamOrbs(balance=2, cap=8, progress=4)
        pool.start_turn(natural=False)
        pool.end_turn(natural=False)
        self.assertEqual((pool.progress, pool.balance), (4, 2))
        pool.start_turn(natural=True)
        self.assertEqual((pool.progress, pool.balance), (5, 2))
        pool.end_turn(natural=False)
        self.assertEqual((pool.progress, pool.balance), (5, 2))
        pool.end_turn(natural=True)
        self.assertEqual((pool.progress, pool.balance), (0, 5))

    def test_defeated_units_and_battle_end(self):
        battle = Battle((OUR_FROG, OUR_TONGUE, replace(THEIR_TONGUE, hp=10),
                         replace(THEIR_FROG, hp=10)), RULES)
        hit = battle.act(PRESS.name, "敌舌")
        self.assertEqual((hit.damage, hit.hp_before, hit.hp_after), (787.5, 10, 0))
        self.assertEqual(battle.next_actor, "我舌")
        for shift in (battle.advance_gauge, battle.delay_gauge):
            with self.assertRaises(ValueError):
                shift("敌舌", 0.30)
        with self.assertRaises(ValueError):
            battle.act(TONGUE.name, "敌舌")
        battle.act(TONGUE.name, "敌呱")
        self.assertIsNone(battle.next_actor)
        with self.assertRaises(ValueError):
            battle.act(MASK.name, "敌舌")

    def test_ties_follow_fixture_input_order(self):
        a = replace(OUR_FROG, speed=150)
        b = replace(THEIR_TONGUE, speed=150)
        self.assertEqual(Battle((a, b), RULES).next_actor, a.key)
        self.assertEqual(Battle((b, a), RULES).next_actor, b.key)

    def test_critical_probability_threshold_and_total_multiplier(self):
        a = replace(OUR_FROG, crit=0.25, crit_damage=2)
        for roll, expected_crit, expected_damage in ((0.249, True, 1000), (0.25, False, 500)):
            with self.subTest(roll=roll):
                rng = Mock(spec=Random)
                rng.random.return_value = roll
                battle = Battle((a, THEIR_TONGUE), RULES, rng=rng)
                turn = battle.act(MASK.name, THEIR_TONGUE.key)
                self.assertEqual((turn.critical, turn.damage), (expected_crit, expected_damage))

    def test_invalid_panels_and_rules(self):
        for fields in ({"defense": -1}, {"speed": 0}, {"attack": float("nan")}, {"crit": 25}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(OUR_FROG, **fields)
        for config in ((4, 3), (-1, 8), (3.5, 8), (True, 8), (4, 9)):
            with self.subTest(config=config), self.assertRaises(ValueError):
                OrbRules(*config)
        with self.assertRaises(ValueError):
            SingleHit("无效", 1, -1)
        with self.assertRaises(ValueError):
            Battle((OUR_FROG, replace(THEIR_FROG, key=OUR_FROG.key)), RULES)


class MultiHitTests(unittest.TestCase):
    def fox_skill(self, level=1):
        reading = load_direct_skill("三尾狐", "红颜怒发", level)
        self.assertIsNotNone(reading.skill, reading.reason)
        return reading.skill

    def test_fox_levels_use_catalog_overrides_and_keep_omissions_empty(self):
        expected = (0.88, 0.97, 0.97, 1.06, 1.06, 1.06)
        new_ratios = (0.88, 0.97, None, 1.06, None, None)
        for level, ratio in enumerate(expected, 1):
            with self.subTest(level=level):
                reading = load_direct_skill("三尾狐", "红颜怒发", level)
                self.assertIsNotNone(reading.skill, reading.reason)
                self.assertEqual(reading.skill.multipliers, (ratio,) * 3)
                self.assertEqual(reading.skill.cost, 3)
                self.assertEqual([change.multiplier for change in reading.changes],
                                 list(new_ratios[:level]))
                self.assertTrue(reading.catalog_sha)
                self.assertEqual(reading.source, "https://yys.huijiwiki.com/wiki/Data:Character/202.json")
        skips = {c.level: c.omitted_reason for c in reading.changes if c.multiplier is None}
        self.assertEqual(set(skips), {3, 5, 6})
        self.assertIn("间接伤害", skips[3])
        self.assertIn("间接伤害", skips[5])
        self.assertIn("持续时间", skips[6])

    def test_fox_no_crit_per_hit_and_total_at_all_levels(self):
        for level, amount in enumerate((440, 485, 485, 530, 530, 530), 1):
            with self.subTest(level=level):
                skill = self.fox_skill(level)
                fox = replace(OUR_FROG, key="三尾狐", crit=0, skills=(skill,))
                battle = Battle((fox, THEIR_TONGUE))
                turn = battle.act(skill.name, THEIR_TONGUE.key)
                self.assertEqual([h.multiplier for h in turn.hits], list(skill.multipliers))
                self.assertEqual([h.critical for h in turn.hits], [False] * 3)
                self.assertEqual([h.damage for h in turn.hits], [amount] * 3)
                self.assertEqual([h.hp_after for h in turn.hits],
                                 [3000 - amount, 3000 - 2 * amount, 3000 - 3 * amount])
                self.assertEqual(turn.damage, 3 * amount)
                self.assertEqual(battle.hp_of(THEIR_TONGUE.key), 3000 - turn.damage)
                self.assertIsNone(turn.critical)
                self.assertEqual((turn.orbs_before, turn.orbs_after_cost, turn.orbs_after), (4, 1, 1))

    def test_each_hit_rolls_against_crit_in_order(self):
        skill = self.fox_skill()
        fox = replace(OUR_FROG, key="三尾狐", crit=0.5, skills=(skill,))
        histogram = [0, 0, 0, 0]
        for flags in product((False, True), repeat=3):
            with self.subTest(flags=flags):
                rng = Mock(spec=Random)
                rng.random.side_effect = [0.49 if flag else 0.50 for flag in flags]
                turn = Battle((fox, THEIR_TONGUE), rng=rng).act(skill.name, THEIR_TONGUE.key)
                self.assertEqual(rng.random.call_count, 3)
                self.assertEqual(tuple(hit.critical for hit in turn.hits), flags)
                self.assertEqual([h.damage for h in turn.hits], [660 if flag else 440 for flag in flags])
                self.assertEqual(turn.damage, 1320 + 220 * sum(flags))
                histogram[sum(h.critical for h in turn.hits)] += 1
        self.assertEqual(histogram, [1, 3, 3, 1])

    def test_seeded_crit_counts_against_independent_bernoulli_reference(self):
        # A check on the simulator's declared sampling model, not a live-game test.
        seed, casts = 20261208, 4096
        rng, reference = Random(seed), Random(seed)
        skill = self.fox_skill()
        fox = replace(OUR_FROG, key="三尾狐", crit=0.5, skills=(skill,))
        observed, expected = [0] * 4, [0] * 4
        for _ in range(casts):
            turn = Battle((fox, THEIR_TONGUE), rng=rng).act(skill.name, THEIR_TONGUE.key)
            observed[sum(hit.critical for hit in turn.hits)] += 1
            expected[sum(reference.random() < 0.5 for _ in range(3))] += 1
        self.assertEqual(observed, expected)
        for count, weight in zip(observed, (1, 3, 3, 1)):
            p = weight / 8
            self.assertLessEqual(abs(count - casts * p), 5 * (casts * p * (1 - p)) ** 0.5)

    def test_multihit_pays_once_and_advances_one_orb_step_on_fifth_turn(self):
        skill = self.fox_skill()
        fox = replace(OUR_FROG, key="三尾狐", crit=0, speed=250, skills=(MASK, skill))
        enemy = replace(THEIR_TONGUE, speed=20, hp=20000)
        battle = Battle((fox, enemy))
        for _ in range(4):
            self.assertEqual(battle.act(MASK.name, enemy.key).orbs_after, 4)
        fifth = battle.act(skill.name, enemy.key)
        self.assertEqual(len(fifth.hits), 3)
        self.assertEqual((fifth.orbs_before, fifth.orbs_after_cost, fifth.orbs_after), (4, 1, 4))
        self.assertEqual(fifth.time, Fraction(5, 250))
        self.assertEqual(battle.orbs_for(enemy.side), 4)
        for _ in range(4):
            self.assertEqual(battle.act(MASK.name, enemy.key).orbs_after, 4)
        self.assertEqual(battle.act(MASK.name, enemy.key).orbs_after, 8)

    def test_unaffordable_multihit_never_rolls(self):
        skill = self.fox_skill()
        fox = replace(OUR_FROG, key="三尾狐", skills=(MASK, skill))
        rng = Mock(spec=Random)
        rng.random.return_value = 0.8
        battle = Battle((fox, THEIR_TONGUE), OrbRules(initial=2), rng=rng)
        with self.assertRaisesRegex(ValueError, "Insufficient orbs"):
            battle.act(skill.name, THEIR_TONGUE.key)
        rng.random.assert_not_called()
        self.assertEqual(battle.hp_of(THEIR_TONGUE.key), 3000)
        self.assertEqual(battle.orbs_for(fox.side), 2)
        self.assertEqual(battle.act(MASK.name, THEIR_TONGUE.key).time, Fraction(1, 180))

    def test_different_ratios_and_overkill_keep_one_target(self):
        # Synthetic hit order, using the three catalog ratios to distinguish the segments.
        skill = MultiHit("分段夹具", (0.88, 0.97, 1.06), 3)
        actor = replace(OUR_FROG, crit=0, skills=(skill,))
        target = replace(THEIR_TONGUE, hp=600)
        rng = Mock(spec=Random)
        rng.random.return_value = 0.5
        battle = Battle((actor, target, THEIR_FROG), rng=rng)
        turn = battle.act(skill.name, target.key)
        self.assertEqual(turn.target, target.key)
        self.assertEqual([h.multiplier for h in turn.hits], [0.88, 0.97, 1.06])
        self.assertEqual([h.damage for h in turn.hits], [440, 485, 530])
        self.assertEqual([h.hp_loss for h in turn.hits], [440, 160, 0])
        self.assertEqual([(h.hp_before, h.hp_after) for h in turn.hits], [(600, 160), (160, 0), (0, 0)])
        self.assertEqual((turn.damage, turn.hp_before - turn.hp_after), (1455, 600))
        self.assertEqual(battle.hp_of(THEIR_FROG.key), THEIR_FROG.hp)
        self.assertEqual(rng.random.call_count, 3)

    def test_single_hit_summary_matches_the_only_segment(self):
        turn = Battle(LINEUP).act(PRESS.name, "敌舌")
        hit, = turn.hits
        self.assertEqual(hit.multiplier, PRESS.multiplier)
        self.assertEqual((hit.critical, hit.damage, hit.hp_before, hit.hp_after),
                         (turn.critical, turn.damage, turn.hp_before, turn.hp_after))

    def test_incomplete_or_mixed_catalog_entries_leave_direct_skill_empty(self):
        for owner, name, level in (("烟烟罗", "烟之鬼", 1), ("三尾狐", "不存在", 1),
                                   ("三尾狐", "红颜怒发", 7)):
            with self.subTest(name=name, level=level):
                reading = load_direct_skill(owner, name, level)
                self.assertIsNone(reading.skill)
                self.assertTrue(reading.reason)
        with self.assertRaises(ValueError):
            load_direct_skill("三尾狐", "红颜怒发", 0)

    def test_catalog_tracks_text_changes_in_level_order_and_rejects_ambiguity(self):
        # Mutate only a disposable SQLite backup to detect hard-coded values or loose parsing.
        name = "红颜怒发"
        selector = " WHERE character_id=202 AND name=? AND rev=(SELECT sha FROM active)"
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.sqlite"
            with closing(sqlite3.connect(path)) as db:
                with closing(sqlite3.connect(DEFAULT_DB.as_uri() + "?mode=ro", uri=True)) as source:
                    source.backup(db)
                levels = json.loads(db.execute("SELECT levels_json FROM skill_version" + selector,
                                               (name,)).fetchone()[0])
                levels.reverse()
                for row in levels:
                    if row["level"] == 2:
                        row["effect"] = "伤害增加至88%"
                    if row["level"] == 4:
                        row["effect"] = "伤害增加至97%"
                db.execute("UPDATE skill_version SET effect=?,levels_json=?" + selector,
                           ("攻击敌方目标2次，每次造成攻击106%伤害。", json.dumps(levels), name))
                db.commit()
                for level, ratio in ((1, 1.06), (3, 0.88), (4, 0.97)):
                    reading = load_direct_skill("三尾狐", name, level, db_path=path)
                    self.assertIsNotNone(reading.skill, reading.reason)
                    self.assertEqual(reading.skill.multipliers, (ratio, ratio))
                for row in levels:
                    if row["level"] == 3:
                        row["effect"] += "，并改变最后一段直接伤害"
                db.execute("UPDATE skill_version SET levels_json=?" + selector, (json.dumps(levels), name))
                db.commit()
                bad = load_direct_skill("三尾狐", name, 4, db_path=path)
                self.assertIsNone(bad.skill)
                self.assertIn("Lv.3", bad.reason)
                db.execute("UPDATE skill_version SET levels_json=?" + selector, ("{", name))
                db.commit()
                bad = load_direct_skill("三尾狐", name, 2, db_path=path)
                self.assertIsNone(bad.skill)
                self.assertIn("levels_json", bad.reason)
                db.execute("UPDATE decision_skill SET cost=0 WHERE owner=? AND name=?", ("三尾狐", name))
                db.commit()
                self.assertIsNone(load_direct_skill("三尾狐", name, 1, db_path=path).skill)

    def test_invalid_direct_hit_definitions(self):
        for ratios in ((), (0.88, 0), (-0.97,), (float("nan"),), (1.06, float("inf"))):
            with self.subTest(ratios=ratios), self.assertRaises(ValueError):
                MultiHit("分段夹具", ratios, 3)
        with self.assertRaises(ValueError):
            MultiHit("分段夹具", (0.88,) * 3, -1)


def duel_unit(key, side, speed, skills=None, **panels):
    unit = Unit(key, side, hp=1000, attack=100, defense=0, speed=speed, crit=0,
                crit_damage=1.5, skills=skills or (SingleHit("打", 1, 0),))
    return replace(unit, **panels)


class DuelPrimitiveTests(unittest.TestCase):
    def test_shield_absorbs_then_overflows(self):
        battle = Battle((duel_unit("甲", "我", 250), duel_unit("乙", "敌", 20, shield=130)))
        first, = battle.act("打", "乙").hits
        self.assertEqual((first.damage, first.absorbed, first.hp_loss, battle.shield_of("乙")),
                         (100, 100, 0, 30))
        second, = battle.act("打", "乙").hits
        self.assertEqual((second.absorbed, second.hp_loss, battle.hp_of("乙"), battle.shield_of("乙")),
                         (30, 70, 930, 0))

    def test_true_damage_and_shield_piercing_are_separate_flags(self):
        rng = Mock(spec=Random)
        rng.random.return_value = 0.5
        skills = (SingleHit("真", 1, 0, true_damage=True), SingleHit("穿", 1, 0, pierces_shield=True),
                  SingleHit("打", 1, 0))
        battle = Battle((duel_unit("甲", "我", 250, skills, crit=1),
                         duel_unit("乙", "敌", 20, defense=300, shield=300)), rng=rng)
        actual = []
        for name in ("真", "穿", "打"):
            hit, = battle.act(name, "乙").hits
            actual.append((hit.critical, hit.absorbed, hit.hp_loss, battle.shield_of("乙")))
        self.assertEqual(actual, [(False, 0, 100, 300), (True, 0, 75, 300), (True, 75, 0, 225)])
        self.assertEqual(rng.random.call_count, 2)

    def test_rank_modifiers_against_neutral_hand_calculation(self):
        actor = duel_unit("甲", "我", 250, attack=600)
        target = duel_unit("乙", "敌", 20, (SupportSkill("恢复", "self", heal=100, shield=40),),
                           defense=300, shield=40)
        profiles = {"合成段位": DuelModifiers(max_hp=2, healing=0.5, shield=1.5, damage_taken=0.5)}
        for rank, expected in [(None, (1000, 300, 40, 740, 100, 40, 840)),
                               ("合成段位", (2000, 150, 60, 1910, 50, 60, 1960))]:
            with self.subTest(rank=rank):
                battle = Battle((actor, target), rank=rank, rank_profiles=profiles)
                hit, = battle.act("打", "乙").hits
                battle.grant_turn("乙")
                support, = battle.act("恢复").support
                self.assertEqual((battle.max_hp_of("乙"), hit.damage, hit.absorbed, hit.hp_after,
                                  support.healed, battle.shield_of("乙"), battle.hp_of("乙")), expected)

    def test_five_scopes_and_observed_clicks(self):
        cases = [("enemy", "丙", ("丙",), "丙"), ("all_enemies", "甲", ("丙", "丁"), None),
                 ("ally", "乙", ("乙",), "乙"), ("all_allies", None, ("甲", "乙"), None),
                 ("self", "丙", ("甲",), "甲")]
        for scope, click, expected, primary in cases:
            with self.subTest(scope=scope):
                skill = SupportSkill("加盾", scope, cost=1, shield=25)
                units = [duel_unit("甲", "我", 250, (skill,)), duel_unit("乙", "我", 50),
                         duel_unit("丙", "敌", 30), duel_unit("丁", "敌", 20)]
                battle = Battle(units)
                turn = battle.act(skill.name, click)
                self.assertEqual((turn.scope, turn.selected_target, turn.target, turn.affected_targets),
                                 (scope, click, primary, expected))
                self.assertEqual(tuple(item.target for item in turn.support), expected)
                self.assertEqual(turn.orbs_after_cost, 3)
                for unit in units:
                    self.assertEqual(battle.shield_of(unit.key), 25 if unit.key in expected else 0)

    def test_group_with_one_survivor_and_wrong_side_click(self):
        skills = (SingleHit("单", 1, 0), SingleHit("群", 1, 1, scope="all_enemies"))
        battle = Battle((duel_unit("甲", "我", 250, skills), duel_unit("乙", "敌", 20, hp=10),
                         duel_unit("丙", "敌", 15)))
        for click in (None, "甲"):
            with self.assertRaises(ValueError):
                battle.act("单", click)
        battle.act("单", "乙")
        with self.assertRaises(ValueError):
            battle.act("群", "乙")
        turn = battle.act("群")
        self.assertEqual((turn.selected_target, turn.target, turn.hp_before, turn.affected_targets),
                         (None, None, None, ("丙",)))
        self.assertEqual([(h.target, h.hp_loss) for h in turn.hits], [("丙", 100)])

    def test_timed_panel_changes_and_self_refresh(self):
        buff = Status("强攻", "buff", 1, attack_delta=50)
        debuff = Status("弱防", "debuff", 1, defense_delta=-150)
        refresh = SupportSkill("刷新", "self", status=buff)
        battle = Battle((duel_unit("甲", "我", 250, (refresh, SingleHit("打", 1, 0))),
                         duel_unit("乙", "敌", 20, defense=300)))
        battle.apply_status("甲", "甲", buff)
        battle.apply_status("甲", "乙", debuff)
        battle.act("刷新")
        self.assertIn(buff, battle.statuses_for("甲"))
        self.assertEqual(battle.act("打", "乙").damage, 100)   # 150 × 300/450
        self.assertNotIn(buff, battle.statuses_for("甲"))
        self.assertTrue(battle.dispel("乙", debuff.name))
        self.assertEqual(battle.act("打", "乙").damage, 50)    # 100 × 300/600
        battle.apply_status("甲", "甲", replace(buff, turns=2))
        battle.act("打", "乙")
        self.assertEqual(battle.statuses_for("甲"), (replace(buff, turns=1),))

    def test_control_and_net_hit_chance_threshold(self):
        freeze = Status("冰冻", "control", 1, blocks_action=True)
        source = duel_unit("甲", "我", 20, effect_hit=0.2)
        target = duel_unit("乙", "敌", 250, effect_resist=0.5)
        rng = Mock(spec=Random)
        rng.random.side_effect = [0.40, 0.39, 0.8]
        battle = Battle((source, target), rng=rng)
        self.assertEqual(battle.apply_status("甲", "乙", freeze, base_chance=0.5), "not_applied")
        self.assertEqual(battle.apply_status("甲", "乙", freeze, base_chance=0.5), "applied")
        with self.assertRaises(ValueError):
            battle.act("打", "甲")
        skipped = battle.skip_turn()
        self.assertTrue(skipped.skipped and skipped.natural)
        self.assertEqual((skipped.hits, skipped.orbs_after, battle.statuses_for("乙")), ((), 4, ()))
        self.assertEqual(battle.act("打", "甲").actor, "乙")

    def test_injected_effect_policy_and_rejection_before_payment(self):
        debuff = Status("弱化", "debuff", 2)
        skill = SupportSkill("测试", "all_enemies", cost=3, status=debuff, base_chance=0.5)
        source = duel_unit("甲", "我", 250, (skill,), effect_hit=0.2)
        targets = (duel_unit("乙", "敌", 20), duel_unit("丙", "敌", 10, effect_resist=0.8))
        invalid = Mock(side_effect=[1, 1.01])
        battle = Battle((source, *targets), effect_policy=invalid)
        with self.assertRaises(ValueError):
            battle.act("测试")
        self.assertEqual((battle.orbs_for("我"), battle.statuses_for("乙")), (4, ()))
        policy = Mock(side_effect=[0, 1])
        battle = Battle((source, *targets), effect_policy=policy)
        turn = battle.act("测试")
        self.assertEqual([r.status_result for r in turn.support], ["not_applied", "applied"])
        self.assertEqual([call.args for call in policy.call_args_list],
                         [(0.5, 0.2, 0), (0.5, 0.2, 0.8)])

    def test_granted_turns_take_no_gauge_time_and_no_fifth_payout(self):
        units = (duel_unit("快", "我", 250, attack=0), duel_unit("慢", "敌", 20, attack=0))
        battle = Battle(units, OrbRules(initial=2))
        for _ in range(4):
            fourth = battle.act("打", "慢")
        battle.grant_turn("慢")
        battle.grant_turn("快")
        for key, target in (("慢", "快"), ("快", "慢")):
            self.assertEqual(battle.next_actor, key)
            turn = battle.act("打", target)
            self.assertEqual((turn.natural, turn.time, turn.orbs_after), (False, fourth.time, 2))
        fifth = battle.act("打", "慢")
        self.assertEqual((fifth.time, fifth.natural, fifth.orbs_after), (Fraction(5, 250), True, 5))
        # An extra slow-unit turn left its natural gauge intact.
        while battle.next_actor == "快":
            battle.act("打", "慢")
        self.assertEqual(battle.act("打", "快").time, Fraction(1, 20))

    def test_pending_turn_precedes_a_later_grant_and_dead_grants_expire(self):
        units = (duel_unit("甲", "我", 250), duel_unit("乙", "敌", 20, hp=10), duel_unit("丙", "敌", 10))
        battle = Battle(units)
        self.assertEqual(battle.begin_turn(), "甲")
        battle.grant_turn("乙")
        battle.grant_turn("丙")
        self.assertEqual(battle.next_actor, "甲")
        battle.act("打", "乙")
        self.assertEqual(battle.next_actor, "丙")
        self.assertFalse(battle.act("打", "甲").natural)
        with self.assertRaises(ValueError):
            battle.grant_turn("乙")

    def test_invalid_effect_settings(self):
        for kwargs in ({"shield": -1}, {"healing": float("inf")}, {"max_hp": 0}, {"damage_taken": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DuelModifiers(**kwargs)
        units = (duel_unit("甲", "我", 250), duel_unit("乙", "敌", 20))
        with self.assertRaises(ValueError):
            Battle(units, rank="未知")
        with self.assertRaises(ValueError):
            SupportSkill("错", "everyone")
        with self.assertRaises(ValueError):
            Status("控制", "control", 0)
        with self.assertRaises(ValueError):
            replace(units[0], effect_resist=-1)
        with self.assertRaises(ValueError):
            replace(units[0], soul="未实现")


class SoulHookTests(unittest.TestCase):
    def test_hook_contracts_match_active_sqlite_four_piece_rows(self):
        # Curated source clauses make a future catalog change a visible review item.
        clauses = {
            "返魂香": ("25%基础概率", "眩晕1回合"),
            "日女巳时": ("20%概率", "30%行动条", "触发概率提升10%"),
            "应声虫": ("20%协战概率",),
            "木魅": ("25%概率", "单次攻击内最多触发1次"),
            "海月火玉": ("额外消耗1点", "提升40%伤害"),
            "针女": ("40%概率", "生命上限10%", "攻击120%"),
            "魅妖": ("25%基础概率", "混乱"),
            "地藏像": ("受到暴击", "30%", "10%生命上限"),
            "隐念": ("20%", "40%", "60%"),
            "伤魂鸟": ("阵亡", "20%", "120%"),
            "轮入道": ("回合结束时", "20%概率获得新的回合"),
            "油赤子": ("唯一效果", "2层灵元", "每层提升友方全体8%的防御", "鬼火不足", "替代等量鬼火"),
            "骰子鬼": ("抵抗时","反击来源目标","提升50%伤害","未被控制","增加25%行动条"),
            "钟灵": ("10%基础概率", "眩晕1回合", "敌方无人处于眩晕", "改为20%"),
            "火灵": ("战斗开始时", "获得3点鬼火"),
            "招财猫": ("回合开始时", "50%的概率获得2点鬼火"),
            "蚌精": ("战斗开始时", "友方全体", "无法驱散的护盾1回合", "生命上限10%"),
            "薙魂": ("唯一效果", "50%概率守护", "单体伤害降低20%", "再分担50%", "直到攻击结束",
                   "每次攻击最多触发一次"),
            "共潜": ("回合结束时随机驱散己方1个负面状态", "未造成伤害", "额外随机驱散己方2个负面状态"),
            "破势": ("造成伤害时", "生命比例高于70%", "提升40%伤害"),
            "狂骨": ("造成伤害时", "每拥有1点鬼火", "提升8%伤害"),
            "青女房": ("首次受到致命伤害", "移除所有状态和印记", "恢复100%生命", "冰封1回合",
                    "提升100%防御", "免疫所有减益", "仍存活", "再次恢复100%生命", "每回目仅触发一次"),
        }
        self.assertEqual(SOUL_IDS.keys(), clauses.keys())
        with closing(sqlite3.connect(DEFAULT_DB.as_uri() + "?mode=ro", uri=True)) as db:
            for name, phrases in clauses.items():
                with self.subTest(soul=name):
                    row = db.execute("SELECT name, effect_pieces, effect_text FROM soul WHERE id=?",
                                     (SOUL_IDS[name],)).fetchone()
                    self.assertIsNotNone(row)
                    self.assertEqual(row[:2], (name, 4))
                    for phrase in phrases:
                        self.assertIn(phrase, row[2])

    def test_fire_spirit_opening_once_per_side_and_cap(self):
        team = (duel_unit("甲", "我", 250, soul="火灵"), duel_unit("乙", "我", 100, soul="火灵"),
                duel_unit("丙", "敌", 20))
        battle = Battle(team)
        self.assertEqual((battle.orbs_for("我"), battle.orbs_for("敌")), (7, 4))
        self.assertEqual(battle.act("打", "丙").orbs_after, 7)
        capped = Battle((*team[:2], replace(team[2], soul="火灵")), OrbRules(initial=7))
        self.assertEqual((capped.orbs_for("我"), capped.orbs_for("敌")), (8, 8))

    def test_fortune_turn_start_funds_cast_only_once(self):
        actor = duel_unit("甲", "我", 250, (SingleHit("耗火", 1, 3), SingleHit("打", 1, 0)), soul="招财猫")
        enemy = duel_unit("乙", "敌", 20)
        rng = Mock(spec=Random)
        rng.random.side_effect = [0.49, 0.8]
        battle = Battle((actor, enemy), OrbRules(initial=2), rng=rng)
        self.assertEqual((battle.next_actor, battle.orbs_for("我")), ("甲", 2))
        self.assertEqual((battle.begin_turn(), battle.orbs_for("我")), ("甲", 4))
        battle.begin_turn()
        turn = battle.act("耗火", "乙")
        self.assertEqual((turn.orbs_before, turn.orbs_after_cost, turn.orbs_after), (4, 1, 1))
        self.assertEqual(rng.random.call_count, 2)
        rng.random.side_effect = [0.50, 0.8]
        battle = Battle((actor, enemy), OrbRules(initial=2), rng=rng)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "Insufficient orbs"):
                battle.act("耗火", "乙")
        self.assertEqual(battle.act("打", "乙").orbs_after, 2)
        self.assertEqual(rng.random.call_count, 4)

    def test_clam_shield_uses_wearer_and_recipient_duration(self):
        wearer = duel_unit("甲", "我", 250, hp=2000, crit=1, soul="蚌精")
        ally, enemy = duel_unit("乙", "我", 30), duel_unit("丙", "敌", 120)
        battle = Battle((wearer, ally, enemy), rank="合成",
                        rank_profiles={"合成": DuelModifiers(max_hp=2, shield=1.5)})
        # 2000 × 2 × 10% × 1.5 (wearer crit) × 1.5 (rank shield) = 900.
        self.assertEqual([battle.shield_of(key) for key in ("甲", "乙", "丙")], [900, 900, 0])
        self.assertFalse(battle.dispel("乙", "蚌精"))
        battle.act("打", "丙")
        self.assertEqual((battle.shield_of("甲"), battle.shield_of("乙")), (0, 900))
        battle.grant_turn("乙")
        battle.act("打", "丙")
        self.assertEqual(battle.shield_of("乙"), 0)

    def test_guard_reduces_then_shares_all_segments_on_one_draw(self):
        skill = MultiHit("连击", (1, 1), 0)
        attacker = duel_unit("甲", "我", 250, (skill,))
        target = duel_unit("乙", "敌", 20)
        guard = duel_unit("丙", "敌", 10, soul="薙魂", defense=900, shield=50)
        rng = Mock(spec=Random)
        rng.random.side_effect = [0.49, 0.8, 0.8]
        battle = Battle((attacker, target, guard), rng=rng)
        turn = battle.act("连击", "乙")
        self.assertEqual(rng.random.call_count, 3)
        self.assertEqual((turn.damage, turn.affected_targets), (160, ("乙",)))
        self.assertEqual([(h.segment, h.target, h.damage, h.redirected_from) for h in turn.hits],
                         [(1, "乙", 40, None), (1, "丙", 40, "乙"), (2, "乙", 40, None), (2, "丙", 40, "乙")])
        self.assertEqual((battle.hp_of("乙"), battle.hp_of("丙"), battle.shield_of("丙")), (920, 970, 0))

    def test_guard_miss_self_and_group_do_not_redirect(self):
        skills = (SingleHit("单", 1, 0), SingleHit("群", 1, 0, scope="all_enemies"))
        team = (duel_unit("甲", "我", 250, skills), duel_unit("乙", "敌", 20),
                duel_unit("丙", "敌", 10, soul="薙魂"))
        for name, click, count, draws in (("单", "乙", 1, 2), ("单", "丙", 1, 1), ("群", "乙", 2, 2)):
            with self.subTest(skill=name, target=click):
                rng = Mock(spec=Random)
                rng.random.return_value = 0.5
                turn = Battle(team, rng=rng).act(name, click)
                self.assertEqual((turn.damage, len(turn.hits), rng.random.call_count), (100 * count, count, draws))
                self.assertTrue(all(h.redirected_from is None for h in turn.hits))

    def test_multiple_guard_holders_share_one_proc_and_one_guardian(self):
        team = (duel_unit("甲", "我", 250), duel_unit("乙", "敌", 30),
                duel_unit("丙", "敌", 20, soul="薙魂"), duel_unit("丁", "敌", 10, soul="薙魂"))
        rng = Mock(spec=Random)
        rng.random.side_effect = [0.49, 0.9, 0.50, 0.9]
        rng.choice.return_value = "丁"
        battle = Battle(team, rng=rng)
        self.assertEqual([h.target for h in battle.act("打", "乙").hits], ["乙", "丁"])
        self.assertEqual([h.target for h in battle.act("打", "乙").hits], ["乙"])
        self.assertEqual(rng.random.call_count, 4)
        rng.choice.assert_called_once_with(["丙", "丁"])

    def test_team_dispel_cleanses_one_or_three_and_preserves_protected_states(self):
        skill = SupportSkill("待机", "self")
        actor = duel_unit("甲", "我", 250, (skill, SingleHit("打", 1, 0)), soul="共潜")
        ally, enemy = duel_unit("乙", "我", 40), duel_unit("丙", "敌", 20)
        for action, shield, count in (("待机", 0, 3), ("打", 0, 1), ("打", 150, 3)):
            with self.subTest(action=action, shield=shield):
                battle = Battle((actor, ally, replace(enemy, shield=shield)), rng=Random(14))
                candidates = [("甲", "甲减"), ("乙", "乙减"), ("乙", "乙控")]
                for key, name in candidates:
                    kind = "control" if name == "乙控" else "debuff"
                    battle.apply_status("丙", key, Status(name, kind, 4))
                protected = (Status("不可驱散", "control", 4, dispellable=False),
                             Status("印记", "debuff", 4, mark=True), Status("增益", "buff", 4))
                for state in protected:
                    battle.apply_status("丙", "乙", state)
                battle.apply_status("甲", "丙", Status("敌方状态", "debuff", 4))
                turn = battle.act(action, "丙" if action == "打" else None)
                self.assertEqual(len(set(turn.dispelled)), count)
                self.assertTrue(set(turn.dispelled) <= set(candidates))
                for key, name in candidates:
                    self.assertEqual(name in [s.name for s in battle.statuses_for(key)],
                                     (key, name) not in turn.dispelled)
                self.assertTrue(set(protected) <= set(battle.statuses_for("乙")))
                self.assertEqual(len(battle.statuses_for("丙")), 1)

    def test_shadow_strict_threshold_per_hit(self):
        skill = MultiHit("两段", (3, 1), 0)
        actor = duel_unit("甲", "我", 250, (skill,), soul="破势")
        target = duel_unit("乙", "敌", 20, hp=1400)
        hits = Battle((actor, target)).act("两段", "乙").hits
        # 1400 − 300 × 1.4 = 980, exactly 70%, so the second hit receives no bonus.
        self.assertEqual([(h.damage, h.hp_after) for h in hits], [(420, 980), (100, 880)])

    def test_damage_dealt_soul_bonuses_apply_to_shield_overflow(self):
        for soul, bonus in (("破势", 1.40), ("狂骨", 1.32)):
            for shield in (50, 200):
                with self.subTest(soul=soul, shield=shield):
                    battle = Battle((duel_unit("甲", "我", 250, soul=soul), duel_unit("乙", "敌", 20, shield=shield)))
                    hit, = battle.act("打", "乙").hits
                    self.assertEqual(hit.absorbed, min(100, shield))
                    self.assertAlmostEqual(hit.hp_loss, max(0, 100 - shield) * bonus)
                    self.assertEqual(battle.shield_of("乙"), max(0, shield - 100))

    def test_kyoukotsu_uses_balance_after_cost_before_fifth_end(self):
        skills = (SupportSkill("待机", "self"), SingleHit("耗火", 1, 3))
        battle = Battle((duel_unit("甲", "我", 250, skills, soul="狂骨"), duel_unit("乙", "敌", 20)))
        for _ in range(4):
            battle.act("待机")
        turn = battle.act("耗火", "乙")
        self.assertEqual((turn.orbs_before, turn.orbs_after_cost, turn.orbs_after), (4, 1, 4))
        self.assertAlmostEqual(turn.damage, 108)

    def test_ice_saves_once_clears_marks_and_expires_with_full_recovery(self):
        skill = MultiHit("两段", (3, 1), 0)
        actor = duel_unit("甲", "我", 250, (skill, SingleHit("真", 2, 0, true_damage=True)))
        holder = duel_unit("乙", "敌", 20, hp=100, defense=300, soul="青女房")
        battle = Battle((actor, holder))
        marks = [Status("印记", "debuff", 4, dispellable=False, mark=True), Status("增益", "buff", 4)]
        for state in marks:
            battle.apply_status("甲", "乙", state)
        first, second = battle.act("两段", "乙").hits
        self.assertEqual((first.damage, first.hp_loss, first.recovered, first.hp_after), (150, 100, 100, 100))
        self.assertAlmostEqual(second.damage, 100 / 3)  # 300 defense doubled to 600.
        self.assertEqual([s.name for s in battle.statuses_for("乙")], ["青女房·冰封"])
        self.assertEqual(battle.apply_status("甲", "乙", marks[0], base_chance=1), "immune")
        self.assertFalse(battle.dispel("乙", "青女房·冰封"))
        battle.grant_turn("乙")
        self.assertTrue(battle.skip_turn().skipped)
        self.assertEqual((battle.hp_of("乙"), battle.statuses_for("乙")), (100, ()))
        self.assertEqual(battle.act("真", "乙").hp_after, 0)
        self.assertIsNone(battle.next_actor)

    def test_lethal_second_segment_can_kill_during_ice(self):
        actor = duel_unit("甲", "我", 250, (MultiHit("两段", (2, 2), 0, true_damage=True),))
        target = duel_unit("乙", "敌", 20, hp=100, shield=300, soul="青女房")
        battle = Battle((actor, target))
        first, second = battle.act("两段", "乙").hits
        self.assertEqual((first.absorbed, first.recovered, second.recovered, second.hp_after), (0, 100, 0, 0))
        self.assertEqual(battle.shield_of("乙"), 0)
        self.assertIsNone(battle.next_actor)


if __name__ == "__main__":
    unittest.main()
