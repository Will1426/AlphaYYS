"""Inference contract tests and an independent, pixel-quantized combat replay fixture."""

from collections import Counter
from contextlib import closing
from dataclasses import replace
from functools import partial
from itertools import product
from math import ceil, exp, sqrt
from pathlib import Path
from random import Random
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from combat_sim import Battle, DuelModifiers, SingleHit, SupportSkill, Unit
from soul_inference import (BUILDS, MAIN, OTHER, PUBLIC_ROLL, SCATTER, SOULS, TWO_PIECE, BarHit,
                            Build, GaugeWindow, IncompatibleEvidence, Panel, Piece, SoulInference,
                            catalog_panel, equip, generate_particles, inventory_panel, inventory_rolls,
                            role_soul_priors)
from test_public_catalog import catalog_path


RULER = Panel(27140, 6382, 1051, 128)
BASE = Panel(12000, 3000, 430, 117, .08, 1.5)
public_particles = partial(generate_particles, profile=inventory_rolls(None))


def bar(before, after, crit=False, sigma=.001, **options):
    return BarHit(before, after, crit, sigma=sigma,
                  **({"shield_before": 0., "shield_after": 0.} | options))


class InventoryAndBudgetTests(unittest.TestCase):
    def test_sqlite_uses_complete_ordinary_rows_and_distinguishes_per_hand_means(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"gear.sqlite"
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE soul(account_key,soul_key,slot,stars,level,initial_substat_count)")
                db.execute("CREATE TABLE soul_stat(account_key,soul_key,kind,stat_type,unit,value,enhancement_count)")
                db.executemany("INSERT INTO soul VALUES(?,?,?,?,?,?)", [
                    ("A", "x", 2, 6, 15, 4), ("A", "y", 6, 6, 15, 3), ("B", "x", 2, 6, 15, None),
                    ("A", "z", 2, 5, 15, 4), ("A", "w", 2, 6, 12, 4)])
                db.executemany("INSERT INTO soul_stat VALUES(?,?,?,?,?,?,?)", [
                    ("A","x","sub","speed","points","2.6",0), ("A","y","sub","speed","points","8.1",2),
                    ("B","x","sub","speed","points","200",0), ("A","x","sub","crit_rate",None,".03",0),
                    ("A","x","sub","effect_hit","fraction",".04",None), ("A","x","fixed","speed","points","8",0),
                    ("A","x","main","speed","points","57",0), ("A","x","sub","crit_rate","unknown",".5",0),
                    ("A","x","sub","defense_flat","points",None,0), ("A","z","sub","speed","points","1.9",0),
                    ("A","w","sub","speed","points","2.99",0)])
            original = path.read_bytes()
            profile = inventory_rolls(path)
            self.assertEqual((profile.eligible_souls, profile.unknown_initial, profile.used_rows), (3, 1, 2))
            self.assertEqual(profile.pooled.keys(), {"speed"})
            self.assertEqual(profile.pooled["speed"].observed_range, (2.6, 2.6))
            self.assertAlmostEqual(profile.by_slot[6, "speed"].means[0], 2.7)
            self.assertIsNone(profile.by_slot[6, "speed"].observed_range)
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(inventory_rolls(Path(tmp)/"absent").pooled)
            self.assertFalse((Path(tmp)/"absent").exists())

    def test_null_initial_count_inferred_only_from_four_valid_distinct_substats(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "gear.sqlite"
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE soul(account_key,soul_key,slot,stars,level,initial_substat_count)")
                db.execute("CREATE TABLE soul_stat(account_key,soul_key,kind,stat_type,unit,value,enhancement_count)")
                stats = ("speed", "hp_flat", "crit_rate", "effect_hit")
                for key, counts in enumerate(((2,1,1,1), (2,1,1,0), (1,1,1,0), (3,1,1), (2,1,1,1), (2,1,1,1))):
                    db.execute("INSERT INTO soul VALUES('A',?,2,6,15,NULL)", (key,))
                    for i, upgrades in enumerate(counts):
                        stat = stats[1] if key == 4 and i == 0 else stats[i]
                        unit = "points" if stat in stats[:2] else "fraction"
                        unit = "invalid" if key == 5 and i == 1 else unit
                        value = (2.5 if unit == "points" else .026) * (upgrades + 1)
                        db.execute("INSERT INTO soul_stat VALUES('A',?,'sub',?,?,?,?)", (key,stat,unit,value,upgrades))
                    db.execute("INSERT INTO soul_stat VALUES('A',?,'fixed','speed','points',3,0)", (key,))
            original = path.read_bytes()
            p = inventory_rolls(path)
            self.assertEqual((p.eligible_souls, p.used_souls, p.used_rows, p.inferred_initial), (6,2,8,{4:1,3:1}))
            self.assertEqual(original, path.read_bytes())
            public = inventory_rolls(Path(tmp) / "missing" / "gear.sqlite")
            self.assertEqual(public.used_souls, 0)
            for stat, (lo, hi) in PUBLIC_ROLL.items():
                draw = public.draw(stat, 2, Random(2))
                self.assertLessEqual(lo, draw)
                self.assertLessEqual(draw, hi)
            self.assertFalse((Path(tmp) / "missing").exists())

    def test_own_panel_units_crit_damage_and_account_disambiguation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"panels.sqlite"
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE hero_panel(account_key,hero_key,stat_type,unit,total_value)")
                values = {"hp": 12000, "attack": 3000, "defense": 430, "speed": 247.32,
                          "crit_rate": 1.04, "crit_damage_bonus": 1.6, "effect_hit": .4, "effect_resist": .2}
                for stat, val in values.items():
                    unit = "points" if stat in ("hp","attack","defense","speed") else "fraction"
                    for account in ("A","B"):
                        db.execute("INSERT INTO hero_panel VALUES(?,?,?,?,?)", (account,"h",stat,unit,str(val)))
            with self.assertRaises(ValueError):
                inventory_panel("h", path)
            p = inventory_panel("h", path, account_key="A")
            self.assertEqual((p.speed,p.crit,p.crit_damage,p.effect_hit), (247.32,1.,2.6,.4))
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE hero_panel SET unit=NULL WHERE stat_type='speed' AND account_key='A'")
            with self.assertRaises(ValueError):
                inventory_panel("h", path, account_key="A")

    def test_catalog_ruler_and_soul_bonuses_agree_with_public_db(self):
        self.assertEqual(catalog_panel("晴明",catalog_path()), RULER)
        PUBLIC_DB = catalog_path()
        with closing(sqlite3.connect(PUBLIC_DB.as_uri()+"?mode=ro", uri=True)) as db:
            rows = dict(db.execute("SELECT name,suit_text FROM soul"))
        terms = {"hp_rate":"生命加成", "defense_rate":"防御加成", "attack_rate":"攻击加成",
                 "effect_hit":"效果命中", "effect_resist":"效果抵抗", "crit_rate":"暴击"}
        for name, (stat, ratio) in TWO_PIECE.items():
            self.assertEqual(rows[name], f"{terms[stat]}{ratio*100:g}%")

    def test_every_particle_is_a_legal_six_slot_allocation(self):
        bank = public_particles(BASE, draws=18, seed=11)
        self.assertEqual(set(p.soul for p in bank), set(SOULS))
        for p in bank:
            self.assertEqual(sum(len(s.upgrades) for s in p.pieces), 30)
            self.assertTrue(48 <= p.sub_rolls <= 54)
            self.assertEqual(p.sub_rolls, 30+sum(len(s.initial) for s in p.pieces))
            counts = Counter()
            for s in p.pieces:
                counts.update(s.initial + s.upgrades)
                names = Counter(s.initial+s.upgrades)
                self.assertEqual(len(names), 4)
                for stat, value in s.totals:
                    lo, hi = PUBLIC_ROLL[stat]
                    self.assertLessEqual(lo-1e-10, value/names[stat])
                    self.assertLessEqual(value/names[stat], hi+1e-10)
            self.assertEqual(counts["speed"], p.speed_rolls)
            self.assertLessEqual(p.speed_rolls, 36)
            self.assertEqual(p.sub_rolls-counts["speed"], sum(v for k,v in counts.items() if k!="speed"))
        bases = bank[0].pieces
        for name, n, pair in [("薙魂",4,1),("薙魂",5,1),("薙魂",6,2)]:
            sets = [name]*n + ["三味"]*(6-n)
            p = equip(BASE, bases, sets)
            hp_rate = sum(dict(s.totals).get("hp_rate",0) + (MAIN["hp_rate"] if s.main=="hp_rate" else 0)
                          for s in bases)
            extra = sum(dict(s.totals).get("hp_flat",0) for s in bases) + MAIN["hp_flat"]
            self.assertAlmostEqual(p.panel.hp, BASE.hp*(1+hp_rate+.15*pair)+extra)
        self.assertTrue(any(p.pieces[1].main=="speed" and "speed" in dict(p.pieces[1].totals) for p in bank))
        with self.assertRaises(ValueError):
            replace(bases[0], upgrades=("speed",)*6)

    def test_high_speed_floor_removes_offstat_roll_capacity(self):
        bank = public_particles(BASE, draws=80, seed=4)
        f = SoulInference({"敌": bank}, RULER)
        before = f.non_speed_cap("敌")
        floor = 258.
        f.observe_order("敌", floor, enemy_first=True)
        min_speed, _ = f.speed_bounds("敌")
        minimum_hands = ceil((floor-BASE.speed-MAIN["speed"])/PUBLIC_ROLL["speed"][1])
        self.assertGreaterEqual(min_speed, np.nextafter(floor,-np.inf))
        self.assertLessEqual(f.non_speed_cap("敌"), 54-minimum_hands)
        self.assertLess(f.non_speed_cap("敌"), before-15)


class ObservationTests(unittest.TestCase):
    def bank(self, n=5, souls=SOULS):
        return public_particles(BASE, draws=n, souls=souls, seed=141)

    def test_soft_reveal_scatter_other_and_seal_preserve_support(self):
        f = SoulInference({"a": self.bank(3, ("薙魂", "青女房", OTHER, SCATTER))}, RULER)
        f.observe_equipped_soul("a", "青女房", confidence=.95)
        self.assertAlmostEqual(dict(f.top_souls("a"))["青女房"], .95)
        for label in ("薙魂", "青女房", None):
            self.assertTrue(f.observe_equipped_soul("a", label, confidence=1))
            self.assertTrue(np.all(f.probabilities("a") > 0))
        for _ in range(5):
            f.observe_equipped_soul("a", "散件")
        self.assertGreater(dict(f.top_souls("a"))[SCATTER], .999)
        g = SoulInference({"a": self.bank(3, ("薙魂", "青女房", OTHER, SCATTER))}, RULER)
        g.observe_equipped_soul("a", "未建模套装")
        self.assertAlmostEqual(dict(g.top_souls("a"))[OTHER], .95)
        h = SoulInference({"a": self.bank(2, ("薙魂", SCATTER))}, RULER)
        h.observe_equipped_soul("a", "未建模套装")
        self.assertAlmostEqual(dict(h.top_souls("a"))[SCATTER], .95)
        prior = g.probabilities("a")
        intervals = (g.interval("a","speed"), g.interval("a","bulk"))
        g.observe_soul_sealed("a", True)
        self.assertFalse(g.observe_equipped_soul("a", None))
        self.assertFalse(g.guard(("a",)))
        self.assertFalse(g.signature("a", "lethal_ice"))
        self.assertFalse(g.fortune("a", 4, 4))
        self.assertEqual(g.observed_seals, {"a":True})
        g.observe_soul_sealed("a", False)
        self.assertEqual(g.observed_seals, {"a":False})
        np.testing.assert_array_equal(g.probabilities("a"), prior)
        self.assertEqual((g.interval("a","speed"), g.interval("a","bulk")), intervals)
        for bad in (float("nan"), -1, 1.2, True):
            with self.assertRaises(ValueError):
                g.observe_equipped_soul("a","青女房",confidence=bad)

    def test_role_prior_is_soft_and_explicit_priors_take_precedence(self):
        for role, fav in (("阎魔",SCATTER),("封阳君","破势"),("千姬","火灵"),("禅心云外镜","蚌精")):
            weights = role_soul_priors(role)
            self.assertEqual(set(weights), set(SOULS))
            self.assertGreater(min(weights.values()), 0)
            self.assertGreater(weights[fav], weights[OTHER])
        f = SoulInference({"a":self.bank(2)}, RULER, roster={"a":"阎魔"}, use_role_priors=True)
        self.assertEqual(f.top_souls("a")[0][0], SCATTER)
        g = SoulInference({"a":self.bank(2)}, RULER, roster={"a":"阎魔"}, use_role_priors=True,
                          soul_priors={"a":{"狂骨":1}})
        self.assertAlmostEqual(dict(g.top_souls("a"))["狂骨"],1.)

    def test_joint_draw_of_fire_guard_and_clam_matches_team_posterior(self):
        bank = self.bank(2, ("火灵", "薙魂", "蚌精", SCATTER))
        f = SoulInference({"a":bank,"b":bank}, RULER)
        f.opening_orbs(7, other_income={0:1.})
        f.guard(("a","b"))
        f.observe_equipped_soul("b","蚌精",confidence=.65)
        rng, n = Random(72), 4000
        count = {key: Counter() for key in f.keys}
        any_guard = any_fire = 0
        for _ in range(n):
            team = f.sample_enemy_team(rng)
            labels = [p.soul for p in team.values()]
            any_fire += "火灵" in labels
            any_guard += "薙魂" in labels
            for key, p in team.items():
                count[key][p.soul] += 1
        self.assertAlmostEqual(any_fire/n, f.team_probability("火灵"), delta=.015)
        self.assertAlmostEqual(any_guard/n, f.team_probability("薙魂"), delta=.025)
        for key in f.keys:
            for name, mass in f.top_souls(key):
                self.assertAlmostEqual(count[key][name]/n, mass, delta=.025)

    def test_opening_fire_is_a_team_prior_with_lineup_and_clean_four_is_exclusive(self):
        bank = self.bank(souls=("火灵","薙魂",SCATTER))
        def estimate(roster):
            f = SoulInference({"甲":bank,"乙":bank}, RULER, roster=roster)
            prior = f.team_probability("火灵")
            f.opening_orbs(7)
            self.assertLess(f.team_probability("火灵"), 1.)
            self.assertGreater(f.team_probability("火灵"), prior)
            return f.team_probability("火灵")
        self.assertGreater(estimate(()), estimate(("辉夜姬",)))
        automatic = SoulInference({"辉夜姬":bank,"乙":bank},RULER)
        automatic.opening_orbs(7)
        self.assertAlmostEqual(automatic.team_probability("火灵"),estimate(("辉夜姬",)))
        f = SoulInference({"甲":bank,"乙":bank}, RULER, roster=("追月神","千姬"))
        self.assertFalse(f.opening_orbs(4, clean=False))
        f.opening_orbs(4)
        self.assertEqual(f.team_probability("火灵"), 0.)
        with self.assertRaises(ValueError):
            f.opening_orbs(7)

    def test_opportunity_censoring_half_odds_and_attributed_signatures(self):
        bank = self.bank(souls=("招财猫",SCATTER))
        f = SoulInference({"甲":bank}, RULER)
        for before, after, natural, clean in [(8,8,True,True),(4,4,False,True),(3,5,True,False),(1,4,True,True)]:
            self.assertFalse(f.fortune("甲", before, after, natural=natural, isolated=clean))
        for _ in range(3):
            f.fortune("甲",3,3)
        prob = dict(f.top_souls("甲"))["招财猫"]
        self.assertAlmostEqual(prob/(1-prob), .5**3)
        f.fortune("甲",7,8)
        self.assertEqual(dict(f.top_souls("甲"))["招财猫"], 1.)
        for event, name in [("lethal_ice","青女房"),("end_cleanse","共潜")]:
            f = SoulInference({"甲":self.bank()}, RULER)
            self.assertFalse(f.signature("甲", event, attributed=False))
            f.signature("甲",event)
            self.assertAlmostEqual(dict(f.top_souls("甲"))[name],1.)
            prior = f.probabilities("甲")
            with self.assertRaises(IncompatibleEvidence):
                f.fortune("甲",4,6)
            np.testing.assert_array_equal(f.probabilities("甲"), prior)

    def test_guard_failure_is_one_team_roll_not_one_per_possible_holder(self):
        bank = self.bank(souls=("薙魂",SCATTER))
        f = SoulInference({"甲":bank,"乙":bank}, RULER)
        for _ in range(3):
            f.guard(("甲","乙"))
        # Prior odds of any guardian vs none = 3; one miss per cast multiplies odds by .5.
        prob = f.team_probability("薙魂")
        self.assertAlmostEqual(prob/(1-prob), 3*.5**3)
        f.guard(("甲","乙"),"乙")
        self.assertAlmostEqual(dict(f.top_souls("乙"))["薙魂"],1.)
        self.assertGreater(dict(f.top_souls("甲"))["薙魂"], 0.)
        self.assertFalse(f.guard(("甲","乙"), isolated_single=False))

    def test_multi_clam_crit_and_unknown_scale_match_joint_enumeration(self):
        bank = self.bank(2, ("蚌精","火灵",SCATTER))
        scales, observed, sigma = {.8:.4,1.3:.6}, .16, .014
        f = SoulInference({"甲":bank,"乙":bank}, RULER, shield_scales=scales)
        f.opening_orbs(7, other_income={0:.9,3:.1})
        f.opening_shield(observed,sigma=sigma)
        exact = np.zeros((len(bank),len(bank)))
        for i,p in enumerate(bank):
            for j,q in enumerate(bank):
                if "火灵" in (p.soul,q.soul):
                    fire = .9
                else:
                    fire = .1
                options = []
                for x in (p,q):
                    nominal = .10*x.panel.hp/RULER.hp
                    options.append([(nominal,1-x.panel.crit),(nominal*x.panel.crit_damage,x.panel.crit)]
                                   if x.soul=="蚌精" else [(0.,1.)])
                for (s1,w1),(s2,w2) in product(*options):
                    for scale,mass in scales.items():
                        exact[i,j] += fire*w1*w2*mass*exp(-.5*((observed-scale*max(s1,s2))/sigma)**2)
        exact /= exact.sum()
        np.testing.assert_allclose(f.probabilities("甲"), exact.sum(axis=1), atol=1e-12)
        np.testing.assert_allclose(f.probabilities("乙"), exact.sum(axis=0), atol=1e-12)
        # Compare draws to the complete finite joint, including the strongest of two clam shields.
        by_identity = {id(p): i for i, p in enumerate(bank)}
        observed_joint = np.zeros_like(exact)
        rng = Random(267)
        for _ in range(2000):
            team = f.sample_enemy_team(rng)
            observed_joint[by_identity[id(team["甲"])], by_identity[id(team["乙"])]] += 1
        np.testing.assert_allclose(observed_joint/2000, exact, atol=.025)
        self.assertAlmostEqual(sum(f.main_probabilities("甲").values()),1.)
        groups = f.loadout_probabilities("甲")
        self.assertAlmostEqual(sum(groups.values()),1.)
        for i,p in enumerate(bank):
            cond = [j for j,q in enumerate(bank) if (q.soul,q.mains,q.panel.crit==1) ==
                    (p.soul,p.mains,p.panel.crit==1)]
            self.assertAlmostEqual(groups[p.soul,p.mains,p.panel.crit==1],exact[cond].sum())

    def test_gauge_midround_reset_realized_push_and_incompatible_input_is_atomic(self):
        bank = self.bank(48)
        v = bank[len(bank)//2].panel.speed
        f = SoulInference({"甲":bank}, RULER)
        # .004 natural time, reference crossed once, target's push .30 from .10 realized -.10.
        ref = GaugeWindow(.8,.6,natural_resets=1)
        target = GaugeWindow(.1, v*.004, shift=-.1) if v*.004 < 1 else GaugeWindow(.1,v*.004-1,1,-.1)
        self.assertTrue(f.observe_gauge("甲",200,ref,target,error=.001))
        a,b = f.speed_bounds("甲")
        self.assertTrue(a-1e-9 <= v <= b+1e-9)
        self.assertLess(b-a,3.)
        prev = f.probabilities("甲")
        self.assertFalse(f.observe_gauge("甲",200,replace(ref,usable=False),target))
        with self.assertRaises(IncompatibleEvidence):
            f.observe_order("甲",900,enemy_first=True)
        np.testing.assert_array_equal(prev,f.probabilities("甲"))
        self.assertFalse(f.observe_order("甲",900,enemy_first=True,natural=False))

    def test_independent_crit_and_partial_or_censored_drops_never_enter_ratio(self):
        f = SoulInference({"甲":self.bank()}, RULER)
        a,b = bar(.80,.72),bar(.90,.87)
        prior = f.probabilities("甲")
        for t,r in [(replace(a,critical=True),b),(a,replace(b,critical=True)),(a,replace(b,critical=None)),
                    (replace(a,shield_before=.03),b),(replace(a,shield_before=None),b),
                    (replace(a,after=0.),b),(a,replace(b,clean=False))]:
            self.assertFalse(f.aoe_pair("甲",t,r))
        np.testing.assert_array_equal(prior,f.probabilities("甲"))
        self.assertTrue(f.aoe_pair("甲",a,b))
        self.assertFalse(np.allclose(prior, f.probabilities("甲")))

    def test_scale_is_phase_specific_and_pending_single_hits_are_reweighted(self):
        bank = self.bank(24)
        f = SoulInference({"甲":bank}, RULER)
        power = Panel(13000,7000,450,130)
        first, later = .65, .65*1.30
        frac = power.attack * 300/RULER.bulk
        target = bank[7].panel
        f.incoming("甲",bar(1,1-first*power.attack*300/target.bulk),power,1,layer=0)
        prior = f.probabilities("甲")
        self.assertIsNone(f.scale(0))
        self.assertFalse(f.calibrate(bar(1,1-frac),power,1,layer=None))
        f.calibrate(bar(1,1-frac*later),power,1,layer=3)
        np.testing.assert_array_equal(f.probabilities("甲"),prior)
        f.calibrate(bar(1,1-frac*first),power,1,layer=0)
        self.assertAlmostEqual(f.scale(0).mean,first)
        self.assertAlmostEqual(f.scale(3).mean,later)
        self.assertGreater(f.scale(0).sd,0)
        self.assertFalse(np.allclose(f.probabilities("甲"),prior))
        # Known own receiver also works, if the attacking power is independently known.
        f.calibrate(bar(1,1-first*power.attack*300/BASE.bulk),power,1,receiver=BASE,layer=0)
        self.assertEqual(f.scale(0).count,2)

    def test_duel_hp_once_and_referee_factor_in_both_directions(self):
        from duel_ranks import RANK_PROFILES
        rate = RANK_PROFILES["duel_2400"].max_hp
        bank = self.bank(2, ("狂骨", "破势", SCATTER))
        duel = [p.for_duel(rate).for_duel(rate) for p in bank]
        for raw, scaled in zip(bank, duel):
            self.assertAlmostEqual(scaled.panel.hp, raw.panel.hp*2.42)
            self.assertAlmostEqual(scaled.equipment_panel.hp, raw.panel.hp)
        first, second = (SoulInference({"甲":duel}, RULER) for _ in range(2))
        ally = Panel(18000,7200,420,210)
        for f in (first,second):
            f.calibrate(bar(1,1-ally.attack*300/RULER.bulk),ally,1,layer=0)
        hit = bar(.72,.622,crit=True,sigma=.003)
        first.outgoing("甲",hit,ally,1,layer=0,paid_orbs=4,known_bonus=1.15)
        second.outgoing("甲",hit,ally,1.15,layer=0,paid_orbs=4)
        np.testing.assert_allclose(first.probabilities("甲"),second.probabilities("甲"))

    def test_shared_ruler_scale_is_integrated_once_across_incoming_and_outgoing_hits(self):
        bank = self.bank(2,("狂骨","破势",SCATTER))
        f = SoulInference({"甲":bank,"乙":bank},RULER)
        ally = Panel(18000,7200,420,210)
        anchor = bar(1,1-.74*ally.attack*300/RULER.bulk)
        f.calibrate(anchor,ally,1,layer=0)
        a,b = bar(.81,.752,sigma=.003),bar(.72,.622,crit=True,sigma=.003)
        f.incoming("甲",a,ally,1,layer=0)
        f.outgoing("乙",b,ally,1,layer=0,paid_orbs=4)
        estimate = f.scale(0)
        exact = np.zeros((len(bank),len(bank)))
        for i,p in enumerate(bank):
            x1 = ally.attack*300/p.panel.bulk
            for j,q in enumerate(bank):
                bonus = {"破势":1.4,"狂骨":1.32}.get(q.soul,1.)
                x2 = q.panel.attack*q.panel.crit_damage*300/ally.bulk*bonus
                x = np.array([x1,x2])
                v = np.array([a.variance(.01),b.variance(.01)])
                residual = np.array([a.loss,b.loss]) - estimate.mean*x
                covariance = np.diag(v) + estimate.sd**2*np.outer(x,x)
                exact[i,j] = exp(-.5 * residual @ np.linalg.solve(covariance,residual))/sqrt(np.linalg.det(covariance))
        exact /= exact.sum()
        np.testing.assert_allclose(f.probabilities("甲"),exact.sum(axis=1),atol=1e-8)
        np.testing.assert_allclose(f.probabilities("乙"),exact.sum(axis=0),atol=1e-8)
        ids = {id(p): i for i, p in enumerate(bank)}
        counts = np.zeros_like(exact)
        rng = Random(54)
        for _ in range(600):
            draw = f.sample_enemy_team(rng)
            counts[ids[id(draw["甲"])], ids[id(draw["乙"])]] += 1
        np.testing.assert_allclose(counts/600, exact, atol=.055)
        f.calibrate(anchor,ally,1,layer=1)
        f.incoming("甲",a,ally,1,layer=1)
        f.outgoing("乙",b,ally,1,layer=1,paid_orbs=4)
        # Both phases now share a scale across seats, independently of the other phase.
        exact **= 2
        exact /= exact.sum()
        np.testing.assert_allclose(f.probabilities("甲"),exact.sum(axis=1),atol=.001)
        np.testing.assert_allclose(f.probabilities("乙"),exact.sum(axis=0),atol=.001)

    def test_different_legal_hp_and_defense_with_equal_bulk_remain_indistinguishable(self):
        pieces = self.bank(1,("狂骨",))[0].pieces
        hp_set = ["狂骨"]*4 + ["地藏像"]*2
        def_set = ["狂骨"]*4 + ["雪幽魂"]*2
        unarmored = replace(BASE,defense=0.)
        no_def = equip(unarmored,pieces,hp_set).panel.defense
        def_rate = equip(replace(BASE,defense=1.),pieces,hp_set).panel.defense-no_def
        hp = equip(BASE,pieces,def_set).panel.hp
        # Choose a common base so substituting 15% HP for 30% DEF yields identical bulk.
        d = (.15*BASE.hp*(300+no_def))/(.30*hp-.15*BASE.hp*def_rate)
        base = replace(BASE,defense=d)
        a,b = (equip(base,pieces,gear) for gear in (hp_set,def_set))
        self.assertGreater(a.panel.hp,b.panel.hp)
        self.assertLess(a.panel.defense,b.panel.defense)
        self.assertAlmostEqual(a.panel.bulk/b.panel.bulk,1.)
        f = SoulInference({"席":(a,b)},RULER)
        for _ in range(3):
            r = bar(.9,.87)
            f.aoe_pair("席",bar(.85,.85-r.loss*RULER.bulk/a.panel.bulk),r)
        np.testing.assert_allclose(f.probabilities("席"),(.5,.5),atol=1e-12)

    def test_offensive_set_changes_with_hp_threshold_and_postpayment_orbs(self):
        bank = self.bank(6,("破势","狂骨",SCATTER))
        for soul,a,b,obs in [("破势",bar(.9,.76),bar(.7,.6),(3,3)),
                             ("狂骨",bar(.68,.516),bar(.5,.392),(8,1))]:
            f = SoulInference({"甲":bank},RULER)
            f.outgoing_pair("甲",a,b,first_orbs=obs[0],second_orbs=obs[1])
            self.assertGreater(dict(f.top_souls("甲"))[soul],.99)
            self.assertFalse(f.outgoing_pair("甲",a,b,first_orbs=1,second_orbs=1,comparable=False))


ROSTER = ("阎魔", "镰鼬", "匣中少女", "白藏主", "妖刀姬")
ENEMY_RULER, PROBE, MEDIC, OUR_RULER = "对方阴阳师", "己方输出", "己方辅助", "己方阴阳师"
PROBE_PANEL = Panel(23000, 9200, 420, 250, 0, 1.5)
PIXELS = 480


def simulate_visible_replay(seed=61):
    """The oracle lives only here. Return a public replay plus separate scoring truth.
    No damage amounts, hidden speeds, exact timestamps, gear, or rank in replay records.
    """
    builds = [BUILDS[0], Build(("speed","effect_resist","hp_rate"), (("speed",6),("effect_resist",4))),
              BUILDS[2], Build(("speed","defense_rate","hp_rate"), (("hp_rate",7),("defense_rate",5))),
              BUILDS[5]]
    equipped = ("招财猫","火灵","蚌精","薙魂","狂骨")
    hidden = {k:public_particles(catalog_panel(k,catalog_path()),draws=1,souls=(equipped[i],),
                                   builds=(builds[i],),seed=seed+17*i)[0] for i,k in enumerate(ROSTER)}
    one, paid = SingleHit("单击",1,0), SingleHit("付费单击",1,3)
    area = SingleHit("群击",.82,0,scope="all_enemies")
    rest, spend = SupportSkill("等待","self"), SupportSkill("消耗","self",cost=3)
    heal = SupportSkill("治疗","all_allies",heal=25000)
    def unit(key, side, p, skills, soul=None):
        return Unit(key,side,p.hp,p.attack,p.defense,p.speed,p.crit,p.crit_damage,skills,soul=soul)
    units = [unit(k,"敌",p.panel,(one,paid,rest,spend,heal),p.soul) for k,p in hidden.items()]
    units += [unit(ENEMY_RULER,"敌",RULER,(rest,)), unit(PROBE,"我",PROBE_PANEL,(one,area)),
              unit(MEDIC,"我",Panel(18000,3000,480,175),(heal,)), unit(OUR_RULER,"我",RULER,(rest,))]
    rank = DuelModifiers(max_hp=1.8,damage_taken=.77,shield=1.25)
    battle = Battle(units,rank="隐藏段位",rank_profiles={"隐藏段位":rank},rng=Random(seed))
    def bars():
        return {u.key:tuple(round(x/battle.max_hp_of(u.key)*PIXELS)/PIXELS
                            for x in (battle.hp_of(u.key),battle.shield_of(u.key))) for u in units}
    opening = {"orbs":battle.orbs_for("敌"),"shield":bars()[ENEMY_RULER][1]}
    records, counts = [], Counter()
    for _ in range(140):
        key = battle.next_actor
        before = bars()
        orbs0 = battle.orbs_for("敌")
        battle.begin_turn()
        # The simulator has no public screen renderer; sample positions ONLY, to a 240-pixel rail.
        rail = {k:round(min(1.,float(g.position))*240)/240 for k,g in battle._gauges.items()}
        orbs1 = battle.orbs_for("敌")
        idx = counts[key]
        counts[key] += 1
        if key == PROBE:
            if idx % 5 == 1:
                action, target = one, ENEMY_RULER
            elif idx % 5 == 3:
                action, target = one, ROSTER[(idx//5) % len(ROSTER)]
            else:
                action, target = area,None
        elif key == "妖刀姬":
            action, target = (paid if idx%2 and orbs1>=3 else one), PROBE
        elif key in ("匣中少女",MEDIC):
            action, target = heal,None
        elif key in ("阎魔","镰鼬") and orbs1 >= 7:
            action, target = spend,None
        else:
            action, target = rest,None
        turn = battle.act(action.name,target)
        colors = {hit.target:hit.critical for hit in turn.hits if hit.redirected_from is None}
        guard = next((h.target for h in turn.hits if h.redirected_from is not None),None)
        records.append(dict(actor=key,name=action.name,target=target,rail=rail,before=before,after=bars(),
                            colors=colors,guard=guard,orbs=(orbs0,orbs1,turn.orbs_after_cost if key in ROSTER else None)))
    return (opening,records), (hidden,rank)


def infer_replay(replay):
    """Consumer has public base panels, known own panel and observations. No oracle argument."""
    banks = {k:public_particles(catalog_panel(k,catalog_path()), draws=400, seed=800+i) for i,k in enumerate(ROSTER)}
    f = SoulInference(banks,RULER,roster=ROSTER)
    snapshots = []
    def checkpoint(name):
        snapshots.append((name, {k:f.speed_bounds(k) for k in ROSTER},
                          {k:dict(f.top_souls(k)) for k in ROSTER}))
    checkpoint("prior")
    opening, records = replay
    f.opening_orbs(opening["orbs"])
    f.opening_shield(opening["shield"],sigma=1/PIXELS)
    checkpoint("opening")
    seen, last_attack = set(), {}
    prev_actor, rail = None, dict.fromkeys((*ROSTER,PROBE),0.)
    accepted = Counter()
    for frame in records:
        actor, current = frame["actor"], frame["rail"]
        if actor not in seen and actor in ROSTER:
            f.observe_order(actor,PROBE_PANEL.speed,enemy_first=PROBE not in seen)
        seen.add(actor)
        ref = GaugeWindow(rail[PROBE],current[PROBE],int(prev_actor==PROBE))
        for k in ROSTER:
            if k in current and k in rail:
                trace = GaugeWindow(rail[k],current[k],int(prev_actor==k))
                f.observe_gauge(k,PROBE_PANEL.speed,ref,trace,error=.008)
        if prev_actor is None:
            checkpoint("first_gauge")
        prev_actor,rail = actor,current
        orb0,orb1,paid = frame["orbs"]
        if actor in ROSTER:
            f.fortune(actor,orb0,orb1)
        def hit(k):
            hp0,sh0 = frame["before"][k]
            hp1,sh1 = frame["after"][k]
            return BarHit(hp0,hp1,frame["colors"].get(k),sh0,sh1,1/PIXELS,
                          clean=frame["guard"] is None)
        if actor == PROBE and frame["name"] == "单击":
            victim = frame["target"]
            f.guard([k for k in ROSTER if k != victim and frame["before"][k][0] > 0],frame["guard"])
            if victim == ENEMY_RULER:
                accepted["anchor"] += f.calibrate(hit(victim),PROBE_PANEL,1.,layer=0)
            else:
                f.incoming(victim,hit(victim),PROBE_PANEL,1.,layer=0)
        if actor == PROBE and frame["name"] == "群击":
            # Each matched ruler drop is used once, preserving independent measurement errors.
            order = tuple(reversed(ROSTER))
            for offset in range(len(order)):
                key = order[(accepted["ratio"] + offset) % len(order)]
                if f.aoe_pair(key,hit(key),hit(ENEMY_RULER)):
                    accepted["ratio"] += 1
                    if accepted["ratio"] == 1:
                        checkpoint("exposed_bars")
                    break
        if actor in ROSTER and frame["target"] == PROBE:
            shot = hit(PROBE)
            if shot.usable:
                if actor in last_attack:
                    old,orbs = last_attack.pop(actor)
                    if f.outgoing_pair(actor,old,shot,first_orbs=orbs,second_orbs=paid):
                        accepted["offense_pair"] += 1
                else:
                    last_attack[actor] = shot,paid
    checkpoint("final")
    return f,snapshots,accepted


class ClosedLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        replay,(cls.truth,cls.rank) = simulate_visible_replay()
        cls.filter,cls.stages,cls.accepted = infer_replay(replay)

    def test_realistic_battle_reduces_speed_intervals_without_access_to_truth(self):
        self.assertEqual(len(self.stages),5)
        for key in ROSTER:
            intervals = [bounds[key] for _,bounds,_ in self.stages]
            for (a,b),(c,d) in zip(intervals,intervals[1:]):
                self.assertLessEqual(a,c)
                self.assertLessEqual(d,b)
            lo,hi = intervals[-1]
            self.assertLess(hi-lo, .25*(intervals[0][1]-intervals[0][0]))
            self.assertTrue(lo <= self.truth[key].panel.speed <= hi)
            self.assertNotIn(self.truth[key],self.filter.banks[key])

    def test_unknown_rank_ruler_recovers_bulk_and_separates_hp_defense_tiers(self):
        self.assertGreater(self.accepted["anchor"],0)
        self.assertGreaterEqual(self.accepted["ratio"],5)
        self.assertGreaterEqual(self.accepted["offense_pair"],2)
        estimate = self.filter.scale(0)
        self.assertAlmostEqual(estimate.mean,self.rank.damage_taken/self.rank.max_hp,delta=.035)
        for key in ("妖刀姬","白藏主"):
            pred = self.filter.interval(key,"bulk",(.5,.5))[0]
            self.assertLess(abs(pred/self.truth[key].panel.bulk-1),.16)
            for stat in ("hp","defense"):
                median = self.filter.interval(key,stat,(.5,.5))[0]
                self.assertLess(abs(median/getattr(self.truth[key].panel,stat)-1),.32)
        for stat in ("hp","defense","bulk"):
            self.assertGreater(self.filter.interval("白藏主",stat,(.5,.5))[0],
                               self.filter.interval("妖刀姬",stat,(.5,.5))[0])

    def test_true_sets_gain_mass_and_distinct_triggers_lock_the_wearer(self):
        for key,p in self.truth.items():
            before = self.stages[0][2][key][p.soul]
            after = self.stages[-1][2][key][p.soul]
            with self.subTest(key=key, soul=p.soul):
                self.assertGreater(after,before+.12)
                self.assertIn(p.soul,dict(self.filter.top_souls(key,2)))
        self.assertAlmostEqual(dict(self.filter.top_souls("阎魔"))["招财猫"],1)
        self.assertAlmostEqual(dict(self.filter.top_souls("白藏主"))["薙魂"],1)


if __name__ == "__main__":
    unittest.main()
