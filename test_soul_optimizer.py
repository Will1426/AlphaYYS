"""Small public gear fixtures. No account, footage, network or catalog download required."""
from collections import Counter
from contextlib import closing
from dataclasses import replace
import os
from pathlib import Path
from random import Random
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from match_loadouts import EnemySeat
from optimizer_inventory import Intrinsic, Inventory, Item, load_inventory, stat_sum, validate_six
from optimizer_search import Role, Search, disjoint, fits, frontier, joint_assign, make_outfit
from soul_inference import Panel, inventory_panel
from soul_optimizer import Plan, paired, paired_wins

BASE = Intrinsic((1000., 100., 100.), (1000., 100., 100., 110., .1, 1.5, .3, 0.))
BONUS = {"生命套": ("hp_rate", .15), "防御套": ("defense_rate", .30)}


def gear(slot, prefix="a", name="生命套", owner=None, account="fixture", **values):
    lines = tuple(("sub", s, "points" if s == "speed" or s.endswith("_flat") else "fraction", str(v))
                  for s, v in values.items())
    return Item(account, f"{prefix}{slot}", name, slot, 15, 6, owner, lines)


def make_fixture(root):
    inventory, catalog = root / "fixture-gear.db", root / "fixture-catalog.db"
    with closing(sqlite3.connect(catalog)) as db, db:
        db.executescript("""
        CREATE TABLE soul(name,kind,suit_text,effect_pieces);
        INSERT INTO soul VALUES('生命套','御魂','生命加成15%',4);
        CREATE TABLE decision_unit(name,hp,atk,def,spd,cri,crid,efh,efr);
        INSERT INTO decision_unit VALUES('合成式神',1000,100,100,120,.1,1.5,.3,.75);
        """)
    with closing(sqlite3.connect(inventory)) as db, db:
        db.executescript("""
        CREATE TABLE hero_instance(account_key,hero_key,catalog_name,level,awakened);
        INSERT INTO hero_instance VALUES('fixture','unit','合成式神',40,1);
        CREATE TABLE equipment(account_key,hero_key,soul_key,slot);
        CREATE TABLE soul(account_key,soul_key,catalog_name,set_code,slot,level,stars);
        CREATE TABLE soul_stat(account_key,soul_key,kind,stat_type,unit,value,source_ordinal);
        CREATE TABLE hero_panel(account_key,hero_key,stat_type,unit,base_value,flat_add,rate_add_fraction,total_value);
        """)
        for i in range(1, 7):
            db.execute("INSERT INTO soul VALUES('fixture',?,'生命套','x',?,15,6)", (str(i),i))
            db.execute("INSERT INTO equipment VALUES('fixture','unit',?,?)", (str(i),i))
            db.execute("INSERT INTO soul_stat VALUES('fixture',?,'main','hp_flat','points','10.5',0)", (str(i),))
        # Export contains 6*10.5 HP, two life pair bonuses and a hidden +10 awaken SPD.
        db.executemany("INSERT INTO hero_panel VALUES('fixture','unit',?,?,?,?,?,?)", [
            ("hp","points",1000,63,.30,1363), ("attack","points",100,0,0,100), ("defense","points",100,0,0,100),
            ("speed","points",110,10,0,120), ("crit_rate","fraction",.1,0,0,.1),
            ("crit_damage_bonus","fraction",.5,0,0,.5), ("effect_hit","fraction",None,None,None,.3),
            ("effect_resist","fraction",None,None,None,.75)])
    return inventory, catalog


class AccountingTests(unittest.TestCase):
    def test_unrounded_real_lines_fixed_bonus_and_six_piece_double_pair(self):
        a = [gear(i, hp_flat=10.2) for i in range(1,7)]
        a[0] = replace(a[0], lines=a[0].lines+(("fixed","effect_hit","fraction",".08"),))
        p = BASE.panel(a, BONUS)
        self.assertAlmostEqual(p.hp, 1361.2)
        self.assertAlmostEqual(p.effect_hit, .38)
        a[5] = gear(6, name="首领", crit_rate=1.2)
        p = BASE.panel(a, BONUS)
        self.assertAlmostEqual(p.hp, 1201.)
        self.assertEqual(p.crit, 1.)

    def test_awaken_percentage_additive_with_gear_and_independent_hit_resist(self):
        naked = Panel(1100, 100, 100, 120, .1, 1.5, .3, .75)
        split = {"hp":(1000,20,.35), "attack":(100,0,0), "defense":(100,0,0),
                 "speed":(110,20,0), "crit_rate":(.1,0,0), "crit_damage_bonus":(.5,0,0)}
        base = Intrinsic.from_export(split, Counter(hp_rate=.25,hp_flat=20,speed=10), naked)
        self.assertEqual(base.naked, (1100,100,100,120,.1,1.5,.3,.75))
        gearset = [gear(i, name="散", hp_rate=.50 if i == 1 else 0) for i in range(1,7)]
        self.assertEqual(base.panel(gearset, {}).hp, 1600)
        self.assertEqual(base.base[0], 1000)

    def test_revision_changes_are_read_from_components_for_every_species(self):
        old = Panel(11734, 3055, 384, 115, .1, 1.5)
        for hp, atk, defense in [(11735, 3055, 384), (13785.1, 1876, 480.9), (16000, 2100, 500)]:
            rows = dict(hp=(hp, 20, .15), attack=(atk, 0, 0), defense=(defense, 0, 0),
                        speed=(115, 0, 0), crit_rate=(.1, 0, 0), crit_damage_bonus=(.5, 0, 0))
            actual = Intrinsic.from_export(rows, Counter(hp_flat=20, hp_rate=.15), old)
            self.assertEqual(actual.naked[:3], (hp, atk, defense))
            self.assertEqual(actual.base, (hp, atk, defense))

    def test_innate_rates_stack_without_scaling_gear_twice(self):
        rows = dict(attack=(100, 0, .08), defense=(100, 0, .4), speed=(110, 0, 0),
                    crit_rate=(.1, 0, 0), crit_damage_bonus=(.5, 0, 0))
        stats = Counter(hp_flat=20, hp_rate=.25, defense_rate=.3)
        for bonus in (0., .10, .15, .20):
            rows["hp"] = (1000, 20, .25 + bonus)
            base = Intrinsic.from_export(rows, stats, Panel(*BASE.naked))
            self.assertEqual(base.base, (1000, 100, 100))
            for value, expected in zip(base.naked, (1000 * (1 + bonus), 108, 110)):
                self.assertAlmostEqual(value, expected)
            self.assertAlmostEqual(base.contribution(Counter(hp_rate=.50))[0], 500)
        for rate in (.16, .284916):
            with self.assertRaisesRegex(ValueError, "生命加成"):
                Intrinsic.from_export(dict(rows, hp=(1000, 20, rate)), stats, Panel(*BASE.naked))

    def test_readonly_ledger_gate_rejects_wrong_total_or_missing_piece_line(self):
        with TemporaryDirectory() as tmp:
            inv, cat = make_fixture(Path(tmp))
            a, b = inv.read_bytes(), cat.read_bytes()
            checked = load_inventory(inv, cat)
            self.assertEqual(max(checked.errors.values()), 0.)
            self.assertEqual((inv.read_bytes(),cat.read_bytes()), (a,b))
            with closing(sqlite3.connect(inv)) as db, db:
                db.execute("UPDATE soul_stat SET value=9 WHERE soul_key='1'")
            with self.assertRaisesRegex(ValueError,"面板校验失败"):
                load_inventory(inv, cat)
            with closing(sqlite3.connect(inv)) as db, db:
                db.execute("UPDATE soul_stat SET value='10.5' WHERE soul_key='1'")
                db.execute("UPDATE hero_panel SET total_value=119 WHERE stat_type='speed'")
            with self.assertRaisesRegex(ValueError,"面板校验失败"):
                load_inventory(inv,cat)

    def test_all_six_slot_instances_reconcile_against_exported_totals(self):
        with TemporaryDirectory() as tmp:
            private = os.environ.get("ONMYOJI_TEST_INVENTORY")
            if private:
                inv, cat = Path(private), Path(os.environ["ONMYOJI_TEST_CATALOG"])
            else:
                inv, cat = make_fixture(Path(tmp))
            stock = load_inventory(inv, cat)
            with closing(sqlite3.connect(inv.resolve().as_uri()+"?mode=ro", uri=True)) as db:
                rows = db.execute("SELECT account_key,hero_key FROM equipment GROUP BY account_key,hero_key HAVING count(DISTINCT slot)=6").fetchall()
            self.assertEqual({k for k,six in stock.worn.items() if len(six)==6}, {k for _,k in rows})
            for account, key in rows:
                outfit = stock.bases[key].panel(stock.worn[key], stock.bonuses)
                reported = inventory_panel(key, inv, account_key=account)
                for field in Panel.__slots__:
                    self.assertAlmostEqual(getattr(outfit,field),getattr(reported,field),delta=1e-7)

    def test_slot_and_account_validation(self):
        row = [gear(i) for i in range(1,7)]
        for bad in ([*row[:-1],row[0]],[*row[:-1], replace(row[-1],account="another")]):
            with self.assertRaises(ValueError):
                validate_six(bad)

    def test_mode_b_filters_before_search(self):
        pool=(gear(1,"free"), gear(1,"mine",owner="one"), gear(1,"other",owner="two"))
        inv=Inventory(pool,(),{}, {}, {}, {}, {})
        self.assertEqual(inv.eligible({"one"},"A"),pool)
        self.assertEqual(inv.eligible({"one"},"B"),pool[:2])


class SearchTests(unittest.TestCase):
    def test_pareto_prunes_dominated_keeps_tradeoffs_and_cap(self):
        a=np.zeros((5,8)); a[:,0]=[2,1,3,2,2]; a[:,3]=[2,1,1,2,0]
        self.assertEqual(set(frontier(a)),{0,2,3})
        self.assertEqual(set(frontier(a,bounded_speed=True)),{0,2,3,4})

    def test_exact_fastest_and_fallback_after_a_frontier_piece_is_claimed(self):
        pool=tuple(gear(i,x,speed=s) for i in range(1,7) for x,s in (("fast",3),("back",2)))
        s=Search(BASE,pool,{},Role("fast"))
        self.assertEqual(s.candidates()[0].panel.speed,128)
        blocked=[pool[0].identity]
        best=s.candidates(blocked)[0]
        self.assertEqual(best.panel.speed,127)
        self.assertNotIn(pool[0].identity,best.ids)

    def test_fastest_named_four_piece_bound_and_donor_restriction(self):
        pool = tuple(g for i in range(1,7) for g in (
            gear(i,"boss","首领",speed=4), gear(i,"pair","生命套",speed=3), gear(i,"def","防御套",speed=2)))
        search = Search(BASE,pool,BONUS,Role("fast", ("生命套","防御套")))
        rows = search.candidates()
        self.assertEqual([(o.four,o.panel.speed) for o in rows], [("生命套",130.),("防御套",126.)])
        blocked = [g.identity for g in pool if g.name == "生命套" and g.slot <= 3]
        self.assertEqual([o.four for o in search.candidates(blocked)],["防御套"])

    def test_set_quota_speed_band_and_crit_constraint(self):
        role=Role("attack",("生命套",),115,117,1.)
        pool = tuple(g for i in range(1,7) for g in
                     (gear(i,"life",crit_rate=.16,speed=1),gear(i,"tank","防御套",attack_rate=.35,speed=2)))
        choices=Search(BASE,pool,BONUS,role,width=8).candidates()
        self.assertTrue(choices)
        for outfit in choices:
            self.assertTrue(fits(outfit,role))
            self.assertGreaterEqual(sum(g.name=="生命套" for g in outfit.items),4)
            self.assertEqual(outfit.panel.crit,1.)

    def test_joint_five_way_exclusion_and_order(self):
        def option(prefix, speed, override=None):
            six=[gear(i,prefix,speed=speed/6) for i in range(1,7)]
            if override:
                six[0]=override
            return make_outfit(BASE,six,BONUS,Role("fast"))
        fast=option("a",18)
        conflict=option("b",15,fast.items[0])
        ok=option("bb",14)
        bench=[option(prefix,6) for prefix in ("c","d","e")]
        result=joint_assign([[fast],[conflict,ok],*[[g] for g in bench]],[(0,1)])
        self.assertEqual(len(result),1)
        self.assertEqual(result[0][1],ok)
        self.assertTrue(disjoint(result[0]))
        self.assertFalse(joint_assign([[ok],[fast]],[(0,1)]))
        with self.assertRaises(ValueError):
            Plan("x","冲突",(),(fast,conflict,*bench))

    def test_threshold_opponent_samples_whole_requested_band(self):
        seat=EnemySeat("阎魔","散件",("speed","effect_hit","hp_rate"),(282,290),uniform_speed=True)
        base=Panel(1000,100,100,127,.05,1.5)
        speeds=[seat.draw(base,Random(i)).panel.speed for i in range(60)]
        self.assertTrue(all(282 <= v <= 290 for v in speeds))
        self.assertTrue(any(v>289 for v in speeds) and any(v<283 for v in speeds))

    def test_paired_intervals_keep_discordance_and_saturation_uncertainty(self):
        a=[1,0,1,0]*25
        self.assertEqual(paired(a,a)["se"],0.)
        self.assertEqual(paired_wins(a,a,True)["ci95"],[0.,0.])
        self.assertGreater(paired_wins(a,a)["ci95"][1],0.)
        self.assertEqual(paired_wins([1]*100,a)["delta"],.5)


if __name__ == "__main__":
    unittest.main()
