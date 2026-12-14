import unittest
from dataclasses import replace
from itertools import product
from unittest.mock import patch
import numpy as np

from calculator_search import Proof, display_panel, target_sets
from calculator_index import RangeJoin
from ingame_calculator import verify
from optimizer_inventory import Intrinsic, Item
from types import SimpleNamespace


BASE=Intrinsic((1000.,100.,50.),(1020.,103.,55.,110.,.15,1.5,.3,.1))
BONUS={"甲":("hp_rate",.15),"乙":("crit_rate",.15),"丙":("crit_rate",.15)}


def pieces(sets):
    mains=("attack_flat","speed","defense_flat","effect_hit","hp_flat","crit_rate")
    return tuple(Item("example",f"gear-{i}",name,i,15,6,None,
                      (("main",mains[i-1],"fraction" if i in (4,6) else "points",
                        {4:"0.55",6:"0.9"}.get(i,"3")),("sub","hp_flat","points",str(10*i))))
                 for i,name in enumerate(sets,1))


class CalculatorCases(unittest.TestCase):
    def test_basic_mixed_and_boss_pairs(self):
        self.assertEqual(target_sets(pieces(["甲"]*4+["乙","丙"]),BONUS),("甲",None,None))
        self.assertEqual(target_sets(pieces(["甲"]*4+["首领"]*2),BONUS),("甲","首领","首领"))
        self.assertEqual(target_sets(pieces(list("甲乙丙丁戊己")),BONUS),(None,None,None))
        self.assertEqual(target_sets(pieces(["甲"]*6),BONUS),("甲","甲","生命加成"))

    def test_exporter_keeps_all_instances_in_unrelated_account(self):
        from ingame_calculator import assignments
        gear=pieces(["甲"]*4+["乙","丙"])
        hero=SimpleNamespace(key="example",species="式神示例",panel=SimpleNamespace(speed=174),label="示例")
        inventory=SimpleNamespace(items=gear,pool=[hero],worn={hero.key:gear})
        ordered,outfits,alternatives=assignments(inventory,{"plans":{}})
        self.assertEqual((ordered,outfits,alternatives),([hero],{hero.key:gear},{}))

    def test_inverse_checks_ties_and_other_members_of_category(self):
        six=pieces(["甲"]*4+["乙"]*2)
        alts=tuple(replace(g,key="new"+g.key,name="丙") for g in six[4:])
        proof=Proof(six+alts,BASE,BONUS,six)
        _,hits=proof.verify((0,1,2,3))
        self.assertEqual(len(hits),2)
        inv=SimpleNamespace(items=six+alts,bases={"unit":BASE},bonuses=BONUS)
        tied=verify(inv,SimpleNamespace(key="unit",species="阎魔"),six,None)
        self.assertEqual((tied["found"],tied["ties"],tied["better"]),(2,2,0))
        self.assertGreater(proof.panel[4],100)

    def test_scope_exclusions_mains_and_stars(self):
        six=pieces(["首领"]*6)
        original=six[1]
        foreign=[replace(original,key="equipped",owner="unit"),replace(original,key="low",level=14),
                 replace(original,key="five",stars=5),replace(original,key="foreign",account="other"),
                 replace(original,key="main",lines=(("main","hp_rate","fraction","0.55"),))]
        proof=Proof(six+tuple(foreign),BASE,{},six,unused=True)
        self.assertEqual(len(proof.items),6)
        unrestricted=Proof(six+tuple(foreign),BASE,{},six,exclude=[foreign[0].identity])
        self.assertEqual(len(unrestricted.verify((0,1,2,3))[1]),1)
        with self.assertRaises(ValueError):Proof(six,BASE,{},six,exclude=[six[0].identity])

    def test_broaden_for_display_rounding_and_preserve_awakened_panel(self):
        six=pieces(["甲"]*4+["乙"]*2)
        g=six[0]
        near=replace(g,key="rounded-tie",lines=(*g.lines,("sub","speed","points","0.12")))
        p=Proof((*six,near),BASE,BONUS,six)
        dims=(0,1,2,3)
        limits,rows=p.verify(dims)
        self.assertEqual(len(rows),2)
        self.assertEqual(len(p.verify(dims,display_margin=0)[1]),1)
        self.assertAlmostEqual(p.panel[0],1020+150+210+3)
        self.assertAlmostEqual(p.panel[6],85.)
        for lo,hi in limits:self.assertAlmostEqual(round(lo*10),lo*10)

    def test_range_join_against_cartesian_enumeration(self):
        rng=np.random.default_rng(91)
        groups=tuple(np.arange(4*i,4*i+4) for i in range(6))
        raw=rng.uniform(-6.,6.,(24,4))
        low,high=np.array((-3.,-2.,-1.,-5.)),np.array((4.,6.,3.,1.))
        expected={ids for ids in product(*groups) if np.all(raw[list(ids)].sum(0)>=low) and np.all(raw[list(ids)].sum(0)<=high)}
        self.assertTrue(expected)
        # The native join may reorder slots internally. Proof canonicalizes by item.slot.
        expected={frozenset(keys) for keys in expected}
        with RangeJoin() as engine:
            native={frozenset(keys) for keys in engine.find(raw,groups,low,high)}
            self.assertEqual(native,expected)
        engine=RangeJoin();engine.proc=None
        self.assertEqual({frozenset(keys) for keys in engine.find(raw,groups,low,high)},expected)
