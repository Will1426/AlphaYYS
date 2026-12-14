from dataclasses import replace
from types import SimpleNamespace
import unittest

from calculator_order import ranked_cards
from calculator_prefix import MetricIndex, certify
from calculator_search import main_stat
from match_loadouts import Worn
from optimizer_search import DEFAULTS, Search, fits, make_outfit
from stripped_optimizer import allocate
from test_soul_optimizer import BASE
from test_stripped_inventory import piece


def inventory(teams, sets, extras=()):
    pool = {k: Worn(k, k, "散件", BASE.panel(six, sets)) for k, six in teams.items()}
    inv = SimpleNamespace(bases=dict.fromkeys(teams, BASE), bonuses=sets, pool=tuple(pool.values()),
                          items=[g for six in teams.values() for g in six] + list(extras))
    return inv, pool


class ResultOrderTests(unittest.TestCase):
    def test_unique_top_needs_no_endpoints_and_a_real_tie_only_needs_one(self):
        kit = tuple(piece(i, "target", "甲", 3, 40) for i in range(1, 7))
        self.assertEqual(certify(MetricIndex(BASE, kit, {}), kit, 3, None)["limits"], {})
        for hp, end in ((20, 0), (65, 1)):
            rival = piece(4, "other", "甲", 3, hp)
            result = certify(MetricIndex(BASE, (*kit, rival), {}), kit, 3, None)
            self.assertEqual(result["pre_ties"], 2)
            self.assertTrue(result["verified"])
            self.assertEqual(list(result["limits"]), ["生命"])
            self.assertIsNotNone(result["limits"]["生命"][end])
            self.assertIsNone(result["limits"]["生命"][1-end])
        twin = replace(kit[5], key="identical")
        self.assertFalse(certify(MetricIndex(BASE, (*kit, twin), {}), kit, 3, None)["verified"])

    def test_score_first_order_can_require_the_bench_card_before_the_starter(self):
        teams = {n:tuple(piece(i,n,n+str(i),spd) for i in range(1,7))
                 for n,spd in (("首发",9),("替补",14))}
        inv,pool = inventory(teams,{})
        cards = ranked_cards(inv,{k:(v,3) for k,v in teams.items()},pool,[],set(),("首发",))
        self.assertEqual([(c["hero"], c["available"]) for c in cards],[("替补",12),("首发",6)])
        for c in cards:
            self.assertEqual((c["local_rank"],c["pre_ties"],c["limits"]),(1,1,{}))
            self.assertEqual(c["result_panel"]["速度"], c["panel"][3])

    def test_pair_filter_is_printed_only_when_omitting_it_changes_winner(self):
        sets = {"甲":("hp_rate",.15), "乙":("defense_rate",.3)}
        kit = tuple(piece(i,"goal","甲" if i<=4 else "乙",i+1) for i in range(1,7))
        rival = piece(6,"other","单件",20)
        for extra,expected in (((),None),((rival,),"防御加成")):
            inv,pool = inventory({"甲方":kit},sets,extra)
            card, = ranked_cards(inv,{"甲方":(kit,3)},pool,[],set())
            self.assertEqual((card["four_filter"],card["pair_filter"],card["limits"]),("甲",expected,{}))
            self.assertEqual(card["pieces"],[g.key for g in kit])

    def test_consumes_competing_rounded_score_before_publishing_starter(self):
        sets = {"甲":("hp_rate",.15), "乙":("defense_rate",.3)}
        own = tuple(piece(i,"own","甲" if i<=4 else "单"+str(i),9.004) for i in range(1,7))
        bench = tuple(piece(i,"bench","乙",9.003 if i==5 else 4,100) for i in range(1,7))
        inv, pool = inventory({"首发":own,"替补":bench},sets)
        cards = ranked_cards(inv,{"首发":(own,3),"替补":(bench,0)},pool,[],set(),("首发",))
        self.assertEqual([c["hero"] for c in cards],["替补","首发"])
        self.assertFalse(any(c["display_tie"] for c in cards))

    def test_explicit_pair_name_is_narrower_than_its_attribute_category(self):
        sets = {"甲":("hp_rate",.15),"乙":("defense_rate",.3),"丙":("defense_rate",.3)}
        first = tuple(piece(i,"甲","甲",6) for i in range(1,5))
        tail = [piece(i,n,n,speed) for i in (5,6) for n,speed in (("乙",7),("丙",4))]
        ix = MetricIndex(BASE,(*first,*tail),sets)
        for pair, chosen in (("防御加成","乙"),("乙","乙"),("丙","丙")):
            six, _ = ix.best(3,(None,)*3,"甲",pair=pair)
            self.assertEqual([g.name for g in six],["甲"]*4+[chosen]*2)

    def test_rank_margin_exposes_two_distinct_sets_with_same_visible_score(self):
        kit = tuple(piece(i,"target","甲",9.004) for i in range(1,7))
        other = piece(5,"slower","甲",9.003,50)
        inv,pool = inventory({"候选":kit},{"甲":("hp_rate",.15)},(other,))
        card, = ranked_cards(inv,{"候选":(kit,3)},pool,[],set())
        self.assertEqual(card["local_rank"],1)
        self.assertAlmostEqual(card["top"]-card["runner_up"],.001)
        self.assertTrue(card["display_tie"])

    def test_enma_hit_slot_is_required_even_with_a_faster_wrong_main_or_retained_gear(self):
        kit = tuple(piece(i,"old","甲",18) for i in range(1,7))
        hit = replace(kit[3], key="hit", lines=(("main","effect_hit","fraction",".55"),("sub","speed","points","17")))
        inv,pool = inventory({"阎魔":kit},{"甲":("attack_rate",.15)},(hit,))
        old = [dict(number=1,hero_key="阎魔",worn_now=True,pieces=[dict(key=g.key) for g in kit])]
        for variant,request in ((0,{}),(2,{"阎魔":{"set":"甲"}})):
            chosen,_ = allocate(inv,{"阎魔":{}},old,variant,overrides=request)
            self.assertEqual(chosen["阎魔"][0][3].key,hit.key)
        role = DEFAULTS["阎魔"]
        self.assertFalse(fits(make_outfit(BASE,kit,inv.bonuses,role),role))
        best = Search(BASE,inv.items,inv.bonuses,role).candidates()[0]
        self.assertEqual(main_stat(best.items[3]),"effect_hit")
        inv.items = kit
        with self.assertRaisesRegex(ValueError,"四号位效果命中"):
            allocate(inv,{"阎魔":{}},old,0)
