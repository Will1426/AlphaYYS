"""Public synthetic panels for real kits; these tests run with no databases or guide file."""
from collections import Counter
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from random import Random
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from action_evaluator import legal_actions

from combat_sim import Battle
from match_loadouts import EnemySeat, GuideTeam, Worn, combatant, inventory_lineup_pool
from match_report import gear_note, planning
from match_sim import (Lineup, candidate_lineups, matchup_winrate, play_match, select_base,
                       standard_error, unique_warnings)
from shikigami_registry import registry
from soul_inference import Panel, PUBLIC_ROLL, equip


PUBLIC = Panel(18000,3000,570,117,.1,1.5)
FIVE = ("鬼王酒吞童子","封阳君","神启荒","彼岸花","因幡辉夜姬")


def team(side,names=FIVE,speeds=None):
    speeds = speeds or [160,140,130,125,115]
    units = [combatant(name,replace(PUBLIC,speed=s),side,side+str(i))
             for i,(name,s) in enumerate(zip(names,speeds,strict=True))]
    return (*units,combatant("神乐",replace(PUBLIC,speed=128),side,side+"C"))


class FixtureTeam:
    def __init__(self):
        self.speeds = []

    def sample(self,rng):
        speed = rng.uniform(145,175)
        self.speeds.append(speed)
        return team("E",speeds=[speed,140,130,125,115])


def worn(name,key,speed=150,soul="火灵"):
    return Worn(key,name,soul,replace(PUBLIC,speed=speed))


class InstanceTests(unittest.TestCase):
    def test_same_species_can_fill_all_five_seats_and_be_swapped_in(self):
        copies = [worn("鬼王酒吞童子",f"copy{i}",130+i) for i in range(5)]
        other = worn("神启荒","other")
        for count in range(1,6):
            before = tuple(copies[:count-1]+[other]+[
                worn(n,"filler"+str(i)) for i,n in enumerate(FIVE[1:6-count])])
            self.assertEqual(len(before),5)
            pool = tuple({h.key:h for h in (*before,*copies)}.values())
            rows,_ = candidate_lineups(pool,before)
            self.assertTrue(any(sum(h.species=="鬼王酒吞童子" for h in row.heroes)==count for row in rows))
        row = Lineup(tuple(copies),"神乐")
        self.assertEqual(len({u.key for u in row.units(PUBLIC)}),6)
        self.assertEqual([u.speed for u in row.units(PUBLIC)[:5]],[130,131,132,133,134])
        self.assertEqual(len(unique_warnings(row.units(PUBLIC))),1)
        with self.assertRaisesRegex(ValueError,"hero_key"):
            Lineup((*copies[:4],copies[0]),"神乐")

    def test_explicit_selectors_distinguish_two_builds_and_keep_unmodeled_panel(self):
        pool = tuple(worn(n,str(i)) for i,n in enumerate(FIVE)) + (worn(FIVE[0],"extra",190,"遗念火"),)
        base = select_base(pool,[pool[0].key,pool[-1].label,*[h.key for h in pool[2:5]]])
        unit = base[1].unit(1)
        self.assertEqual((unit.speed,unit.soul),(190,None))
        self.assertIn("仅面板生效",gear_note(base[1].soul))
        self.assertEqual(base[0].unit(0).soul,"火灵")
        with self.assertRaisesRegex(ValueError,"2 个实例"):
            select_base(pool,[FIVE[0],*FIVE[1:]])

    def test_dual_shuten_aura_does_not_stack_and_both_can_act(self):
        for count in (1,2,5):
            a = team("A",["鬼王酒吞童子"]*count+list(FIVE[1:6-count]))
            b = Battle((*a,*team("E")),rng=Random(8))
            key = "AC"
            b._field.hp[key] = b.max_hp_of(key)/2
            self.assertAlmostEqual(b._field.aura_factor(key,"damage"),1.5)
            for u in a[:count]:
                self.assertEqual(b._field.aura_factor(u.key,"control_immunity"),0)
                b.grant_turn(u.key)
                options = legal_actions(b)
                self.assertEqual(b.next_actor,u.key)
                choice = next(o for o in options if o.skill_name=="焚天")
                b.act(choice.skill_name,choice.target_key)
            if count>1:
                self.assertIn("唯一效果，双上只生效一份",unique_warnings(a)[0])

    def test_five_flowers_emit_one_enemy_pulse_and_dead_holder_hands_off(self):
        a = team("A",["彼岸花"]*5)
        b = Battle((*a,*team("E",speeds=[300,140,130,125,115])),rng=Random(8))
        b._kit.trigger("pre_turn","E0")
        pulses = [x for x in b.trigger_log if x[0]=="pre_turn" and x[2]=="赤团华" and x[4]]
        self.assertEqual(len(pulses),1)
        b._field.hp[pulses[0][1]] = 0
        b._kit.trigger("pre_turn","E0")
        pulses = [x for x in b.trigger_log if x[0]=="pre_turn" and x[2]=="赤团华" and x[4]]
        self.assertEqual(len(pulses),2)
        self.assertNotEqual(pulses[0][1],pulses[1][1])

    def test_identical_fields_and_wishes_are_side_scoped(self):
        a = team("A",["因幡辉夜姬"]*5)
        e = team("E",["因幡辉夜姬"]*5)
        b = Battle((*a,*e))
        self.assertEqual(len(b._kit.fields),2)
        self.assertEqual(sum(b.reserve_for(u.key,"愿力") for u in a),3)
        skill = next(s for s in a[1].skills if s.name=="愿满夜")
        b._kit.resolve(a[1],skill,skill.effects,(),None,a[1].key)
        self.assertEqual(len(b._kit.fields),2)
        self.assertEqual(sum(b.reserve_for(u.key,"愿力") for u in a),6)
        self.assertEqual(sum(b.reserve_for(u.key,"愿力") for u in e),3)

    def test_only_actual_six_equipped_slots_qualify_even_if_fully_leveled(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp,"inventory.sqlite")
            with self.assertRaisesRegex(ValueError,"未找到"):
                inventory_lineup_pool(db)
            with closing(sqlite3.connect(db)) as c, c:
                c.executescript("""CREATE TABLE hero_instance(account_key,hero_key,catalog_name,level);
                CREATE TABLE soul(account_key,soul_key,catalog_name);
                CREATE TABLE equipment(account_key,hero_key,soul_key,slot);
                CREATE TABLE hero_panel(account_key,hero_key,stat_type,unit,total_value);""")
                for key,slots in (("first",5),("second",6)):
                    c.execute("INSERT INTO hero_instance VALUES ('local',?,'刻世命',40)",(key,))
                    for i in range(1,slots+1):
                        c.execute("INSERT INTO soul VALUES ('local',?,'火灵')",(key+str(i),))
                        c.execute("INSERT INTO equipment VALUES ('local',?,?,?)",(key,key+str(i),i))
                for stat,unit,value in (("hp","points",12000),("attack","points",3000),("defense","points",500),
                                        ("speed","points",143),("crit_rate","fraction",1.2),
                                        ("crit_damage_bonus","fraction",.6),("effect_hit","fraction",.1),
                                        ("effect_resist","fraction",.1)):
                    c.execute("INSERT INTO hero_panel VALUES ('local','second',?,?,?)",(stat,unit,value))
            roster = inventory_lineup_pool(db)
            self.assertEqual([h.key for h in roster],["second"])
            self.assertEqual((roster[0].panel.crit,roster[0].panel.crit_damage),(1,1.6))
            self.assertAlmostEqual(roster[0].unit(1).skills[0].effects[0]["multipliers"][0],1.25)


class FullMatchTests(unittest.TestCase):
    def test_ties_alternate_and_non_ties_follow_panel(self):
        a,e = team("A"),team("E")
        for swap,key in ((False,"A0"),(True,"E0")):
            result = play_match(a,e,Random(0),max_turns=1,swap_tie_order=swap)
            self.assertEqual(result.first_actor,key)
            self.assertFalse(result.terminal)
            self.assertTrue(0 < result.score < 1)
            a_fast = (replace(a[0],speed=161),*a[1:])
            self.assertEqual(play_match(a_fast,e,Random(0),max_turns=1,swap_tie_order=swap).first_actor,"A0")

    def test_distinct_per_game_draws_and_repeatable_series(self):
        a = team("A")
        specs = [FixtureTeam(),FixtureTeam(),FixtureTeam()]
        results = [matchup_winrate(lambda:a,s,8,seed=seed,max_turns=12) for s,seed in zip(specs,[43,43,44])]
        self.assertEqual(results[0],results[1])
        self.assertEqual(specs[0].speeds,specs[1].speeds)
        self.assertEqual(len(set(specs[0].speeds)),8)
        self.assertNotEqual(specs[0].speeds,specs[2].speeds)
        stats = results[0]
        self.assertEqual(stats["wins"]+stats["losses"]+stats["draws"],8)
        self.assertEqual(stats["win_rate"],stats["wins"]/8)

    def test_terminal_and_score_orientation_when_smaller_team_has_first_turn(self):
        a = team("A",["葛叶"]*5)
        a = tuple(replace(u,attack=1000000,speed=290,hp=90000) for u in a)
        e = tuple(replace(u,hp=1,defense=0) for u in team("E"))
        for own,opp,value in ((a,e,1.),(e,a,0.)):
            res = play_match(own,opp,Random(37),max_turns=12,swap_tie_order=True)
            self.assertEqual((res.terminal,res.score),(True,value))

    def test_shared_prophecy_only_on_free_enemy_turn_and_indirect_damage(self):
        ally = team("A",["神启荒"]*5)
        enemy = list(team("E",["妖琴师"]*5,speeds=[300,180,160,140,115]))
        enemy[0] = replace(enemy[0],soul="青女房")
        b = Battle((*ally,*enemy),rng=Random(2))
        self.assertEqual(len(b._kit.fields),1)
        b.act("余音","E1")
        self.assertFalse(any(row[0]=="after_free_action" for row in b.trigger_log))
        b._field.hp["E0"] = 1
        b.act("惊弦","A0")
        pulses = [row for row in b.trigger_log if row[0]=="after_free_action"]
        self.assertEqual(len(pulses),1)
        self.assertEqual(len(pulses[0][4]),6)
        self.assertEqual(b.hp_of("E0"),0)
        source = pulses[0][1]
        self.assertEqual(b._kit.counters[(source,"星辰之力")],1)
        b.grant_turn(source)
        turn = b.act("星流霆击")
        self.assertEqual([h.multiplier for h in turn.hits if h.target=="E1"],[1.39,.68])
        self.assertEqual(b._kit.counters.get((source,"星辰之力"),0),0)

    def test_real_level_one_stays_compatible_and_max_is_attributed(self):
        from shikigami_registry import registry
        for lvl,ratio in ((1,.3),("max",.4)):
            rows = registry.skills_of("鬼王酒吞童子",skill_level=lvl)
            push = next(s for s in rows if s["name"]=="天火怒焱")["effects"][0]
            self.assertEqual(push["fraction"],ratio)
            if lvl=="max": self.assertIn("Lv.4",push["level_source"])
        rows = registry.skills_of("刻世命",skill_level="max")
        damage, heal = rows[2]["effects"]
        self.assertEqual((damage["basis"], damage["cap_attack"]), ("caster_max_hp", 8))
        self.assertEqual(damage["multipliers"], [.08]*3)
        self.assertEqual((heal["type"], heal["recipient"], heal["ratio"]), ("heal", "self", .12))
        self.assertIn("https://yys.huijiwiki.com/wiki/刻世命",damage["level_source"])
        self.assertIn("无界拓印 Lv.5",damage["level_source"])
        self.assertEqual(heal["level_source"],damage["level_source"])
        base = registry.skills_of("刻世命",skill_level=1)[2]["effects"]
        self.assertEqual([e["multipliers"] for e in base], [[.06]*3])

    def test_budget_constrained_draws_are_legal_including_high_speed_and_full_crit(self):
        for spec in [EnemySeat("葛叶","散件",("speed","hp_rate","defense_rate"),(267,280)),
                     EnemySeat("雪御前","隐念",("attack_rate","attack_rate","crit_damage"),(146,158),True)]:
            draws = [spec.draw(PUBLIC,Random(i)) for i in range(50)]
            self.assertGreater(len({p.panel.speed for p in draws}),45)
            for p in draws:
                self.assertTrue(spec.speed[0]-1e-8<=p.panel.speed<=spec.speed[1]+1e-8)
                self.assertEqual(p.mains,spec.mains)
                self.assertEqual(equip(PUBLIC,p.pieces,p.sets),p)
                self.assertEqual(max(Counter(p.sets).values())>=4,spec.soul!="散件")
                if spec.full_crit: self.assertAlmostEqual(p.panel.crit,1.)
                for gear in p.pieces:
                    counts = Counter(gear.initial+gear.upgrades)
                    for stat,total in gear.totals:
                        lo,hi = PUBLIC_ROLL[stat]
                        self.assertTrue(lo-1e-8<=total/counts[stat]<=hi+1e-8)

    def test_endpoint_pilot_does_not_promise_zero_games(self):
        self.assertGreater(planning({"n":100,"win_rate_se":0})["per_side"]["0.05"]["power80"],100)
        self.assertGreater(standard_error([0,1,1,0]),0)


if __name__=="__main__":
    unittest.main()
