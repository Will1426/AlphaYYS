"""Hand-calculated level-one combat fixtures. All panel totals below are synthetic."""
from dataclasses import replace
from pathlib import Path
import random
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from check_opensource_clean import public_path, scan
from combat_declarations import compile_skill
from combat_effects import DuelModifiers, Status
from combat_sim import Battle, OrbRules, SingleHit, Unit
from shikigami_registry import Registry, registry

ROOT = Path(__file__).resolve().parent
ATTACK = SingleHit("普攻",1,0)
PANEL = dict(hp=1000,attack=100,defense=0,speed=100,crit=0,crit_damage=1.5)


def fighter(key,side,speed,**kw):
    return Unit(key,side,skills=(ATTACK,),**{**PANEL,"speed":speed,**kw})


def character(name,side,speed,**kw):
    return registry.build_unit(name,side=side,**{**PANEL,"speed":speed,**kw})


def declaration(name,kind,scope,effects,**kw):
    return dict(name=name,kind=kind,scope=scope,slot=1,cost=0,triggers=[],effects=effects,
                source="https://example.org/synthetic-test",**kw)


class RegistryTests(unittest.TestCase):
    def test_all_files_build_units_without_reading_databases(self):
        from unittest.mock import patch
        with patch("sqlite3.connect",side_effect=AssertionError("database access")):
            kits = Registry()
            for name in kits.names:
                unit = kits.build_unit(name,side="A",**PANEL)
                self.assertEqual(unit.species,name)
                self.assertTrue(any(s.castable for s in unit.skills))
                self.assertTrue(all(s.source for s in unit.skills))
            self.assertIn("刻界牌",[s["name"] for s in kits.skills_of("刻世命")])

    def test_drop_in_discovery_and_failed_reload_is_atomic(self):
        raw = declaration("示例普攻","basic","enemy",[dict(type="basic",multipliers=[1])])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"_忽略.py").write_text("raise AssertionError()",encoding="utf8")
            (root/"原型.py").write_text("UNIT_NAME='原型'\nSKILLS="+repr([raw]),encoding="utf8")
            kits = Registry(root)
            (root/"新角色.py").write_text("UNIT_NAME='新角色'\nSKILLS="+repr([raw]),encoding="utf8")
            kits.reload()
            self.assertEqual(kits.build_unit("新角色",side="A",**PANEL).skills[0].name,"示例普攻")
            kits.skills_of("原型")[0]["effects"].clear()
            self.assertTrue(kits.build_unit("原型",side="B",**PANEL).skills[0].castable)
            bad = root/"错误.py"
            bad.write_text("UNIT_NAME='别名'\nSKILLS=[]",encoding="utf8")
            with self.assertRaisesRegex(ValueError,"UNIT_NAME"):
                kits.reload()
            self.assertEqual(set(kits.names),{"原型","新角色"})
            bad.write_text("UNIT_NAME='错误'\nSKILLS="+repr([raw,raw]),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                kits.reload()

    def test_reject_malformed_atoms_and_scopes(self):
        good = declaration("技能","active","all_enemies",[dict(type="damage",multipliers=[1])])
        for change in [
            dict(source=" "),dict(scope="everyone"),dict(cost=True),dict(effects=[]),
            dict(effects=[dict(type="heal",ratio=.2)]),dict(effects=[dict(type="seal",turns=2)]),
            dict(effects=[dict(type="push",fraction=float("nan"))]),
            dict(effects=[dict(type="damage",multipliers=[False])]),
            dict(effects=[dict(type="damage",multipliers=[1],splash=True,splash_multiplier=.5)]),
            dict(triggers=[dict(phase="maybe",who="self",effects=[])]),
            dict(effects=[dict(type="pull",fraction=.3,unrecognized=True)]),
            dict(effects=[dict(type="swap_gauge")]),
            dict(selection_scope="enemy",effects=[dict(type="damage_share",fraction=.2)]),
            dict(effects=[dict(type="push",fraction=.3,exclude_kinds=["unsourced-role"])]),
        ]:
            with self.subTest(change=change), self.assertRaises((ValueError,TypeError)):
                compile_skill({**good,**change})

    def test_publication_includes_new_modules_and_rejects_forced_binary(self):
        self.assertTrue(public_path("shikigami/刻世命.py"))
        for name in ("shikigami/图.png","shikigami/private/a.py","private/刻世命.py"):
            self.assertFalse(public_path(name))
        if not shutil.which("git"):
            self.skipTest("Git unavailable")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy2(ROOT/".gitignore",root/".gitignore")
            shutil.copytree(ROOT/"shikigami",root/"shikigami",ignore=shutil.ignore_patterns("__pycache__"))
            subprocess.run(["git","init","-q",str(root)],check=True)
            subprocess.run(["git","-C",str(root),"add","."],check=True,capture_output=True)
            clean = scan(root,True)
            self.assertEqual(clean["violations"],[])
            self.assertEqual(clean["files"],len(list((ROOT/"shikigami").glob("*.py")))+1)
            (root/"shikigami"/"截图.png").write_bytes(b"\x89PNG\r\n")
            subprocess.run(["git","-C",str(root),"add","-f","shikigami/截图.png"],check=True)
            self.assertEqual(scan(root,True)["violations"][0][0],"shikigami/截图.png")


class DeclaredBattleTests(unittest.TestCase):
    def test_fengyang_selected_and_splash_each_segment_once(self):
        b = Battle([character("封阳君","A",400),fighter("乙","B",80,defense=300),fighter("甲","B",90)])
        with self.assertRaises(ValueError):
            b.act("望月星河")
        turn = b.act_observed(dict(skill="望月星河",command_target=dict(mode="select_unit",side="enemy",slot_id=2),
                                   effect_scope="all_enemies"),{("enemy",2):"甲"})
        self.assertEqual((turn.selected_target,turn.affected_targets,turn.effect_scope),("甲",("乙","甲"),"all_enemies"))
        self.assertEqual((b.hp_of("甲"),b.hp_of("乙"),turn.orbs_after_cost),(925,962.5,3))
        self.assertEqual([h.segment for h in turn.hits],[1,1,2,2,3,3])
        self.assertEqual(b.stance_of("封阳君"),"晴空")
        with self.assertRaises(ValueError):
            b.act("望月星河","甲")
        b.act("龙韬豹略")
        self.assertEqual(b.stance_of("封阳君"),None)
        self.assertEqual(b.gauge_of("封阳君"),.5)

    def test_distinct_primary_and_splash_ratios_and_true_damage(self):
        effect = dict(type="damage",multipliers=[1,.5],splash=True,splash_multiplier=[.25,.1],
                      true_damage=True)
        skill = compile_skill(declaration("溅射","active","all_enemies",[effect],selection_scope="enemy"))
        a = replace(fighter("甲","A",200),skills=(skill,))
        b = Battle([a,fighter("乙","B",40,shield=100,defense=300),fighter("丙","B",40,defense=300)])
        turn = b.act("溅射","乙")
        self.assertEqual((b.hp_of("乙"),b.hp_of("丙"),b.shield_of("乙")),(850,965,100))
        self.assertEqual(turn.selected_target,"乙")

    def test_enemy_silence_and_morph_are_independent_and_disallow_active_cast(self):
        enemy = character("葛叶","B",90)
        b = Battle([character("阎魔","A",100),enemy],rng=random.Random(0))
        b.act("怨魂重压","葛叶")
        self.assertEqual(b.hp_of("葛叶"),1000-211*1.5)  # 驰魂：敌方无白色小鬼
        self.assertEqual([(s.name,s.turns) for s in b.statuses_for("葛叶")],[("沉默",2)])
        with self.assertRaisesRegex(ValueError,"Silence"):
            b.act("狐影阵")
        self.assertEqual(b.act("狐言","阎魔").damage,100)

    def test_pull_and_opponent_post_turn_only_once(self):
        b = Battle([character("葛叶","A",200),fighter("友","A",100),fighter("敌","B",120)])
        b.act("渡灵","友")
        self.assertAlmostEqual(float(b.gauge_of("友")),.5+.3)  # 2026-11-11 渡灵
        self.assertEqual(b.next_actor,"友")
        b = Battle([fighter("敌","B",200),character("千姬","A",100)])
        b.begin_turn()
        b.begin_turn()
        b.act("普攻","千姬")
        self.assertAlmostEqual(float(b.gauge_of("千姬")),.6)
        self.assertEqual(len(b.trigger_log),1)

    def test_shuten_self_click_push_enters_stance_and_real_splash(self):
        b = Battle([character("鬼王酒吞童子","A",200),fighter("乙","B",100,defense=300),fighter("丙","B",80)])
        with self.assertRaises(ValueError):
            b.act("天火怒焱","乙")
        t = b.act("天火怒焱","鬼王酒吞童子")
        self.assertEqual((t.selected_target,t.affected_targets),("鬼王酒吞童子",("乙","丙")))
        self.assertAlmostEqual(float(b.gauge_of("乙")),.2)
        self.assertEqual(b.stance_of("鬼王酒吞童子"),"鬼王姿态")
        follow = b.act("烈焰焚天","乙")
        self.assertAlmostEqual(b.hp_of("乙"),1000-98*1.24)  # 灼烧后大妖之力
        self.assertEqual(b.hp_of("丙"),976.)  # 3414 truncates 98 * 1.24 * .2
        self.assertEqual(follow.affected_targets,("乙","丙"))
        self.assertEqual(b.apply_status("乙","鬼王酒吞童子",Status("晕","control",1,blocks_action=True)),"immune")

    def test_pre_turn_flower_is_not_an_active_turn_and_can_preempt_a_dead_actor(self):
        b = Battle([fighter("快","B",200),character("彼岸花","A",100)])
        self.assertEqual(b.begin_turn(),"快")
        self.assertAlmostEqual(b.hp_of("快"),883)  # 100 * 39% * 3.
        b.begin_turn()
        self.assertEqual(b.hp_of("快"),883)
        self.assertEqual(b.act("普攻","彼岸花").damage,100)
        b = Battle([fighter("快","B",200,hp=50),character("彼岸花","A",100)])
        turn = b.act("普攻","彼岸花")
        self.assertTrue(turn.skipped)
        self.assertEqual((turn.orbs_after_cost,b.hp_of("彼岸花"),b.next_actor),(4,1000,None))

    def test_ratio_shield_heal_and_modifiers_use_public_bases(self):
        profiles = {"fixture":DuelModifiers(max_hp=2,shield=.5,healing=.5)}
        b = Battle([character("禅心云外镜","A",200),fighter("友","A",50,hp=600),
                    fighter("敌","B",30)],rank="fixture",rank_profiles=profiles)
        turn=b.act("万法皆空")
        self.assertEqual((turn.selected_target,turn.affected_targets),(None,("禅心云外镜","友")))
        self.assertEqual((b.hp_of("友"),b.shield_of("友"),b.shield_of("禅心云外镜")),(600,300,500))
        b=Battle([character("梦引蝴蝶精","A",100),fighter("友","A",30,hp=500),
                  fighter("敌","B",150,attack=300)],rank="fixture",rank_profiles=profiles)
        b.act("普攻","友")
        t=b.act("梦引之声","友")
        self.assertEqual(b.hp_of("友"),800)  # max 1000, -300 + 1000*.20*.50.
        self.assertEqual(t.selected_target,"友")
        self.assertEqual(t.affected_targets,("梦引蝴蝶精","友"))

    def test_seal_pauses_and_restores_soul_after_two_recipient_turns(self):
        b = Battle([character("般若","A",200),fighter("首领","B",150,soul="招财猫")],rng=random.Random(4))
        b.act("鬼之假面","首领")
        self.assertIsNone(b.active_soul("首领"))
        b.act("普攻","般若")
        self.assertEqual(b.orbs_for("B"),4)
        b.grant_turn("首领")
        b.act("普攻","般若")
        self.assertEqual(b.active_soul("首领"),"招财猫")
        self.assertEqual(b.orbs_for("B"),4)

    def test_kagura_duel_swaps_positions_pve_extra_is_not_natural(self):
        units = [character("神乐","A",200),fighter("友","A",100),fighter("敌","B",120)]
        b=Battle(units)
        t=b.act("通灵·疾风","友")
        self.assertEqual((t.selected_target,b.gauge_of("神乐"),b.gauge_of("友")),("友",.5,1))
        following=b.act("普攻","敌")
        self.assertTrue(following.natural)
        self.assertEqual(t.time,following.time)
        b=Battle(units,mode="pve")
        t=b.act("通灵·疾风","友")
        following=b.act("普攻","敌")
        self.assertFalse(following.natural)
        self.assertEqual((following.time,b.gauge_of("友")),(t.time,.5))

    def test_field_orb_reserve_and_input_validation(self):
        b=Battle([character("因幡辉夜姬","A",200),character("葛叶","A",150),
                  fighter("敌","B",90)],orbs=OrbRules(initial=2))
        with self.assertRaises(ValueError):
            b.act("愿满夜","因幡辉夜姬")
        t=b.act("愿满夜")
        self.assertEqual((t.selected_target,t.affected_targets,b.fields_for("因幡辉夜姬")),(None,(),{"愿满夜":1}))
        self.assertEqual((b.orbs_for("A"),b.reserve_for("因幡辉夜姬","愿力")),(0,3))
        b.act("狐影阵")
        self.assertEqual((b.hp_of("敌"),b.reserve_for("因幡辉夜姬","愿力")),(820,0))

    def test_seimei_shared_barrier_does_not_multiply_by_team_size(self):
        b=Battle([character("晴明","A",200),fighter("友","A",80),
                  fighter("敌","B",150,attack=150)])
        t=b.act("言灵·守")
        self.assertEqual((t.scope,t.selected_target,t.affected_targets),("field",None,()))
        hit=b.act("普攻","友").hits[0]
        self.assertEqual(b.fields_for("晴明"), {})
        self.assertEqual((hit.absorbed,b.hp_of("友")),(100,950))
        b.grant_turn("敌")
        self.assertEqual(b.act("普攻","晴明").hits[0].absorbed,0)

    def test_awakened_new_unit_primary_and_time_limited_seal(self):
        b=Battle([character("刻世命","A",200),fighter("敌","B",80,soul="狂骨"),fighter("乙","B",70)])
        b.act("刻界牌","敌")
        self.assertEqual(b.hp_of("敌"),900)
        b.act("心界","敌")
        self.assertEqual(b.shield_of("刻世命"),120)
        self.assertIsNone(b.active_soul("敌"))
        b.act("普攻","刻世命")
        self.assertEqual(b.active_soul("敌"),"狂骨")

    def test_orbs_once_per_side_and_cap(self):
        rows=[dict(type="orbs",amount=1), dict(type="orbs",amount=1,recipient="all_allies"),
              dict(type="orbs",amount=-9,recipient="all_enemies")]
        skill=compile_skill(declaration("收支","active","field",rows))
        b=Battle([replace(fighter("甲","A",200),skills=(skill,)),fighter("友","A",45),fighter("敌","B",99)])
        turn = b.act("收支")
        self.assertEqual((b.orbs_for("A"), b.orbs_for("B"), turn.affected_targets), (6, 0, ()))
        b.grant_turn("甲")
        b.act("收支")
        b.grant_turn("甲")
        b.act("收支")
        self.assertEqual(b.orbs_for("A"), 8)

    def test_visible_natural_arrival_and_new_lap_pull_are_both_preserved(self):
        b = Battle([character("封阳君", "A", 200), fighter("乙", "B", 80)])
        b.begin_turn()
        self.assertEqual(b.gauge_of("封阳君"), 1)
        b.advance_gauge("封阳君", .1)
        self.assertEqual(b.gauge_of("封阳君"), 1)
        b.act("龙韬豹略")
        self.assertAlmostEqual(float(b.gauge_of("封阳君")), .6)

    def test_stance_mitigation_and_primary_mark(self):
        b = Battle([character("封阳君", "A", 200), fighter("甲", "B", 180), fighter("乙", "B", 150)])
        turn = b.act("望月星河", "甲")
        self.assertEqual((turn.selected_target, turn.affected_targets), ("甲", ("甲", "乙")))
        self.assertEqual([s.name for s in b.statuses_for("甲")], ["通缉"])
        self.assertEqual(b.statuses_for("乙"), ())
        self.assertEqual(b.act("普攻", "封阳君").damage, 50)
        b.grant_turn("封阳君")
        b.act("龙韬豹略")
        b.grant_turn("乙")
        self.assertEqual(b.act("普攻", "封阳君").damage, 100)

    def test_shields_expire_on_the_caster_and_ignore_summons(self):
        b = Battle([character("禅心云外镜", "A", 200), fighter("友", "A", 100),
                    fighter("召唤物", "A", 40, unit_kind="summon"), fighter("敌", "B", 40)])
        t = b.act("万法皆空")
        self.assertEqual(t.affected_targets, ("禅心云外镜", "友"))
        self.assertEqual(b.hp_of("召唤物"), 1000)
        for _ in range(2):
            b.grant_turn("友")
            b.act("普攻", "敌")
        self.assertEqual(b.shield_of("友"), 500)
        for expected in (500, 0):
            b.grant_turn("禅心云外镜")
            b.act("水无垠", "敌")
            self.assertEqual(b.shield_of("友"), expected)

    def test_transferred_slot_can_change_and_expire_while_sealed(self):
        b = Battle([fighter("受方", "A", 200, soul="招财猫"), fighter("来源", "A", 80), fighter("敌", "B", 50)])
        b.apply_status("敌", "受方", Status("封印", "debuff", 1, seals_soul=True))
        b.set_effective_soul("受方", "破势", turns=1, source="来源")
        self.assertIsNone(b.active_soul("受方"))
        self.assertEqual(b.act("普攻", "敌").damage, 100)
        self.assertEqual(b.active_soul("受方"), "破势")
        b.grant_turn("受方")
        self.assertEqual(b.act("普攻", "敌").damage, 140)
        b.apply_status("敌", "受方", Status("再次封印", "debuff", 1, seals_soul=True))
        b.grant_turn("来源")
        b.act("普攻", "敌")
        self.assertIsNone(b.active_soul("受方"))
        b.grant_turn("受方")
        self.assertEqual(b.act("普攻", "敌").damage, 100)
        self.assertEqual(b.active_soul("受方"), "招财猫")

    def test_unmodeled_branch_does_not_charge_or_advance_and_rollover_does_not_hit_summons(self):
        b = Battle([character("刻世命", "A", 200), fighter("怪物", "B", 80, unit_kind="monster")], mode="pve")
        for skill in ("心界", "无界拓印"):
            with self.assertRaises(ValueError):
                b.act(skill, "怪物")
        self.assertEqual((b.next_actor, b.orbs_for("A")), ("刻世命", 4))
        b = Battle([fighter("召唤物", "B", 200, unit_kind="summon"), character("千姬", "A", 100)])
        b.act("普攻", "千姬")
        self.assertEqual((b.gauge_of("千姬"), b.trigger_log), (.5, ()))

    def test_splash_zero_and_guard_do_not_create_extra_primary_recipients(self):
        skill = compile_skill(declaration("溅射", "active", "all_enemies", [
            dict(type="damage", multipliers=[1], splash=True, splash_multiplier=0)], selection_scope="enemy"))
        b = Battle([replace(fighter("施", "A", 200), skills=(skill,)), fighter("乙", "B", 80), fighter("丙", "B", 50)])
        t = b.act("溅射", "丙")
        self.assertEqual((t.selected_target, t.affected_targets), ("丙", ("丙",)))

    def test_dream_discount_and_damage_reduction(self):
        b=Battle([character("神无月","A",200),character("葛叶","A",150),
                  fighter("敌","B",180)],orbs=OrbRules(initial=2))
        b.act("美梦赐予","葛叶")
        self.assertEqual(b.act("普攻","葛叶").damage,60)
        b.act("狐影阵")
        self.assertEqual((b.orbs_for("A"),b.hp_of("敌")),(0,1000-180*1.12))
        self.assertEqual(b.statuses_for("葛叶")[0].charges,1)


if __name__ == "__main__":
    unittest.main()

