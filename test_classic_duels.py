"""Hand calculations for the registered duel kits, using only public synthetic panels."""

import unittest
from fractions import Fraction

from action_evaluator import legal_actions
from combat_classics import KITS
from combat_effects import Status
from combat_sim import Battle, OrbRules
from shikigami_registry import registry
from test_combat_mechanics import Scripted, character, fighter, grant


def arena(*units, chance=None):
    return Battle(units, rng=Scripted(), orbs=OrbRules(initial=8), effect_policy=chance)


class OpeningProtectionTests(unittest.TestCase):
    def test_seed_heals_after_damage_and_uses_prior_overheal_before_own_heal(self):
        name = "渺念萤草"
        b = arena(character(name), fighter("友", "A"), fighter("甲", "B"), fighter("乙", "B"))
        self.assertEqual(b._classic.by_key[name].seeds["友"], 2)
        grant(b, "甲", "普攻", "友")
        self.assertEqual(b.hp_of("友"), 935)
        self.assertEqual(b._speed(name), 108)
        b._field.heal("乙", 100)  # Enemy overheal is unrelated.
        b._field.heal(name, 100)
        turn = grant(b, name, "萤光落世")
        self.assertEqual([h.damage for h in turn.hits], [183, 183, 50, 50])
        self.assertEqual(b.hp_of("友"), 970)
        self.assertEqual(b._classic.by_key[name].power, 35)

    def test_fox_starts_fast_but_protection_requires_field(self):
        name = "白藏主"
        b = arena(character(name), fighter("友", "A"), fighter("敌", "B"))
        self.assertEqual(b._speed(name), 160)
        self.assertFalse(b.fields_for(name))
        grant(b, "敌", "普攻", "友")
        self.assertEqual(b.hp_of("友"), 900)
        grant(b, name, "梦山狐影")
        turn = grant(b, "敌", "普攻", "友")
        self.assertEqual((turn.selected_target, turn.hits[0].target), ("友", name))
        self.assertEqual((b.hp_of(name), b.hp_of("友")), (950, 900))

    def test_dream_fox_protects_highest_attacker_and_commander_changes_third_skill(self):
        name = "梦山白藏主"
        for leader, skill in (("晴明", "斩梦刀"), ("神乐", "梦山誓")):
            with self.subTest(leader=leader):
                b = arena(
                    character(name),
                    character(leader),
                    fighter("核", "A", attack=300),
                    fighter("敌", "B", hp=9000),
                )
                self.assertIn("守护之印", b._field.states["核"])
                b.grant_turn(name)
                names = {a.skill_name for a in legal_actions(b)}
                self.assertEqual(names & {"梦山誓", "斩梦刀"}, {skill})
                b.act(skill)
                self.assertIn("符咒·破", b._field.states["敌"])

    def test_taki_opening_shield_and_three_vigil_reduce_crit_before_hp_loss(self):
        name = "泷"
        b = arena(
            character(name, defense=20), fighter("友", "A"), fighter("敌", "B", crit=1.0, crit_damage=2.5)
        )
        self.assertEqual((b.shield_of(name), b._classic.by_key[name].vigil), (150, 3))
        self.assertAlmostEqual(grant(b, "敌", "普攻", "友").damage, 100 * (2.5 - 3 * 0.4))
        turn = grant(b, name, "泷之决荡", "友")
        self.assertEqual(turn.hits[0].damage, 1.5 * 20 * (1 + 3))
        self.assertEqual(b._classic.total("discount", "友"), 2)

    def test_magatsu_curse_returns_45_percent_and_prayer_shields_other(self):
        name = "祸津神"
        b = arena(character(name), fighter("友", "A"), fighter("敌", "B"))
        grant(b, "敌", "普攻", name)
        self.assertEqual((b.hp_of(name), b.hp_of("敌")), (900, 955))
        grant(b, name, "祷言", "友")
        self.assertEqual((b.shield_of("友"), b._classic.by_key[name].layers), (200, 4))
        self.assertAlmostEqual(b._field.states["友"]["祷言·增伤"].effect.damage_factor, 1.4)

    def test_omoikane_opening_pays_current_health_and_gives_fire_then_faith_shield(self):
        name = "思金神"
        b = Battle(
            [character(name), fighter("核", "A", attack=150), fighter("敌", "B")],
            rng=Scripted(),
            orbs=OrbRules(initial=1),
        )
        self.assertEqual((b.hp_of(name), b.shield_of(name), b.orbs_for("A")), (760, 240, 4))
        self.assertIn("智识之火", b._field.states["核"])
        self.assertEqual(b._classic.total("crit_bonus", "核", "敌"), 0.6)
        b._classic.by_key[name].grow(12)
        self.assertEqual((b.shield_of("核"), b.next_actor), (160, "核"))

    def test_stone_quarters_splash_and_target_rewind_do_not_replay_team_orbs(self):
        name = "石长姬"
        b = arena(
            character(name), character("思金神"), fighter("甲", "B", hp=5000), fighter("乙", "B", hp=5000)
        )
        self.assertEqual((b.max_hp_of(name), b.shield_of(name)), (250, 24))
        hits = grant(b, name, "永恒回响", "乙").hits
        self.assertEqual([h.target for h in hits], ["甲", "乙"])
        self.assertAlmostEqual(hits[0].damage, 348)
        self.assertAlmostEqual(hits[1].damage, 678)
        b._orbs["A"].balance = 2
        b.apply_status("甲", "思金神", Status("减益", "debuff", 2))
        grant(b, name, "磐长纪", "思金神")
        self.assertEqual(b.orbs_for("A"), 2)
        self.assertNotIn("减益", b._field.states["思金神"])
        self.assertEqual(registry.public_panels[name], (12839, 3899, 551, 120, 0.1, 1.5))

    def test_stone_remembers_attack_until_third_flower_is_lost_and_rewinds_layers(self):
        n = "石长姬"
        b = arena(character(n), character("祸津神"), fighter("敌", "B", attack=8000, hp=10000))
        b.apply_status(n, n, Status("攻击提升", "buff", 1, attack_factor=1.5))
        grant(b, n, "叩岩", "敌")
        self.assertEqual(b._field.effective_attack(b._units[n]), 150)
        grant(b, "敌", "普攻", n)
        self.assertEqual(b._classic.by_key[n].flowers, 3)
        self.assertEqual(b._field.effective_attack(b._units[n]), 150)
        grant(b, "敌", "普攻", n)
        self.assertEqual(b._field.effective_attack(b._units[n]), 100)
        b._classic.by_key["祸津神"].use(2)
        grant(b, n, "磐长纪", "祸津神")
        self.assertEqual(b._classic.by_key["祸津神"].layers, 7)

    def test_taki_mitigates_a_lethal_opener_and_allows_counterkill(self):
        def duel(fifth):
            b = arena(
                character("天照", key="核心", attack=800),
                character(fifth),
                character("天照", "B", key="先手", crit=1.0, crit_damage=2.5, attack=360),
            )
            grant(b, "先手", "神光", "核心")
            survives = b._field.living("核心")
            if survives:
                grant(b, "核心", "神光", "先手")
            return survives, b.terminal_score("A")

        self.assertEqual(duel("泷"), (True, 1.0))
        self.assertEqual(duel("镰鼬"), (False, None))

    def test_mountain_opens_fire_field_and_heals_with_initial_defense(self):
        name = "云间不见岳"
        b = arena(character(name, defense=100), fighter("友", "A"), fighter("敌", "B"))
        self.assertIn("御神火界", b.fields_for(name))
        b._field.hp["友"] = 100
        grant(b, name, "归山之路")
        self.assertGreaterEqual(b.hp_of("友"), 700)  # 2*DEF heal, plus two 2*DEF rock cores.
        buff = b._field.states["友"]["归山之路"].effect
        self.assertEqual((buff.defense_delta, buff.attack_delta), (25, 25))


class RailAndPressureTests(unittest.TestCase):
    def test_white_menreiki_pulls_quarter_then_repeat_eye_seals_passive(self):
        name = "空相面灵气"
        b = arena(character(name), fighter("友", "A"), fighter("敌", "B"))
        turn = grant(b, name, "梦虚空境", "敌")
        self.assertEqual(turn.selected_target, "敌")
        self.assertEqual(b.gauge_of("友"), Fraction(1, 4))
        self.assertEqual(b._field.states["敌"]["一线目"].effect.defense_factor, 0.8)
        grant(b, name, "梦虚空境", "敌")
        self.assertTrue(b._field.flag("敌", "seals_passive"))

    def test_dai_enma_selected_transform_and_book(self):
        name = "大夜摩天阎魔"
        b = arena(character(name), fighter("友", "A"), fighter("敌", "B"), chance=lambda *_: 1.0)
        turn = grant(b, name, "安魂鬼域", "敌")
        self.assertEqual(turn.hits[0].damage, 256)
        self.assertTrue(b._field.blocked("敌"))
        self.assertEqual(b._classic.by_key[name].book, 600)

    def test_kamaitachi_team_push_attack_resist(self):
        name = "镰鼬"
        b = arena(character(name), fighter("友", "A"), fighter("敌", "B"))
        grant(b, name, "兄弟之绊")
        self.assertEqual(b.gauge_of("友"), Fraction(3, 10))
        self.assertEqual(b._field.effective_attack(b._units["友"]), 125)
        self.assertAlmostEqual(sum(s.effect.resist_delta for s in b._field.states["友"].values()), 0.20)

    def test_moon_opens_four_meter_steps_and_gains_two_glow_after_action(self):
        n = "流光追月神"
        b = Battle(
            [character(n), fighter("友", "A"), fighter("敌", "B")], rng=Scripted(), orbs=OrbRules(initial=3)
        )
        self.assertEqual(b._orbs["A"].progress, 4)
        grant(b, n, "流明", "敌")
        self.assertEqual((b.orbs_for("A"), b._orbs["A"].progress), (6, 2))
        self.assertEqual(b._speed("友"), 106)

    def test_whale_blessing_turns_control_into_ice_and_sea_reduces_cost(self):
        n = "鲸汐千姬"
        b = arena(character(n), fighter("友", "A"), fighter("敌", "B"))
        self.assertIn("永生之海", b.fields_for(n))
        self.assertEqual(b._classic.total("discount", "友"), 1)
        grant(b, n, "鲛人歌", "友")
        self.assertEqual(
            b.apply_status("敌", "友", Status("眩晕", "control", 1, blocks_action=True)), "applied"
        )
        self.assertIn("冰眠", b._field.states["友"])
        self.assertNotIn("眩晕", b._field.states["友"])

    def test_false_orbs_replace_all_fake_three_orb_cast(self):
        n = "言灵"
        b = arena(character(n), fighter("友", "A"), character("天照", side="B"))
        grant(b, n, "真言奥秘")
        self.assertEqual(b._classic.by_key[n].false_fire, 3)
        hp = b.hp_of("友")
        turn = grant(b, "天照", "神圣裁决", "友")
        self.assertEqual(turn.skill, "诳默")
        self.assertEqual(b.hp_of("友"), hp)
        self.assertEqual((b.orbs_for("B"), b._classic.by_key[n].false_fire), (5, 0))

    def test_dice_ghost_counters_the_source_only_on_resist_and_pulls_on_first_control(self):
        b = Battle(
            [
                fighter("佩戴", "A", soul="骰子鬼", effect_resist=1.0),
                fighter("施法", "B"),
                fighter("旁观", "B"),
            ],
            rng=Scripted(0.9, 0.6, 0.99),
        )
        stun = Status("眩晕", "control", 1, blocks_action=True)
        # At 20% base the .9 roll misses even before resistance.
        b.apply_status("施法", "佩戴", stun, base_chance=0.2)
        self.assertEqual(b.hp_of("施法"), 1000)
        # At 100% base and 100% resistance, .6 lands in the resistant half.
        b.apply_status("施法", "佩戴", stun, base_chance=1.0)
        self.assertEqual((b.hp_of("施法"), b.hp_of("旁观")), (850, 1000))
        b.apply_status("施法", "佩戴", stun)
        b.apply_status("施法", "佩戴", stun)
        self.assertEqual(b.gauge_of("佩戴"), Fraction(1, 4))

    def test_maple_assist_uses_leaf_blade_and_keeps_forest(self):
        n = "心狩鬼女红叶"
        b = arena(character(n), fighter("友", "A"), fighter("甲", "B", hp=3000), fighter("乙", "B", hp=3000))
        b._turns.extra_basic(n, "乙", starfire=True)
        self.assertEqual(b._classic.by_key[n].forest, 2)
        self.assertEqual((b.hp_of("甲"), b.hp_of("乙")), (2800, 2800))
        b.advance_gauge("甲", 0.30)
        self.assertEqual(b._classic.by_key[n].ashes["甲"], 3)
        grant(b, n, "叶刃", "乙")
        self.assertEqual(b._classic.by_key[n].forest, 1)


class FateAndTransferTests(unittest.TestCase):
    def test_corrupt_blood_converts_one_point_to_three_unhealable_damage(self):
        n = "入内雀"
        b = arena(character(n, defense=50), fighter("核", "A", attack=250), fighter("敌", "B", attack=10000))
        self.assertIn("附身", b._field.states["核"])
        grant(b, "敌", "普攻", "核")
        self.assertEqual((b.hp_of("核"), b.max_hp_of("核")), (1, 1))
        self.assertEqual(b._classic.by_key[n].blood["核"], 999)
        self.assertEqual(b._classic.absorb("核", 300, "敌"), 300)
        self.assertEqual(b._classic.by_key[n].blood["核"], 899)
        self.assertEqual(b._field.heal("核", 100), 0)

    def test_surf_starts_after_death_no_soul_trigger_no_revive_and_scales(self):
        n = "骁浪荒川之主"
        b = arena(character(n, soul="魅妖"), fighter("友", "A"), fighter("敌", "B", attack=5000))
        grant(b, "敌", "普攻", n)
        self.assertFalse(b.can_revive(n))
        self.assertFalse(b._field.living(n))
        self.assertTrue(b._classic.standing(n))
        hp = b.hp_of("敌")
        b.grant_turn(n)
        b.begin_turn()
        self.assertAlmostEqual(hp - b.hp_of("敌"), 44)
        b.skip_turn()
        b.grant_turn(n)
        b.begin_turn()
        self.assertAlmostEqual(hp - b.hp_of("敌"), 44 + 52.8)
        self.assertFalse(b._field.blocked("敌"))

    def test_snow_revives_frozen_ally_and_consumes_spring_once(self):
        n = "蝉冰雪女"
        b = arena(character(n, defense=100), fighter("友", "A"), fighter("敌", "B", attack=2000))
        self.assertEqual(b.shield_of(n), 585)
        grant(b, "敌", "普攻", "友")
        b.grant_turn(n)
        self.assertIn(("息吹", "友"), {(a.skill_name, a.target_key) for a in legal_actions(b)})
        b.act("息吹", "友")
        self.assertEqual(b.hp_of("友"), 1000)
        self.assertEqual(b._speed("友"), 120)
        self.assertFalse(b._classic.by_key[n].corpses)

    def test_amaterasu_three_group_hits_three_primary_and_copied_multiplier(self):
        n = "天照"
        b = arena(
            character(n),
            fighter("友", "A", attack=200),
            fighter("甲", "B", hp=3000),
            fighter("乙", "B", hp=3000),
        )
        turn = grant(b, n, "神圣裁决", "乙")
        self.assertEqual(sum(h.damage for h in turn.hits if h.target == "乙"), 600)
        self.assertEqual(sum(h.damage for h in turn.hits if h.target == "甲"), 300)
        self.assertEqual(b.gauge_of("友"), Fraction(1, 5))
        before = b.hp_of("甲")
        grant(b, "友", "普攻", "甲")
        self.assertAlmostEqual(before - b.hp_of("甲"), 200 * 0.85 + 100 * 0.70)

    def test_ebisu_transfers_own_soul_only_and_external_seal_suspends_both(self):
        n = "晨晖惠比寿"
        b = arena(
            character(n, soul="魅妖"), fighter("友", "A", soul="地藏像"), fighter("敌", "B", soul="钟灵")
        )
        grant(b, n, "委以重任", "友")
        self.assertEqual(b._field.effective_souls(n), ())
        self.assertEqual(set(b._field.effective_souls("友")), {"魅妖", "地藏像"})
        self.assertEqual(b._field.effective_souls("敌"), ("钟灵",))
        b.apply_status("敌", "友", Status("外部封印", "debuff", 1, seals_soul=True))
        self.assertEqual(b._field.effective_souls("友"), ())

    def test_sparrow_possession_delays_surf_until_arakawa_really_dies(self):
        surf, sparrow = "骁浪荒川之主", "入内雀"
        b = arena(character(surf), character(sparrow, defense=50), fighter("敌", "B", attack=6000))
        grant(b, "敌", "普攻", surf)
        self.assertFalse(b._classic.standing(surf))
        self.assertEqual(b.hp_of(surf), 1.0)
        grant(b, "敌", "普攻", surf)
        self.assertTrue(b._classic.standing(surf))
        self.assertFalse(b.can_revive(surf))

    def test_all_twenty_ship_public_panels_and_non_basic_playable_effects(self):
        self.assertEqual(len(KITS), 20)
        for name in KITS:
            with self.subTest(name=name):
                rows = registry.skills_of(name, skill_level="max")
                self.assertTrue(any(row["slot"] >= 2 and row["effects"] for row in rows))
                self.assertEqual(len(registry.public_panels[name]), 6)


class ClassicDraftTests(unittest.TestCase):
    def test_supplemented_plan_keeps_unique_items_and_exposes_unplanned_instances(self):
        import json, sqlite3
        from contextlib import closing
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        from draft_benchmarks import digest
        from inventory_plans import PLAN_NAME, RESERVE_NAME, recommended_pool
        from match_loadouts import Worn
        from soul_inference import Panel
        from test_soul_optimizer import BASE as inherent
        from test_stripped_inventory import piece

        with TemporaryDirectory() as directory:
            root = Path(directory)
            inventory, catalog, plan = root / "gear.db", root / "catalog.db", root / PLAN_NAME
            catalog.touch()
            with closing(sqlite3.connect(inventory)) as db, db:
                db.execute("CREATE TABLE inventory_snapshot(account_key,selected_data_sha256)")
                db.execute("INSERT INTO inventory_snapshot VALUES('fixture','revision')")
            kits = [tuple(piece(i, label, "生命套", 2) for i in range(1, 7)) for label in ("base", "extra")]
            roster = [
                Worn(key, name, "待配御魂", Panel(*inherent.naked))
                for key, name in (("base", "白藏主"), ("extra", "泷"), ("future", "渺念萤草"))
            ]
            inv = SimpleNamespace(
                items=kits[0] + kits[1],
                pool=roster,
                bases={w.key: inherent for w in roster},
                bonuses={"生命套": ("hp_rate", 0.15)},
                worn={w.key: () for w in roster},
            )
            rows = [dict(hero="base", pieces=[g.key for g in kits[0]])]
            saved = dict(account="fixture", snapshot="revision", main=["base"], outfits=rows)
            plan.write_text(json.dumps(saved), encoding="utf8")
            supplement = dict(
                account="fixture",
                snapshot="revision",
                baseline=digest(rows),
                outfits=[dict(hero="extra", pieces=[g.key for g in kits[1]])],
            )
            aux = plan.with_name(RESERVE_NAME)
            with patch("inventory_plans.load_inventory", return_value=inv):
                aux.write_text(json.dumps(supplement), encoding="utf8")
                self.assertEqual(
                    [w.soul for w in recommended_pool(inventory, catalog, "fixture", plan)],
                    ["生命套", "生命套", "待配御魂"],
                )
                supplement["outfits"][0]["pieces"][0] = kits[0][0].key
                aux.write_text(json.dumps(supplement), encoding="utf8")
                with self.assertRaises(ValueError):
                    recommended_pool(inventory, catalog, "fixture", plan)
                supplement["baseline"] = "superseded"
                aux.write_text(json.dumps(supplement), encoding="utf8")
                self.assertEqual(
                    [w.soul for w in recommended_pool(inventory, catalog, "fixture", plan)],
                    ["生命套", "待配御魂", "待配御魂"],
                )

    def test_two_burst_teams_carry_a_supported_defender_into_both_shortlists(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from time import perf_counter
        from draft_live import prepare
        from draft_advisor import BASE
        from test_live_draft_deadline import board, fixture

        defenses = ("白藏主", "梦山白藏主", "泷")
        with TemporaryDirectory() as directory:
            advisor = fixture(Path(directory), defenses)
            for reveal in (("葛叶", "封阳君", "平将门"), ("空相面灵气", "因幡辉夜姬", "天照")):
                advisor.definitions = [
                    dict(
                        id="public",
                        name="开局速攻",
                        memory_weight=1,
                        opening_threat=dict(reveals=reveal, first_speed=[275, 280], tag="防秒"),
                    )
                ]
                advisor.templates = [("开局速攻", (*reveal, "神启荒", "不见岳"))]
                for allies in (BASE, (*BASE, "封阳君")):
                    start = perf_counter()
                    screen = prepare(advisor, board(reveal, allies), use_cache=False)
                    self.assertLess(perf_counter() - start, 1.8)
                    self.assertTrue(set(defenses) <= {card.species for card, _ in screen.entries})
                    self.assertTrue(all(advisor.model_for(n) == n for n in reveal))


if __name__ == "__main__":
    unittest.main()
