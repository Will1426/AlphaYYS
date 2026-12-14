"""Numeric regression tests for the public ladder roster, equipment, and recall."""
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from combat_effects import Status
from combat_sim import Battle, OrbRules, SingleHit
from combat_souls import SOUL_IDS
from draft_advisor import Advisor, BASE, Draft
from draft_live import prepare, refine
from ladder_profiles import PROFILES
from ladder_recall import eligible_instances, recall_scores
from match_loadouts import EnemySeat, Worn
from shikigami_registry import registry
from soul_inference import Panel
from test_classic_duels import arena
from test_combat_mechanics import Scripted, character, fighter, grant


class LadderSoulTests(unittest.TestCase):
    def test_jade_charges_one_extra_only_when_can_pay(self):
        source=replace(fighter('甲','A',soul='海月火玉',speed=200),skills=(SingleHit('妖术',1,3),))
        for initial,cost,expect in ((4,4,140),(3,3,100)):
            battle=Battle((source,fighter('乙','B')),orbs=OrbRules(initial=initial),rng=Scripted())
            turn=battle.act('妖术','乙')
            self.assertEqual(turn.orbs_before-turn.orbs_after_cost,cost)
            self.assertAlmostEqual(turn.damage,expect)

    def test_needle_independent_cap_and_noncritical_exclusion(self):
        h=SimpleNamespace(critical=True,segment=1,damage=5)
        for max_hp,expected in ((1000,100),(3000,120)):
            b=arena(fighter('甲','A',soul='针女'),fighter('乙','B',hp=max_hp,defense=1000))
            with patch.object(b._souls,'roll',return_value=True) as roll:
                bonus=b._souls.after_contact(b,b._units['甲'],'乙',h,set())
                self.assertAlmostEqual(bonus.hp_loss,expected)
                self.assertIsNone(b._souls.after_contact(b,b._units['甲'],'乙',
                                  SimpleNamespace(critical=False,damage=4),set()))
                roll.assert_called_once_with('甲',.40)

    def test_return_incense_taunt_modifier_and_stun(self):
        chances=[]
        def apply(base,*_):
            chances.append(base)
            return 1.
        b=arena(fighter('甲','A'),fighter('乙','B',soul='返魂香'),chance=apply)
        for taunt,expected in ((False,.25),(True,.10)):
            if taunt:b._field.put_status('甲',Status('嘲讽','control',1),1.)
            b._souls.after_contact(b,b._units['甲'],'乙',SimpleNamespace(damage=5,critical=False),set())
            self.assertAlmostEqual(chances[-1],expected)
            self.assertTrue(b._field.blocked('甲'))

    def test_sun_push_30_percent_and_positive_state_bonus(self):
        b=arena(fighter('甲','A',soul='日女巳时'),fighter('乙','B'))
        for buff,chance in ((False,.20),(True,.30)):
            b._gauges['乙'].position=Fraction(8,10)
            if buff:b._field.put_status('乙',Status('加防','buff',1),1.)
            with patch.object(b._souls,'roll',return_value=True) as roll:
                b._souls.after_contact(b,b._units['甲'],'乙',SimpleNamespace(damage=5,critical=False),set())
                roll.assert_called_once_with('甲',chance)
            self.assertAlmostEqual(float(b.gauge_of('乙')),.5)

    def test_wood_only_one_orb_for_multiple_contacts_and_wearers(self):
        b=arena(fighter('甲','A'),fighter('乙','B',soul='木魅'),fighter('丙','B',soul='木魅'))
        seen=set()
        with patch.object(b._souls,'roll',return_value=True) as roll:
            for target in ('乙','丙','乙'):
                b._souls.after_contact(b,b._units['甲'],target,SimpleNamespace(damage=5,critical=False),seen)
        self.assertEqual(b.orbs_for('A'),7)
        roll.assert_called_once_with('乙',.25)

    def test_echo_assist_basic_uses_other_wearer_once(self):
        b=arena(fighter('甲','A'),fighter('助','A',soul='应声虫'),fighter('乙','B'))
        with patch.object(b._souls,'roll',return_value=True) as roll:
            grant(b,'甲','普攻','乙')
        self.assertEqual(b.hp_of('乙'),800)
        roll.assert_called_once_with('助',.20)


class LadderKitTests(unittest.TestCase):
    def test_all_public_profiles_have_a_real_set_and_executable_spell(self):
        self.assertEqual(len(registry.names),88)
        self.assertEqual(len(SOUL_IDS),22)
        self.assertEqual(set(PROFILES),{n for n in registry.names if registry.kind_of(n)=='shikigami'})
        for n,p in PROFILES.items():
            with self.subTest(role=n):
                self.assertTrue(p.sets and set(p.sets)<=SOUL_IDS.keys())
                self.assertTrue(p.counters)

    def test_cocoon_pays_three_and_shields_fifteen_percent(self):
        name='笼梦祸津神'
        b=arena(character(name),fighter('友','A',hp=2000),fighter('敌','B'))
        self.assertEqual(b.orbs_for('A'),5)
        self.assertEqual((b.shield_of('友'),b.shield_of(name)),(150,150))
        b._classic.by_key[name].before('友')
        self.assertEqual(b.hp_of('友'),1000)

    def test_hannya_nine_masks_seal_both_and_reduce_speed(self):
        name='御怨般若'
        b=arena(character(name),fighter('敌','B',soul='招财猫'))
        kit=b._classic.by_key[name]
        self.assertFalse(kit.allowed('积重难返',None))
        kit.gain(3)
        grant(b,name,'积重难返')
        self.assertTrue(b._field.flag('敌','seals_passive'))
        self.assertFalse(b._field.has_soul('敌','招财猫'))
        self.assertAlmostEqual(b._speed('敌'),80)

    def test_season_self_loss_and_guaranteed_noncrit(self):
        name='季'
        b=arena(character(name,crit=1.,crit_damage=2.),fighter('乙','B',hp=5000))
        self.assertEqual(b.hp_of(name),760)
        self.assertEqual(b._classic.by_key[name].outgoing(name),1.5)
        self.assertFalse(grant(b,name,b._units[name].skills[0].name,'乙').hits[0].critical)

    def test_white_mirror_cleanse_and_heal_by_defense(self):
        b=arena(character('云外镜',defense=30),fighter('友','A'),fighter('敌','B'))
        b._field.hp['友']=200
        b._field.put_status('友',Status('中毒','debuff',1),1.)
        grant(b,'云外镜','苦海浮生','友')
        self.assertNotIn('中毒',b._field.states['友'])
        self.assertAlmostEqual(b.hp_of('友'),308)

    def test_lu_soul_is_155_percent_for_three_attacks(self):
        b=arena(character('龙吟铃鹿御前'),fighter('友','A'),fighter('敌','B',hp=5000))
        for expected in (155.,155.,155.,100.):
            self.assertAlmostEqual(grant(b,'友','普攻','敌').damage,expected)

    def test_phoenix_ember_protects_but_cannot_win_alone(self):
        b=arena(character('百羽凤凰火'),fighter('友','A'),fighter('敌','B',attack=2000))
        grant(b,'敌','普攻','百羽凤凰火')
        self.assertIn('百羽凤凰火',b._field.ember_forms)
        self.assertEqual(b._speed('百羽凤凰火'),200)
        self.assertEqual(b.terminal_score('A'),None)
        grant(b,'敌','普攻','百羽凤凰火')
        self.assertEqual(b.hp_of('百羽凤凰火'),1.)
        grant(b,'敌','普攻','友')
        self.assertEqual(b.terminal_score('A'),0.)

    def test_mikami_sword_unlock_changes_crit_and_defense_ignore(self):
        b=arena(character('市加美'),fighter('乙','B',hp=3000))
        kit=b._classic.by_key['市加美']
        self.assertEqual((kit.crit_delta('市加美','乙'),kit.defense_ignore('市加美')),(0,0))
        kit.phantoms=5
        self.assertEqual((kit.crit_delta('市加美','乙'),kit.defense_ignore('市加美')),(.5,350))

    def test_immediately_cleansed_mark_does_not_get_a_new_clock(self):
        battle = arena(character('浮世青行灯'), fighter('敌','B'))
        lamp = battle._classic.by_key['浮世青行灯']
        def cleanse(event, *args):
            if event == 'negative':
                battle.dispel('敌','掠火')
        with patch.object(battle._classic,'emit',side_effect=cleanse):
            lamp.burn('敌')
        self.assertNotIn('掠火',battle._field.states['敌'])
        lamp.burn('敌')
        self.assertEqual(battle._field.states['敌']['掠火'].clock_owner,'敌')

    def test_guardian_stops_distributing_debuff_if_owner_dies_mid_resolution(self):
        owner = '神乐'
        battle = arena(character(owner,loadout=('伞击','天狐神火')),
                       fighter('甲','B'),fighter('乙','B'))
        original = battle.apply_status
        targets = []
        def counterattack(source, target, status, **kwargs):
            targets.append(target)
            result = original(source,target,status,**kwargs)
            battle._field.hp[source] = 0
            return result
        battle._guardians.pending.append((owner,'fox'))
        with patch.object(battle,'apply_status',side_effect=counterattack):
            battle._guardians.resolve()
        self.assertEqual(targets,['甲'])
        self.assertIn('天狐神火·破防',battle._field.states['甲'])
        self.assertNotIn('天狐神火·破防',battle._field.states['乙'])

    def test_core_hit_uses_finite_legal_speed_skill_rolls(self):
        p=Panel(12500,2750,430,115,.1,1.5)
        s=EnemySeat('言灵','钟灵',('speed','effect_hit','hp_rate'),(225,245))
        trials=[s.draw(p,Random(i)) for i in range(64)]
        self.assertGreaterEqual(mean(v.panel.effect_hit for v in trials),1.30)
        for v in trials:
            self.assertTrue(225<=v.panel.speed<=245.001)
            self.assertTrue(all(len(piece.upgrades)==5 for piece in v.pieces))


class LadderRecallTests(unittest.TestCase):
    def test_deep_equipped_specialist_scored_on_fourth_and_fifth(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            p=Panel(16000,3700,500,225,.8,1.7)
            names=list(BASE)+[n for n in PROFILES if n not in BASE and n not in ('三尾狐','铁鼠','入内雀')][:29]+['入内雀']
            pool=tuple(Worn(str(i),n,'薙魂',p,i if i<5 else None) for i,n in enumerate(names))
            a=Advisor(pool,catalog=path/'empty',memory=path/'mem',table=path/'book')
            a.custom_pool=False
            key=pool[-1].key
            reveal=('神无月','龙珏','平将门',None,None)
            a.recall_index={'scenarios':[dict(enemy=list(reveal[:3])+['荒骷髅','鬼王酒吞童子'],ban=None,scores={key:2})]}
            for allies in ((*BASE,None,None),(*BASE,names[3],None)):
                d=Draft(ally=allies,enemy=reveal)
                start=monotonic()
                entries=list(a.lineups(d,live=True))
                self.assertLessEqual(len(entries),16)
                self.assertIn(key,[w.key for w,*_ in entries])
                board=prepare(a,d,use_cache=False)
                self.assertIn(key,[c.instance for c,_ in board.entries])
                result=refine(a,d,board,start+.30)
                self.assertTrue(result)
                self.assertLess(monotonic()-start,1.8)
                self.assertFalse(recall_scores(replace(d,mode='ban',bans=('龙珏',None)),a.recall_index))

    def test_two_measured_builds_reach_refinement_but_share_one_display_slot(self):
        p = Panel(16000,3700,500,225,.8,1.7)
        names = (*BASE,'神启荒','神启荒','言灵','阎魔','月读','般若')
        items = tuple(Worn(str(i),name,'薙魂' if i != 4 else '伤魂鸟',p)
                      for i,name in enumerate(names))
        reveal = ('神无月','龙珏','平将门',None,None)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = Advisor(items,catalog=root/'no-catalog',memory=root/'memory',table=root/'table')
            a.recall_index = {'scenarios':[dict(enemy=list(reveal[:3]),ban=None,
                                               scores={'3':2.,'4':1.9,'5':1.8,'6':1.7})]}
            d = Draft(ally=(*BASE,None,None),enemy=reveal)
            screen = prepare(a,d,use_cache=False)
            self.assertEqual(len({c.species for c in screen.cards}),3)
            self.assertTrue({'3','4'} <= {c.instance for c,_ in screen.entries})
            self.assertLessEqual(len(screen.entries),6)
            win = SimpleNamespace(outcome='win',score=1.,turns=5)
            with patch('draft_live.play_match',return_value=win):
                cards = refine(a,d,screen,monotonic()+1.4)
            self.assertEqual(len({c.species for c in cards}),3)
            self.assertTrue(all(c.samples > 0 for c in cards))

    def test_pve_and_underdeveloped_copy_excluded(self):
        data={n:dict(species=s,levels=l) for n,s,l in [('a','三尾狐',(5,5,5)),('b','铁鼠',(5,5,5)),
              ('weak','鬼王酒吞童子',(1,1,1)),('good','鬼王酒吞童子',(1,5,5)),('second','鬼王酒吞童子',(5,5,5))]}
        data['uncapped'] = dict(species='独眼小僧', levels=(1,1,1), caps=(1,1,1))
        data['only_copy'] = dict(species='山风', levels=(1,1,1), caps=(5,5,5))
        data['spare_unbuilt'] = dict(data['only_copy'])
        winners,reasons=eligible_instances(data)
        self.assertEqual(winners,{'good','second','uncapped'})
        self.assertEqual(set(reasons),{'a','b','weak','only_copy','spare_unbuilt'})

    def test_holdout_keeps_five_exact_instances_and_requires_full_budget(self):
        from ladder_optimizer import verify_main_lineup
        keys = ('a', 'b', 'c', 'd', 'e')
        names = ('封阳君', '封阳君', '葛叶', '阎魔', '神启荒')
        pool = {key: SimpleNamespace(species=name) for key, name in zip(keys,names)}
        definitions = [{'id': 'pressure'}]
        rows = [{'id':'pressure', 'results':{'a':{'n':100, 'win':.68}}}]
        with patch('ladder_optimizer.benchmarks', return_value=rows) as simulate:
            result = verify_main_lineup(pool,keys,definitions,'catalog',seed=44,workers=1,cache=None)
            self.assertEqual(result['by_opponent']['pressure']['win'],.68)
            options = simulate.call_args.kwargs
            self.assertEqual((options['fixed_keys'],options['n'],options['seed']), (keys,100,44))
            self.assertFalse(options['single_bans'])
            rows[0]['results']['a']['n'] = 99
            with self.assertRaises(ValueError):
                verify_main_lineup(pool,keys,definitions,'catalog',seed=44,workers=1,cache=None)

    def test_mixed_reveals_all_have_a_working_soul_in_clean_checkout(self):
        names=('云外镜','神酿星熊童子','季','市加美','心狩鬼女红叶')
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            a=Advisor(private=p/'noinv',catalog=p/'nodb',memory=p/'mem',table=p/'book')
            for j in range(12):
                _,team=a.enemy_sample(Draft(enemy=names),Random(j))
                self.assertEqual(tuple(u.species for u in team[:5]),names)
                self.assertTrue(all(u.soul in SOUL_IDS for u in team[:5]))

    def test_each_template_and_non_template_slot_gets_a_fitted_four_piece(self):
        import json
        from soul_inference import PUBLIC_DB
        guide_path = PUBLIC_DB.with_name("meta_opponents.json")
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            a = Advisor(private=p/"inventory", catalog=PUBLIC_DB if PUBLIC_DB.is_file() else p/"catalog",
                        memory=p/"memory", table=p/"benchmarks")
            if guide_path.is_file() and PUBLIC_DB.is_file():
                definitions = json.loads(guide_path.read_text("utf-8-sig"))["opponents"]
                self.assertEqual(len(definitions), 20)
                for definition in definitions:
                    seats = definition["seats"]
                    names = tuple(s["name"] for s in seats)
                    with self.subTest(template=definition["id"]):
                        _, team = a.enemy_sample(Draft(enemy=names), Random(27))
                        self.assertEqual(tuple(u.species for u in team[:5]), names)
                        for u, row in zip(team, seats):
                            self.assertIn(u.soul, SOUL_IDS)
                            self.assertGreaterEqual(u.speed + 1e-6, row["speed"][0])
                            self.assertLessEqual(u.speed, row["speed"][1] + 1e-6)
                            if row.get("full_crit"):
                                self.assertGreaterEqual(u.crit, 1 - 1e-8)
            names = list(PROFILES)
            for begin in range(0, len(names), 5):
                mixed = tuple((names + names)[begin:begin+5])
                with self.subTest(mixed=mixed):
                    _, team = a.enemy_sample(Draft(enemy=mixed), Random(begin))
                    self.assertEqual(tuple(u.species for u in team[:5]), mixed)
                    self.assertTrue(all(u.soul in SOUL_IDS for u in team[:5]))
