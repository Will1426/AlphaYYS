"""Offline smoke and regression tests. Inventories are generated in memory and disposed of."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from duel_advisor import Match, ORDER, PICK, legal_targets
from duel_book import GUIDE, HEROES, LEADERS, NAMES, TARGETS, RULES, ids, skill, skills_of, lookup
from duel_bridge import Brain, PolicyError, revision
from duel_inventory import SESSION, validate, prepare, recover, exclusive, read_export, remaining_kits, prepared
from duel_options import auxiliary, identify, secondary_actions
from duel_states import Observed, battle_panel


def inventory(directory, count=12, *, desktop=False):
    from duel_book import ROSTER
    heroes, items = {}, []
    for ident, name, _, hp, atk, defense, speed, crit, cd, hit, resist in ROSTER['units']:
        if name not in HEROES:
            continue
        heroes['h'+str(ident)] = dict(heroId=ident, star=6, level=40, awake=1, skinfo=[], equips=[],
                                      attrs=[[v, 0, 0, v] for v in (hp, speed, cd-1, crit, defense, atk)]+[hit, resist])
    for j in range(count):
        for n, (key, value) in enumerate((('attack_flat', 486), ('speed', 57), ('defense_flat', 104),
                                           ('effect_hit', .55), ('hp_flat', 2052), ('crit_rate', .55)), 1):
            items.append(dict(id=f'g-{j}-{n}', slot=n, level=15, quality=6, setId='招财猫', equippedState='bag',
                              mainAttrType=key, mainAttrValue=value,
                              subAttributes=[dict(type='hp_rate', value=.04+j*.001),
                                             dict(type='attack_rate', value=.05+j*.003),
                                             dict(type='crit_damage', value=.04+j*.003),
                                             dict(type='defense_rate', value=.04+j*.001)]))
    raw = dict(format='yys-desktop-cache-v1' if desktop else 'mumu-snapshot-v1', completeness='complete',
               capturedAt='2026-01-01T00:00:00Z', heroes=heroes, heroCount=len(heroes),
               retainedCount=len(items), inventoryCount=len(items),
               player=dict(serverId='sample', shortId='unused'))
    raw['souls' if desktop else 'hero_equips'] = items
    path = Path(directory)/'导入 全量.json'
    path.write_text(json.dumps(raw, ensure_ascii=False), encoding='utf-8-sig')
    return path


def battle(actor, turn, buttons=None, *, secondary=None, stamp=None, leader=False):
    friendly = [n for n in sorted(HEROES) if n != actor][:5]
    if not leader:
        friendly[0] = actor
    friendly.append(actor if leader else next(iter(LEADERS)))
    enemy = [n for n in sorted(HEROES, reverse=True) if n not in friendly][:5]+[next(iter(LEADERS))]
    units = friendly+enemy
    return dict(timestamp=stamp if stamp is not None else 2.*turn, actor=actor, match_id=1,
                scene='battle', turn=turn, side='ally', panel=True, panel_owner=True, countdown=18,
                actor_slot=ORDER[5 if leader else 0], orbs={'ally': 8}, available=buttons or {},
                secondary=secondary, slots=[dict(slot=k, unit=n, life='alive', registered=True,
                hp=.8, shield=.15, identity=True) for k,n in zip(ORDER, units)])


class WindowNotices(unittest.TestCase):
    def test_waiting_codes_follow_received_source_only(self):
        from duel_sidebar import READY, LOST, capture_hint, received_hint
        from duel_advisor import Hint
        plain = Hint('scanning', '等待斗技画面')
        for method, default, extra in [('WGC', False, None), ('WGC', True, 'C16'),
                ('PrintWindow', False, 'C09'), ('PrintWindow(parent)', True, 'C09')]:
            meta = dict(method=method, system_defaults=default)
            item = received_hint(plain, meta)
            self.assertIn('C08', item.note)
            self.assertEqual('C09' in item.note, extra == 'C09')
            self.assertEqual('C16' in item.note, extra == 'C16')
            for other in (READY, LOST, capture_hint('正在查找（C01）'), Hint('advice', '选 言灵'),
                          Hint('scanning', '等待我方回合')):
                self.assertIs(received_hint(other, meta), other)

    def test_closed_window_and_failed_position_clear_stale_suggestion(self):
        from unittest.mock import Mock, patch
        from duel_sidebar import Host, CLOSED, NO_POSITION
        from duel_advisor import Hint
        from types import SimpleNamespace
        from time import monotonic
        host = Host.__new__(Host)
        host.desktop, host.root, host.ui = Mock(), Mock(), Mock()
        host.ui.hint = Hint('advice', '选 言灵')
        last = (0, host.ui.hint, monotonic())
        host.live = SimpleNamespace(target=777, latest=last, epoch=0)
        host.last = last
        host.refresh = monotonic()+3600
        host.next_place = 0.
        host.box = (0, 0, 300, 600)
        host.desktop.u.IsIconic.return_value = False
        host.desktop.outer.return_value = None
        host.desktop.u.IsWindowVisible.return_value = False
        host.tick()
        host.ui.render.assert_called_once_with(CLOSED)
        self.assertIn('C14', CLOSED.note)
        host.desktop.u.IsWindowVisible.return_value = True
        host.next_place = 0.
        host.tick()
        host.ui.render.assert_called_with(NO_POSITION)
        self.assertIn('W02', NO_POSITION.note)
        host.desktop.outer.return_value = (300, 0, 1000, 600)
        host.displays = [dict(work=(0, 0, 1000, 600), rect=(0, 0, 1000, 600), scale=1)]
        host.game = None
        with patch('coach_dock.place_native'):
            self.assertTrue(host.position(monotonic()))
        self.assertIsNone(host.notice)

    def test_launcher_keeps_both_docking_diagnostics(self):
        from alpha_desktop import StartScreen
        from unittest.mock import Mock
        from queue import Queue
        screen = Mock(busy=False, mail=Queue())
        for status, expected in [(31, 'W01'), (33, 'W02')]:
            screen.child = Mock(returncode=status)
            StartScreen.poll(screen)
            self.assertIn(expected, screen.fail.call_args.args[0])
        from duel_sidebar import Host
        h = Host.__new__(Host)
        h.root, h.desktop = Mock(), Mock()
        h.desktop.locate.return_value = None
        h.position = Mock(side_effect=OSError())
        self.assertEqual(h.run(), 33)


class RecognitionBackends(unittest.TestCase):
    def test_unavailable_gpu_marks_fallback_but_cpu_option_does_not(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from coach_ocr import CoachOCR
        cpu = Mock()
        cpu.text_rec.session.session.get_providers.return_value = ['CPUExecutionProvider']
        factory = Mock(return_value=cpu)
        with patch.dict('sys.modules', onnxruntime=SimpleNamespace(get_available_providers=lambda: []),
                        rapidocr_onnxruntime=SimpleNamespace(RapidOCR=factory)):
            fallback, manual = CoachOCR(), CoachOCR('cpu')
            self.assertIn('G04', fallback.label)
            self.assertEqual(manual.label, 'CPU')
            manual.warmup()
            cpu.text_rec.assert_not_called()

    def test_warmup_exercises_different_shapes_and_survives_device_loss(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from coach_ocr import CoachOCR
        gpu, cpu = Mock(), Mock()
        gpu.text_rec.session.session.get_providers.return_value = ['DmlExecutionProvider']
        cpu.text_rec.session.session.get_providers.return_value = ['CPUExecutionProvider']
        cpu.text_rec.return_value = ([(x, .99) for x in ('0/8', '3/8', '7/8')], .01)
        factory = Mock(side_effect=[gpu, cpu])
        with patch.dict('sys.modules', onnxruntime=SimpleNamespace(get_available_providers=lambda: ['DmlExecutionProvider']),
                        rapidocr_onnxruntime=SimpleNamespace(RapidOCR=factory)):
            reader = CoachOCR()
            reader.warmup()
            self.assertIn('GPU', reader.label)
            calls = [call.args[0] for call in gpu.text_rec.call_args_list]
            self.assertTrue({1, 2, 4, 8}.issubset({len(batch) for batch in calls}))
            self.assertGreaterEqual(len({im.shape for batch in calls for im in batch}), 4)
            gpu.text_rec.side_effect = RuntimeError('device lost')
            reader.warmup()
            self.assertEqual(reader.label, 'CPU · 已回退（G04）')
            self.assertEqual(cpu.text_rec.call_count, 2)

    def test_gpu_preserves_hud_order_without_extra_labels(self):
        from types import SimpleNamespace
        from duel_readers import ShortText
        import numpy as np
        batches = []
        def read(images):
            batches.append(len(images))
            return [(int(c[0,0,0]), 1.) for c in images], .01
        engine = SimpleNamespace(text_rec=SimpleNamespace(rec_image_shape=[3,48,320]))
        reader = ShortText(SimpleNamespace(rec=read, ocr=SimpleNamespace(backend='GPU · DirectML', engine=engine)))
        labels = [np.full((70,124,3), i, np.uint8) for i in range(7)]
        output, _ = reader(labels)
        self.assertEqual([v[0] for v in output], list(range(7)))
        self.assertEqual(batches, [3,3,3])
        reader([np.zeros((12,170,3),np.uint8)])
        self.assertEqual(batches[-1], 1)

    def test_waiting_keeps_compatibility_notice_and_backend_changes(self):
        from duel_sidebar import Live, Hint, received_hint, recognition_hint
        live = Live('auto')
        waiting = received_hint(Hint('scanning', '等待斗技画面'), dict(method='PrintWindow'))
        for label in ('CPU', 'GPU · DirectML', 'CPU · 已回退（G04）'):
            live.recognition = label
            live.output(waiting)
            current = live.latest[1]
            self.assertTrue(all(x in current.note for x in ('C08', 'C09', label)))
            self.assertEqual('G04' in current.note, 'G04' in label)
        active = Hint('advice', '选择', note='推荐率')
        self.assertIs(recognition_hint(active, live.recognition), active)


class DesktopStartup(unittest.TestCase):
    def test_explicit_path_is_passed_without_a_timer(self):
        import alpha_desktop as ui
        with patch.object(ui, 'make_window') as make, patch.object(ui, 'StartScreen') as screen:
            ui.main(['另一个 存档.json'])
            screen.assert_called_once_with(make.return_value, initial_path='另一个 存档.json')
            make.return_value.after.assert_not_called()

    def test_select_exactly_one_startup_job(self):
        import alpha_desktop as ui
        with TemporaryDirectory() as folder:
            saved = Path(folder) / SESSION
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_text('{}', encoding='utf8')
            for path, purpose in [('新存档.json', 'compute'), (None, 'restore')]:
                window = ui.make_window()
                try:
                    window.attributes('-alpha', 0)
                    with patch.object(ui.StartScreen, 'run') as run, patch.object(ui, 'prepare') as prepare_new, \
                            patch.object(ui, 'recover') as read_old:
                        ui.StartScreen(window, folder, initial_path=path)
                        run.assert_called_once()
                        _, job, operation = run.call_args.args
                        self.assertEqual(operation, purpose)
                        job()
                        if path is not None:
                            read_old.assert_not_called()
                            self.assertEqual(prepare_new.call_args.args, (path, Path(folder)))
                        else:
                            prepare_new.assert_not_called()
                            read_old.assert_called_once_with(Path(folder), current=False)
                finally:
                    window.destroy()


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.home = Path(cls.tmp.name)
        cls.snap = prepare(inventory(cls.home), cls.home)
        cls.addClassCleanup(cls.tmp.cleanup)

    def test_reject_slot_reuse_or_invalid_uid(self):
        snap = self.snap
        for kind in range(4):
            plan = deepcopy(snap['plan'])
            if kind == 0:
                plan[1]['items'][0] = plan[0]['items'][0]
            elif kind == 1:
                plan[0]['items'].reverse()
            elif kind == 2:
                plan[1]['unit'] = plan[0]['unit']
            else:
                plan[1]['unit'] = 'unknown'
            with self.assertRaises(PolicyError):
                validate(snap, plan)

    def test_persistence_contains_no_player_or_raw_identity(self):
        saved = (self.home / SESSION).read_text('utf8')
        for s in ('serverId', 'shortId', 'sample', 'unused', 'g-10-', 'capturedAt', self.home.name):
            self.assertNotIn(s, saved)
        self.assertEqual(self.snap['ours'], recover(self.home)['ours'])

    def test_invalid_input_keeps_previous_result(self):
        with TemporaryDirectory() as temp:
            f = inventory(temp)
            text = f.read_text('utf-8-sig')
            before = (self.home / SESSION).read_bytes()
            for bad in ('{', text.replace('"complete"', '"partial"'),
                        text.replace('"g-0-2"', '"g-0-1"')):
                f.write_text(bad, 'utf8')
                with self.assertRaises(ValueError):
                    prepare(f, self.home)
                self.assertEqual(before, (self.home / SESSION).read_bytes())
            with self.assertRaises(ValueError):
                read_export(inventory(temp, 4))
            self.assertEqual(read_export(inventory(temp, 5, desktop=True))['account']['mode'], 'ordinary')

    def test_second_task_cannot_overwrite_live_account(self):
        with TemporaryDirectory() as temp, exclusive(temp):
            with self.assertRaisesRegex(ValueError, 'I02'), exclusive(temp):
                self.fail('duplicate writer')

    def test_intact_worn_bench_excludes_moved_or_partial_kits(self):
        s = deepcopy(self.snap)
        used = {p['unit'] for p in s['plan']}
        bench = next(u for u in s['account']['units'] if u['id'] not in used)
        ref = [bench['name'], bench['copy']]
        extras = [dict(g, id='x'+str(i)) for i,g in enumerate(s['account']['items'][:6])]
        self.assertEqual(sorted(g['slot'] for g in extras), [1,2,3,4,5,6])
        s['account']['items'].extend(extras)
        for g in extras:
            s['owners'][g['id']] = ref
        self.assertEqual([bench['id']], [k['unit'] for k in remaining_kits(s)])
        self.assertEqual(prepared(s)[-1]['id'],bench['id'])
        s['owners'].pop('x0')
        s['owners'][s['plan'][0]['items'][0]] = ref
        self.assertEqual(remaining_kits(s), [])

    def test_capacity_is_measured_with_full_roster_and_legal_options(self):
        from duel_inventory import draft_capacity
        from unittest.mock import Mock
        roster = [dict(id='u'+str(i)) for i in range(151)]
        for max_size in (11, 31, 50, 150, 151):
            elapsed = 0
            def probe(phase, payload):
                nonlocal elapsed
                self.assertEqual(phase, 'draft')
                self.assertIs(payload['ours'], roster)
                self.assertEqual(payload['phase'], 'pick')
                self.assertEqual(payload['picked'], [])
                self.assertTrue(payload['options'])
                elapsed += round(1_000_000_000 * len(payload['options']) / max_size)
                return dict(choice=0)
            policy = Mock()
            policy.ask.side_effect = probe
            with patch('duel_inventory.prepared', return_value=roster):
                limit, total = draft_capacity(policy, self.snap, lambda msg: None, clock=lambda: elapsed)
            self.assertEqual((limit, total), (max_size, len(roster)))
            self.assertLess(policy.ask.call_count, 40)

    def test_large_roster_keeps_players_actual_choice_in_picked(self):
        from unittest.mock import Mock
        s = deepcopy(self.snap)
        roster = s['ours']
        bench = next(u for u in s['account']['units'] if u['name'] not in {p['name'] for p in roster})
        extra = dict(roster[0], id=bench['id'], name=bench['name'], copy=bench['copy'])
        s['draft_limit'] = len(roster)
        policy = Mock()
        policy.begin.return_value = s['plan']
        policy.ask.return_value = dict(choice=0)
        with patch('duel_advisor.prepared', return_value=[*roster, extra]):
            m = Match(s, policy)
        try:
            h = m.step(dict(scene='draft', match_id=1, picks={'ally':{1:extra['name']}}, revealed_rounds=1))
            self.assertIn('选人只在配装单里推荐', h.warning)
            payload = policy.ask.call_args.args[1]
            self.assertEqual(payload['picked'], [extra['id']])
            self.assertEqual(payload['options'], [u['id'] for u in roster])
            self.assertIn(extra, payload['ours'])
        finally:
            m.close()

    def test_draft_rates_follow_current_options_and_disappear_after_correction(self):
        from unittest.mock import Mock
        from duel_advisor import card_name
        policy = Mock()
        policy.begin.return_value = self.snap['plan']
        m = Match(self.snap, policy)
        self.addCleanup(m.close)
        hand = {i:u['name'] for i,u in enumerate(m.ours[:3],1)}
        row = dict(scene='draft',match_id=1,picks={'ally':hand},revealed_rounds=3)
        policy.ask.return_value = dict(choice=1, advice=dict(
            list=[dict(option=1,rate=.962),dict(option=0,rate=.038)]))
        hint = m.step(row)
        options = policy.ask.call_args.args[1]['options']
        labels = [card_name(m.by_id[k],m.copies) for k in options]
        self.assertEqual(hint.unit,options[1])
        self.assertEqual(hint.title,'选 '+labels[1])
        self.assertEqual(hint.advice.choices,((labels[1],.962),(labels[0],.038)))
        self.assertEqual(m.step(row),hint)
        self.assertEqual(policy.ask.call_count,1)
        policy.ask.return_value = dict(choice=0)
        m.correct(ORDER[6],sorted(HEROES)[0])
        updated = m.step(row)
        self.assertIsNone(updated.advice)
        self.assertEqual(updated.unit,options[0])
        hand[4] = m.by_id[options[0]]['name']
        row['revealed_rounds'] = 4
        policy.ask.return_value = dict(choice=0)
        last = m.step(row)
        self.assertIsNone(last.advice)
        self.assertEqual(last.unit,policy.ask.call_args.args[1]['options'][0])

    def test_only_the_last_two_hands_may_show_the_three_highest_rates(self):
        from duel_advisor import pick_advice, card_name
        from duel_sidebar import percentage
        cards = {u['id']:u for u in self.snap['ours']}
        options = list(cards)
        def read(hand,**data):
            return pick_advice(dict(choice=2,**data),hand,options,cards,Counter())
        rows = [dict(option=i,rate=p) for i,p in ((2,.543),(0,.248),(3,.178),(1,.031))]
        for hand in range(1,6):
            self.assertIsNone(read(hand))
            self.assertIsNone(read(hand,advice=dict(list=[])))
            self.assertIsNone(read(hand,advice=dict(list=rows[:1])))
        for hand in (1,2,3):
            self.assertIsNone(read(hand,advice=dict(list=rows)))
        expected = tuple((card_name(cards[options[r['option']]],Counter()),r['rate'])
                         for r in rows[:3])
        for hand in (4,5):
            self.assertEqual(read(hand,advice=dict(list=rows)).choices,expected)
        self.assertEqual([percentage(p) for p in (0,.0001,.01,.722,.99,.9999,1)],
                         ['0%','<0.1%','1%','72.2%','99%','>99.9%','100%'])

    def test_invalid_draft_rates_never_replace_the_primary_choice(self):
        from duel_advisor import pick_advice
        cards = {u['id']:u for u in self.snap['ours']}
        options = list(cards)
        def parse(rows):
            return pick_advice(dict(choice=0,advice=dict(list=rows)),5,options,cards,Counter())
        first = dict(option=0,rate=.5)
        for v in (None, True, '1', -1, 1.1, float('nan'), float('inf')):
            self.assertIsNone(parse([first,dict(option=1,rate=v)]))
        for v in (None,False,-1,len(options),'0',0):
            self.assertIsNone(parse([first,dict(option=v,rate=.5)]))
        for invalid in ([first,first],None,{},[first,None],[first,dict(option=1,rate=.8)]):
            self.assertIsNone(parse(invalid))
        self.assertIsNotNone(parse([first,dict(option=1,rate=.5)]))

    def test_ambiguous_copy_has_a_reversible_one_click_selection(self):
        s = deepcopy(self.snap)
        a = s['ours'][0]
        b = dict(a, id='u-extra', copy=a['copy']+1)
        s['ours'].append(b)
        m = Match(s)
        try:
            request = dict(scene='draft', match_id=1, picks={'ally':{1:a['name']}}, revealed_rounds=1)
            h = m.step(request)
            self.assertEqual(h.state, 'advice')
            key, name, current, other, nxt = h.switches[0]
            self.assertEqual((key,current,nxt), (ORDER[0],a['copy'],b['id']))
            m.correct(key,nxt)
            h = m.step(request)
            self.assertEqual((h.switches[0][2],h.switches[0][-1]), (other,a['id']))
        finally:
            m.close()

    def test_gear_comes_from_the_plan_before_a_turn_and_survives_a_wrong_flash(self):
        snap = deepcopy(self.snap)
        ours = list({u['name']:u for u in reversed(snap['ours'])}.values())[:5]
        # Cover the no-four-set case independently of which plan the policy returns.
        ours[1].update(soul='散件', suits=[], equipment=['招财猫','魅妖','火灵']*2)
        actor = ours[0]['name']
        basic = skill(ids(actor)[0])
        m = Match(snap)
        try:
            row = battle(actor, 1, {basic['name']:'1'})
            row['picks'] = {'ally':{j:u['name'] for j,u in enumerate(ours,1)}}
            for seat,u in zip(row['slots'],ours):
                seat.update(unit=u['name'])
            h = m.step(dict(row, panel=False, side='enemy'))
            expected = {ORDER[j]:u['soul'] for j,u in enumerate(ours)}
            self.assertEqual(dict(h.gear),expected)
            for seat in row['slots']:
                seat['equipment'] = '蚌精'
            h = m.step(row)
            self.assertEqual(h.missing, ())
            self.assertEqual(dict(h.gear),{**expected, **dict.fromkeys(ORDER[6:11], '蚌精')})
            seats = m.latest_data['screen']['seats']
            for j,u in enumerate(ours):
                self.assertEqual(seats[j]['unit'],u['id'])
                self.assertEqual(seats[j]['equipment'],u['equipment'])
                self.assertIn('panel',seats[j])
            for seat in row['slots']:
                seat.pop('equipment')
            self.assertEqual(dict(m.step(row).gear),dict(h.gear))
            m.correct(ORDER[6], '雪女')
            self.assertNotIn(ORDER[6], dict(m.step(row).gear))
        finally:
            m.close()

    def test_gear_resolves_later_duplicate_before_defaulting_to_the_first_copy(self):
        snap = deepcopy(self.snap)
        first = snap['ours'][0]
        second = dict(first,id='other-kit',copy=first['copy']+1,suits=['蚌精'],soul='蚌精')
        snap['ours'] = [first,second]
        m = Match(snap)
        names = [first['name']]*2
        a,b = ORDER[:2]
        self.assertEqual(m._lineup(names,{b:'招财猫'}),{a:second,b:first})
        self.assertEqual(m._lineup(names,{a:'火灵'}),{a:first,b:second})
        self.assertEqual(m._lineup(names,{a:'蚌精'}),{a:second,b:first})
        m.correct(a,first['id'])
        self.assertEqual(m._lineup(names,{a:'蚌精',b:'招财猫'}),{a:first,b:second})
        self.assertEqual(m._lineup(names*2),{a:first,b:second})

    def test_unmatched_honours_actual_round_and_omits_unknown_panel(self):
        m = Match(self.snap)
        try:
            outside = next(n for n in sorted(HEROES) if all(c['name'] != n for c in m.ours))
            revealed = {1:outside}
            for j in range(2,7):
                h = m.step(dict(scene='draft', match_id=1, picks={'ally':revealed}, revealed_rounds=j-1))
                self.assertEqual(h.state, 'advice')
                self.assertEqual(h.missing, (ORDER[0],))
                if j <= 5:
                    self.assertIn(f'{j} / 5',h.phase)
                    self.assertNotIn(m.by_id[h.unit]['name'], revealed.values())
                    revealed[j] = m.by_id[h.unit]['name']
                else:
                    self.assertIn(h.unit, LEADERS)
            button = skill(ids(outside)[0])
            h = m.step(battle(outside, 1, {button['name']:'1'}))
            self.assertEqual(h.state, 'advice')
            seat = m.latest_data['screen']['seats'][0]
            self.assertEqual(seat['species'], outside)
            self.assertNotIn('unit', seat)
            self.assertNotIn('panel', seat)
        finally:
            m.close()

    def test_real_brain_runs_all_secondary_windows(self):
        m = Match(self.snap)
        try:
            for turn, (actor, names, count) in enumerate((
                ('初翎山风', ['迅·庇羽', '迅·猎目'], 12),
                ('初翎山风', ['迅·庇羽', '迅·猎目', '迅·击空'], 18),
                ('夜刀神', ['二之楔·涸魂', '六之楔·祸心'], 4),
                ('泷夜叉姬', ['残阳无影', '胧月无眠'], 8)), 1):
                secondary = identify(names, actor)
                self.assertIsNotNone(secondary)
                got = m.step(battle(actor, turn, secondary=secondary))
                self.assertEqual(got.state, 'advice')
                self.assertEqual(m.latest_data['window'], secondary[0])
                self.assertEqual(len(m.latest_data['actions']), count)
                self.assertIn(got.title, names)
                self.assertTrue(got.target)
            self.assertIsNone(identify(['二之楔·涸魂'], '夜刀神'))
            hint = m.step(battle('夜刀神', 5, secondary=identify(['二之楔·涸魂', '回合后'], '夜刀神')))
            self.assertEqual(hint.state, 'unclear')
            self.assertIn('请自己选', hint.title)
            self.assertEqual(m.brain.diagnostic_count, 0)
        finally:
            m.close()

    def test_all_distinct_curse_pairs_require_both(self):
        curses = [v['skill'] for v in TARGETS.values() if v.get('window') == 'extra_curse']
        self.assertEqual(len(curses), 7)
        for a, b in combinations(curses, 2):
            window, options = identify((a, b), '任一出手者')
            picks = secondary_actions(window, options, [], set(), [])
            self.assertEqual({(x['skill'], x['option']) for x in picks},
                             {(n,o) for n in (a,b) for o in ('回合前', '回合后')})

    def test_three_seals_and_location(self):
        m = Match(self.snap)
        try:
            h = m.step(battle('八百比丘尼', 1, {'占卜之印': '2'}, leader=True))
            self.assertEqual(h.state, 'advice')
            self.assertIn(h.title, ('占卜 · 复活印', '占卜 · 反伤印', '占卜 · 治疗印'))
            self.assertEqual({a['id'] for a in m.latest_data['actions']}, {1205, 1206, 1207})
            h = m.step(battle('金鱼姬', 2, {'金鱼·助阵': '3'}))
            self.assertEqual(h.state, 'advice')
            self.assertEqual(m.latest_data['actions'][0]['place'], 100)
            self.assertIsNone(m.latest_data['actions'][0]['target'])
        finally:
            m.close()

    def test_every_name_and_basic_attack_go_through_real_policy(self):
        m = Match(self.snap)
        try:
            for turn, name in enumerate(NAMES, 1):
                basic = next(r for r in skills_of(name) if r['kind'] == 'basic')
                row = battle(name, turn, {basic['name']: '1'}, leader=name in LEADERS)
                got = m.step(row)
                self.assertEqual(got.state, 'advice', (name, basic['name'], got.title))
                self.assertEqual(got.action_id, basic['id'])
                self.assertTrue(got.target)
                self.assertFalse(any('panel' in v for v in m.latest_data['screen']['seats'][6:]))
            self.assertEqual(m.brain.diagnostic_count, 0)
        finally:
            m.close()

    def test_hero_late_menu_and_temporary_ko(self):
        m = Match(self.snap)
        try:
            for i, (t, life) in enumerate(((0., True), (.2, True), (1.25, True), (1.5, False), (2., True)), 1):
                row = battle('云间不见岳', i, {'归山之路': '3'}, stamp=t)
                if .1 < t < 2.:
                    row['slots'][6].update(life='dead', registered=False, hp=None)
                got = m.step(row)
                self.assertEqual(got.title, '归山之路')
                self.assertIn('我方全体', got.target)
                self.assertEqual({x['target'] for x in m.latest_data['actions']}, set(range(6)))
                self.assertIs(got.slots[6][2], life)
                self.assertEqual(got.actor, '云间不见岳')
            locked = battle('云间不见岳', 99, {'巍峨': '1', '归山之路': '3'})
            locked['slots'][0]['observed_states'] = ('沉默',)
            locked['slots'][6]['selectable'] = False
            locked['slots'][7]['selectable_by'] = []
            h = m.step(locked)
            self.assertEqual(h.action_id, 5861)
            self.assertTrue(all(x['target'] >= 8 for x in m.latest_data['actions']))
            locked['disabled_buttons'] = [1]
            self.assertEqual(m.step(locked).state, 'empty')
            locked['auto'] = True
            self.assertEqual(m.step(locked).state, 'empty')
        finally:
            m.close()

    def test_open_buttons_do_not_target_one_stale_lane_in_a_clear_formation(self):
        game = Match(self.snap)
        try:
            row = battle('平将门', 1, {'凌空一击': '1', '骄阳长明': '3'})
            row['button_check'] = True
            game.step(row)
            both = {5921, 5923}
            def offered():
                return {a['id'] for a in game.latest_data['actions'] if a['target'] == 10}
            self.assertEqual(offered(), both)
            row['slots'][10].update(registered=False, hp=None, life_proof='lane')
            row['timestamp'] += .2
            game.step(row)
            self.assertEqual(offered(), both)
            row['timestamp'] += 4
            hint = game.step(row)
            self.assertIn((ORDER[10], '待确认'), hint.conditions)
            self.assertFalse(offered())
            stale = game.latest_data['screen']['seats'][10]
            self.assertTrue(stale['alive'])
            self.assertFalse(stale['selectable'] or stale['selectable_by'] or stale['hp_known'])
            # When a second lane flickers, the first one still has no
            # evidence of a return. Do not alternate the recommendation.
            row['slots'][9].update(registered=False, hp=None)
            for _ in range(3):
                row['timestamp'] += .2
                self.assertIn((ORDER[10], '待确认'), game.step(row).conditions)
                self.assertFalse(offered())
            row['timestamp'] += .2
            row['slots'][10]['ring'] = True
            game.step(row)
            self.assertEqual(offered(), both)
            row['slots'][10].update(ring=False, unavailable=True)
            row['timestamp'] += .2
            game.step(row)
            self.assertFalse(offered())
            row['slots'][10].pop('unavailable')
            row['timestamp'] += .2
            game.step(row)
            self.assertFalse(offered())
            row['slots'][10].update(registered=True, hp=.34)
            row['timestamp'] += .2
            game.step(row)
            self.assertEqual(offered(), both)
        finally:
            game.close()

    def test_occlusion_uses_history_never_unknown_or_conflicted_lanes(self):
        game = Match(self.snap)
        try:
            row = battle('云间不见岳', 1, {'巍峨':'1'})
            for i in (10,11):
                row['slots'][i].update(registered=False, hp=None)
            game.step(row)
            self.assertEqual({a['target'] for a in game.latest_data['actions']}, {6,7,8,9})
            row['timestamp'] += 9
            for seat in row['slots'][6:]:
                seat.update(registered=False, hp=None)
            row['slots'][6]['merged'] = True
            row['slots'][7]['entombed'] = True
            row['slots'][8]['conflict'] = True
            got = game.step(row)
            self.assertEqual(got.seat, ORDER[9])
            self.assertIn('沿用已见位置', got.note)
            self.assertEqual({a['target'] for a in game.latest_data['actions']}, {9})
            row['slots'][9]['life'] = 'dead'
            self.assertEqual(game.step(row).state, 'empty')
            row['slots'][10]['ring'] = True
            self.assertEqual(game.step(row).seat, ORDER[10])
        finally:
            game.close()

    def test_tomb_is_an_enemy_seat_linked_to_the_caster_then_disappears(self):
        game = Match(self.snap)
        try:
            row = battle('云间不见岳', 1, {'巍峨':'1'})
            trapped = row['slots'][1]
            trapped.update(entombed=True, life='dead', registered=False, hp=None, tomb_hp=.4)
            for j in range(6,12):
                row['slots'][j]['selectable'] = False
            row['slots'][8]['unit'] = '须佐之男'
            h = game.step(row)
            self.assertEqual(h.target, '雷冢 · '+trapped['unit'])
            self.assertEqual(h.seat, ORDER[1])
            seats = game.latest_data['screen']['seats']
            self.assertEqual(len(seats),13)
            self.assertEqual(seats[12]['summoner'],8)
            self.assertFalse(seats[12]['ours'])
            self.assertEqual(seats[12]['species'],'')
            self.assertEqual(seats[12]['hp'],192)
            self.assertEqual(seats[12]['effects'][0]['name'],'雷冢')
            self.assertTrue(seats[12]['alive'] and seats[12]['selectable'])
            self.assertEqual((seats[1]['alive'],seats[1]['hp'],seats[1]['selectable']),(False,0,False))
            self.assertEqual(game.latest_data['actions'][0]['target'],12)
            row['timestamp'] += 1
            trapped.pop('tomb_hp')
            self.assertIn('估算', game.step(row).warning)
            row['timestamp'] += 1
            trapped.update(entombed=False,life='alive',hp=.21,registered=True)
            row['slots'][8]['selectable'] = True
            h = game.step(row)
            seats = game.latest_data['screen']['seats']
            self.assertEqual(len(seats),12)
            self.assertTrue(seats[1]['alive'])
            self.assertEqual(seats[1]['hp'],101)
            self.assertNotIn(ORDER[1],dict(h.conditions))
        finally:
            game.close()

    def test_tomb_without_caster_and_non_targetable_enemy_tomb(self):
        game = Match(self.snap)
        try:
            row = battle('须佐之男', 1)
            s = next(k for k in skills_of('须佐之男') if k['kind']=='basic')
            row['available'] = {s['name']:'1'}
            row['slots'][6].update(entombed=True,registered=False,hp=None,tomb_hp=.33)
            h = game.step(row)
            self.assertTrue(h.action_id)
            seat = game.latest_data['screen']['seats'][12]
            self.assertTrue(seat['ours'])
            self.assertFalse(seat['selectable'])
            self.assertNotIn(12,[a['target']for a in game.latest_data['actions']])
            row['slots'][2].update(entombed=True,registered=False,hp=None)
            row['timestamp']+=.3
            h = game.step(row)
            self.assertIn('位置未明',h.warning)
            self.assertEqual(len(game.latest_data['screen']['seats']),13)
        finally:
            game.close()

    def test_confirmed_history_and_secondary_boundary(self):
        from duel_history import Ledger
        h = Ledger(ORDER)
        seats = [{'ours':i<6, 'species':name} for i,name in enumerate(
            ['平将门','云间不见岳','桃花妖','辉夜姬','白藏主','神乐',
             '百羽凤凰火','一反木绵','千姬','入内雀','言灵','晴明'])]
        screen = dict(actor=0,seats=seats)
        e = dict(actor='百羽凤凰火', side='enemy', skill='百羽衔火', confirmed=True,
                 turn=2, target={'slot_id': ORDER[1]})
        row = dict(turn=3, panel=True, countdown=16, actions=[e])
        h.observe(row)
        one = h.recent(row, screen, 'cmd')
        self.assertEqual([(x['id'],x['actor'],x['target']) for x in one], [(6073,6,1)])
        h.observe(dict(row,panel=False,countdown=None))
        self.assertEqual(h.recent(row,screen,'cmd'),one)
        row['actions'].append(dict(actor='平将门',side='ally',skill='时隙轮转',confirmed=True,turn=3))
        row['actions'].append(dict(actor='平将门',side='ally',skill='骄阳长明',confirmed=False,turn=3))
        h.observe(dict(row,panel=False,countdown=None))
        self.assertEqual([x['id'] for x in h.recent(row,screen,'extra')], [5922])
        self.assertEqual(h.recent(row,screen,'cmd'), [])
        self.assertEqual(h.pending(seats), [])
        tracked = Observed()
        tracked.remember(dict(row,turn=4),ORDER)
        tracked.remember(dict(turn=220), ORDER)
        self.assertEqual(set(tracked.casts), {2,3})
        self.assertEqual(tracked.swaps,{3})

    def test_same_name_standins_keep_visual_order(self):
        self.assertEqual([(s['id'], k) for s,k in auxiliary(['普攻','被动','诳默'], [3])], [(3995,'3')])
        self.assertEqual([(s['id'], k) for s,k in auxiliary(['普攻','邪光','邪光','合守'], [3,4])],
                         [(2935,'3'), (5976,'4')])
        self.assertEqual(auxiliary(['普攻',None,'诳默'], [3]), [])
        self.assertEqual(auxiliary(['普攻','诳默'], []), [])
        self.assertEqual(auxiliary(['普攻','天威','被动'], [2])[0][0]['use'], 'foe')
        self.assertEqual(auxiliary(['普攻','花烬'], [2], [None,0])[0][0]['cost'], 0)
        m = Match(self.snap)
        try:
            r = battle('平将门', 1)
            r['auxiliary'] = auxiliary(['普攻','诳默','诳默','合守'], [2,3,4])
            self.assertEqual(m.step(r).state, 'advice')
            self.assertEqual([a['id'] for a in m.latest_data['actions']], [3995,3996,5976])
            self.assertEqual({a['target'] for a in m.latest_data['actions']}, {0})
        finally:
            m.close()

    def test_false_fire_is_not_gold_and_a_stand_in_is_not_the_old_spell(self):
        from duel_prices import Meter, resolve
        meter = Meter()
        badges = [(0,'gold',False), (0,'gold',False), (2,'red',True)]
        raw = meter.confirm(4., ('ally-2',1), badges)
        self.assertTrue(all(p is None for p,_,_ in raw))
        verified = meter.confirm(4.2, ('ally-2',1), badges)
        self.assertEqual(verified,badges)
        labels, prices, disabled, guess, unsure = resolve(
            ['唤羽','未熄羽',None], verified, '百羽凤凰火', 2, {1,2,3})
        self.assertEqual((labels[-1],prices[-1],disabled,guess,unsure), ('诳默',0,set(),set(),set()))
        self.assertIn(3, resolve(labels,verified,'百羽凤凰火',1,{1,2,3})[2])
        self.assertIn(3, resolve(labels,verified,'百羽凤凰火',None,{1,2,3})[3])
        self.assertEqual(meter.confirm(4.3, ('ally-2',2), badges)[2][0],None)
        game = Match(self.snap)
        try:
            row = battle('百羽凤凰火',1)
            row['orbs']['ally'] = 3
            row['false_fire'] = 2
            row['slots'][6]['unit'] = '言灵'
            row['prices'] = {3:0}
            row['auxiliary'] = auxiliary(labels,{3},prices)
            h = game.step(row)
            self.assertEqual((h.action_id,h.path,h.burnt,h.fire),(3995,'3',2,1))
            self.assertIn('只烧义火',h.target)
            self.assertEqual(game.latest_data['actions'][0]['target'],0)
            screen = game.latest_data['screen']
            self.assertEqual((screen['fire'],screen['usable'],screen['buttons'][0]['cost']), (1,1,0))
            self.assertEqual(screen['seats'][6]['effects'][0]['stacks'], 2)
            row.update(available={'百羽衔火':'3'},prices={3:1},auxiliary=[])
            h = game.step(row)
            self.assertEqual(h.action_id,6073)
            self.assertEqual(game.latest_data['screen']['buttons'][0]['cost'],1)
            row['prices'][3] = 2
            self.assertEqual(game.step(row).state,'empty')
        finally:
            game.close()

    def test_one_conflicting_price_waits_for_a_second_read(self):
        from duel_prices import Meter
        from duel_book import skills_of
        m = Meter()
        gold = [(1,'gold',False)]
        self.assertIsNone(m.confirm(10., 'menu', gold)[0][0])
        self.assertTrue(m.first_read)
        game = Match(self.snap)
        try:
            row = battle('百羽凤凰火',0,{'百羽衔火':'3'})
            row.update(orbs={'ally':2}, pending_prices={3:1}, first_price_read=m.first_read)
            hint = game.step(row)
            self.assertEqual(hint.state, 'scanning')
            self.assertFalse(hint.action_id)
            third = next(d for d in hint.buttons if d.index==3)
            self.assertEqual((third.price, third.state), (None, 'checking'))
            confirmed = m.confirm(10.4,'menu',gold)
            self.assertFalse(m.first_read)
            row.update(prices={3:confirmed[0][0]},first_price_read=m.first_read)
            self.assertEqual(game.step(row).action_id,6073)
            self.assertEqual(game.latest_data['screen']['buttons'][0]['cost'],1)
            # A persistently ambiguous digit must not freeze a verified alternative.
            first = next(s['name'] for s in skills_of('百羽凤凰火') if s['kind']=='basic')
            row.update(prices={},available={first:'1','百羽衔火':'3'})
            self.assertEqual(game.step(row).path,'1')
            self.assertNotIn(6073, [s['id'] for s in game.latest_data['screen']['buttons']])
            row.update(first_price_read=True,pending_prices={3:2},available={'百羽衔火':'3'})
            self.assertEqual(game.step(row).action_id,6073)
        finally:
            game.close()

    def test_partial_fire_keeps_original_action_at_net_cost(self):
        game = Match(self.snap)
        try:
            row = battle('流光追月神',1,{'飞彩凝辉':'3'})
            row.update(false_fire=1, orbs={'ally':2}, partial_fire=(3,), prices={3:1}, by_position=(3,))
            h = game.step(row)
            self.assertEqual((h.action_id, h.fire, h.burnt), (3953,1,1))
            self.assertIn('效果打折', h.warning)
            self.assertIn('按位置认定', h.note)
            self.assertEqual(game.latest_data['screen']['buttons'][0]['cost'], 1)
            row['orbs']['ally'] = 1
            self.assertEqual(game.step(row).state, 'empty')
            row.update(orbs={'ally':2},disabled_buttons=(3,))
            self.assertEqual(game.step(row).state, 'empty')
        finally:
            game.close()

    def test_rings_apply_only_to_selected_skill(self):
        game = Match(self.snap)
        try:
            row = battle('市加美',1,{'寂灭现前':'3'})
            row['slots'][1].update(ring=(170,285),marked_button=1)
            self.assertEqual(game.step(row).state,'empty')
            row['slots'][1]['marked_button'] = 3
            self.assertEqual(game.step(row).action_id,6003)
            self.assertTrue(all(x['target'] < 6 for x in game.latest_data['actions']))
            row['slots'][7].update(ring=(440,210),marked_button=3)
            self.assertEqual(game.step(row).state,'empty')
        finally:
            game.close()

    def test_host_absence_needs_independent_turns_and_a_clear_field(self):
        game = Match(self.snap)
        try:
            row = battle('平将门', 1, {'凌空一击':'1'})
            row['button_check'] = True
            host, other = row['slots'][10], row['slots'][7]
            host.update(unit='葛叶')
            game._seats(row)
            host.update(registered=False, unavailable=True, hp=None)
            other.update(registered=False, unavailable=True, hp=None)
            def check(turn, t, actor):
                row.update(turn=turn, timestamp=t, actor_slot=ORDER[actor])
                seats = game._seats(row)
                self.assertTrue(seats[ORDER[7]]['alive'])
                return seats[ORDER[10]]
            self.assertTrue(check(2, 6., 0)['alive'])
            row['slots'][6].update(ring=True)
            self.assertTrue(check(3, 9., 1)['alive'])
            self.assertTrue(check(3, 12., 1)['alive'])
            self.assertFalse(check(4, 14., 2)['alive'])
            self.assertFalse(check(4, 15., 2)['visible'])
            host.update(registered=True, hp=.4, unavailable=False)
            back = check(5, 20., 1)
            self.assertTrue(back['alive'] and back['visible'])
            game.reset()
            self.assertFalse(game.host_gaps)
        finally:
            game.close()

    def test_hidden_transformation_freezes_observed_values_and_excludes_target(self):
        game = Match(self.snap)
        try:
            row = battle('平将门', 1, {'凌空一击':'1'})
            row['slots'][7].update(unit='葛叶')
            other = row['slots'][6]
            other.update(unit='鬼王酒吞童子', hp=.35, shield=.14, observed_states=['速度增加'])
            row['rail'] = [dict(side='enemy', unit=other['unit'], y=.2),
                           dict(side='enemy', unit='葛叶', y=.6)]
            game.step(row)
            seen = game.latest_data['screen']['seats'][6]
            self.assertTrue(seen['selectable'])
            self.assertEqual((seen['hp'], seen['bar']), (168, 192))
            row.update(timestamp=12., turn=3, rail=[])
            other.update(registered=False, merged=True, hp=None, shield=None, observed_states=[])
            result = game.step(row)
            after = game.latest_data['screen']['seats'][6]
            self.assertIn((ORDER[6], '暂时离场'), result.conditions)
            for key in ('hp','hp_known','shield','effects','bar','bar_known'):
                self.assertEqual(after[key], seen[key], key)
            self.assertTrue(after['alive'])
            self.assertFalse(after['selectable'] or after['selectable_by'])
            self.assertFalse(any(a['target'] == 6 for a in game.latest_data['actions']))
            other.update(registered=True, merged=False, hp=.2, shield=0.)
            row.update(timestamp=14., turn=4)
            game.step(row)
            back = game.latest_data['screen']['seats'][6]
            self.assertTrue(back['selectable'])
            self.assertEqual((back['hp'], back['shield']), (96, 0))
            game.reset()
            self.assertFalse(game.before_shade)
        finally:
            game.close()

    def test_visible_recovery_keeps_per_ally_choices_without_adding_status(self):
        game = Match(self.snap)
        try:
            row = battle('市加美', 1, {'寂灭现前':'3'})
            row['slots'][0]['button_form'] = '垂悯之刃'
            hint = game.step(row)
            self.assertEqual((hint.action_id, hint.scope, hint.seat), (6003, 'all_allies', ''))
            self.assertEqual(hint.target, '我方全体，无需挑人')
            self.assertEqual([a['target'] for a in game.latest_data['actions']], list(range(6)))
            effects = game.latest_data['screen']['seats'][0]['effects']
            self.assertFalse(any(e['name'] in ('垂悯之刃', '断罪之刃') for e in effects))
            row['slots'][0]['button_form'] = '断罪之刃'
            hint = game.step(row)
            self.assertTrue(hint.seat.startswith('enemy-'))
            self.assertEqual([a['target'] for a in game.latest_data['actions']], list(range(6, 12)))
        finally:
            game.close()

    def test_brief_detail_overlay_does_not_reroll_the_same_menu(self):
        game = Match(self.snap)
        try:
            row = battle('平将门', 4, {'凌空一击': '1'}, stamp=10.)
            row.update(button_check=True, countdown=19)
            first = game.step(row)
            request = game.latest_data
            self.assertEqual(first.action_id, 5921)
            for stamp in (10.4, 10.7):
                hidden = game.step(dict(row, detail=True, countdown=None, timestamp=stamp))
                self.assertFalse(hidden.action_id)
            row['slots'][7]['hp'] = .5
            row.update(timestamp=11.2, countdown=18)
            back = game.step(row)
            self.assertEqual((back.path, back.seat), (first.path, first.seat))
            self.assertIs(game.latest_data, request)
            # Changed fire, a long pause or auto play still invalidates the choice.
            game.step(dict(row, detail=True, timestamp=11.4))
            row.update(timestamp=11.6, orbs={'ally': 7})
            game.step(row)
            self.assertIsNot(game.latest_data, request)
            for flag, gap in [('detail', 2.), ('auto', .4)]:
                request = game.latest_data
                t = row['timestamp']
                game.step(dict(row, timestamp=t+.2, **{flag:True}))
                row.update(timestamp=t+gap)
                self.assertEqual(game.step(row).action_id, 5921)
                self.assertIsNot(game.latest_data, request)
        finally:
            game.close()

    def test_unread_bright_skill_holds_advice_instead_of_dropping_to_basic(self):
        game = Match(self.snap)
        try:
            row = battle('平将门', 1, {'凌空一击':'1'})
            row.update(button_check=True, unread_lit=(3,), command_count=3)
            hint = game.step(row)
            self.assertEqual(hint.state, 'unclear')
            self.assertIn('3 号按钮未认出', hint.title)
            self.assertFalse(hint.action_id)
            self.assertIsNone(game.latest_data)
            row.update(fire_pending=True, disabled_buttons=(3,))
            blocked = game.step(row)
            self.assertIn('3 号按钮未认出', blocked.title)
            self.assertEqual(blocked.buttons[2].title, '待确认')
            self.assertIsNone(game.latest_data)
            row.update(unread_lit=(), disabled_buttons=(2, 3), fire_pending=False)
            self.assertEqual(game.step(row).action_id, 5921)
        finally:
            game.close()

    def test_folder_swap_and_invalid_choice(self):
        with TemporaryDirectory() as temp:
            entry = Path(temp)/'entry.py'
            for offset in (0, 1, 3):
                entry.write_text("import sys,json\nfor line in sys.stdin:\n"
                                 "    q=json.loads(line)\n"
                                 f"    q['result']=dict(choice={offset})\n"
                                 "    print(json.dumps(q),flush=True)\n", encoding='utf8')
                with Brain(entry.parent) as other:
                    if offset == 3:
                        with self.assertRaisesRegex(PolicyError, 'B04'):
                            other.ask('draft', {'options': [1, 2]})
                    else:
                        self.assertEqual(other.ask('draft', {'options':[1, 2]})['choice'], offset)
            entry.unlink()
            with self.assertRaisesRegex(PolicyError,'B01'):
                revision(entry.parent)


    def test_same_open_menu_does_not_chase_hp_or_ocr_noise(self):
        game = Match(self.snap)
        try:
            r = battle('云间不见岳',2,{'巍峨':'1'},stamp=3.)
            r['button_check'] = True
            h1 = game.step(r)
            self.assertTrue(h1.action_id)
            n = game.brain.seq
            r['timestamp'] += .35
            r['turn'] += 1
            r['slots'][6].update(hp=None,shield=None)
            r['slots'][7]['hp'] = .68
            h2 = game.step(r)
            self.assertEqual((h1.action_id,h1.seat), (h2.action_id,h2.seat))
            self.assertEqual(n,game.brain.seq)
            r['timestamp'] += .35
            r['slots'][ORDER.index(h1.seat)]['selectable'] = False
            h3 = game.step(r)
            self.assertGreater(game.brain.seq,n)
            self.assertNotEqual(h3.seat,h1.seat)
            n = game.brain.seq
            r['timestamp'] += .35
            r['orbs']['ally']=4
            game.step(r)
            self.assertGreater(game.brain.seq,n)
        finally:
            game.close()

    def test_only_direct_or_repeated_exposed_absences_are_defeats(self):
        from duel_vitals import VitalSigns
        from types import SimpleNamespace
        m = Match(self.snap)
        signs = VitalSigns()
        row = battle('云间不见岳',1,{'巍峨':'1'},stamp=1.)
        a, b, c = row['slots'][2],row['slots'][6],row['slots'][7]
        fates = SimpleNamespace(track={},formation=SimpleNamespace(points={}))
        visible = {c['slot']:(395,113)}
        try:
            def send(round_id,t):
                row['timestamp']=t
                signs.round = round_id
                signs.last_panel = t,row['actor_slot']
                signs.reconcile(row,fates,visible)
                return m.step(row)
            send(1,1.)
            for t in (1.2,1.4,2.2,3.5):
                for s in (a,b):
                    s.update(life='dead',life_proof='lane',registered=False,hp=None)
                    fates.track[s['slot']]=dict(fate='dead')
                h = send(1,t)
                self.assertTrue(h.slots[2][2] and h.slots[6][2])
            h = send(2,6.)
            self.assertTrue(h.slots[2][2])
            self.assertFalse(h.slots[6][2])
            self.assertFalse(m.latest_data['screen']['seats'][6]['selectable'])
            b.update(life='alive',life_proof='emblem',unavailable=False)
            h = send(3,8.)
            self.assertTrue(h.slots[6][2])
            self.assertEqual(signs.returns,1)
        finally:
            m.close()

    def test_embers_and_attachment_keep_the_original_seat(self):
        game = Match(self.snap)
        try:
            row = battle('思金神',1,{'智火长明':'3'})
            row['slots'][1].update(unit='百羽凤凰火',embers=True,hp=.26,
                                   icons_full=[dict(key='buf567',stacks=2)])
            row['slots'][6].update(unit='平将门',observed_states=['附身'])
            row['slots'][7].update(unit='入内雀')
            row['available']['焰途']='1'
            h = game.step(row)
            seats = game.latest_data['screen']['seats']
            self.assertNotIn(ORDER[1], dict(h.conditions))
            self.assertTrue({1,6,7}<={q['target']for q in game.latest_data['actions']})
            self.assertEqual([e['stacks'] for e in seats[1]['effects'] if e['name']=='余烬'], [2])
            self.assertIn('附身',[e['name'] for e in seats[6]['effects']])
            self.assertTrue(seats[7]['alive'])
        finally:
            game.close()


class Reference(unittest.TestCase):
    def test_pointer_keeps_only_a_confirmed_price_on_the_same_lit_menu(self):
        from unittest.mock import patch
        from duel_vision import Panel
        panel = Panel()
        menu = (7, 11, 'ally-2', '平将门', 3)
        masked = (None, 'gold', False)
        zero = (0, 'gold', False)

        def read(raw, checked=masked, same=True, price=menu, fire=6, enabled=True, image=None):
            badges = [masked, masked, checked]
            panel.covered_prices(image, [680, 748, 816], {'orbs':{'ally':fire}}, price,
                                 same, {3} if enabled else set(), [None, None, '骄阳长明'],
                                 [masked, masked, raw], badges)
            return badges[2]

        with patch('duel_vision.tip', return_value=(819, 454)):
            self.assertEqual(read(masked), masked)
            read(zero, zero)
            for _ in range(6):
                self.assertEqual(read(masked), zero)
            self.assertEqual(read(zero), zero)
            for args in ({'same':False}, {'fire':5}, {'enabled':False},
                         {'price':(7, 12, *menu[2:])}):
                read(zero, zero)
                self.assertEqual(read(masked, **args), masked)
            for raw in ((2, 'gold', False), (None, 'red', False), (None, 'gold', True)):
                read(zero, zero)
                self.assertEqual(read(raw), masked)
                self.assertEqual(read(masked), masked)
        with patch('duel_vision.tip', return_value=(685, 450)):
            read(zero, zero)
            self.assertEqual(read(masked), masked)
            import numpy as np
            screen = np.zeros((480, 852, 3), np.uint8)
            screen[467:475, 820:822] = 205
            one = (1, 'gold', False)
            read(one, one, image=screen)
            screen[471, 821] = 190
            self.assertEqual(read(masked, image=screen), one)
            screen[468:474, 817:826] = 205
            self.assertEqual(read(masked, image=screen), masked)

    def test_same_menu_clock_keeps_identity_through_a_delayed_counter(self):
        from duel_vision import Panel
        p = Panel()
        menu = (12, 7, 'ally-2', '云间不见岳', 3)
        next_count = (12, 8, *menu[2:])
        p.known_menu = menu
        p.menu_timer = 19
        p.paths[3] = '归山之路'
        self.assertEqual(p.open_menu(next_count, 18, True), menu)
        self.assertIn(3, p.paths)
        self.assertEqual(p.open_menu((12,8,'ally-2','思金神',3), 17, True)[3], '思金神')
        self.assertEqual(p.open_menu(next_count, 20, True), next_count)
        self.assertFalse(p.paths)
        p.paths[3] = '归山之路'
        self.assertEqual(p.open_menu(next_count, 18, False), next_count)
        self.assertFalse(p.paths)

    def test_faint_translucent_body_needs_height_and_colour(self):
        import numpy as np
        from duel_vision import FreshFates
        strip = np.full((104, 120, 3), (54,87,172), np.uint8)
        self.assertFalse(FreshFates.faint_shade(strip, 6, 2))
        strip[24:31, 20:59] = (128, 105, 117)
        self.assertFalse(FreshFates.faint_shade(strip, 6, 2))
        strip[26:70, 27:32] = (129, 105, 117)
        self.assertTrue(FreshFates.faint_shade(strip, 6, 2))
        self.assertFalse(FreshFates.faint_shade(strip, 82, 74))

    def test_native_shield_requires_an_anchored_thin_strip(self):
        import numpy as np
        from duel_notices import native_shield
        img = np.full((960, 1704, 3), 78, np.uint8)
        rect = (0,0,852,480)
        img[210:212, 206:260] = (168,202,151)
        self.assertAlmostEqual(native_shield(img, rect, 100, 100), .4, delta=.02)
        img[206:220, 206:260] = (168,202,151)
        self.assertIsNone(native_shield(img, rect, 100, 100))
        img[:] = 78
        img[210:213, 251:300] = (168,202,151)
        self.assertIsNone(native_shield(img, rect, 100, 100))

    def test_missing_art_can_use_all_fixed_playable_slots_without_pointer(self):
        from duel_vision import Panel, fixed_slots
        from panel_profile import BUTTON_X
        panel = Panel()
        gold = [(0, 'gold', False), (1, 'gold', False), (2, 'gold', False)]
        with patch.object(panel, 'lit_disk', return_value=True), patch('duel_vision.tip', return_value=None):
            for owner in HEROES:
                menu = (1, 1, 'ally-1', owner, 3)
                paths = {}
                pos = panel.restore(None, None, menu, BUTTON_X[1:], set(), gold, [None]*3, paths, gold)
                expected = {s['slot']: s['name'] for s in skills_of(owner) if s['kind'] != 'passive'}
                self.assertEqual(set(pos), set(expected), owner)
                self.assertEqual(paths, {v:str(k) for k,v in expected.items()}, owner)
        for leader in LEADERS:
            self.assertFalse(fixed_slots(leader))

    def test_position_never_overrides_special_or_unverified_buttons(self):
        from duel_vision import Panel
        from panel_profile import BUTTON_X
        p = Panel()
        menu = (1, 1, 'ally-1', '平将门', 3)
        one = (0, 'gold', False)
        def apply(tag, *, off=(), label=None, last=None):
            paths = {}
            p.restore(None, None, menu, BUTTON_X[1:], set(off), [one, one, tag],
                      ['凌空一击', '时隙轮转', label], paths, [one, one, last or tag])
            return paths
        with patch.object(p, 'lit_disk', return_value=True), patch('duel_vision.tip', return_value=None):
            self.assertFalse(apply((None, 'gold', False)))
            self.assertFalse(apply((2, None, False)))
            self.assertFalse(apply(one, off=(3,)))
            self.assertFalse(apply(('被动', 'gold', False)))
            self.assertFalse(apply((2, 'red', True)))
            self.assertFalse(apply((2, 'gold', True)))
            for label in ('诳默', '邪光', '天威', '合守', '花烬'):
                self.assertFalse(apply(one, label=label))
            self.assertFalse(apply(one, last=(2, 'red', True)))
            p.foreign.add(3)
            self.assertFalse(apply(one))
            p.foreign.clear()
            self.assertEqual(apply((0, 'gold', False)), {'骄阳长明':'3'})
        with patch.object(p, 'lit_disk', return_value=False):
            self.assertFalse(apply(one))

    def test_button_form_beats_stale_seat_icon_and_does_not_depend_on_advice(self):
        obs = Observed()
        seat = dict(unit='平将门', icons_full=[dict(key='buf492')], button_form='防守架势')
        self.assertEqual(obs.stance(seat, 4, None, True)['name'], '防守架势')
        seat.update(icons_full=[dict(key='buf493')], button_form='攻击架势')
        self.assertEqual(obs.stance(seat, 4, None, True)['name'], '攻击架势')
        self.assertEqual(obs.stance(seat, 6, None, False)['name'], '防守架势')

    def test_short_plaque_vocabulary_and_independent_reveals(self):
        import numpy as np
        from duel_readers import Plaques
        p = Plaques(None)
        p.known = {n:n for n in ('阎魔','鬼灯','鬼切','大夜摩天阎魔')}
        vocab = {'魔':1,'鬼':2,'灯':3}
        a = np.zeros((4,16,4))
        a[1,8,1] = .999
        self.assertIsNone(p._fragment(a,vocab))
        a[2,8,1] = .987
        self.assertEqual(p._fragment(a,vocab)['name'],'阎魔')
        a[:,:,1] = 0
        a[:,3,2] = .99
        self.assertIsNone(p._fragment(a,vocab))
        a[:,8,1] = .998
        a[:,9,3] = .997
        self.assertIsNone(p._fragment(a,vocab))

    def test_specific_physical_indicator_and_dark_commander_art(self):
        import numpy as np
        from duel_disks import illumination
        from duel_vitals import medallion
        f = np.zeros((480,852,3),np.uint8)
        self.assertIs(illumination(f,752),False)
        f[408:480,721:784]=(26,150,196)
        f[431:461,737:767]=25
        f[467:474,750:756]=232
        self.assertIs(illumination(f,752),True)
        self.assertFalse(medallion(f,459,122))
        f[110:135,447:472]=(72,151,199)
        self.assertTrue(medallion(f,459,122))

    def test_names_text_and_ids(self):
        self.assertEqual(len(HEROES), 249)
        self.assertEqual(set(HEROES), {d['name'] for d in GUIDE['heroes'].values()})
        for name in HEROES:
            rows = skills_of(name)
            self.assertEqual(len(rows), 3)
            self.assertEqual(sorted(r['slot'] for r in rows), [1,2,3])
            self.assertTrue(all(lookup(name,r['name']) and 'description' not in r and 'cost' in r and r['scope'] for r in rows))
        self.assertEqual(set(RULES['skills']), set(GUIDE['skills']))
        self.assertEqual(len(LEADERS), 6)
        for sid, r in TARGETS.items():
            if sid in RULES['skills'] and not r.get('window'):
                self.assertEqual(skill(int(sid))['use'], r['use'])

    def test_stance_and_panel_copy(self):
        obs = Observed()
        seat = dict(unit='平将门', hp=.75, alive=True)
        card = dict(panel=dict(attack=6000, defense=1000))
        self.assertEqual(obs.stance(seat, 1, card, True)['name'], '防守架势')
        obs.remember(dict(turn=2, actions=[dict(turn=1, side='ally', confirmed=True,
                         actor='平将门', skill='时隙轮转')]), ORDER)
        self.assertEqual(obs.stance(seat, 1, card, True)['name'], '攻击架势')
        seat['icons_full'] = [dict(key='buf493')]
        self.assertEqual(obs.stance(seat, 1, card, True)['name'], '防守架势')
        panel = {'hp': 10000.}
        self.assertEqual(battle_panel(obs, [dict(unit='')], 0, panel, 8)['hp'], 24200.)
        self.assertEqual(panel['hp'], 10000.)

    def test_low_health_recovery_requires_roster_and_exclusive_evidence(self):
        import numpy as np
        from unittest.mock import Mock
        from duel_witness import corroborate
        row = battle('思金神',1)
        target, guest = row['slots'][6], row['slots'][9]
        target.update(unit='平将门', registered=False, hp=None, life='dead')
        guest.update(unit='入内雀', registered=False, hp=None)
        icons = Mock()
        icons.fit.return_value = 1.8
        icons.native.return_value = (920,211)
        icons.seat.return_value = [dict(key='buf223',score=.94)]
        def observe():
            corroborate(np.zeros((720,1280,3),np.uint8), (0,0,852,480), row, icons, [(467,127,36.,23)])
        observe()
        self.assertEqual(target['life'],'dead')
        icons.seat.return_value.append(dict(key='buf494',score=.91))
        target['conflict'] = True
        observe()
        self.assertEqual(target['life'],'dead')
        target['conflict'] = False
        observe()
        self.assertEqual(target['life_proof'],'emblem')
        self.assertIsNone(target['hp'])
        self.assertFalse(guest.get('merged'))  # 附身 does not imply a merged seat.
        guest.update(registered=True, merged=False, hp=.4)
        observe()
        self.assertFalse(guest['merged'])

    def test_cost_reader_needs_consistent_observations(self):
        from duel_prices import Meter
        from duel_badges import read_badges, weights
        from duel_flames import false_fires
        from duel_disks import red_rim
        import cv2 as cv
        import numpy as np
        frame = np.zeros((480,852,3), np.uint8)
        self.assertTrue({'0','1','2','3','passive','stand_in'} <= weights().keys())
        self.assertEqual(read_badges(frame, (0,0,852,480), frame, [683], None), [(None,None,False)])
        cv.circle(frame,(816,445),25,(10,12,210),5)
        self.assertTrue(red_rim(frame,816))
        self.assertFalse(red_rim(frame,683))
        frame[429:451,411:428] = (12,178,214)
        frame[456:466,411:428] = (61,155,206)
        frame[429:451,437:454] = (38,41,210)
        frame[456:466,437:454] = (75,118,151)
        self.assertEqual(false_fires(frame,2),1)
        meter = Meter()
        for n in range(2):
            r = dict(orbs={'ally':2},timestamp=n*.2,slots=[])
            meter.count(frame,r)
            if n == 0:
                self.assertTrue(r['fire_pending'])
            else:
                self.assertEqual(r['false_fire'],1)

    def test_live_badges_use_a_separate_frame_only_in_the_same_menu(self):
        from duel_badges import Band, native_crop
        from duel_prices import Meter
        import numpy as np
        import cv2 as cv
        rect, xs = (0,0,852,480), (687,752,818)
        rng = np.random.default_rng(42)
        im = rng.integers(0,255,(886,1576,4),dtype=np.uint8)
        norm = cv.resize(im[:,:,:3], (852,480), interpolation=cv.INTER_AREA)
        prev = Band(im)
        self.assertIsNotNone(prev.previous(im, rect, norm, xs))
        # Verification must run on the older crop, with a separate fallback
        # read for narrow digits which the shape classifier cannot recover.
        fn = object()
        with patch('duel_badges.read_badges', return_value=[(1,'gold',False)]*3) as decode:
            self.assertEqual(prev.previous(im, rect, norm, xs, fn)[1][2], (1,'gold',False))
            self.assertIs(decode.call_args.args[0], prev)
            self.assertIs(decode.call_args.args[-1], fn)
        for x in xs:
            np.testing.assert_array_equal(native_crop(im[:,:,:3],rect,x), native_crop(prev,rect,x))
        changed = norm.copy()
        changed[425:,650:720] = 0
        self.assertIsNone(prev.previous(im,rect,changed,xs))
        self.assertIsNone(prev.previous(im[:-2],rect,norm,xs))
        self.assertIsNone(prev.previous(im,(0,0,852,441),norm,xs))
        meter = Meter()
        tag = [(1,'gold',False)]
        self.assertEqual(meter.confirm(.2,'a',tag,tag), tag)
        self.assertEqual(meter.confirm(.4,'b',tag,[(2,'gold',False)])[0][0], None)
        self.assertEqual(meter.confirm(2.1,'b',tag)[0][0], None)
        self.assertEqual(meter.confirm(2.4,'b',tag), tag)

    def test_policy_shipping_inventory_is_separate_from_the_runtime(self):
        from check_opensource_clean import decision_files, inspect, INVENTORY
        payload = Path(__file__).with_name(INVENTORY).read_bytes()
        records = json.loads(payload)
        self.assertIsNone(inspect(INVENTORY,payload))
        self.assertTrue(inspect(INVENTORY,b'[]'))
        self.assertIn('大脑/entry.py',decision_files(payload))
        for name in ('../other.py','training.zip','private/file.py','E:bad.py'):
            with self.assertRaises(ValueError):
                decision_files(json.dumps(records+[[name,*records[0][1:]]]))
        with self.assertRaises(ValueError):
            decision_files(json.dumps(records+records))
        self.assertTrue(inspect('大脑/entry.py',b'x'))

    def test_optional_state_feature(self):
        import coach_icons_full as full
        try:
            with TemporaryDirectory() as temp, patch.object(full,'FILE', Path(temp)/'missing.npz'):
                full.data.cache_clear()
                self.assertFalse(full.data())
                full.FILE.write_bytes(bytes(full.SIZE))
                full.data.cache_clear()
                self.assertFalse(full.data())
        finally:
            full.data.cache_clear()
        if full.FILE.is_file():
            self.assertEqual(len(full.data()['icons_keys']), 569)
            self.assertEqual((full.FLOOR, full.GAP, full.CLEAR), (.8,.045,.865))

    def test_price_needs_two_corroborating_reads_on_the_same_menu(self):
        from duel_prices import Meter
        m = Meter()
        obscured = [(None, 'gold', False)]
        first = [(1, 'gold', False)]
        second = [(2, 'gold', False)]
        self.assertIsNone(m.confirm(.5, 'a', obscured, first)[0][0])
        self.assertIsNone(m.confirm(.6, 'b', obscured, first, [second])[0][0])
        self.assertEqual(m.confirm(.7, 'c', obscured, first, [first]), first)
        self.assertEqual(m.confirm(.8, 'd', first, obscured, [first]), first)
        self.assertIsNone(m.confirm(.9, 'e', second, first, [first])[0][0])
        self.assertIsNone(m.confirm(1., 'f', first, [(1, 'red', True)])[0][0])

    def test_sidebar_avoids_game_on_all_dpis(self):
        from duel_sidebar import area_for
        from coach_dock import overlap
        for dpi in (1, 1.25, 1.5):
            for x in (0, -1920):
                rect = (x,0,x+1920,1040)
                monitors = [dict(rect=rect, scale=dpi)]
                self.assertIsNone(area_for(rect,monitors))
                for game in ((x,0,x+1420,900),(x+499,45,x+1920,980),(x,0,x+1920,460)):
                    side = area_for(game,monitors)
                    self.assertTrue(side)
                    self.assertEqual(overlap(side,game),0)
                    self.assertGreaterEqual(side[0], x)
                    self.assertLessEqual(side[2],x+1920)


class FieldMarks(unittest.TestCase):
    def test_no_status_symbols_on_the_field(self):
        from duel_advisor import Hint
        from duel_battle_ui import SPECIAL
        self.assertNotIn('badges', Hint.__dataclass_fields__)
        self.assertEqual(SPECIAL, {'雷冢':'雷冢', '暂时离场':'幻化', '待确认':'待定'})
        self.assertNotIn('火焰形态', SPECIAL)

    def test_only_rings_and_full_shield_readings_by_the_seats(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from duel_advisor import Hint
        from duel_battle_ui import _team
        slots = tuple((k,'平将门',i!=4,.75) for i,k in enumerate(ORDER[:6]))
        hint = Hint('scanning','', slots=slots, gear=((ORDER[2],'蚌精'),),
                    shields=((ORDER[2],1.), (ORDER[3],.82)),
                    conditions=((ORDER[0],'雷冢'),(ORDER[1],'暂时离场')))
        calls, labels = [], []
        b = SimpleNamespace(hint=hint, images=[], scale=1., cv=Mock(), card=Mock(),
                            text=lambda x,y,t,*a,**kw: labels.append(t),
                            u=round, measure=lambda t,*a:len(t)*13, pos=lambda p:p,
                            _gauge=lambda *args:calls.append(args))
        _team(b, 0, 225, False)
        self.assertEqual([c[5] for c in calls], ['雷冢','幻化','','','倒下',''])
        self.assertEqual([c[2] for c in calls], [0,0,100,82,0,0])
        self.assertEqual(labels.count('1+'),1)
        self.assertIn('蚌精', labels)
        self.assertFalse(set(labels) & {'余烬','火焰形态','+3','冰冻','幻化'})

        from dataclasses import replace
        # A narrow window must leave room for the longest names even at the smallest scale.
        b.scale = 252/352
        b.u = lambda v: round(v*b.scale)
        b.hint = replace(hint, slots=tuple((k, '天剑韧心鬼切', True, 1.) for k in ORDER[:6]),
                         conditions=(), shields=())
        b.text = Mock()
        _team(b, 0, 116, False)
        widths = [b.u(c.kwargs['maxw']) for c in b.text.call_args_list if c.args[2] == '天剑韧心鬼切']
        self.assertEqual(len(widths), 6)
        self.assertGreaterEqual(min(widths), 49)


class LaneUncertainty(unittest.TestCase):
    def test_counter_is_the_only_exception_to_normal_channel_order(self):
        import numpy as np
        from types import SimpleNamespace
        from coach_icons_full import FullIcons
        reader = FullIcons()
        frame = np.full((720,1280,3), [10,22,37], np.uint8)
        seen = []
        def classified(instance, image, *args):
            if instance is reader:
                return [dict(key='buf475', stacks=None)]
            seen.append(tuple(image[0,0]))
            return [dict(key='buf473', stacks=1),dict(key='buf567', stacks=2)]
        slots = [dict(position=(205,169),slot=key,unit=name,registered=True,life='alive')
                 for key,name in zip(ORDER[:2]+ORDER[6:8],['百羽凤凰火','思金神','百羽凤凰火','葛叶'])]
        with patch('coach_icons_full.data',return_value=True), patch('coach_icons_full.bank_of',
                   side_effect=lambda size:SimpleNamespace(size=size)), patch.object(FullIcons,'seat',classified):
            reader.observe(frame,(0,0,852,480),dict(timestamp=5., match_id=2, panel=True,turn=1,slots=slots))
        self.assertEqual(seen, [(37,22,10)]*2)
        for seat in slots:
            keys = [s['key'] for s in seat['icons_full']]
            self.assertEqual(keys,['buf475','buf567'] if seat['unit']=='百羽凤凰火' else ['buf475'])

    def test_own_menu_overrides_a_tomb_only_for_the_confirmed_actor(self):
        from coach_fates import Fates
        from duel_vitals import VitalSigns
        f = Fates()
        for k in ('ally-1', 'ally-2'):
            f.track[k] = dict(fate='sealed', tomb=(135,266,.5,120))
        seats = [dict(slot='ally-1',unit='平将门'),dict(slot='ally-2',unit='流光追月神')]
        row = dict(slots=seats, side='ally', panel=True, panel_owner=True, actor_slot='ally-2',
                   actor='流光追月神', timestamp=34.)
        f.apply(row)
        s = seats[1]
        s.update(identity=True,life_proof='menu')
        for flag in ('detail','auto','nonstandard'):
            VitalSigns.confirm_actor(dict(row, **{flag:True}), f, None)
            self.assertTrue(s['entombed'])
        VitalSigns.confirm_actor(row,f,None)
        self.assertNotIn('entombed',s)
        self.assertNotIn('tomb_hp',s)
        self.assertEqual(s['life'],'alive')
        self.assertIsNone(s['hp'])
        self.assertIsNone(f.track['ally-2']['tomb'])
        self.assertTrue(seats[0]['entombed'])

    def test_stale_tomb_does_not_survive_an_unreadable_transition(self):
        from coach_fates import Fates, LAYOUTS, TOMB_GRACE
        f = Fates()
        seat = dict(slot='ally-1', unit='思金神')
        row = dict(slots=[seat, dict(slot='enemy-1',unit='须佐之男')],
                   emblem=lambda k,bar:True)
        stone = (*LAYOUTS[0]['ally'][0],.38,160)
        enemy = (*LAYOUTS[0]['enemy'][0],.9,153)
        seen = dict(layout=0,gold=[],red=[stone,enemy],shade=lambda x,y:0.)
        for i in range(5):
            f.step(i*.25,seen,row)
        f.apply(row)
        self.assertTrue(seat['entombed'])
        f.step(1.2,None,row)
        f.apply(row)
        self.assertTrue(seat['entombed'])
        row['emblem'] = lambda k,bar:None
        f.step(1.35,seen,row)
        f.step(1+TOMB_GRACE,None,row)
        f.apply(row)
        self.assertFalse(seat.get('entombed'))
        self.assertTrue(seat.get('unavailable'))
        self.assertIsNone(seat.get('life'))
        self.assertIsNone(seat.get('hp'))
        self.assertIsNone(seat.get('tomb_hp'))
        for i in range(4):
            f.step(4+i*.25,dict(seen,red=[enemy],gold=[stone]),row)
        f.apply(row)
        self.assertEqual(seat['life'],'alive')
        self.assertFalse(seat.get('unavailable'))

    def test_several_shades_need_a_present_host_and_their_missing_bars(self):
        from coach_fates import Fates, LAYOUTS
        f = Fates()
        team = ['言灵','平将门','葛叶','神乐','妖琴师','帝释天']
        row = dict(slots=[dict(slot=f'enemy-{n+1}',unit=name) for n,name in enumerate(team)])
        bars = [(x,y,.78,150) for x,y in LAYOUTS[0]['enemy']]
        def observe(t, active, shade):
            f.step(t,dict(layout=0, gold=[], red=[bars[i] for i in active], shade=lambda x,y:shade),row)
            f.apply(row)
        for t in range(3):
            observe(t,range(6),.3)
        for t in range(3,12):
            observe(t,[0,2,3],.32)
        for i in (1,4,5):
            self.assertTrue(row['slots'][i]['merged'])
            self.assertEqual(row['slots'][i]['life'],'alive')
        self.assertFalse(row['slots'][0].get('merged'))
        for t in range(12,24):
            observe(t,[0,2,3],.01)
        self.assertIsNone(row['slots'][1]['life'])
        self.assertFalse(row['slots'][1].get('merged'))
        for t in range(24,30):
            observe(t,[0,3],.3)
        self.assertIsNone(row['slots'][1]['life'])
        self.assertFalse(row['slots'][1].get('merged'))
        for t in range(30,33):
            observe(t,range(6),.3)
        for s in row['slots']:
            self.assertEqual(s['life'],'alive')
            self.assertFalse(s.get('merged'))
            self.assertFalse(s.get('unavailable'))

    def test_merge_needs_fresh_evidence_and_no_returning_bar(self):
        from coach_fates import Fates, LAYOUTS
        f = Fates()
        units = ['言灵', '平将门', '葛叶', '神乐', '妖琴师', '帝释天']
        row = dict(slots=[dict(slot=f'enemy-{n+1}', unit=name) for n, name in enumerate(units)])
        bars = [(x, y, .82, 160) for x, y in LAYOUTS[0]['enemy']]
        def frame(time, visible=None):
            seen = None if visible is None else dict(layout=0, gold=[], red=[bars[i] for i in visible],
                                                     shade=lambda x, y: .3)
            f.step(time, seen, row)
            f.apply(row)
        for n in range(4):
            frame(n*.2, range(6))
        for n in range(4, 16):
            frame(n*.2, [0, 2, 3])
        first, second = row['slots'][1], row['slots'][4]
        self.assertTrue(first['merged'] and second['merged'])
        frame(3.2, [0, 1, 2, 3])
        self.assertFalse(first.get('merged'))
        self.assertIsNone(first['life'])
        self.assertTrue(second['merged'])
        frame(3.4, [0, 1, 2, 3])
        self.assertEqual(first['life'], 'alive')
        frame(3.6)
        self.assertTrue(second['merged'])
        frame(4.4)
        self.assertFalse(second.get('merged'))
        self.assertIsNone(second['life'])
        self.assertTrue(second['unavailable'])

    def test_red_invaders_do_not_become_tiny_friendly_health_bars(self):
        from coach_fates import Fates, LAYOUTS
        f = Fates()
        row = dict(slots=[dict(slot='ally-5', unit='市加美'),dict(slot='ally-2',unit='百羽凤凰火'),
                          dict(slot='enemy-1',unit='须佐之男')], emblem=lambda k,b:False)
        x,y = LAYOUTS[0]['ally'][4]
        seen=dict(layout=0, red=[(x,y,.06,162),(*LAYOUTS[0]['enemy'][0],.53,144)],
                  gold=[(*LAYOUTS[0]['ally'][1],.22,158)], shade=lambda x,y:0.)
        for n in range(6):
            f.step(n,seen,row)
        f.apply(row)
        self.assertTrue(row['slots'][0]['foreign_bar'])
        self.assertIsNone(row['slots'][0]['hp'])
        self.assertIsNone(row['slots'][0]['life'])
        self.assertFalse(row['slots'][0].get('entombed'))

    def test_stackless_counter_does_not_default_to_one(self):
        seat = dict(unit='百羽凤凰火',alive=True,icons_full=[dict(key='buf567',stacks=None)])
        self.assertNotIn('余烬',[e['name']for e in Observed().read([seat],0)])
        for n in (4, 9, True, 0, -1):
            seat['icons_full'][0].update(stacks=n)
            self.assertNotIn('余烬',[e['name']for e in Observed().read([seat],0)])
        for n in (3,2,1):
            seat['icons_full'][0].update(stacks=n)
            self.assertEqual([e['stacks']for e in Observed().read([seat],0) if e['name']=='余烬'], [n])


class FastRevealAndForms(unittest.TestCase):
    def test_pair_requires_two_shared_timestamps_and_never_commits_hover(self):
        from types import SimpleNamespace
        from duel_readers import accept_reveal
        locked = {}
        def lock(side,ordinal,name):
            locked[side,ordinal] = name
            return True
        a,b='平将门','帝释天'
        reads = dict(ally=[(2.,a),(2.2,a)], enemy=[(2.2,b)])
        draft = SimpleNamespace(match_id=1, last_count=0, history={0:reads}, confirmed={})
        vision = SimpleNamespace(draft=draft,tracker=SimpleNamespace(lock_pick=lock))
        row = dict(match_id=1,scene='draft',picks=dict(ally={},enemy={}),timestamp=2.2)
        accept_reveal(vision,row)
        self.assertFalse(locked)
        reads['enemy'].append((2.4,b))
        row['timestamp']=2.4
        accept_reveal(vision,row)
        self.assertFalse(locked)
        reads['ally'].append((2.4,a))
        accept_reveal(vision,dict(row,ban_phase=True))
        self.assertFalse(locked)
        accept_reveal(vision,row)
        self.assertEqual(row['picks'],{'ally':{1:a},'enemy':{1:b}})
        self.assertEqual(row['revealed_rounds'],1)
        self.assertEqual(draft.last_count,0)
        reads['ally'].append((2.6,b))
        row.update(timestamp=2.6,picks=dict(ally={1:a},enemy={}))
        accept_reveal(vision,row)
        self.assertEqual(locked,{('ally',1):a,('enemy',1):b})

    def test_fire_requires_repeated_body_shape_without_moving_bar(self):
        from types import SimpleNamespace
        from duel_vitals import Phoenix
        import numpy as np
        fates = SimpleNamespace(formation=SimpleNamespace(layout=0))
        state = Phoenix()
        frame = np.zeros((480,852,3),dtype=np.uint8)
        seat = dict(slot='ally-1',unit='百羽凤凰火',registered=True,identity=True,life='alive',
                    position=(142,260),hp=.62,icons_full=[dict(key='buf567',stacks=2)])
        row = dict(match_id=1,timestamp=1.,slots=[seat])
        state.observe(frame,row,fates)
        self.assertFalse(seat.get('embers'))
        frame[322:352,128:155]=(33,104,251)
        row['timestamp']=1.4
        state.observe(frame,row,fates)
        self.assertFalse(seat.get('embers'))
        row['timestamp']=1.8
        state.observe(frame,row,fates)
        self.assertTrue(seat.get('embers'))
        self.assertEqual(seat['hp'],.62)
        frame[292:309,126:159]=(38,110,253)
        row['timestamp']=2.2
        state.observe(frame,row,fates)
        self.assertFalse(seat.get('embers'))
        self.assertEqual(seat['icons_full'][0]['stacks'],2)


if __name__=='__main__':
    unittest.main()

