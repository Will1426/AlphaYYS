"""Fictional snapshots for offline acceptance. No account dumps or image templates."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from alpha_catalog import ROOT, ensure_offline
from alpha_loadouts import prepare, REPORT, INVENTORY, PLAN


def fixture(directory, copies=23):
    from shikigami_registry import registry
    roster = json.loads((ROOT/'offline-roster.json').read_text('utf-8'))
    heroes, pieces = {}, []
    for ident,name,_,hp,atk,defense,spd,cri,crid,hit,res in roster['units']:
        if name not in registry.names:
            continue
        heroes['hero-'+str(ident)] = dict(heroId=ident, level=40, star=6, awake=1,
            attrs=[[n,0,0,n] for n in (hp,spd,crid-1,cri,defense,atk)]+[hit,res],
            skinfo=[],equips=[])
    for i in range(copies):
        for slot,(key,val) in enumerate(zip(('attack_flat','speed','defense_flat','effect_hit','hp_flat','crit_rate'),
                                           (486,57,104,.55,2052,.55)),1):
            stats = ['speed','attack_rate','hp_rate','crit_damage','defense_rate']
            # Monotone synthetic rolls exercise the uniqueness proof in each remaining pool.
            pieces.append(dict(id=f'piece-{i}-{slot}', setId='招财猫', quality=6, level=15, slot=slot,
                               equippedState='bag', mainAttrType=key, mainAttrValue=val,
                               subAttributes=[dict(type=s,value=(i+1)*(.4 if s=='speed' else .004))
                                              for s in stats if s != key][:4]))
    data = dict(format='mumu-snapshot-v1',completeness='complete',capturedAt='2026-01-01T12:00:00Z',
                player=dict(serverId='test',shortId='fixture'),heroes=heroes,hero_equips=pieces,
                heroCount=len(heroes),retainedCount=len(pieces),inventoryCount=len(pieces))
    path=Path(directory)/'合成 库存.json'
    path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    return path


class ReleaseTests(unittest.TestCase):
    def test_default_sequential_no_sharing(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            cards=prepare(fixture(tmp), root=root)
            self.assertEqual(len(cards), 20)
            self.assertEqual(len(set(k for c in cards for k in c['pieces'])),120)
            self.assertTrue(all(c['verified'] and c['pre_ties']==1 and c['number']==i+1 for i,c in enumerate(cards)))
            self.assertEqual((root/REPORT).read_text('utf8').count('<article>'),20)
            from inventory_plans import recommended_pool
            saved=json.loads((root/PLAN).read_text('utf8'))
            self.assertEqual(len(recommended_pool(root/INVENTORY,ensure_offline(root),saved['account'])),20)

    def test_desktop_export_with_support_soul_and_bad_instance_isolated(self):
        from optimizer_inventory import readonly
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture(root)
            data = json.loads(path.read_text('utf8'))
            data['format'] = 'yys-desktop-cache-v1'
            data['souls'] = data.pop('hero_equips')
            # One unusable item and a partial support set must not stop allocation.
            data['souls'][0].update(setId='空蝉',level=0)
            data['souls'][1].update(setId='空蝉')
            bad = next(iter(data['heroes'].values()))
            bad['attrs'][0][3] += 30
            path.write_text(json.dumps(data), encoding='utf-8-sig')
            notices = []
            cards = prepare(path, root=root, notices=notices)
            self.assertEqual(len(cards), 20)
            self.assertEqual(len({p for c in cards for p in c['pieces']}), 120)
            self.assertTrue(all(c['verified'] for c in cards))
            self.assertIn('生命分项', notices[0])
            self.assertIn(notices[0], (root/REPORT).read_text('utf8'))
            with readonly(root/INVENTORY) as db:
                self.assertEqual(db.execute('SELECT format FROM inventory_snapshot').fetchone()[0],data['format'])
                self.assertEqual(db.execute("SELECT count(*) FROM soul WHERE catalog_name='空蝉'").fetchone()[0],2)

    def test_every_supported_hero_roundtrips_different_gear_and_awakening(self):
        from dataclasses import astuple
        from optimizer_inventory import Intrinsic, Item, readonly, stat_sum
        from shikigami_registry import registry
        from soul_inference import Panel
        from draft_species import PUBLIC_SPECIES
        with TemporaryDirectory() as tmp:
            with readonly(ensure_offline(tmp)) as db:
                catalog = {name: Panel(*values) for name, *values in db.execute(
                    "SELECT name,hp,atk,def,spd,cri,crid,efh,efr FROM decision_unit")}
                units = {n for n, in db.execute('SELECT name FROM shikigami')} | set(PUBLIC_SPECIES.values())
        heroes = sorted(units.intersection(registry.names))
        self.assertEqual(set(registry.names) - set(heroes), {'晴明', '神乐', '源赖光'})
        def kit(count):
            return tuple(Item('fixture', str(i), '生命套', i, 15, 6, None,
                              (('main','hp_flat','points','10'), ('sub','hp_rate','fraction','.016'),
                               ('sub','speed','points','1.5'))) for i in range(1,count+1))
        bonuses = {'生命套': ('hp_rate', .15)}
        for name in heroes:
            public = catalog.get(name)
            # Also exercise a supported hero missing from the older catalog.
            reference = public or Panel(13333, 3000, 444, 120, .11, 1.5)
            hp, atk, defense, speed, crit, damage, hit, resist = astuple(reference)
            for size, bonus in ((0, 0.), (2, .15), (4, .1), (6, .15)):
                with self.subTest(name=name, current=size):
                    current = stat_sum(kit(size), bonuses)
                    hp_rate = .016 * size + {0:0., 2:.15, 4:.15, 6:.3}[size]
                    rows = dict(hp=(hp, size*10, hp_rate+bonus), attack=(atk,0,0),
                                defense=(defense,0,0), speed=(speed,1.5*size,0),
                                crit_rate=(crit,0,0), crit_damage_bonus=(damage-1,0,0))
                    base = Intrinsic.from_export(rows, current, public, totals=reference)
                    self.assertAlmostEqual(base.naked[0], hp*(1+bonus))
                    self.assertEqual(base.naked[1:], astuple(reference)[1:])
                    new = base.panel(kit(6), bonuses)
                    self.assertAlmostEqual(new.hp, hp*(1+bonus+.396)+60)
                    self.assertAlmostEqual(new.speed, speed+9)

    def test_same_gear_on_different_heroes_and_no_partial_set_bonus(self):
        from import_inventory import import_file
        from optimizer_inventory import load_inventory
        from calculator_search import target_sets
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture(tmp, copies=2)
            directory = ensure_offline(tmp)
            data = json.loads(path.read_text('utf8'))
            roster = json.loads((ROOT/'offline-roster.json').read_text('utf8'))
            names = {i:n for i,n,*_ in roster['units']}
            owners = list(data['heroes'].items())[:3]
            for turn, (owner, entry) in enumerate(owners):
                raw = json.loads(json.dumps(data))
                hero = raw['heroes'][owner]
                name = names[entry['heroId']]
                # These public values deliberately differ from the old directory.
                hero['attrs'][0][0] += 2000
                hero['attrs'][0][2] = .1 + .05 * turn
                hero['attrs'][0][3] = hero['attrs'][0][0] * (1 + hero['attrs'][0][2])
                for piece in raw['hero_equips'][:6]:
                    piece.update(setId='招财猫' if piece['slot'] <= 4 else '空蝉',
                                 equippedState=f'已装备 · {name}（实例 {owner}）',
                                 mainAttrType='speed', mainAttrValue=1, subAttributes=[])
                    hero['equips'].append(piece['id'])
                hero['attrs'][1][1] = 6
                hero['attrs'][1][3] += 6
                hero['attrs'][4][2] = .30
                hero['attrs'][4][3] *= 1.30
                path.write_text(json.dumps(raw), encoding='utf8')
                db = root / f'ledger-{turn}.sqlite'
                import_file(path, db, directory)
                inv = load_inventory(db, directory, registered_only=True)
                self.assertFalse(inv.warnings)
                key, = [k for k, pieces in inv.worn.items() if pieces]
                self.assertAlmostEqual(inv.bases[key].naked[0], hero['attrs'][0][3])
                self.assertAlmostEqual(inv.bases[key].naked[3], entry['attrs'][1][0])
                self.assertEqual(target_sets(inv.worn[key], inv.bonuses), ('招财猫', None, None))
                self.assertEqual(len(inv.items), 12)

    def test_unverified_full_support_set_excluded_with_notice(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture(root, 3)
            data = json.loads(path.read_text('utf8'))
            for piece in data['hero_equips'][:6]:
                piece['setId'] = '空蝉'
            path.write_text(json.dumps(data), encoding='utf8')
            notices = []
            self.assertEqual(len(prepare(path, root=root, notices=notices)), 2)
            self.assertIn('空蝉可组成六件套', notices[0])

    def test_input_failures_explain_the_field_without_echoing_player_data(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture(root, 1)
            data = json.loads(path.read_text('utf8'))
            for edits, label in [({'format':'untrusted-marker'}, '桌面版或 MuMu'),
                                 ({'format':'yys-desktop-cache-v1'}, 'souls'),
                                 ({'hero_equips':None}, 'hero_equips'),
                                 ({'excludedCount':1}, '排除项'),
                                 ({'completeness':'partial'}, '完整'),
                                 ({'capturedAt':'untrusted-marker'}, 'capturedAt'),
                                 ({'player':{}}, '区服与角色')]:
                path.write_text(json.dumps(dict(data, **edits)), encoding='utf8')
                with self.assertRaisesRegex(ValueError, label) as caught:
                    prepare(path, root=root)
                self.assertNotIn('untrusted-marker', str(caught.exception))
            path.write_text('{"x":', encoding='utf8')
            with self.assertRaisesRegex(ValueError, '第 1 行'):
                prepare(path, root=root)
            self.assertFalse((root/INVENTORY).exists())

    def test_short_inventory_and_bad_json_keep_previous(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=fixture(tmp,2)
            self.assertEqual(len(prepare(path, root=root)),2)
            before=(root/INVENTORY).read_bytes()
            path.write_text('{}')
            with self.assertRaises(ValueError):
                prepare(path, root=root)
            self.assertEqual((root/INVENTORY).read_bytes(),before)
            with self.assertRaises(ValueError):
                prepare(path,0,root=root)


    def test_drop_with_spaces_and_larger_count(self):
        from alpha_desktop import make_window, StartScreen
        from types import SimpleNamespace
        import time
        with TemporaryDirectory() as tmp:
            f=fixture(tmp)
            window=make_window()
            try:
                app=StartScreen(window,Path(tmp))
                window.update()
                self.assertEqual(app.amount.get(),'20')
                if window.TkdndVersion:
                    self.assertTrue(app.pick.tk.call('bind',str(app.pick),'<<Drop>>'))
                app.amount.set('21')
                event=SimpleNamespace(data='{'+f.as_posix()+'}')
                self.assertEqual(app.drop(event),'copy')
                deadline=time.monotonic()+35
                while app.busy and time.monotonic()<deadline:
                    window.update()
                    time.sleep(.025)
                self.assertEqual(app.recent,21,app.message.get())
                self.assertEqual(str(app.open_btn['state']),'normal')
            finally:
                window.destroy()

    def test_empty_gpu_result_falls_back_but_invalid_cpu_result_fails(self):
        from unittest.mock import Mock, patch
        from types import SimpleNamespace
        from coach_ocr import CoachOCR
        gpu, cpu = Mock(), Mock()
        gpu.text_rec.session.session.get_providers.return_value = ['DmlExecutionProvider']
        cpu.text_rec.session.session.get_providers.return_value = ['CPUExecutionProvider']
        gpu.text_rec.return_value = ([("", 0.)] * 3, .002)
        cpu.text_rec.return_value = ([(x, .99) for x in ("0/8", "3/8", "7/8")], .02)
        factory = Mock(side_effect=[gpu, cpu])
        with patch.dict('sys.modules', onnxruntime=SimpleNamespace(get_available_providers=lambda:['DmlExecutionProvider']),
                        rapidocr_onnxruntime=SimpleNamespace(RapidOCR=factory)):
            engine = CoachOCR()
            engine.verify_digits()
            self.assertEqual(engine.backend, 'CPU')
            self.assertIn('DirectML', engine.fallback_reason)
            cpu.text_rec.return_value = ([], .1)
            with self.assertRaises(ValueError):
                engine.verify_digits()

    def test_self_check_timeout_and_cpu_switch(self):
        import subprocess
        from unittest.mock import patch
        from alpha_desktop import dispatch_coach, check_recognition
        with patch("alpha_desktop.subprocess.run", side_effect=subprocess.TimeoutExpired("check", 45)) as run:
            self.assertIn("超时", check_recognition(True))
            self.assertEqual(run.call_args.args[0][-2:], ["--check-runtime", "--cpu"])
        with patch("alpha_desktop.subprocess.Popen") as launch:
            for cpu, expected in ((True, "cpu"), (False, "auto")):
                dispatch_coach(cpu=cpu)
                self.assertEqual(launch.call_args.args[0][-3:], ["--coach", "--ocr-device", expected])

    def test_directml_init_failure_uses_cpu(self):
        from unittest.mock import Mock,patch
        from types import SimpleNamespace
        from coach_ocr import CoachOCR
        cpu=Mock()
        cpu.text_rec.session.session.get_providers.return_value=['CPUExecutionProvider']
        factory=Mock(side_effect=[RuntimeError('adapter unavailable'),cpu])
        with patch.dict('sys.modules',onnxruntime=SimpleNamespace(get_available_providers=lambda:['DmlExecutionProvider']),
                        rapidocr_onnxruntime=SimpleNamespace(RapidOCR=factory)):
            self.assertEqual(CoachOCR().backend,'CPU')
            self.assertEqual(factory.call_count,2)
            self.assertNotIn('rec_use_dml',factory.call_args.kwargs)

    def test_empty_art_is_not_evidence(self):
        from coach_client_index import client_index,portrait_owner
        from coach_state_icons import atlas
        from coach_queue import client_faces
        from unittest.mock import patch
        readers = (client_index, client_faces, atlas)
        for reader in readers:
            reader.cache_clear()
            self.addCleanup(reader.cache_clear)
        with patch("vision_reference.bank", return_value={}):
            self.assertEqual(client_index(),({},{}))
            self.assertIsNone(portrait_owner({'unit':'unknown'}))
            self.assertIsNone(client_faces())
            self.assertIsNone(atlas())

