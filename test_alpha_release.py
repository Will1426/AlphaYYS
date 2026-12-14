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
        self.assertEqual(client_index(),({},{}))
        self.assertIsNone(portrait_owner({'unit':'unknown'}))
        self.assertIsNone(client_faces())
        self.assertIsNone(atlas())

