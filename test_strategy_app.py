"""Desktop integration tests use temporary synthetic accounts and real registered skill kits."""
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from threading import Thread
import unittest
from unittest.mock import patch

from import_inventory import import_file
from match_learner import MatchMemory
from match_loadouts import inventory_lineup_pool
from strategy_local import CARDS, PLAN, REPORT, RecordingCounts, dashboard, document, exclusive, save_json, save_recordings
from strategy_tasks import TaskController, python_console
from strategy_workflow import DRAFT_BOOK, GEAR_FOLDER, INVENTORY, JOURNAL, LAST, copy_database, full_optimize, job_folder, recover

OWN=("妖琴师","阎魔","卑弥呼","千姬","食灵","绘世花鸟卷")
FOES=(("三尾狐","阎魔","铁鼠","神启荒","千姬"),("封阳君","禅心云外镜","鬼王酒吞童子","神无月","彼岸花"))


def synthetic_account(root):
    data=root/"data";data.mkdir()
    catalog=data/"onmyoji.sqlite"
    names=tuple(dict.fromkeys((*OWN,"素材","备用",*FOES[0],*FOES[1],"神乐","晴明","源赖光")))
    with closing(sqlite3.connect(catalog)) as db,db:
        db.executescript("""CREATE TABLE active(sha);INSERT INTO active VALUES('fixture');
            CREATE TABLE shikigami(id,name);CREATE TABLE soul(id,name,kind,suit_text,effect_pieces);
            INSERT INTO soul VALUES(1,'招财猫','御魂','防御加成30%',4);
            CREATE TABLE decision_unit(name,hp,atk,def,spd,cri,crid,efh,efr);
            CREATE TABLE skill(character_id,ordinal,name,effect,levels_json);""")
        db.executemany("INSERT INTO shikigami VALUES(?,?)",enumerate(names,1))
        db.executemany("INSERT INTO decision_unit VALUES(?,12000,1600,450,115,.1,1.5,0,0)",[(n,) for n in names])
    heroes={};gear=[]
    def hero(i,name,level,eq,b):
        speed=sum(i+.01*slot for slot in range(1,7)) if eq else 0
        delta=.1 if eq else 0
        attrs=[[12000,100*b,delta,12000*(1+delta)+100*b],[115,20*b+speed,0,115+20*b+speed],
               [.5,0,0,.5],[.1,0,0,.1],[450,3*b,.6*b,450*(1+.6*b)+3*b],[1600,11*b,0,1600+11*b],0,0]
        return dict(heroId=names.index(name)+1,level=level,star=6 if level==40 else 2,awake=1,
                    attrs=attrs,skinfo=[],equips=eq)
    for i in range(6):
        keys=[f"piece-{i}-{s}" for s in range(1,7)]
        owner="hero0" if i==5 else "donor" if i==0 else None
        for slot,(typ,value) in enumerate(zip(("attack_flat","speed","defense_flat","hp_rate","hp_flat","hp_rate"),
                                               (11,20,3,.05,100,.05)),1):
            if slot == 4 and i in (1,3):
                typ, value = "effect_hit", .55
            label="妖琴师" if i==5 else "素材"
            gear.append(dict(id=keys[slot-1],quality=6,level=15,setId="招财猫",slot=slot,
                             equippedState=f"已装备 · {label}（实例 {owner}）" if owner else "bag",
                             mainAttrType=typ,mainAttrValue=value,
                             subAttributes=[dict(type="speed",value=i+.01*slot)]))
        if owner:
            heroes[owner]=hero(i,label,40 if i==5 else 1,keys,1)
    for i,n in enumerate(OWN[1:],1):
        heroes[f"hero{i}"]=hero(0,n,40,[],0)
    reserve=[dict(piece,id=f"reserve-{piece['slot']}",level=12,
                  equippedState="已装备 · 备用（实例 reserve）") for piece in gear[:6]]
    heroes["reserve"]=hero(0,"备用",1,[p["id"] for p in reserve],1)
    gear.extend(reserve)
    gear.append(dict(gear[0],id="discarded",equippedState="bag",garbage=True,
                     subAttributes=[dict(type="speed",value=99)]))
    raw=dict(format="mumu-snapshot-v1",completeness="complete",capturedAt="2026-01-01T12:00:00Z",
             player={"serverId":"demo","shortId":"synthetic"},heroes=heroes,hero_equips=gear,
             heroCount=len(heroes),retainedCount=len(gear),inventoryCount=len(gear))
    snapshot=root/"fixture.json";save_json(snapshot,raw)
    definitions=[dict(id=f"team-{i}",name=f"合成对手{i}",commander="神乐",seats=[
        dict(name=n,soul="招财猫",mains=["speed","hp_rate","hp_rate"],speed=[177,190]) for n in team])
        for i,team in enumerate(FOES)]
    save_json(data/"meta_opponents.json",dict(opponents=definitions))
    return snapshot,catalog


class DesktopWorkflowTests(unittest.TestCase):
    def test_dressed_json_to_cards_experience_weighted_report_and_active_coach_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            file,catalog=synthetic_account(root)
            memory=MatchMemory(root/"private/match_memory.sqlite")
            memory.store(dict(source="synthetic",game="1",played=time.time(),personal=True,result="win",
                              picks={"ally":list(OWN[:5]),"enemy":list(FOES[0])},masters={"enemy":"神乐"},
                              seats={"1":{"name":FOES[0][0],"soul":"薙魂","soul_confirmed":True,
                                          "speed":[183,187],"speed_measured":True}},
                              bans={"ally":"葛叶"}))
            old_catalog=catalog.read_bytes()
            called=[]
            def cache(advisor,weights,mapper):
                called.append(tuple((h.key,h.panel.speed) for h in advisor.pool))
                advisor.book.flush()
                return dict(tables=1,paired_worlds_replaced=0)
            result=full_optimize(root=root,snapshot=file,workers=1,optimization={"rollouts":1,"screen":1,"turns":2},
                                 training={"samples":2,"validation_samples":2,"population":1,"generations":1,
                                           "cache_refresh":cache},log=lambda _:None)
            self.assertEqual(catalog.read_bytes(),old_catalog)
            folder=root/GEAR_FOLDER
            proof=document(folder/"INGAME-PROOFS.json")
            self.assertEqual(proof["baseline"],"equipment")
            self.assertEqual(proof["memory_games"],1)
            d,e=proof["opponents"]
            self.assertGreater(d["memory_weight"],e["memory_weight"])
            self.assertGreater(d["seats"][0]["speed"][0],177)
            self.assertIn("薙魂",d["seats"][0]["observed_souls"])
            rows=proof["comparison"]
            self.assertTrue(any(r["species"]=="素材" and not r["keep"] for r in rows))
            self.assertTrue(any(r["species"]=="备用" and r["keep"] for r in rows))
            blocked={g for r in rows if r["keep"] for g in r["keys"]}
            cards=proof["cards"]
            for i,c in enumerate(cards,1):
                self.assertEqual((c["number"],c["verified"],c["at_best_after_limits"]),(i,True,1))
                self.assertNotIn(c["metric"],c["limits"])
                self.assertFalse(blocked.intersection(c["pieces"]))
                blocked.update(c["pieces"])
            plan_keys={piece for row in document(folder/PLAN)["outfits"] for piece in row["pieces"]}
            self.assertEqual(len(plan_keys),36)
            self.assertTrue(plan_keys.issubset(blocked))
            md=(folder/CARDS).read_text("utf8")
            self.assertIn("第一步请先在游戏内一键卸载",md.split("##")[0])
            self.assertIn("已在身上保持不动",md.split("##")[0])
            self.assertIn("未装备",md)
            self.assertEqual(result["mode"],"full")
            self.assertEqual(called[0],tuple((h.key,h.panel.speed) for h in inventory_lineup_pool(root/INVENTORY,catalog=catalog)))
            self.assertTrue((root/DRAFT_BOOK).exists())
            self.assertFalse((root/JOURNAL).exists())
            stats=dashboard(root)
            self.assertEqual((stats["usable"],stats["main"],stats["kits"],stats["bans"]),(36,5,6,1))

    def test_failure_before_publication_keeps_old_snapshot_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);snapshot,catalog=synthetic_account(root)
            import_file(snapshot,root/INVENTORY,catalog)
            before=(root/INVENTORY).read_bytes()
            original={"message":"old"};save_json(root/LAST,original)
            with patch("stripped_optimizer.run",side_effect=ValueError("incomplete")):
                with self.assertRaisesRegex(ValueError,"incomplete"):
                    full_optimize(root=root,snapshot=snapshot,workers=1,log=lambda _:None)
            self.assertEqual((root/INVENTORY).read_bytes(),before)
            self.assertEqual(document(root/LAST),original)
            self.assertFalse((root/JOURNAL).exists())

    def test_publication_recovery_after_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);work=job_folder(root)
            save_json(work/LAST,{"published":True})
            save_json(root/JOURNAL,dict(job=work.name,outputs=[LAST.as_posix()]))
            recover(root);recover(root)
            self.assertEqual(document(root/LAST),{"published":True})
            self.assertFalse(work.exists())

    def test_import_selection_reuses_salt_and_selects_explicit_account_on_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);snapshot,catalog=synthetic_account(root)
            first=import_file(snapshot,root/INVENTORY,catalog,include_account=True)["account_key"]
            raw=document(snapshot);raw["player"]["shortId"]="other"
            second_file=root/"other.json";save_json(second_file,raw)
            second=import_file(second_file,root/INVENTORY,catalog,include_account=True)["account_key"]
            self.assertNotEqual(first,second)
            with closing(sqlite3.connect(root/INVENTORY)) as db:
                salt=db.execute("SELECT salt FROM inventory_secret").fetchone()
                stamp=db.execute("SELECT selected_data_sha256 FROM inventory_snapshot WHERE account_key=?",(second,)).fetchone()[0]
            save_json(root/GEAR_FOLDER/PLAN,dict(account=second,snapshot=stamp))
            def inspect_staged(inventory,*args,account,**kwargs):
                with closing(sqlite3.connect(inventory)) as db:
                    self.assertEqual(db.execute("SELECT salt FROM inventory_secret").fetchone(),salt)
                self.assertEqual(account,first)
                raise ValueError("verified staging")
            with patch("stripped_optimizer.run",side_effect=inspect_staged),self.assertRaisesRegex(ValueError,"verified staging"):
                full_optimize(root=root,snapshot=snapshot,workers=1,log=lambda _:None)

    def test_open_reader_sees_complete_database_during_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            original=root/"old.sqlite"
            with closing(sqlite3.connect(original)) as db,db:
                db.execute("CREATE TABLE v(i)")
                db.execute("INSERT INTO v VALUES(1)")
            updated=root/"updated.sqlite";copy_database(original,updated)
            with closing(sqlite3.connect(updated)) as db,db:
                db.execute("UPDATE v SET i=2")
            with closing(sqlite3.connect(original)) as reader:
                reader.execute("BEGIN")
                self.assertEqual(reader.execute("SELECT i FROM v").fetchone(),(1,))
                worker=Thread(target=copy_database,args=(updated,original));worker.start()
                self.assertEqual(reader.execute("SELECT i FROM v").fetchone(),(1,))
                reader.commit()
                worker.join(5)
                self.assertFalse(worker.is_alive())
                self.assertEqual(reader.execute("SELECT i FROM v").fetchone(),(2,))

    def test_prior_six_kept_while_a_partial_donor_is_unloaded(self):
        from types import SimpleNamespace
        from stripped_report import changes
        old=[dict(worn_now=True,number=i,hero_key=k,species=k,pieces=[dict(key=p) for p in keys])
             for i,(k,keys) in enumerate((("阎魔",range(6)),("妖琴师",[7,8])),1)]
        make=lambda keys:(tuple(SimpleNamespace(key=p) for p in keys),None)
        rows,reserved=changes(old,{"阎魔":make(range(6)),"千姬":make(range(7,13))})
        self.assertEqual(reserved,set(range(6)))
        self.assertEqual([(r["same"],r["keep"],r["displaced"]) for r in rows],
                         [(True,True,[]),(False,False,["千姬"])])

    def test_external_sidebar_and_project_lock_prevent_double_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            controller=TaskController(root)
            with patch("strategy_tasks.subprocess.Popen") as launch:
                with patch("strategy_tasks.focus_coach",return_value=True):
                    self.assertFalse(controller.start_coach())
                with exclusive(root/"private/strategy-coach.lock"), patch("strategy_tasks.focus_coach",return_value=False):
                    self.assertFalse(controller.start_coach())
                launch.assert_not_called()

    def test_settings_dedup_and_status_read_without_creating_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);counter=RecordingCounts()
            self.assertEqual(dashboard(root,counter)["games"],0)
            self.assertFalse((root/"private").exists())
            video=root/"录屏";video.mkdir()
            save_json(root/"private/local_settings.json",{"other":7})
            save_recordings(root,video)
            self.assertEqual(document(root/"private/local_settings.json")["other"],7)
            first=video/"甲.MP4";first.write_bytes(b"same")
            (video/"renamed.mp4").write_bytes(b"same");(video/"new.mp4").write_bytes(b"new")
            memory=MatchMemory(root/"private/match_memory.sqlite")
            memory.store_video(sha256(b"same").hexdigest(),first,first.stat(),[])
            memory.store(dict(source="me",game=1,personal=True,played=time.time(),picks={"enemy":["阎魔"]},
                              bans={"enemy":"阎魔"},actions=[dict(turn=1,side="enemy",actor="阎魔",skill="鬼面")]))
            for _ in range(2):
                state=dashboard(root,counter)
                self.assertEqual([state[k] for k in ("pending","ingested","games","personal","bans","actions")],[1,1,1,1,1,1])
            self.assertFalse((root/"data").exists())

    def test_process_tree_streams_lines_cancels_children_and_releases_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);ctrl=TaskController(root)
            with exclusive(root/"private/strategy-learning.lock"):
                self.assertFalse(ctrl.start("full"))
            marker=root/"child survived"
            child="import time,sys,pathlib;time.sleep(2);pathlib.Path(sys.argv[1]).touch()"
            script="import sys,subprocess,time;sys.stdin.readline();p=subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]);print('child ready',flush=True);time.sleep(30)"
            self.assertTrue(ctrl.start("quick",command=[python_console(),"-u","-c",script,child,str(marker)]))
            try:
                self.assertEqual(ctrl.events.get(timeout=10),("line","child ready"))
                self.assertFalse(ctrl.start("full"))
                self.assertTrue(ctrl.stop())
                self.assertFalse(ctrl.stop())
                kind,(code,stop)=ctrl.events.get(timeout=10)
                self.assertEqual((kind,stop),("done",True))
                self.assertNotEqual(code,0)
                time.sleep(2.1)
                self.assertFalse(marker.exists())
                self.assertIsNone(ctrl.process)
            finally:
                ctrl.stop()

    def test_native_window_layout_and_stop_button(self):
        import tkinter as tk
        from strategy_app import StrategyApp
        from live_capture import dpi_mode
        if os.name=="nt":self.assertEqual(dpi_mode(),"PerMonitorV2")
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);recordings=root/"videos";recordings.mkdir();save_recordings(root,recordings)
            view=tk.Tk()
            app=StrategyApp(view,root)
            try:
                def until(predicate):
                    deadline=time.monotonic()+10
                    while not predicate() and time.monotonic()<deadline:
                        view.update()
                        time.sleep(.015)
                    self.assertTrue(predicate())
                until(lambda:bool(app.state))
                for width in (900,600):
                    view.geometry(f"{width}x570")
                    view.update()
                    for key in ("fast","tune","quick","full","coach","import","stop",CARDS,REPORT):
                        b=app.buttons[key]
                        self.assertGreaterEqual(b.winfo_width(),b.winfo_reqwidth())
                        self.assertLessEqual(b.winfo_rootx()+b.winfo_width(),view.winfo_rootx()+view.winfo_width())
                    for label in app.wrap:
                        if label.winfo_ismapped():self.assertGreaterEqual(label.winfo_height(),label.winfo_reqheight())
                real_start=app.controller.start
                args=[python_console(),"-u","-c","import sys,time;sys.stdin.readline();print('working',flush=True);time.sleep(30)"]
                with patch.object(app.controller,"start",side_effect=lambda *a:real_start("quick",command=args)):
                    app.buttons["fast"].invoke()
                until(lambda:"working" in app.logbox.get("1.0","end"))
                self.assertTrue(all(app.buttons[k]["state"]=="disabled" for k in ("fast","quick","full","tune")))
                app.buttons["stop"].invoke()
                until(lambda:app.status.get()=="已停止")
                self.assertEqual(app.buttons["quick"]["state"],"normal")
            finally:
                app.controller.stop()
                app.close()
