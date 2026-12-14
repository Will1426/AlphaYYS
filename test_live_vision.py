import ctypes as ct
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

import check_opensource_clean as cleaner
from inventory_wizard import main as import_wizard
from live_capture import Desktop, FrameHealth, WGC, Window, WindowSource, client_crop, relative_box, render_rank
from live_pipeline import LiveTurns, Viewport, Vision
from live_vision import Video


def portrait(index=0,side="gold"):
    v=np.eye(3,dtype=np.float32)[index]
    return dict(vector=v,x=823,y=334,radius=24,colour=side,unit=("甲","乙","丙")[index],y_norm=.7)


def observe(clock,n,who=0,panel=False,timer=None,read=None,extra=None):
    face=portrait(who,"gold" if who==0 else "red") if who is not None else None
    hud={"frame":n,"panel":panel,**(extra or {})}
    if timer:
        hud["countdown"]=timer
    return clock.step(n,face,[face] if face else [],hud,{"frame":n,"seats":[]},[read] if read else [],1)


class Turns(unittest.TestCase):
    def test_manual_timer_and_single_publication(self):
        t=LiveTurns(4)
        for n in range(10):
            observe(t,n,panel=True,timer=20-n//4)
        self.assertEqual((t.phase,t.published),("waiting",0))
        for n in range(10,14):
            observe(t,n)
        self.assertEqual((t.published,t.events[0]["frame"]),(1,10))
        for n in range(14,59):
            observe(t,n,panel=n<30)
        self.assertEqual((t.turn,t.published),(1,1))

    def test_fast_cast_can_finish_during_rail_change(self):
        t=LiveTurns(3)
        for n in range(7):
            observe(t,n,panel=True)
        observe(t,7,1)
        observe(t,8,1)
        self.assertEqual((t.events[0]["turn"],t.events[0]["frame"],t.turn),(1,7,2))
        self.assertEqual(t.events[0]["basis"],"manual_panel_closed")
        self.assertEqual(t.actor,"乙")

    def test_enemy_wait_then_banner_and_reacquire(self):
        t=LiveTurns(4)
        for n in range(22):
            observe(t,n,1)
        self.assertEqual(t.published,0)
        title=dict(kind="skill",name="技能乙",frames=[22],side="enemy",localized_to_bar=True,ocr_score=.96,active_title=True)
        observe(t,22,1,read=title)
        for n in range(23,31):
            observe(t,n,None)
        for n in range(31,39):
            observe(t,n,1,read=dict(title,frames=[n]))
        self.assertEqual((t.published,t.turn,t.events[0]["skill"]),(1,1,"技能乙"))

    def test_auto_and_dialog_do_not_release(self):
        for extra in ({"toggle":"自动","auto_cards":["妖术","普攻"]},{"exit_dialog":True}):
            t=LiveTurns(4)
            for n in range(10):
                observe(t,n,panel=n<7,extra=extra)
            self.assertEqual(t.published,0)


class Capture(unittest.TestCase):
    def test_native_wgc_rejects_interval_on_start_and_keeps_callback_throttle(self):
        incompatible, compatible = Mock(), Mock()
        incompatible.start_free_threaded.side_effect = Exception(
            "Capture session threw an exception: Graphics capture error: Setting a minimum update "
            "interval is not supported by the Graphics Capture API on this platform.")
        factory = Mock(side_effect=[incompatible, compatible])
        with patch.dict("sys.modules", windows_capture=SimpleNamespace(WindowsCapture=factory)):
            capture = WGC(23, 4)
        self.assertEqual(factory.call_args_list[0].kwargs["minimum_update_interval"], 250)
        self.assertNotIn("minimum_update_interval", factory.call_args_list[1].kwargs)
        self.assertIs(capture.capture, compatible)
        capture.close()

    def test_native_capture_exception_falls_back_once_per_window(self):
        root = Window(1,4,"mumu","MuMu","Qt",(0,0,320,180),False)
        frame = np.full((180,320,3),100,np.uint8)
        with patch("live_capture.Desktop") as desktop, patch("live_capture.WGC", side_effect=Exception("adapter unavailable")) as native:
            desktop.return_value.locate.return_value = (root,root)
            desktop.return_value.print_client.return_value = frame
            source = WindowSource()
            self.assertIs(source.read(0.)[0], frame)
            self.assertIs(source.read(.25)[0], frame)
            native.assert_called_once()
            self.assertEqual(source.description["method"], "PrintWindow")

    def test_gpu_battle_text_retains_the_cpu_nameplate_glyph_decoder(self):
        from coach_ocr import CoachOCR
        gpu,cpu=Mock(),Mock()
        gpu.text_rec.session.session.get_providers.return_value=["DmlExecutionProvider","CPUExecutionProvider"]
        cpu.text_rec.session.session.get_providers.return_value=["CPUExecutionProvider"]
        factory=Mock(side_effect=[gpu,cpu,cpu])
        with patch.dict("sys.modules",onnxruntime=SimpleNamespace(get_available_providers=lambda:["DmlExecutionProvider"]),
                        rapidocr_onnxruntime=SimpleNamespace(RapidOCR=factory)):
            reader=CoachOCR()
            self.assertIs(reader.roster_recognizer,cpu.text_rec)
            self.assertIs(reader.roster_recognizer.postprocess_op,cpu.text_rec.postprocess_op)
            reader.text_rec(["battle crop"])
            gpu.text_rec.assert_called_once_with(["battle crop"])
            self.assertEqual(factory.call_count,2)
            self.assertIs(CoachOCR("cpu").roster_recognizer,cpu.text_rec)
            self.assertEqual(factory.call_count,3)

    def test_ocr_uses_the_active_provider_and_retries_the_same_crop_on_device_loss(self):
        from coach_ocr import CoachOCR
        gpu,cpu=Mock(),Mock()
        gpu.text_rec.session.session.get_providers.return_value=["DmlExecutionProvider","CPUExecutionProvider"]
        cpu.text_rec.session.session.get_providers.return_value=["CPUExecutionProvider"]
        gpu.text_rec.side_effect=RuntimeError("device removed")
        cpu.text_rec.return_value=([("推条",.98)],0.)
        factory=Mock(side_effect=[gpu,cpu,cpu])
        with patch.dict("sys.modules",onnxruntime=SimpleNamespace(get_available_providers=lambda:["DmlExecutionProvider"]),
                        rapidocr_onnxruntime=SimpleNamespace(RapidOCR=factory)):
            reader=CoachOCR()
            self.assertEqual(reader.backend,"GPU · DirectML")
            crops=[np.ones((8,12,3),np.uint8)]
            self.assertEqual(reader.text_rec(crops),cpu.text_rec.return_value)
            cpu.text_rec.assert_called_once_with(crops)
            self.assertEqual(reader.backend,"CPU")
            self.assertEqual(CoachOCR("cpu").backend,"CPU")
        self.assertTrue(factory.call_args_list[0].kwargs["rec_use_dml"])
        self.assertNotIn("rec_use_dml",factory.call_args_list[-1].kwargs)

    def test_wgc_copies_only_consumer_frames_even_without_native_rate_support(self):
        for legacy in (False,True):
            handlers={}
            def create_session(**options):
                if "minimum_update_interval" in options:
                    self.assertEqual(options["minimum_update_interval"],250)
                    if legacy:
                        raise TypeError("older WGC")
                capture=Mock()
                capture.event.side_effect=lambda f:handlers.update({f.__name__:f})
                return capture
            frame=SimpleNamespace(frame_buffer=np.full((4,5,4),100,np.uint8))
            with patch.dict("sys.modules",windows_capture=SimpleNamespace(WindowsCapture=create_session)):
                capture=WGC(23,4)
            with patch("live_capture.time.monotonic",side_effect=[i/120 for i in range(120)]), \
                    patch.object(cv,"cvtColor",wraps=cv.cvtColor) as copy:
                for _ in range(120):
                    handlers["on_frame_arrived"](frame,None)
                self.assertEqual(copy.call_count,4)
            self.assertEqual(capture.latest[1].shape,(4,5,3))
            frame.frame_buffer.fill(0)
            self.assertEqual(int(capture.latest[1][0,0,0]),100)
            capture.close()
            capture.control.stop.assert_called_once()

    def test_compositor_frames_avoid_printwindow_and_unavailable_capture_falls_back(self):
        root=Window(1,4,"mumu","MuMu","Qt",(0,0,320,180),False)
        frame=np.full((180,320,3),100,np.uint8)
        with patch("live_capture.Desktop") as desktop, patch("live_capture.WGC") as capture:
            desktop.return_value.locate.return_value=(root,root)
            desktop.return_value.wgc_crop.return_value=frame
            desktop.return_value.print_client.return_value=frame
            capture.return_value.closed=False
            capture.return_value.latest=(time.monotonic(),frame)
            source=WindowSource(hz=4)
            self.assertIs(source.read(0.)[0],frame)
            desktop.return_value.print_client.assert_not_called()
            capture.return_value.latest=None
            self.assertIs(source.read(.25)[0],frame)
            desktop.return_value.print_client.assert_called_once_with(1)
            source.close()

    def test_negative_desktop_fractional_dpi_and_edge_rounding(self):
        root=Window(1,4,"mumunxdevice","MuMu","Qt",(-1920,-900,-344,25),False)
        win=Window(2,9,"mumuvmmheadless","display","nemuwin",(-1920,-860,-344,26),False)
        self.assertIsNotNone(render_rank(win,root))
        self.assertEqual(client_crop(win.rect,root.rect),(0,40,1576,925))
        self.assertEqual(relative_box((-1880,-850,-1800,-800),root.rect),(40,50,120,100))
        self.assertIsNone(relative_box((0,0,80,50),root.rect))

    def test_black_core_despite_toolbar_frozen_and_recovered(self):
        guard=FrameHealth()
        f=np.zeros((180,320,3),np.uint8)
        f[:18]=255
        self.assertEqual(guard.check(f,0),"black")
        f[60:130,90:160]=160
        self.assertEqual(guard.check(f,.2),"ok")
        self.assertEqual(guard.check(f,3.3),"frozen")
        f[80:90,110:120]=80
        self.assertEqual(guard.check(f,3.4),"ok")
        self.assertEqual(guard.check(None,4),"empty")

    def test_renderer_priority_over_wrappers(self):
        root=Window(1,1,"mumu","MuMu","Qt",(0,0,1600,920),False)
        wrap=Window(2,1,"mumu","MuMuNxDevice","Qt",(0,20,1600,920),False)
        child=Window(3,2,"mumu","display","nemuwin",wrap.rect,False)
        self.assertGreater(render_rank(child,root),render_rank(wrap,root))

    @unittest.skipUnless(os.name=="nt","Win32 desktop")
    def test_real_printwindow_monitors_and_negative_position(self):
        from ctypes import wintypes as wt
        from live_capture import bind,HANDLE
        desktop=Desktop()
        u=desktop.u
        create=bind(u,"CreateWindowExW",HANDLE,wt.DWORD,wt.LPCWSTR,wt.LPCWSTR,wt.DWORD,ct.c_int,ct.c_int,
                    ct.c_int,ct.c_int,HANDLE,HANDLE,HANDLE,ct.c_void_p)
        destroy=bind(u,"DestroyWindow",wt.BOOL,HANDLE)
        displays=desktop.displays()
        self.assertEqual(displays["dpi_mode"],"PerMonitorV2")
        self.assertTrue(displays["monitors"])
        positions=[(m["rect"][0]+20,m["rect"][1]+20,m["dpi"][0]) for m in displays["monitors"]]+[(-48,-40,None)]
        show=bind(u,"ShowWindow",wt.BOOL,HANDLE,ct.c_int)
        update=bind(u,"UpdateWindow",wt.BOOL,HANDLE)
        for x,y,dpi in positions:
            # Create only a small non-activating fixture, including one straddling the virtual origin.
            h=create(0x08000080,"STATIC","Local capture fixture",0x80000006,x,y,320,180,None,None,None,None)
            self.assertTrue(h)
            try:
                show(h,4)  # SW_SHOWNOACTIVATE
                update(h)
                self.assertEqual(desktop.client(h),(x,y,x+320,y+180))
                if dpi:
                    self.assertEqual(u.GetDpiForWindow(h),dpi)
                deadline=time.monotonic()+1
                while True:
                    desktop.dwm.DwmFlush()
                    frame=desktop.print_client(h)
                    if FrameHealth().check(frame,0)=="ok" or time.monotonic()>deadline:
                        break
                    time.sleep(.025)
                self.assertEqual(frame.shape,(180,320,3))
                self.assertEqual(FrameHealth().check(frame,0),"ok")
                self.assertFalse(desktop.locate(hwnd=h))
            finally:
                destroy(h)


def synthetic_export():
    return {"format":"mumu-snapshot-v1","completeness":"complete","capturedAt":"2026-01-01T00:00:00Z",
            "player":{"serverId":"synthetic","shortId":"demo-user"},"heroes":{"example":{"heroId":"fictional",
            "level":1,"star":2,"awake":0,"attrs":[[1,0,0,1]]*6+[0,0],"skinfo":[],"equips":[]}},
            "hero_equips":[{"id":"example-soul","setId":"测试套装","slot":1,"quality":1,"level":0,
            "equippedState":"bag","mainAttrType":"attack","mainAttrValue":5,"subAttributes":[]}],
            "heroCount":1,"retainedCount":1,"inventoryCount":1}


class PrivateInventory(unittest.TestCase):
    def test_wizard_missing_catalog_and_atomic_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            src=root/"synthetic.json"; db=root/"private/inventory.sqlite"
            opts=["--db",str(db),"--catalog",str(root/"absent.sqlite")]
            data=synthetic_export()
            src.write_text(json.dumps(data),encoding="utf8")
            messages=[]
            execute=lambda:import_wizard(opts,input_fn=lambda _:str(src),output=messages.append)
            self.assertEqual(execute(),0)
            self.assertEqual(execute(),0)
            self.assertIn("最新",messages[-2])
            before=db.read_bytes()
            self.assertNotIn(b"demo-user",before)
            self.assertEqual(sqlite_count(db),1)
            data["inventoryCount"]=0
            src.write_text(json.dumps(data),encoding="utf8")
            self.assertEqual(execute(),1)
            self.assertEqual(db.read_bytes(),before)
            self.assertEqual(import_wizard([str(src),"--db",str(root/"new.sqlite"),"--catalog",str(root/"absent")],output=messages.append),1)
            self.assertFalse((root/"new.sqlite").exists())


def sqlite_count(db):
    con=sqlite3.connect(db)
    try:
        return con.execute("select count(*) from soul").fetchone()[0]
    finally:
        con.close()


class Publication(unittest.TestCase):
    def test_index_uses_staged_bytes_and_denies_forced_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def git(*args):
                subprocess.run(["git","-C",str(root),*args],check=True,capture_output=True)
            git("init","-q")
            file=root/"hello.py"
            file.write_text("print('ok')",encoding="utf8")
            git("add","hello.py")
            self.assertEqual(cleaner.scan(root,True)["violations"],[])
            file.write_text("# "+"a7"*32,encoding="utf8")
            git("add","hello.py")
            file.write_text("print('clean worktree')",encoding="utf8")
            asset=root/"private"/"sample.py"
            asset.parent.mkdir()
            asset.write_text("# demo",encoding="utf8")
            git("add","-f","private/sample.py")
            self.assertEqual({p for p,_ in cleaner.scan(root,True)["violations"]},{"hello.py","private/sample.py"})

    def test_media_and_paths_rejected(self):
        import base64
        self.assertTrue(cleaner.inspect("foo.py",b"# "+base64.b64encode(b"\x89PNG\r\n"+bytes(200))))
        self.assertTrue(cleaner.inspect("foo.py",b"xxXXftypisom"))
        for path in ("results/a.py","samples/answer.json","data/a.npz","a.png","private/a.py","../code.py"):
            self.assertFalse(cleaner.public_path(path))

    def test_clean_runtime_without_assets_and_video_seek(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch("live_pipeline.ROOT",root):
                engine=Vision(3,(0,0,852,480))
            frame=np.full((240,426,3),90,np.uint8)
            result=engine.step(frame,0)
            self.assertEqual((result["scene"],result["published"],len(result["slots"])),("other",0,12))
            self.assertFalse((root/"private").exists())
            path=root/"synthetic.mp4"
            out=cv.VideoWriter(str(path),cv.VideoWriter_fourcc(*"mp4v"),10,(426,240))
            for i in range(12):
                out.write(frame+i*4)
            out.release()
            movie=Video(path,.4)
            try:
                a=movie.read(.4); b=movie.read(.9)
                self.assertGreater(float(b.mean()),float(a.mean()))
            finally:
                movie.close()

