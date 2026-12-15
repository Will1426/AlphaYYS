"""Window selection, first usable frame, docking and photo diagnostics."""
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from live_capture import Desktop, Window, WindowSource, window_probe
from coach_ui import Sidebar
from coach_session import input_hint


TITLE = "阴阳师-MuMu模拟器专版"


def win(handle, exe="specialgame", title=TITLE, cls="QtWindow", *, mini=False, box=(260,0,1333,623)):
    return Window(handle, os.getpid()+100+handle, exe, title, cls, box, mini)


def fake(roots, children=None):
    children = children or {}
    windows = list(roots) + [c for group in children.values() for c in group]
    items = {w.hwnd: w for w in windows}
    parents = {w.hwnd: h for h, group in children.items() for w in group}
    desk = object.__new__(Desktop)
    desk.u = Mock()
    desk.u.GetAncestor.side_effect = lambda h,k: parents.get(h,h)
    desk.u.IsIconic.return_value = False
    desk.u.MonitorFromWindow.return_value = 0
    desk.handles = lambda h=None: [w.hwnd for w in (roots if h is None else children.get(h, []))]
    desk.pid = lambda h: items[h].pid
    desk.process = lambda pid: next(w.exe for w in windows if w.pid==pid)
    desk.caption = lambda h: items[h].title
    desk.window = lambda h: items[h]
    desk.outer = lambda h: items[h].rect if h in items else (10,10,362,615)
    desk.displays = lambda: {"monitors":[{"rect":(0,0,1920,1080)}]}
    return desk


class WindowChoice(unittest.TestCase):
    def test_standalone_and_variant_names(self):
        for exe, caption in [("unlisted", TITLE), ("", " 阴阳师 － MuMu 模拟器专版 "), ("mumunxmain", TITLE)]:
            root = win(100, exe, caption)
            with self.subTest(exe=exe):
                self.assertEqual(fake([root]).locate(), (root, root))

    def test_similarly_named_windows_never_captured(self):
        for root in (win(10,"chrome"),win(11,"wechat"),win(12,title=TITLE+" - 网页"),
                     win(13,title="关于"+TITLE),win(14,title="阴阳师"),win(15,cls="QWindowTool"),
                     win(16,cls="Chrome_WidgetWin_1"), win(17,title="阴阳师 · 翻牌与出手参谋")):
            self.assertIsNone(fake([root]).locate(hwnd=root.hwnd))

    def test_manager_and_real_renderer(self):
        mgr = win(10,"mumunxmain","MuMu模拟器")
        panel = win(11,"mumunxmain","设备列表")
        desk = fake([mgr],{10:[panel]})
        self.assertIsNone(desk.locate())
        self.assertIn("C20",desk.locate_status)
        game = win(12)
        self.assertEqual(fake([mgr,game],{10:[panel]}).locate(),(game,game))
        device = win(13,"mumunxdevice","MuMu安卓设备")
        render = win(14,"mumuvmmheadless","display","nemuwin",box=(260,20,1333,622))
        desk = fake([mgr,device],{10:[panel],13:[render]})
        self.assertEqual(desk.locate(),(device,render))
        self.assertEqual(desk.locate(hwnd=14),(device,render))
        self.assertIsNone(desk.locate(hwnd=11))
        self.assertEqual(fake([mgr],{10:[render]}).locate(),(mgr,render))

    def test_real_child_beats_wrapper_in_both_editions(self):
        for root in [win(10),win(10,"mumunxdevice","阴阳师")]:
            pane=win(11,"mumunxdevice","Qt")
            render=win(12,"mumuvmmheadless","display","nemuwin",box=(260,20,1333,622))
            self.assertEqual(fake([root],{10:[pane,render]}).locate(),(root,render))

    def test_two_real_games_do_not_force_child_edition(self):
        root, other = win(10), win(11,"mumunxdevice","阴阳师")
        desk = fake([root,other],{11:[win(12,"mumuvmmheadless","display","nemuwin")]})
        with self.assertRaisesRegex(ValueError,"C21"):
            desk.locate()
        self.assertEqual(desk.locate(title="专版"),(root,root))
        self.assertEqual(desk.locate(hwnd=10),(root,root))
        self.assertIsNone(desk.locate(hwnd=99))

    def test_probe_never_reads_pixels(self):
        for roots,code in [([],"C01"),([win(1,mini=True)],"C02"),([win(1)],"C07"),
                           ([win(1),win(2)],"C21"),([win(1,box=(0,0,40,30))],"C22")]:
            desk = fake(roots)
            desk.print_client=Mock()
            with patch("live_capture.Desktop",return_value=desk):
                self.assertIn(code,window_probe())
            desk.print_client.assert_not_called()

    def test_loss_of_selection_drops_old_camera_and_hwnd(self):
        desk=fake([win(1)])
        desk.print_client=Mock(return_value=np.full((360,640,3),120,np.uint8))
        with patch("live_capture.Desktop",return_value=desk), patch("live_capture.WGC",side_effect=OSError()):
            src=WindowSource()
            self.assertEqual(src.read(0)[1],"采集中")
            self.assertEqual(src.description["kind"],"MuMu 专版")
            self.assertIn("C04",src.read(5)[1])
            desk.print_client.return_value=np.zeros((360,640,3),np.uint8)
            self.assertIn("C03",src.read(6)[1])
            desk.print_client.return_value=None
            self.assertIn("C05",src.read(7)[1])
            src.wgc=old=Mock()
            desk.locate=Mock(side_effect=ValueError("unrelated"))
            self.assertIn("C21",src.read(8)[1])
            self.assertFalse(src.description)
            self.assertIsNone(src.identity)
            old.close.assert_called_once()

    def test_dock_uses_same_root_before_and_after_first_frame(self):
        ui=object.__new__(Sidebar)
        ui.desktop=fake([win(1)])
        ui.root=Mock()
        ui.root.winfo_id.return_value=88
        ui.args=NS(title=None,hwnd=None)
        with patch("coach_ui.place_native") as place:
            for hwnd in [None,1]:
                self.assertFalse(ui._place(hwnd))
                self.assertEqual(place.call_args.args[-1],(1333,0,1685,623))
            ui.desktop=fake([win(1,box=(0,0,1920,1080))])
            self.assertIn("W01",ui._place(1))
            ui.root.withdraw.assert_not_called()
            ui.free=Mock()
            ui.free.get.return_value=False
            ui.last_probe=0
            ui.dock_warning=""
            ui.dock({"root_hwnd":1})
            self.assertEqual(place.call_count,2)

    def test_connected_requires_frame(self):
        ui=object.__new__(Sidebar)
        ui.stage="waiting"
        ui.editor=ui.archive=ui.desktop=None
        ui.last_revision=-1
        ui.title,ui.info=Mock(),Mock()
        for rev,(status,source,code) in enumerate([("未找到窗口（C01）",None,"C01"),
                  ("找到窗口（C07）",None,"C07"),("采集中",{"kind":"MuMu 专版","method":"WGC"},"C08"),
                  ("画面静止（C04）",None,"C04")]):
            ui.render(dict(revision=rev,stage="waiting",source=source,status=status))
            self.assertIn(code,ui.info.configure.call_args.kwargs["text"])
            self.assertEqual("已连上游戏" in ui.title.configure.call_args.kwargs["text"],code=="C08")
            self.assertEqual("正在等翻牌" in ui.info.configure.call_args.kwargs["text"],code=="C08")

    def test_closed_hwnd_does_not_create_a_dock_warning(self):
        ui=object.__new__(Sidebar)
        ui.desktop=fake([])
        ui.desktop.outer=lambda h:None
        ui.desktop.u.IsWindowVisible.return_value=False
        self.assertEqual(ui._place(111),"")
        ui.desktop.u.IsWindowVisible.return_value=True
        self.assertIn("W02",ui._place(111))

    def test_held_frame_cannot_leave_connected_message_on_closed_game(self):
        ui=object.__new__(Sidebar)
        ui.stage="waiting"
        ui.editor=ui.archive=None
        ui.desktop=fake([win(1)])
        ui.dock=Mock()
        ui.title,ui.info=Mock(),Mock()
        ui.last_revision=-1
        view=dict(stage="waiting",revision=7,status="采集中",source={"root_hwnd":1})
        for visible,mini,code in [(True,False,"C08"),(False,False,"C14"),(True,True,"C02"),(True,False,"C08")]:
            ui.desktop.u.IsWindowVisible.return_value=visible
            ui.desktop.u.IsIconic.return_value=mini
            ui.render(view)
            self.assertIn(code,ui.info.configure.call_args.kwargs["text"])
            self.assertEqual("已连上游戏" in ui.title.configure.call_args.kwargs["text"],code=="C08")
            self.assertEqual(view["status"],"采集中")

    def test_wait_loss_reconnect_only_rebuilds_on_second_game(self):
        from live_vision import stream
        from replay_viewport import FULL
        args=NS(ocr_device="cpu",coach=False,simulate_video=None,title=None,hwnd=None,
                hz=4,viewport=None,duration=None,start=0)
        state=Mock()
        state.is_set.return_value=False
        source=Mock()
        image=np.full((3,4,3),199,np.uint8)
        frames=iter([(0,None,"C01"),(1,image,"采集中"),(2,None,"C01"),
                     (3,None,"渲染面全黑（C03）"),(3,image,"采集中")])
        def read(now):
            generation,frame,status=next(frames)
            source.generation=generation
            source.description={} if generation in (0,2) else {"child_class":"nemuwin"}
            return frame,status
        source.read.side_effect=read
        records=[]
        def publish(r):
            records.append((r["status"],r["capture_generation"],make.call_count))
            if len(records)==5:state.is_set.return_value=True
        def fresh(*args,**kwargs):
            return NS(cleared_screen=None,notices=[],viewport=NS(manual=None,rect=FULL),
                      step=lambda frame,t:dict(scene="other"))
        with patch("live_vision.WindowSource",return_value=source),patch("live_pipeline.Vision",side_effect=fresh) as make:
            stream(args,publish,state)
        self.assertEqual([a[2] for a in records],[1,1,1,1,2])
        self.assertEqual([a[1] for a in records],[0,1,2,3,3])
        source.close.assert_called_once()

    def test_different_missing_prerequisites_have_distinct_codes(self):
        row={"phase":"waiting","panel":True}
        self.assertIn("B02",input_hint(row,{}))
        self.assertIn("B03",input_hint(row,{"ally-1":{"unit":"x"}}))
        from alpha_desktop import import_message
        self.assertTrue(import_message(ValueError("a"*200+"（I13）")).endswith("（I13）"))
        self.assertNotIn("secret",import_message(PermissionError("secret")))
