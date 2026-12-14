"""No desktop needed. Verify producer counts independently of time spent polling."""
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import live_vision
from capture_check import cursor_matches, probe
from live_capture import WindowSource, WGC


class Clock:
    def __init__(self):
        self.now = 10.

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class ProbeSource:
    hz = 4
    identity = 1
    image_stamp = None
    wgc_error = ""
    coach = False
    feed_rail = WindowSource.feed_rail

    def __init__(self, clock):
        self.clock = clock
        self.closed = False
        self.stuck = False
        self.desktop = SimpleNamespace(capture_box=(0,0,852,480))
        self.description = dict(render_rect=(0,0,852,480),method="WGC",pixels=[852,480])
        self.frame = np.full((480,852,3),120,np.uint8)
        self.wgc = SimpleNamespace(closed=False,frame_count=0,strip_count=0,cursor_requested=True,
            convert_seconds=0,interval_ms=None,rail_box=None,strips=deque(),latest=None)

    def read(self, stamp):
        self.clock.now += .002
        if not self.wgc:
            return self.frame, "兼容模式"
        if self.stuck and self.image_stamp is not None:
            return self.frame,"旧帧"
        self.image_stamp = stamp
        self.wgc.latest = stamp,self.frame
        self.wgc.frame_count += 1
        self.wgc.convert_seconds += .001
        if self.wgc.rail_box:
            for offset in (.1875,.125,.0625,0.):
                self.wgc.strips.append((stamp-offset,np.zeros((250,45,3),np.uint8)))
                self.wgc.strip_count += 1
        return self.frame,"采集中"

    def close(self):
        self.closed = True


class Sampling(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.source = ProbeSource(self.clock)

    def read(self, cursor="像素吻合"):
        out = probe(self.source, 2., clock=self.clock.time, sleep=self.clock.sleep,
                    cursor=lambda *args:cursor)
        self.assertTrue(self.source.closed)
        self.assertTrue(self.source.coach)
        return out

    def test_independent_main_and_strip_rates_and_ms(self):
        out = self.read()
        self.assertTrue(out["采集通过"])
        self.assertEqual((out["主帧数"],out["窄条数"],out["送入窄条数"]),(8,32,32))
        self.assertAlmostEqual(out["主画面Hz"],4.,delta=.01)
        self.assertAlmostEqual(out["窄条Hz"],16.,delta=.03)
        self.assertEqual(out["单帧读取P95ms"],2.)
        self.assertEqual(out["整帧转色均值ms"],1.)
        self.assertEqual(out["光标可见性"],"已验证")

    def test_old_frames_do_not_accumulate_and_cannot_prove_cursor(self):
        self.source.stuck = True
        out = self.read()
        self.assertFalse(out["采集通过"])
        self.assertEqual((out["主帧数"],out["有效新帧读取数"],out["窄条数"]),(0,0,0))
        self.assertEqual(out["光标可见性"],"未验证")

    def test_pointer_requested_does_not_prove_its_presence(self):
        out = self.read("光标在渲染区外")
        self.assertTrue(out["已请求光标"])
        self.assertEqual(out["光标可见性"],"未验证")
        self.assertTrue(out["采集通过"])

    def test_fallback_does_not_prove_wgc(self):
        self.source.wgc = None
        self.source.description["method"] = "PrintWindow"
        self.source.wgc_error = "incompatible"
        out = self.read()
        self.assertEqual(out["实际通道"],"PrintWindow")
        self.assertFalse(out["采集通过"])

    def test_missing_window_finishes_immediately(self):
        self.source.identity = None
        self.assertFalse(self.read()["采集通过"])
        self.assertLess(self.clock.now,10.1)

    def test_cursor_pixels_must_match_at_hotspot(self):
        f = np.full((60,90,3),100,np.uint8)
        y,x = np.indices((10,10)).reshape(2,-1)
        pix = np.where((x+y)%2,255,0)[:,None]*np.ones((1,3),np.int16)
        template = x,y,pix
        self.assertFalse(cursor_matches(f,35,30,template))
        f[30+y,35+x] = pix
        self.assertTrue(cursor_matches(f,35,30,template))
        self.assertFalse(cursor_matches(f,21,30,template))
        self.assertFalse(cursor_matches(f,1,1,template))

    def test_interval_fallback_keeps_cursor_and_collects_real_callback_counts(self):
        handlers = {}
        factory = Mock()
        session = factory.return_value
        session.event.side_effect = lambda f:handlers.update({f.__name__:f})
        session.start_free_threaded.side_effect = [RuntimeError("unsupported"),Mock()]
        with patch.dict("sys.modules",windows_capture=SimpleNamespace(WindowsCapture=factory)):
            capture = WGC(7,4,coach=True)
        try:
            self.assertTrue(all(c.kwargs["cursor_capture"] for c in factory.call_args_list))
            self.assertIsNone(capture.interval_ms)
            capture.rail_box = ((480,852),(0,0,852,480))
            frame = SimpleNamespace(frame_buffer=np.full((480,852,4),50,np.uint8))
            with patch("live_capture.time.monotonic",side_effect=[i/30 for i in range(30)]):
                for _ in range(30):
                    handlers["on_frame_arrived"](frame,None)
            self.assertEqual((capture.frame_count,capture.strip_count),(4,15))
            self.assertEqual(len(capture.strips),15)
        finally:
            capture.close()

    def test_shortcut_runs_no_ui_and_signals_failure(self):
        with patch("live_vision.WindowSource"), patch("live_vision.dashboard") as ui, \
                patch("capture_check.probe",return_value={"采集通过":False}) as run, patch("builtins.print"):
            self.assertEqual(live_vision.main(["--self-check"]),2)
            self.assertEqual(run.call_args.args[1],4.)
            ui.assert_not_called()
