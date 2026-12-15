"""Physical-pixel, HWND-only capture. Importing this module does not initialize a desktop."""
from collections import deque
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
from pathlib import PureWindowsPath
import os
import time
import unicodedata

HANDLE = ct.c_void_p
BOOL = wt.BOOL
UINT = wt.UINT
INT = ct.c_int
PTR = ct.c_void_p
RECT = wt.RECT
POINT = wt.POINT
MUMU = {"mumuplayer", "mumu", "mumuemulator", "mumunxdevice", "mumuvmmheadless",
        "nemuplayer", "nemuheadless", "mumunxmain", "mumunxplayer"}

NO_GAME = "未找到游戏，请打开 MuMu 中的阴阳师或模拟器专版（C01）"
MANAGER = "仅找到 MuMu 管理器，请启动设备并打开游戏（C20）"
MULTIPLE = "发现多个游戏窗口，请只保留一个或用 --title / --hwnd 指定（C21）"
TOO_SMALL = "游戏窗口过小或不可见，请还原并放大（C22）"
MINIMIZED = "MuMu 已最小化，请还原游戏窗口（C02）"


def compact_title(title):
    return "".join(unicodedata.normalize("NFKC", title).casefold().split())


def special_edition(title):
    # Standalone editions can use a different process and have no separate render HWND.
    value = compact_title(title)
    return any(value == "阴阳师" + dash + "mumu模拟器专版" for dash in "-–—‐‑−")


def game_kind(root):
    return "MuMu 专版" if special_edition(root.title) else "MuMu"


def window_probe():
    """Check the exact same selector as capture, without acquiring any pixels."""
    try:
        desktop = Desktop()
        pair = desktop.locate()
        if not pair:
            return desktop.locate_status
        return MINIMIZED if pair[0].minimized else "找到" + game_kind(pair[0]) + "窗口（C07）"
    except ValueError:
        return MULTIPLE
    except (AttributeError, OSError):
        return "窗口检测不可用，请检查桌面环境（C06）"


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, result
    return fn


def dpi_mode():
    if os.name != "nt":
        return "unsupported"
    ui = ct.WinDLL("user32", use_last_error=True)
    set_process = bind(ui, "SetProcessDpiAwarenessContext", BOOL, HANDLE)
    set_process(HANDLE(-4))
    # An embedding host can set the process mode before Python starts.
    bind(ui, "SetThreadDpiAwarenessContext", HANDLE, HANDLE)(HANDLE(-4))
    actual = bind(ui, "GetThreadDpiAwarenessContext", HANDLE)()
    same = bind(ui, "AreDpiAwarenessContextsEqual", BOOL, HANDLE, HANDLE)
    return "PerMonitorV2" if same(actual, HANDLE(-4)) else "unavailable"


@dataclass(frozen=True)
class Window:
    hwnd: int
    pid: int
    exe: str
    title: str
    cls: str
    rect: tuple
    minimized: bool


def relative_box(inner, outer):
    x, y, right, bottom = inner
    a, b, c, d = outer
    if right <= x or bottom <= y or not (a <= x < right <= c and b <= y < bottom <= d):
        return None
    return (x-a, y-b, right-a, bottom-b)


def client_crop(inner,outer):
    # Only crop the part of the child actually contained in the captured parent.
    x,y,r,b=inner
    a,t,c,d=outer
    return relative_box((max(x,a),max(y,t),min(r,c),min(b,d)),outer)


def render_rank(win, root):
    x, y, r, b = win.rect
    a, top, right, bottom = root.rect
    # Qt rounds the physical child independently; its last row can extend one pixel beyond the parent.
    if not relative_box(win.rect, (a-2,top-2,right+2,bottom+2)) or r-x < 240 or b-y < 135:
        return None
    cls = (win.cls + " " + win.title).lower()
    named = any(word in cls for word in ("render", "nemuwin", "subwin", "android display"))
    area = (r-x)*(b-y)
    base_area = (root.rect[2]-root.rect[0])*(root.rect[3]-root.rect[1])
    if area < .24*base_area:
        return None
    return named, -abs((r-x)/(b-y)-16/9), area


class MonitorInfo(ct.Structure):
    _fields_ = [("size", wt.DWORD), ("rect", RECT), ("work", RECT),
                ("flags", wt.DWORD), ("name", ct.c_wchar*32)]


class BitmapInfo(ct.Structure):
    _fields_ = [("size", wt.DWORD), ("width", wt.LONG), ("height", wt.LONG),
                ("planes", wt.WORD), ("bits", wt.WORD), ("compression", wt.DWORD),
                ("bytes", wt.DWORD), ("xppm", wt.LONG), ("yppm", wt.LONG),
                ("used", wt.DWORD), ("important", wt.DWORD)]


class Desktop:
    def __init__(self):
        if dpi_mode() != "PerMonitorV2":
            raise OSError("需要支持 PerMonitorV2 的 Windows 10/11 桌面")
        self.u = u = ct.WinDLL("user32", use_last_error=True)
        self.g = g = ct.WinDLL("gdi32", use_last_error=True)
        self.k = k = ct.WinDLL("kernel32", use_last_error=True)
        self.dwm = ct.WinDLL("dwmapi")
        self.sh = ct.WinDLL("shcore")
        self.wcb = ct.WINFUNCTYPE(BOOL, HANDLE, wt.LPARAM)
        self.mcb = ct.WINFUNCTYPE(BOOL, HANDLE, HANDLE, ct.POINTER(RECT), wt.LPARAM)
        for name, ret, args in [
            ("EnumWindows", BOOL, (self.wcb, wt.LPARAM)),
            ("EnumChildWindows", BOOL, (HANDLE, self.wcb, wt.LPARAM)),
            ("IsWindowVisible", BOOL, (HANDLE,)), ("IsIconic", BOOL, (HANDLE,)),
            ("GetAncestor", HANDLE, (HANDLE, UINT)), ("GetWindowThreadProcessId", wt.DWORD, (HANDLE, ct.POINTER(wt.DWORD))),
            ("GetWindowTextW", INT, (HANDLE, wt.LPWSTR, INT)), ("GetClassNameW", INT, (HANDLE, wt.LPWSTR, INT)),
            ("GetClientRect", BOOL, (HANDLE, ct.POINTER(RECT))), ("ClientToScreen", BOOL, (HANDLE, ct.POINTER(POINT))),
            ("GetWindowRect", BOOL, (HANDLE, ct.POINTER(RECT))), ("GetDC", HANDLE, (HANDLE,)),
            ("ReleaseDC", INT, (HANDLE, HANDLE)), ("PrintWindow", BOOL, (HANDLE, HANDLE, UINT)),
            ("EnumDisplayMonitors", BOOL, (HANDLE, PTR, self.mcb, wt.LPARAM)),
            ("GetMonitorInfoW", BOOL, (HANDLE, ct.POINTER(MonitorInfo))), ("GetSystemMetrics", INT, (INT,)),
            ("MonitorFromWindow", HANDLE, (HANDLE, wt.DWORD)), ("GetDpiForWindow",UINT,(HANDLE,))]:
            bind(u, name, ret, *args)
        for name, ret, args in [
            ("CreateCompatibleDC", HANDLE, (HANDLE,)), ("DeleteDC", BOOL, (HANDLE,)),
            ("CreateDIBSection", HANDLE, (HANDLE, ct.POINTER(BitmapInfo), UINT, ct.POINTER(PTR), HANDLE, wt.DWORD)),
            ("SelectObject", HANDLE, (HANDLE, HANDLE)), ("DeleteObject", BOOL, (HANDLE,))]:
            bind(g, name, ret, *args)
        bind(k, "OpenProcess", HANDLE, wt.DWORD, BOOL, wt.DWORD)
        bind(k, "QueryFullProcessImageNameW", BOOL, HANDLE, wt.DWORD, wt.LPWSTR, ct.POINTER(wt.DWORD))
        bind(k, "CloseHandle", BOOL, HANDLE)
        bind(self.sh, "GetDpiForMonitor", ct.c_long, HANDLE, INT, ct.POINTER(UINT), ct.POINTER(UINT))
        bind(self.dwm, "DwmGetWindowAttribute", ct.c_long, HANDLE, wt.DWORD, PTR, wt.DWORD)

    def displays(self):
        rows = []
        @self.mcb
        def collect(handle, dc, rect, data):
            info = MonitorInfo()
            info.size = ct.sizeof(info)
            dx, dy = UINT(), UINT()
            if self.u.GetMonitorInfoW(handle, ct.byref(info)):
                hr = self.sh.GetDpiForMonitor(handle, 0, ct.byref(dx), ct.byref(dy))
                box = info.rect
                rows.append(dict(name=info.name, primary=bool(info.flags & 1),
                                 rect=[box.left, box.top, box.right, box.bottom],
                                 work=[info.work.left,info.work.top,info.work.right,info.work.bottom],
                                 size=[box.right-box.left, box.bottom-box.top],
                                 dpi=[dx.value, dy.value] if hr == 0 else None,
                                 scale=dx.value/96 if hr == 0 else None))
            return True
        self.u.EnumDisplayMonitors(None, None, collect, 0)
        return dict(dpi_mode=dpi_mode(), monitors=rows, virtual_xywh=[self.u.GetSystemMetrics(i) for i in (76,77,78,79)])

    def outer(self, hwnd):
        box = RECT()
        if not self.u.GetWindowRect(hwnd,ct.byref(box)):
            return None
        return (box.left,box.top,box.right,box.bottom)

    def client(self, hwnd):
        rect, pt = RECT(), POINT()
        if not self.u.GetClientRect(hwnd, ct.byref(rect)) or not self.u.ClientToScreen(hwnd, ct.byref(pt)):
            return (0,0,0,0)
        return (pt.x, pt.y, pt.x+rect.right, pt.y+rect.bottom)

    def pid(self, hwnd):
        pid = wt.DWORD()
        self.u.GetWindowThreadProcessId(hwnd, ct.byref(pid))
        return pid.value

    def process(self, pid):
        h = self.k.OpenProcess(0x1000, False, pid)
        if not h:
            return ""
        try:
            buf, n = ct.create_unicode_buffer(32768), wt.DWORD(32768)
            if self.k.QueryFullProcessImageNameW(h, 0, buf, ct.byref(n)):
                return PureWindowsPath(buf.value).stem.lower()
            return ""
        finally:
            self.k.CloseHandle(h)

    def handles(self, parent=None):
        ids = []
        @self.wcb
        def collect(hwnd, data):
            if self.u.IsWindowVisible(hwnd):
                ids.append(hwnd)
            return True
        if parent is None:
            self.u.EnumWindows(collect, 0)
        else:
            self.u.EnumChildWindows(parent, collect, 0)
        return ids

    def caption(self, hwnd):
        title = ct.create_unicode_buffer(512)
        self.u.GetWindowTextW(hwnd, title, len(title))
        return title.value

    def window(self, hwnd):
        cls = ct.create_unicode_buffer(256)
        self.u.GetClassNameW(hwnd, cls, len(cls))
        pid = self.pid(hwnd)
        return Window(hwnd, pid, self.process(pid), self.caption(hwnd), cls.value, self.client(hwnd), bool(self.u.IsIconic(hwnd)))

    def locate(self, title=None, hwnd=None):
        found = []
        self.locate_status = NO_GAME
        wanted = self.u.GetAncestor(hwnd, 2) if hwnd else None
        for h in self.handles():
            if hwnd and h != wanted:
                continue
            pid = self.pid(h)
            # Do not query text on our own UI thread or capture an arbitrary title match.
            if not pid or pid == os.getpid():
                continue
            if self.process(pid) not in MUMU and not special_edition(self.caption(h)):
                continue
            root = self.window(h)
            special = special_edition(root.title)
            if root.pid != pid or (root.exe not in MUMU and not special):
                continue
            if title and title.casefold() not in root.title.casefold():
                continue
            if (not root.title or root.exe in {"chrome","msedge","firefox","qq","wechat","weixin","explorer","code"}
                    or root.cls.casefold().startswith(("mozillawindowclass", "cabinetwclass", "#32770"))
                    or (root.exe not in MUMU and root.cls.casefold().startswith("chrome_widgetwin"))
                    or "qwindowtool" in root.cls.casefold() or "推荐更新" in root.title):
                continue
            manager = not special and (compact_title(root.title) in {"mumu模拟器", "mumuplayer", "mumu多开", "mumu模拟器12"}
                        or any(t in root.title.casefold() for t in ("多开器", "multi-instance", "多开管理")))
            if manager and self.locate_status == NO_GAME:
                self.locate_status = MANAGER
            children = []
            for child in self.handles(h):
                if hwnd and hwnd != h and child != hwnd:
                    continue
                if self.pid(child) != pid and self.process(self.pid(child)) not in MUMU:
                    continue
                win = self.window(child)
                rank = render_rank(win, root)
                if rank and (not manager or (rank[0] and "chrome" not in win.cls.lower())):
                    children.append((rank,win))
            if hwnd and hwnd != h and not children:
                continue
            if not children and (manager or root.exe=="mumunxmain" and not special and "阴阳师" not in root.title):
                if self.locate_status == NO_GAME:
                    self.locate_status = MANAGER
                continue
            chosen = max(children,key=lambda x:x[0])[1] if children else root
            if not root.minimized and (render_rank(chosen,root) is None or
                    special and chosen.rect[2]-chosen.rect[0] < chosen.rect[3]-chosen.rect[1]):
                self.locate_status = TOO_SMALL
                continue
            found.append((root,chosen))
        if len(found)>1:
            active = [p for p in found if not p[0].minimized]
            candidates = active or found
            explicit = [p for p in candidates if "阴阳师" in p[0].title]
            rendered = [p for p in candidates if p[0].hwnd != p[1].hwnd]
            candidates = explicit or rendered or candidates
            if len(candidates)==1:
                return candidates[0]
            raise ValueError(MULTIPLE)
        return found[0] if found else None

    def print_client(self, hwnd):
        import cv2
        import numpy as np
        x,y,r,b = self.client(hwnd)
        w,h = r-x,b-y
        if min(w,h)<1 or w*h>36_000_000:
            return None
        src = self.u.GetDC(hwnd)
        if not src:
            return None
        dc = self.g.CreateCompatibleDC(src)
        info = BitmapInfo(ct.sizeof(BitmapInfo), w, -h, 1, 32)
        pixels = PTR()
        bmp = self.g.CreateDIBSection(src,ct.byref(info),0,ct.byref(pixels),None,0) if dc else None
        old = None
        try:
            if not bmp or not pixels.value:
                return None
            old = self.g.SelectObject(dc,bmp)
            if not old or not self.u.PrintWindow(hwnd,dc,3):  # PW_CLIENTONLY | PW_RENDERFULLCONTENT
                return None
            data = (ct.c_ubyte*(h*w*4)).from_address(pixels.value)
            return cv2.cvtColor(np.ctypeslib.as_array(data).reshape(h,w,4),cv2.COLOR_BGRA2BGR)
        finally:
            if old:
                self.g.SelectObject(dc,old)
            if bmp:
                self.g.DeleteObject(bmp)
            if dc:
                self.g.DeleteDC(dc)
            self.u.ReleaseDC(hwnd,src)

    def wgc_crop(self, frame, root, child):
        self.capture_box = None
        # WGC versions include either extended DWM bounds or the full window rect.
        for dwm in (True, False):
            box = RECT()
            ok = (self.dwm.DwmGetWindowAttribute(root.hwnd,9,ct.byref(box),ct.sizeof(box))==0
                  if dwm else self.u.GetWindowRect(root.hwnd,ct.byref(box)))
            if ok and (box.right-box.left,box.bottom-box.top)==frame.shape[1::-1]:
                crop = client_crop(child.rect,(box.left,box.top,box.right,box.bottom))
                if crop:
                    x,y,r,b=crop
                    self.capture_box = crop
                    return frame[y:b,x:r]
        if frame.shape[1::-1]==(root.rect[2]-root.rect[0],root.rect[3]-root.rect[1]):
            crop=client_crop(child.rect,root.rect)
            if crop:
                x,y,r,b=crop
                self.capture_box = crop
                return frame[y:b,x:r]
        return None


class FrameHealth:
    def __init__(self, freeze_seconds=3):
        self.last = None
        self.changed = None
        self.freeze_seconds = freeze_seconds

    def check(self, image, now):
        import cv2
        import numpy as np
        if image is None or not image.size:
            return "empty"
        # Disregard the title strip, toolbar and outer decorations on a black GPU surface.
        h,w = image.shape[:2]
        core = image[h//8:h-h//8,w//8:w-w//8]
        thumb = cv2.resize(core,(96,54),interpolation=cv2.INTER_AREA)
        if np.percentile(thumb,99)<9:
            return "black"
        if self.last is None or not np.array_equal(thumb,self.last):
            self.last, self.changed = thumb, now
        return "frozen" if now-self.changed >= self.freeze_seconds else "ok"


class WGC:
    """An optional capture session bound to one verified top-level HWND."""
    def __init__(self, hwnd, hz=4, *, coach=False):
        import cv2
        from windows_capture import WindowsCapture
        self.latest = None
        self.closed = False
        interval = 1 / hz
        next_frame = None
        self.rail_box = None
        self.strips = deque(maxlen=48)
        self.cursor_requested = coach
        self.frame_count = self.strip_count = 0
        self.convert_seconds = 0.
        next_strip = 0.
        if coach:
            from coach_blink import rail_crop
        def on_frame_arrived(frame, capture_control):
            nonlocal next_frame, next_strip
            now = time.monotonic()
            box = self.rail_box
            if coach and box and now >= next_strip:
                next_strip = now + .058
                shape, (x,y,r,b) = box
                if frame.frame_buffer.shape[:2] == shape:
                    strip = rail_crop(frame.frame_buffer[y:b, x:r])
                    if strip is not None:
                        self.strips.append((now, strip))
                        self.strip_count += 1
            if next_frame is not None and now+.001 < next_frame:
                return
            next_frame = now+interval if next_frame is None or now-next_frame>=interval else next_frame+interval
            begin = time.perf_counter()
            self.latest = (now, cv2.cvtColor(frame.frame_buffer,cv2.COLOR_BGRA2BGR))
            self.convert_seconds += time.perf_counter() - begin
            self.frame_count += 1
        def on_closed():
            self.closed = True

        def start(**options):
            capture = WindowsCapture(cursor_capture=coach,draw_border=False,window_hwnd=hwnd,**options)
            capture.event(on_frame_arrived)
            capture.event(on_closed)
            return capture, capture.start_free_threaded()
        try:
            self.interval_ms = 66 if coach else max(1,round(1000*interval))
            self.capture, self.control = start(minimum_update_interval=self.interval_ms)
        except Exception as error:
            if not isinstance(error, (OSError, RuntimeError, TypeError)) and "minimum update interval" not in str(error).lower():
                raise
            self.interval_ms = None
            self.capture, self.control = start()

    def close(self):
        if not self.closed:
            self.control.stop()


class WindowSource:
    def __init__(self, title=None, hwnd=None, *, hz=4):
        self.desktop = Desktop()
        self.title, self.hwnd = title, hwnd
        self.hz = hz
        self.coach = False
        self.image_stamp = None
        self.identity = None
        self.wgc = None
        self.wgc_error = ""
        self.guards = {}
        self.description = {}
        self.generation = 0

    def close(self):
        if self.wgc:
            self.wgc.close()
            self.wgc = None

    def read(self,now):
        failure = None
        try:
            pair = self.desktop.locate(self.title,self.hwnd)
        except ValueError:
            pair, failure = None, MULTIPLE
        except OSError:
            pair, failure = None, "窗口检测失败，请检查桌面环境（C06）"
        identity = (pair[0].pid,pair[0].hwnd,pair[1].hwnd) if pair else None
        if identity != self.identity:
            self.close()
            self.description = {}
            self.image_stamp = None
            self.identity = identity
            self.guards.clear()
            self.wgc_error = ""
            self.generation += 1
        if not pair:
            return None, failure or getattr(self.desktop, "locate_status", NO_GAME)
        root, child = pair
        if root.minimized:
            self.close()
            self.guards.clear()
            self.description = {}
            self.image_stamp = None
            return None,MINIMIZED
        info=MonitorInfo()
        info.size=ct.sizeof(info)
        self.desktop.u.GetMonitorInfoW(self.desktop.u.MonitorFromWindow(root.hwnd,2),ct.byref(info))
        self.description = dict(root_hwnd=root.hwnd, child_hwnd=child.hwnd, child_class=child.cls, kind=game_kind(root),
                                monitor=info.name, dpi=self.desktop.u.GetDpiForWindow(root.hwnd),
                                client_rect=root.rect, render_rect=child.rect, window_rect=self.desktop.outer(root.hwnd))
        def test(image, source):
            state = self.guards.setdefault(source,FrameHealth()).check(image,now)
            if state=="ok":
                self.description.update(method=source,pixels=list(image.shape[1::-1]))
                return image,state
            return None,state
        # Prefer compositor frames. PrintWindow synchronously asks MuMu to render again.
        if not self.wgc and not self.wgc_error:
            try:
                self.wgc = WGC(root.hwnd,self.hz,coach=True) if self.coach else WGC(root.hwnd,self.hz)
            except Exception as error:
                self.wgc_error = "窗口采集已切换到兼容模式"
        if self.wgc and not self.wgc.closed and self.wgc.latest:
            stamp, raw = self.wgc.latest
            if time.monotonic()-stamp<2:
                im, reason = test(self.desktop.wgc_crop(raw,root,child),"WGC")
                if im is not None:
                    self.image_stamp = stamp
                    return im,"采集中"
        self.image_stamp = None
        im, reason = test(self.desktop.print_client(child.hwnd),"PrintWindow")
        if im is not None:
            return im,"采集中"
        if child.hwnd!=root.hwnd:
            parent = self.desktop.print_client(root.hwnd)
            box = client_crop(child.rect,root.rect)
            if parent is not None and box:
                x,y,r,b=box
                im, parent_reason = test(parent[y:b,x:r],"PrintWindow(parent)")
                if im is not None:
                    return im,"采集中"
        label, code = {"black":("渲染面全黑，请检查渲染模式","C03"),
                       "empty":("窗口暂不可读，请还原窗口并检查权限","C05"),
                       "frozen":("画面静止或冻结，等待画面变化","C04")}[reason]
        return None, label + (" · 兼容采集" if self.wgc_error else "") + f"（{code}）"


    def feed_rail(self, reader, stamp, active):
        """Use only samples up to the actual image, never future callback frames."""
        if not self.wgc or self.wgc.closed:
            return
        box = getattr(self.desktop, "capture_box", None)
        queue = self.wgc.strips
        if not active or not box or self.image_stamp is None or not self.wgc.latest:
            self.wgc.rail_box = None
            queue.clear()
            return
        current = self.wgc.latest[1].shape[:2], box
        if current != self.wgc.rail_box:
            queue.clear()
            self.wgc.rail_box = current
            return
        while queue and queue[0][0] <= self.image_stamp:
            when, strip = queue.popleft()
            reader.push_rail(strip, stamp + when - self.image_stamp)

