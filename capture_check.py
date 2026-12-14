"""Short, read-only probe of the same compositor and crop path used by the coach."""
from collections import Counter
import ctypes as ct
import time

import numpy as np

from live_capture import BitmapInfo, BOOL, HANDLE, INT, POINT, PTR, UINT, bind


class CursorInfo(ct.Structure):
    _fields_ = [("size", UINT), ("flags", UINT), ("handle", HANDLE), ("pos", POINT)]


class IconInfo(ct.Structure):
    _fields_ = [("icon", BOOL), ("x", UINT), ("y", UINT), ("mask", HANDLE), ("color", HANDLE)]


def cursor_template(desktop, handle):
    """Render the current system cursor offscreen over black and white to isolate opaque pixels."""
    u, g = desktop.u, desktop.g
    icon = IconInfo()
    if not bind(u, "GetIconInfo", BOOL, HANDLE, PTR)(handle, ct.byref(icon)):
        return None
    dc = bitmap = old = None
    try:
        dc = g.CreateCompatibleDC(None)
        if not dc:
            return None
        size = 128
        info = BitmapInfo(ct.sizeof(BitmapInfo), size, -size, 1, 32)
        buf = PTR()
        bitmap = g.CreateDIBSection(dc, ct.byref(info), 0, ct.byref(buf), None, 0)
        if not bitmap or not buf.value:
            return None
        old = g.SelectObject(dc, bitmap)
        if not old:
            return None
        draw = bind(u, "DrawIconEx", BOOL, HANDLE, INT, INT, HANDLE, INT, INT, UINT, HANDLE, UINT)
        flush = bind(g, "GdiFlush", BOOL)
        pixels = np.ctypeslib.as_array((ct.c_ubyte*(size*size*4)).from_address(buf.value))
        renders = []
        for fill in (0,255):
            pixels.fill(fill)
            if not draw(dc,0,0,handle,0,0,0,None,3):
                return None
            flush()
            renders.append(pixels.reshape(size,size,4)[:,:,:3].astype(np.int16))
        black, white = renders
        y, x = np.where(np.abs(white-black).max(axis=2) <= 12)
        if len(x) < 24 or black[y,x].mean(axis=1).std() < 35:
            return None
        return x-int(icon.x), y-int(icon.y), black[y,x]
    finally:
        if old:
            g.SelectObject(dc,old)
        for obj in (bitmap,icon.mask,icon.color):
            if obj:
                g.DeleteObject(obj)
        if dc:
            g.DeleteDC(dc)


def cursor_matches(frame, x, y, template):
    """Position alone cannot prove that WGC actually composited the pointer."""
    dx, dy, pixels = template
    xx, yy = x+dx, y+dy
    if xx.min()<2 or yy.min()<2 or xx.max()+2>=frame.shape[1] or yy.max()+2>=frame.shape[0]:
        return False
    for i in (0,-1,1,-2,2):
        for j in (0,-1,1,-2,2):
            error = np.abs(frame[yy+i,xx+j]-pixels).mean(axis=1)
            if np.mean(error<28) >= .86 and error.mean() < 25:
                return True
    return False


class CursorProbe:
    def __init__(self):
        self.handle = self.template = None

    def __call__(self, desktop, frame, rect):
        info = CursorInfo(ct.sizeof(CursorInfo))
        if not bind(desktop.u,"GetCursorInfo",BOOL,PTR)(ct.byref(info)):
            return "系统状态不可读"
        if not info.flags & 1 or not info.handle:
            return "系统光标隐藏"
        x, y = info.pos.x-rect[0], info.pos.y-rect[1]
        if not (0<=x<frame.shape[1] and 0<=y<frame.shape[0]):
            return "光标在渲染区外"
        if self.handle != info.handle:
            self.template = cursor_template(desktop,info.handle)
            self.handle = info.handle
        if self.template is None:
            return "系统光标模板不可用"
        return "像素吻合" if cursor_matches(frame,x,y,self.template) else "窗内未匹配"


class StripCounter:
    def __init__(self):
        self.n = 0
        self.last = None

    def push_rail(self, strip, stamp):
        if strip.shape == (250,45,3) and (self.last is None or stamp > self.last):
            self.n += 1
            self.last = stamp


def probe(source, seconds=4., *, clock=time.monotonic, sleep=time.sleep, cursor=None):
    """Warm up WGC, then count produced frames, independent of consumer polling speed."""
    source.coach = True
    cursor = cursor or CursorProbe()
    reader = StripCounter()
    methods, visibility = Counter(), Counter()
    latencies = []
    status = ""
    try:
        # A first read may legitimately use PrintWindow while WGC starts.
        warm = clock()
        while True:
            image, status = source.read(clock())
            if source.identity is None or (image is None and not source.wgc):
                return {"采集通过":False, "状态":status, "WGC":"未采到有效帧",
                        "提示":"打开并还原 MuMu 游戏窗口后重试。", "详情":source.wgc_error}
            wgc = source.wgc
            if wgc and not wgc.closed and image is not None and source.image_stamp is not None:
                source.feed_rail(reader,source.image_stamp,True)
                break
            if source.wgc_error or clock()-warm >= 1.25:
                return {"采集通过":False, "状态":status, "WGC":"未采到有效帧",
                        "实际通道":source.description.get("method") if image is not None else None,
                        "详情":source.wgc_error or "WGC 未启动、窗口已关闭或裁剪未对齐"}
            sleep(.05)

        frames, strips, conversion = wgc.frame_count, wgc.strip_count, wgc.convert_seconds
        stamp = source.image_stamp
        start = clock()
        until = start+seconds
        check = start
        reads = 0
        while check < until:
            check = min(until,check+1/source.hz)
            sleep(max(0.,check-clock()))
            begin = clock()
            image,status = source.read(begin)
            latency = (clock()-begin)*1000
            if wgc is not source.wgc or wgc.closed:
                return {"采集通过":False, "状态":"窗口切换或 WGC 断开，请重新自检"}
            method = source.description.get("method") if image is not None else "无有效画面"
            methods[method] += 1
            if method=="WGC" and source.image_stamp is not None and source.image_stamp>stamp:
                stamp = source.image_stamp
                source.feed_rail(reader,stamp,True)
                reads += 1
                latencies.append(latency)
                visibility[cursor(source.desktop,image,source.description["render_rect"])] += 1
            if clock() >= until:
                break
            check = max(check,begin)
        elapsed = max(.001,clock()-start)
        nf, ns = wgc.frame_count-frames, wgc.strip_count-strips
        pixel_ok = visibility["像素吻合"] >= 2
        main, rail = nf/elapsed, ns/elapsed
        ok = (main >= .70*source.hz and rail >= 10 and reads >= 2 and reader.n >= 2
              and len(methods)==1 and methods["WGC"]>0 and wgc.rail_box is not None)
        return {"采集通过":ok, "WGC":"生效" if nf and reads else "无新帧",
                "状态":status, "采样秒":round(elapsed,2), "读帧通道":dict(methods),
                "画面尺寸":source.description.get("pixels"), "目标主画面Hz":source.hz,
                "主画面Hz":round(main,2), "窄条Hz":round(rail,2),
                "主帧数":nf, "有效新帧读取数":reads, "窄条数":ns, "送入窄条数":reader.n,
                "WGC请求间隔ms":wgc.interval_ms,
                "整帧转色均值ms":round(1000*(wgc.convert_seconds-conversion)/nf,2) if nf else None,
                "单帧读取均值ms":round(float(np.mean(latencies)),2) if latencies else None,
                "单帧读取P95ms":round(float(np.percentile(latencies,95)),2) if latencies else None,
                "已请求光标":wgc.cursor_requested, "光标可见性":"已验证" if pixel_ok else "未验证",
                "光标证据":dict(visibility),
                "提示":"" if pixel_ok else "把鼠标静置在 MuMu 游戏画面中部至少一秒，避免停在边缘。"}
    finally:
        source.close()
