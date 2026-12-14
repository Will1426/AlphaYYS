"""Place only the coach HWND, using signed physical desktop coordinates."""
import ctypes as ct
import os

from live_capture import BOOL, HANDLE, INT, UINT, Desktop, bind


def pixel_size(points, dpi, percent=100):
    return -max(1, round(points * dpi * percent / 7200))


class WindowFonts:
    """Size Tk fonts from the window's monitor, independently of the startup screen."""
    def __init__(self, window, changed, *, percent=100, system_fonts=()):
        from tkinter import font
        self.window = window
        self.changed = changed
        self.percent = percent
        self.faces = {}
        self.pending = False
        self.client_size = None
        self.get_dpi = None
        if os.name == 'nt':
            self.get_dpi = bind(ct.WinDLL('user32'), 'GetDpiForWindow', UINT, HANDLE)
        initial = window.winfo_fpixels('1i')
        self.dpi = self.current_dpi() or round(initial)
        for name in system_fonts:
            face = font.nametofont(name, root=window)
            size = int(face.cget('size'))
            points = size if size > 0 else -size * 72 / initial
            self.faces[name] = face, points
        self.resize(percent)
        window.bind('<Map>', self.schedule, add='+')
        window.bind('<Configure>', self.schedule, add='+')

    def current_dpi(self):
        if self.get_dpi:
            return self.get_dpi(self.window.winfo_id())

    def font(self, family, points, bold=False):
        from tkinter import font
        key = family, points, bold
        if key not in self.faces:
            face = font.Font(root=self.window, family=family, weight='bold' if bold else 'normal',
                             size=pixel_size(points, self.dpi, self.percent))
            self.faces[key] = face, points
        return self.faces[key][0]

    def resize(self, percent):
        self.percent = percent
        for face, points in self.faces.values():
            face.configure(size=pixel_size(points, self.dpi, percent))

    def schedule(self, event):
        if self.get_dpi and event.widget is self.window and not self.pending:
            self.pending = True
            self.window.after_idle(self.sync)

    def sync(self):
        self.pending = False
        dpi = self.current_dpi()
        if dpi and dpi != self.dpi:
            previous, self.dpi = self.dpi, dpi
            self.resize(self.percent)
            self.changed(previous, dpi)
        elif self.window.state() == 'normal':
            self.client_size = self.window.winfo_width(), self.window.winfo_height()


def overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def resize_client(window, width, height):
    """Account for the actual non-client border after a per-monitor DPI change."""
    desktop = Desktop()
    rect = desktop.outer(desktop.u.GetAncestor(window.winfo_id(), 2))
    monitors = desktop.displays()['monitors']
    if not rect or not monitors:
        window.geometry(f'{width}x{height}')
        return
    work = max(monitors, key=lambda monitor: overlap(rect, monitor['rect']))['work']
    left, top, right, bottom = work
    width = min(right - left, width + rect[2] - rect[0] - window.winfo_width())
    height = min(bottom - top, height + rect[3] - rect[1] - window.winfo_height())
    x = min(max(left, rect[0]), right - width)
    y = min(max(top, rect[1]), bottom - height)
    place_native(desktop, window, (x, y, x + width, y + height))


def dock_rect(game, monitors, width=352, min_height=310):
    gx,gy,gr,gb=game
    choices=[]
    for m in monitors:
        l,t,r,b=m.get("work",m["rect"])
        scale=m.get("scale") or 1.
        w=round(width*scale)
        minimum=round(min_height*scale)
        if r-l<w or b-t<minimum:
            continue
        height=min(max(gb-gy,minimum),b-t)
        y=max(t,min(gy,b-height))
        x=max(l,min(gx,r-w))
        for edge,pos in enumerate((max(gr,l), min(gx,r)-w)):
            box=(pos,y,pos+w,y+height)
            if l<=pos and box[2]<=r and max(t,gy)<min(b,gb) and not overlap(game,box):
                gap=abs(pos-gr) if edge==0 else abs(box[2]-gx)
                choices.append(((edge,gap,abs(gy-y)),box))
        if gb>=t and b-gb>=minimum:
            box=(x,gb,x+w,gb+min(height,b-gb))
            choices.append(((2,0,abs(x-gx)),box))
        # A monitor above/below can still offer a completely unobscured outer window.
        if not overlap(m["rect"],game):
            box=(x,y,x+w,y+height)
            choices.append(((3,abs(gy-y),abs(gx-x)),box))
    return min(choices)[1] if choices else None


def place_native(desktop, widget, rect):
    hwnd=desktop.u.GetAncestor(widget.winfo_id(),2)
    x,y,r,b=rect
    fn=bind(desktop.u,"SetWindowPos",BOOL,HANDLE,HANDLE,INT,INT,INT,INT,UINT)
    # SWP_NOACTIVATE | SWP_NOZORDER. No calls are issued on the capture target.
    if not fn(hwnd,None,x,y,r-x,b-y,0x14):
        raise ct.WinError(ct.get_last_error())
