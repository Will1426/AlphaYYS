"""Small shared Tk renderer. All dimensions are in 96-dpi units, including hit areas."""
import ctypes
from functools import lru_cache
import sys
import re
import tkinter as tk
from tkinter import font
from PIL import Image, ImageDraw, ImageTk
from duel_art import sign, panorama

PAPER = '#f5f5ef'
WHITE = '#ffffff'
INK = '#133c3c'
MUTED = '#536966'
JADE = '#096459'
MINT = '#e5f3eb'
RULE = '#dce5de'
GOLD = '#ffda86'
GOLD_INK = '#815115'
DARK = '#102f34'
FONT = 'Microsoft YaHei UI'
LATIN = 'Segoe UI'


def scale_for(root):
    if sys.platform == 'win32':
        try:
            read = ctypes.windll.user32.GetDpiForWindow
            dpi = read(ctypes.c_void_p(root.winfo_id()))
            if dpi:
                return max(.75, dpi/96)
        except (AttributeError, OSError):
            pass
    return max(.75, root.winfo_fpixels('1i')/96)


def work_area(root):
    if sys.platform == 'win32':
        from ctypes.wintypes import RECT
        rect = RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
            return rect.left, rect.top, rect.right-rect.left, rect.bottom-rect.top
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


def app_icon(root):
    root.icon_images = [ImageTk.PhotoImage(sign('app', JADE, i), master=root) for i in (16, 32, 64)]
    root.iconphoto(True, *root.icon_images)


class Board:
    """A single tab order for mouse and keyboard controls. Never synthesizes input."""
    def __init__(self, root, *, bg=PAPER, scale=1.):
        self.root, self.scale, self.bg = root, scale, bg
        self.cv = c = tk.Canvas(root, borderwidth=0, relief='flat', highlightthickness=0,
                                background=bg, takefocus=True)
        c.pack(fill='both', expand=True)
        self.hot, self.boxes, self.images = [], [], []
        self.focus_index = -1
        self.hover = -1
        self.pressed = -1
        self.offset = 0
        self.content = 0
        self.width = self.height = 0
        self._font = lru_cache(maxsize=220)(self._font)
        self.tiles = {}
        self._rounded = lru_cache(maxsize=96)(self._rounded)
        self._large = lru_cache(maxsize=6)(self._rounded.__wrapped__)
        self._orb = lru_cache(maxsize=134)(self._orb)
        self._icon = lru_cache(maxsize=90)(self._icon)
        self._scenery = lru_cache(maxsize=2)(self._scenery)
        self._pointer = None
        self.scrollbar = None
        self.drag = None
        c.bind('<ButtonPress-1>', self._press)
        c.bind('<ButtonRelease-1>', self._release)
        c.bind('<Motion>', self._move)
        c.bind('<Leave>', self._leave)
        c.bind('<MouseWheel>', self._wheel)
        root.bind('<Tab>', self._tab)
        root.bind('<Shift-Tab>', lambda event: self._tab(event, -1))
        root.bind('<Return>', self._enter)
        root.bind('<space>', self._enter)
        root.bind('<Next>', lambda _: self.scroll(.78*self.height))
        root.bind('<Prior>', lambda _: self.scroll(-.78*self.height))

    def u(self, val):
        return round(self.scale*val)

    def pos(self, pts):
        return tuple(self.u(n) for n in pts)

    def begin(self, w, h, extent=None, *, reset=False):
        self.width, self.height = w, h
        self.content = max(h, extent or h)
        self.cv.delete('all')
        self.hot.clear()
        self.boxes.clear()
        self.images.clear()
        self.tiles.clear()
        self.scrollbar = None
        self.hover = -1
        if reset:
            self.pressed = -1
            self._pointer = None
            self.offset = 0
            self.focus_index = -1
        self.offset = max(0, min(self.offset, self.content - self.height))

    def end(self):
        if self.offset:
            self.cv.move('all', 0, -self.u(self.offset))
        if self.content > self.height + .5:
            h = max(32, (self.height-12) * self.height/self.content)
            travel = self.height-12-h
            y = 6 + self.offset/(self.content-self.height)*travel
            self.scrollbar = (y, h, (self.content-self.height)/max(1, travel))
            self.card(self.width-8, y, 5, h, '#74978e', 2.5)
        if self.focus_index >= len(self.hot):
            self.focus_index = -1
        if self._pointer and not self.drag:
            self._set_hover(self._at(self._pointer))
        self._outline()

    def _font(self, px, bold, family):
        return font.Font(self.root, family=family, size=-px, weight='bold' if bold else 'normal')

    def face(self, size, bold=False, family=FONT):
        return self._font(max(1, self.u(size)), bold, family)

    def measure(self, text, size, bold=False, family=FONT):
        return self.face(size, bold, family).measure(text)/self.scale

    def text(self, x, y, value, size=14, color=INK, bold=False, *, anchor='w',
             maxw=None, family=FONT, tag=None):
        if value in (None, ''):
            return None
        value = str(value)
        f = self.face(size, bold, family)
        if maxw:
            px = self.u(size)
            while f.measure(value) > self.u(maxw)-1 and px > 7:
                px -= 1
                f = self._font(px, bold, family)
        ident = self.cv.create_text(*self.pos((x, y)), text=value, fill=color, anchor=anchor,
                                    font=f, tags=tag or ())
        self.boxes.append((value, self.cv.bbox(ident), f.cget('size'), ident))
        return ident

    def wrap(self, text, size, width, bold=False):
        f = self.face(size, bold)
        lines = []
        for para in str(text).splitlines():
            start = len(lines)
            line = ''
            for ch in re.findall(r'（[A-Z0-9]+）|[A-Za-z0-9_+.]+|.', para):
                if line and f.measure(line+ch) > self.u(width)-2:
                    if ch in '。，、！）？」' and len(line) > 1:
                        lines.append(line[:-1])
                        line = line[-1:]
                    else:
                        lines.append(line)
                        line = ''
                line += ch
            lines.append(line)
            # Break a short second line at a clause boundary when possible.
            if len(lines) == start + 2 and f.measure(line) < self.u(width*.55):
                choices = [p+1 for p, ch in enumerate(para) if ch in '，。！？、'
                           and self.u(width*.28) < f.measure(para[:p+1]) <= self.u(width)-2
                           and self.u(width*.28) < f.measure(para[p+1:]) <= self.u(width)-2]
                if choices:
                    n = min(choices, key=lambda i: abs(f.measure(para[:i])-f.measure(para[i:])))
                    lines[-2:] = [para[:n].rstrip(), para[n:].lstrip()]
        return lines

    def block(self, x, y, text, size, color, width, gap, *, bold=False, anchor='w'):
        for line in self.wrap(text, size, width, bold):
            self.text(x, y, line, size, color, bold, anchor=anchor, maxw=width)
            y += gap
        return y

    @staticmethod
    @lru_cache(maxsize=64)
    def _corner(radius, inset):
        # Only the small curved parts need supersampling. The long straight
        # edges stay pixel-aligned even in a very large scrollable window.
        k = 6
        d = (radius+1)*k
        mask = Image.new('L', (d, d), 0)
        ImageDraw.Draw(mask).ellipse((inset*k, inset*k, (2*radius-inset)*k-1,
                                      (2*radius-inset)*k-1), fill=255)
        return mask.resize((radius+1, radius+1), Image.Resampling.LANCZOS).crop((0, 0, radius, radius))

    def _mask(self, w, h, r, inset):
        mask = Image.new('L', (w, h), 0)
        if w <= 2*inset or h <= 2*inset:
            return mask
        mask.paste(255, (inset, inset, w-inset, h-inset))
        if r > inset:
            corner = self._corner(r, inset)
            for xy in ((0,0), (0,h-r), (w-r,h-r), (w-r,0)):
                mask.paste(corner, xy)
                corner = corner.transpose(Image.Transpose.ROTATE_90)
        return mask

    def _rounded(self, w, h, r, ink, stroke, border):
        transparent = (0,0,0,0)
        outer = Image.new('RGBA', (w,h), stroke or ink or transparent)
        if stroke or ink:
            outer.putalpha(self._mask(w,h,r,0))
        if stroke:
            inner = Image.new('RGBA', (w,h), ink or transparent)
            outer.paste(inner, mask=self._mask(w,h,r,border))
        return ImageTk.PhotoImage(outer, master=self.root)

    def _tint(self, ident, color):
        produce, dims, edge, thick, old = self.tiles[ident]
        sheet = produce(*dims, color, edge, thick)
        if old is not sheet:
            self.cv.itemconfigure(ident, image=sheet)
            self.tiles[ident] = produce, dims, edge, thick, sheet

    def colorize(self, tag, color):
        for ident in self.cv.find_withtag(tag):
            if ident in self.tiles:
                self._tint(ident, color)
            else:
                self.cv.itemconfigure(ident, fill=color)

    def card(self, x, y, width, height, color, radius=10, stroke=None, border=1):
        l, t, right, bottom = self.pos((x, y, x+width, y+height))
        w, h = max(1, right-l), max(1, bottom-t)
        r = min(self.u(radius), h//2, w//2)
        if not r:
            return self.cv.create_rectangle(l,t,right,bottom,fill=color,outline=stroke or '',
                                            width=max(1, self.u(border)))
        make = self._large if w*h > 155000 else self._rounded
        dims, thick = (w,h,r), max(1,self.u(border))
        sheet = make(*dims, color, stroke, thick)
        ident = self.cv.create_image(l,t,image=sheet,anchor='nw')
        self.tiles[ident] = make, dims, stroke, thick, sheet
        return ident

    def line(self, pts, color=RULE, width=1, *, dash=None):
        x, y, a, b = pts
        # The app uses only horizontal and vertical rules.
        if y == b and width > 1:
            return self.card(min(x,a)-width/2, y-width/2, abs(a-x)+width, width, color, width/2)
        if x == a and width > 1:
            return self.card(x-width/2, min(y,b)-width/2, width, abs(b-y)+width, color, width/2)
        return self.cv.create_line(*self.pos(pts), fill=color, width=max(1, self.u(width)), dash=dash)

    def circle(self, x, y, radius, color, stroke=None, width=1):
        d = 2 * max(1, self.u(radius)) / self.scale
        return self.card(x-d/2, y-d/2, d, d, color, d/2, stroke, width)

    def _orb(self, px, color, gauge, percent, highlight):
        k = 5
        size = k*px
        unit = size/40
        tile = Image.new('RGBA', (size,size))
        pen = ImageDraw.Draw(tile)
        def rect(n):
            m = round(unit*n)
            return m,m,size-1-m,size-1-m
        if highlight:
            pen.ellipse(rect(.8), outline='#ffda86', width=round(unit*2))
        pen.ellipse(rect(4), fill=color, outline='#48676b' if percent is not None else gauge,
                    width=max(1,round(unit*(2.7 if percent is not None else 1.6))))
        if percent:
            pen.arc(rect(4), -90, -90+percent*3.6, fill=gauge, width=max(1,round(unit*2.7)))
        return ImageTk.PhotoImage(tile.resize((px,px), Image.Resampling.LANCZOS), master=self.root)

    def orb(self, x, y, size, color, gauge, ratio=None, highlight=False):
        pct = min(100,max(1,round(ratio*100))) if ratio else (None if ratio is None else 0)
        tile = self._orb(self.u(size), color, gauge, pct, highlight)
        self.images.append(tile)
        self.cv.create_image(*self.pos((x,y)), image=tile)

    def _icon(self, name, color, side):
        return ImageTk.PhotoImage(sign(name, color, side), master=self.root)

    def _scenery(self, w, h):
        return ImageTk.PhotoImage(panorama(w, h), master=self.root)

    def picture(self, x, y, width, height):
        sheet = self._scenery(self.u(width), self.u(height))
        self.images.append(sheet)
        self.cv.create_image(*self.pos((x, y)), image=sheet, anchor='nw')

    def icon(self, x, y, name, color=JADE, size=18):
        icon = self._icon(name, color, max(1, self.u(size)))
        self.images.append(icon)
        self.cv.create_image(*self.pos((x, y)), image=icon)

    def link(self, x, y, w, h, fn, *, hover=None, label=''):
        self.hot.append((x, y, w, h, fn, hover, label))

    def button(self, x, y, w, h, label, fn, *, style='main', icon=None, size=15,
               radius=10, right=False):
        bg, fg, active, edge = {
            'main': (JADE, WHITE, '#084e48', ''),
            'gold': (GOLD, '#1a3836', '#ffe5a8', ''),
            'paper': (WHITE, INK, '#e8f3ef', '#cadbd2'),
            'mint': (MINT, JADE, '#d1ebe1', ''),
            'light': ('', JADE, '#e3ede7', ''),
            'dark': ('#20454a', '#e5f6f2', '#315860', ''),
            'on_dark': ('', '#e4f2eb', '#305d5b', ''),
            'quiet': ('#e7eae6', MUTED, '#e7eae6', ''),
            'danger': ('#fbe8dc', '#97412b', '#f6dacc', ''),
        }[style]
        base = self.card(x, y, w, h, bg, radius, edge)
        glyph = (size + 4) if icon else 0
        space = glyph+8 if glyph else 0
        width = min(w-space-10, self.measure(label, size, True))
        cx, cy = x+w/2, y+h/2
        if icon:
            self.icon(cx+(width+8)/2*(1 if right else -1), cy, icon, fg, glyph)
        self.text(cx+space/2*(-1 if right else 1), cy, label, size, fg, True,
                  maxw=w-space-10, anchor='center')
        if fn:
            self.link(x, y, w, h, fn, hover=(base, bg, active), label=label)

    def _at(self, e):
        x, y = e.x/self.scale, e.y/self.scale+self.offset
        for i in reversed(range(len(self.hot))):
            a, b, w, h = self.hot[i][:4]
            if a <= x <= a+w and b <= y <= b+h:
                return i
        return -1

    def _set_hover(self, i):
        if i == self.hover:
            return
        for n, k in ((self.hover, 1), (i, 2)):
            if 0 <= n < len(self.hot):
                colors = self.hot[n][5]
                if colors:
                    self.colorize(colors[0], colors[k])
        self.hover = i
        self.cv.config(cursor='hand2' if i >= 0 else '')

    def _press(self, e):
        self.cv.focus_set()
        self.focus_index = -1
        self._outline()
        if self.scrollbar and e.x/self.scale > self.width-13:
            self.drag = e.y, self.offset
            return
        chosen = self._at(e)
        self.pressed = (chosen, self.hot[chosen][6], self.hot[chosen][:4]) if chosen >= 0 else -1

    def _leave(self, e):
        self._pointer = None
        self._set_hover(-1)

    def _move(self, e):
        self._pointer = e
        if self.drag and self.scrollbar:
            self.scroll(self.drag[1]-self.offset+(e.y-self.drag[0])/self.scale*self.scrollbar[2])
        else:
            self._set_hover(self._at(e))

    def _release(self, e):
        chosen, self.pressed = self.pressed, -1
        self.drag = None
        i = self._at(e)
        if i >= 0 and chosen == (i, self.hot[i][6], self.hot[i][:4]):
            self.hot[i][4]()

    def _outline(self):
        self.cv.delete('focus')
        if 0 <= self.focus_index < len(self.hot):
            x, y, w, h = self.hot[self.focus_index][:4]
            y -= self.offset
            self.cv.create_rectangle(*self.pos((x-2, y-2, x+w+2, y+h+2)), outline='#c88429',
                                     width=max(1, self.u(2)), tags='focus')

    def _tab(self, e, direction=1):
        if self.hot:
            self.focus_index = (self.focus_index+direction) % len(self.hot)
            x, y, w, h = self.hot[self.focus_index][:4]
            if y < self.offset or y+h > self.offset+self.height:
                self.scroll(y - self.offset - 24)
            self._outline()
        return 'break'

    def _enter(self, e):
        if isinstance(e.widget, tk.Entry):
            return
        if 0 <= self.focus_index < len(self.hot):
            self.hot[self.focus_index][4]()
            return 'break'

    def _wheel(self, e):
        self.scroll(-e.delta/120*52)

    def scroll(self, delta):
        next_offset = min(max(0, self.offset+delta), max(0, self.content-self.height))
        if abs(self.offset-next_offset) > .1:
            self.offset = next_offset
            self.paint()

