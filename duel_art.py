"""Original paper bird, mountains, and line icons, drawn locally at display resolution."""
from functools import lru_cache
from math import sin, cos, pi
from PIL import Image, ImageDraw, ImageColor


class Ink:
    def __init__(self, image, zoom):
        self.s = zoom
        self.im = image
        self.d = ImageDraw.Draw(image)

    def box(self, pts):
        return tuple(round(v*self.s) for v in pts)

    def line(self, pts, color, w=1):
        self.d.line(self.box(pts), fill=color, width=max(1, round(w*self.s)), joint='curve')

    def polygon(self, pts, color):
        self.d.polygon(self.box(pts), fill=color)

    def oval(self, x, y, radius, color=None, stroke=None, w=1):
        self.d.ellipse(self.box((x-radius, y-radius, x+radius, y+radius)),
                       fill=color, outline=stroke, width=max(1, round(w*self.s)))

    def rect(self, pts, r, color=None, stroke=None, w=1):
        self.d.rounded_rectangle(self.box(pts), radius=round(r*self.s),
                                 fill=color, outline=stroke, width=max(1, round(w*self.s)))

    def bead(self, x, y, r, color):
        self.polygon((x-r*.68, y, x-r*.2, y-r*.2, x, y-r, x+r*.2, y-r*.2,
                      x+r*.68, y, x+r*.2, y+r*.2, x, y+r, x-r*.2, y+r*.2), color)


def gradient(a, b, f):
    return tuple(round(x+(y-x)*f) for x, y in zip(ImageColor.getrgb(a), ImageColor.getrgb(b)))


def bird(p, x, y, size, palette):
    """A folded crane. The shorter wing is behind the body."""
    def paper(coords, i):
        p.polygon([v*size + (y if j % 2 else x) for j, v in enumerate(coords)], palette[i])
    paper((90, 138, 93, 69, 215, 11, 158, 121), 3)
    paper((90, 138, 119, 87, 215, 11, 158, 121), 1)
    paper((93, 69, 90, 138, 119, 87), 4)
    paper((139, 135, 326, 97, 176, 149), 3)
    paper((111, 145, 326, 97, 204, 142, 167, 161), 1)
    paper((144, 122, 215, 94, 295, 3, 201, 124), 2)
    paper((61, 133, 137, 114, 167, 161, 103, 154), 0)
    paper((61, 133, 106, 142, 167, 161, 125, 170), 2)
    paper((68, 64, 101, 131, 61, 133, 49, 71), 0)
    paper((49, 71, 101, 131, 61, 133), 2)
    paper((49, 71, 68, 64, 37, 55, 1, 92), 4)
    paper((49, 71, 1, 92, 41, 68), 1)
    paper((102, 136, 129, 77, 295, 3, 188, 129, 167, 161), 0)
    paper((102, 136, 129, 77, 148, 104), 1)
    paper((102, 136, 148, 104, 295, 3, 166, 144), 2)
    paper((102, 136, 166, 144, 167, 161), 3)
    paper((167, 161, 166, 144, 295, 3, 188, 129), 1)


CREAM = ('#fffef0', '#f6e6bd', '#c6d9cc', '#80b3ad', '#cb7143')


@lru_cache(maxsize=3)
def panorama(width, height):
    """Draw on a 960 x 314 logical sheet, with a quiet area reserved at left."""
    z = 3
    im = Image.new('RGB', (960*z, 314*z))
    p = Ink(im, z)
    for y in range(314*z):
        p.d.line((0, y, 960*z, y), gradient('#113b40', '#155855', y/(314*z)))
    for x, y, r in [(467, 46, 4), (552, 178, 2.6), (564, 86, 5), (642, 41, 2),
                    (875, 62, 5), (911, 93, 2), (927, 150, 4.5), (475, 223, 3.2),
                    (510, 116, 1.8), (852, 184, 4.5), (811, 29, 3)]:
        p.bead(x, y, r, '#ead597')
    for a in (125, 132, 167):
        p.oval(735, 151, a, None, '#397069', .65)
    p.oval(735, 151, 105, '#f5c875')
    for y in range(46, 257):
        half = max(0., 105**2-(y-151)**2)**.5
        p.line((735-half, y, 735+half, y), gradient('#ffdb91', '#e6a453', (y-46)/211), 1.2)
    for offset in range(4):
        coords = []
        for x in range(409, 1041, 2):
            y = 162 + 57*sin(.011*(x-335)) + .034*(733-x) + offset*(5 + 2*sin(.024*x))
            coords.extend((x, y))
        p.line(coords, '#4a8179' if offset else '#c39f58', .66)
    for x, y, size in [(535, 70, 48), (818, 96, 52), (610, 186, 56), (888, 131, 30)]:
        p.line((x-size*.6, y, x+size, y, x+size*1.14, y-5, x+size*.27, y-5,
                x+size*.4, y-10, x+size*.77, y-10), '#e7ce90', 1.15)
    # Three overlapping ridges and fine river lines.
    p.polygon((368, 314, 535, 227, 559, 231, 634, 191, 693, 234, 772, 198,
               816, 208, 946, 154, 966, 165, 966, 322), '#38847a')
    p.polygon((259, 316, 293, 287, 387, 268, 464, 237, 553, 271, 600, 268, 705, 230,
               750, 250, 895, 184, 960, 215, 965, 318), '#256761')
    p.polygon((264, 315, 447, 268, 535, 301, 636, 258, 737, 283, 905, 227, 970, 194, 962, 318), '#114446')
    for j in range(15):
        pts = []
        for i in range(390, 977, 3):
            pts.extend((i, 292-25*sin(i*.0127)-.07*(i-490)+j*(6.1+1.8*cos(i*.028))))
        p.line(pts, '#3d7770' if j % 6 else '#b79e5f', .75)
    bird(p, 531, 38, 1.17, CREAM)
    for x, y in ((547, 143), (844, 162), (672, 260), (519, 215), (909, 57)):
        p.bead(x, y, 4.3, '#fff1b6')
    mask = Image.new('L', im.size)
    Ink(mask, z).rect((0, 0, 959.8, 313.8), 20, 255)
    im.putalpha(mask)
    return im.resize((width, height), Image.Resampling.LANCZOS)


@lru_cache(maxsize=144)
def sign(name, color, side):
    p = Ink(Image.new('RGBA', (120, 120)), 5)
    def line(*pts, w=1.8):
        p.line(pts, color, w)
    def ring(x, y, r, w=1.6):
        p.oval(x, y, r, None, color, w)
    if name in ('app', 'brand'):
        p.rect((0, 0, 24, 24), 6, '#134742' if name == 'app' else color)
        p.polygon((3, 7, 9, 9.3, 18, 4, 14, 12, 20, 9, 12, 20, 11, 14, 6.4, 13), '#f4fcf1')
        p.polygon((6.4, 13, 18, 4, 11, 14), '#efc477')
        p.polygon((11, 14, 20, 9, 12, 20), '#9bcfbd')
    elif name in ('next', 'back'):
        s = 1 if name == 'next' else -1
        line(12-8*s, 12, 12+8*s, 12)
        line(12+1.5*s, 5.5, 12+8*s, 12, 12+1.5*s, 18.5)
    elif name == 'lock':
        p.rect((4.5, 10, 19.5, 21), 2.5, None, color, 1.8)
        p.d.arc(p.box((7.5, 2, 16.5, 12)), 180, 360, fill=color, width=9)
        line(7.5, 7, 7.5, 10)
        line(16.5, 7, 16.5, 10)
        line(12, 14, 12, 17)
    elif name == 'test':
        ring(12, 12, 9.5)
        line(4, 12.5, 8, 12.5, 10, 8, 13, 16, 15.5, 11.5, 20, 11.5)
    elif name == 'import':
        line(12, 3, 12, 15)
        line(6.7, 9.7, 12, 15, 17.3, 9.7)
        line(3, 14, 3, 20, 21, 20, 21, 14)
    elif name == 'file':
        line(14.5, 2, 5, 2, 5, 22, 19, 22, 19, 7, 14, 2, 14, 7, 19, 7)
        line(8, 12, 16, 12)
        line(8, 16.5, 14.5, 16.5)
    elif name == 'folder':
        line(3, 19.8, 3, 5, 9, 5, 11, 7.5, 20, 7.5, 20, 10)
        line(3, 19.8, 6, 10.5, 22, 10.5, 19, 19.8, 3, 19.8)
    elif name == 'kit':
        for t in range(6):
            x, y = 12+8*sin(pi*t/3), 12+8*cos(pi*t/3)
            ring(x, y, 2.3, 1.45)
        p.bead(12, 12, 4.7, color)
    elif name == 'coach':
        p.rect((2, 4, 22, 20), 2.5, None, color, 1.8)
        line(14.5, 5, 14.5, 19)
        line(17, 8.5, 20, 8.5)
        line(17, 12, 20, 12)
        p.bead(8.2, 12, 4.8, color)
    elif name in ('check', 'done'):
        if name == 'done':
            ring(12, 12, 10)
            line(6.5, 12, 10.5, 16, 17.5, 8.5, w=2)
        else:
            line(4, 12, 10, 17, 20, 6.5, w=2.2)
    elif name in ('alert', 'info'):
        ring(12, 12, 9.5)
        if name == 'info':
            p.oval(12, 7.5, 1.3, color)
            line(12, 11, 12, 17, w=2)
        else:
            line(12, 6.5, 12, 13.5, w=2)
            p.oval(12, 17, 1.3, color)
    elif name in ('pause', 'play', 'close', 'edit', 'reset'):
        if name == 'pause':
            line(8, 5, 8, 19, w=3.5)
            line(16, 5, 16, 19, w=3.5)
        elif name == 'play':
            line(6, 4, 20, 12, 6, 20, 6, 4)
        elif name == 'close':
            line(5, 5, 19, 19)
            line(19, 5, 5, 19)
        elif name == 'edit':
            line(4, 20, 5, 15, 17, 3, 21, 7, 9, 19, 4, 20)
            line(14, 6, 18, 10)
        else:
            p.d.arc(p.box((3.5, 3.5, 20.5, 20.5)), 200, 505, fill=color, width=9)
            line(3, 3, 3, 10, 10, 10)
    elif name in ('aim', 'scan'):
        if name == 'aim':
            ring(12, 12, 7)
            for a, b in [(0, 1), (1, 0), (-1, 0), (0, -1)]:
                line(12+a*6, 12+b*6, 12+a*11, 12+b*11)
            p.oval(12, 12, 2.1, color)
        else:
            for a in (-1, 1):
                for b in (-1, 1):
                    line(12+9*a, 12+4*b, 12+9*a, 12+9*b, 12+4*a, 12+9*b)
            line(4, 12, 20, 12)
    else:
        raise ValueError(name)
    return p.im.resize((side, side), Image.Resampling.LANCZOS)
