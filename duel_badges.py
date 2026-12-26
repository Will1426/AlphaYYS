"""Read the small badges from native pixels. Features use gradients, never image files."""
from functools import lru_cache
import json
from pathlib import Path
import cv2 as cv
import numpy as np


@lru_cache(maxsize=1)
def weights():
    path = Path(__file__).with_name('duel-badge-model.json')
    model = json.loads(path.read_bytes()) if path.is_file() else {}
    return {k:np.array(v, np.float32) for k,v in model.items()}


class Band:
    """Keep only the lower HUD between full captures. It cannot identify a player."""
    def __init__(self, frame):
        self.shape = h,w = frame.shape[:2]
        self.x, self.y = round(w*400/852), round(h*420/480)
        crop = frame[self.y:,self.x:]
        self.crop = cv.cvtColor(crop,cv.COLOR_BGRA2BGR) if crop.shape[2] == 4 else crop.copy()

    def previous(self, native, rect, image, xs, recognize=None):
        if (native is None or native.shape[:2] != self.shape or tuple(rect) != (0,0,852,480)
                or abs(self.shape[1]/self.shape[0] - 16/9) > .02):
            return None
        reduced = np.zeros((480,852,3), np.uint8)
        reduced[420:,400:] = cv.resize(self.crop,(452,60),interpolation=cv.INTER_AREA)
        # Never cross a menu change, even if the digits happen to match.
        def matches(x):
            box = np.s_[433:461,x-15:x+16]
            if max(cv.meanStdDev(reduced[box])[1].ravel()) < 10:
                return False
            return cv.matchTemplate(image[box], reduced[box],cv.TM_CCOEFF_NORMED)[0,0] >= .76
        same = [matches(x) for x in xs]
        if not same[0] or sum(same) < min(2,len(xs)):
            return None
        # A thin digit may fail the shape test on both frames. Read the
        # earlier crop independently, after the disk match has passed.
        earlier = read_badges(self, rect, reduced, xs, recognize)
        return reduced, [v if ok else (None,None,False) for v,ok in zip(earlier,same)]


def native_crop(native, rect, x):
    x0,y0,w,h = rect
    height,width = native.shape[:2]
    cx = (x0+x*w/852)*width/852
    cy = (y0+471*h/480)*height/480
    a, b = width*w/852**2, height*h/480**2
    if a < .90 or b < .90:
        return None
    left, right = round(cx-22.7*a), round(cx+23.0*a)
    top, bottom = round(cy-8.6*b), round(cy+8.7*b)
    if left < 0 or top < 0 or right > width or bottom > height:
        return None
    if isinstance(native, Band):
        if top < native.y or left < native.x:
            return None
        z = native.crop[top-native.y:bottom-native.y,left-native.x:right-native.x]
    else:
        z = native[top:bottom,left:right]
    if z.shape[:2] == (32,85):
        return z
    return cv.resize(z, (85,32), interpolation=cv.INTER_CUBIC)


def direction(z, cells=4):
    # Spatially pooled edge directions. No absolute brightness, text or pixel array is retained.
    pixels = cv.resize(z,(cells*6,cells*6),interpolation=cv.INTER_LINEAR)
    gx = cv.Sobel(pixels,cv.CV_32F,1,0)
    gy = cv.Sobel(pixels,cv.CV_32F,0,1)
    size, theta = cv.cartToPolar(gx,gy)
    theta *= 8./np.pi
    b = theta.astype(np.int32)
    y,x = np.indices(theta.shape)
    offset = 8*((y//6)*cells+x//6)
    def votes(bins, values):
        return np.bincount((offset+bins%8).ravel(),weights=values.ravel(),minlength=cells*cells*8)
    gradient = votes(b,size*(1-(theta-b)))+votes(b+1,size*(theta-b))
    gradient = np.sqrt(gradient).astype(np.float32)
    return gradient/max(.01,float(np.linalg.norm(gradient)))


def seal(image, x):
    z = image[429:464,x-17:x+18]
    return direction(cv.cvtColor(z,cv.COLOR_BGR2GRAY))


def flame(z):
    h,s,v = cv.split(cv.cvtColor(z[7:25,15:34],cv.COLOR_BGR2HSV))
    red = ((h<12)|(h>=172)) & (s>74)&(v>170)
    gold = (h>=14)&(h<40)&(s>63)&(v>170)
    if red.sum() >= 89 and gold.sum() <= 60 and red.sum() > gold.sum()*2:
        return 'red'
    if gold.sum() >= 84 and gold.sum() > red.sum()*2:
        return 'gold'
    return None


def glyph(z):
    mask = cv.inRange(z, (118,143,147), (255,255,255))
    parts = cv.connectedComponentsWithStats(mask)[2][1:]
    valid = [(x,y,w,h) for x,y,w,h,n in parts if 44 <= x+w*.5 <= 57
             and 10 <= h <= 23 and 3 <= w <= 17 and n>=21 and 10<=y+h*.5<=21]
    if len(valid)!=1:
        return None
    x,y,w,h = valid[0]
    return mask[y:y+h,x:x+w]


def decode(patch):
    digit = glyph(patch)
    if digit is None:
        passive = weights().get('passive')
        if passive is not None:
            gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
            high = np.clip((gray.astype(np.float32)-71)*2, 0, 255)
            if float(np.max(passive @ direction(high[6:27,19:66]))) >= .955:
                return '被动'
        return None
    vec = direction(digit, 3)
    choices = sorted(((float(np.max(model @ vec)), int(k)) for k, model in weights().items()
                      if k.isdigit()), reverse=True)
    if len(choices) < 2 or choices[0][0] < .92 or choices[0][0]-choices[1][0] < .09:
        return None
    number = choices[0][1]
    h, w = digit.shape
    if (number == 1) != (w < .48*h):
        return None
    if number == 0:
        # Thin strokes may break after compression. The tall clear centre
        # still distinguishes 0 from a 6 or 8 with a stroke across the middle.
        center = digit[h//4:h-h//4, w//2-1:w//2+1]
        if np.count_nonzero(center) > 1:
            return None
    return number


def read_badges(native, rect, image, xs, recognize):
    observed = []
    fallback = []
    claw = weights().get('stand_in')
    for x in xs:
        z = native_crop(native, rect, x) if native is not None and rect else None
        tile = bool(claw is not None and float(np.max(claw @ seal(image, x))) >= .945)
        if z is None:
            observed.append((None,None,tile))
            continue
        price, colour = decode(z), flame(z)
        # Reserve the general reader for unfamiliar numerals, including 4–8.
        # An isolated token at this location still needs the second-frame check.
        if price is None and colour and recognize is not None and glyph(z) is not None:
            fallback.append((len(observed), cv.resize(z[:,38:66], (64,76), interpolation=cv.INTER_CUBIC)))
        observed.append((price, colour, tile))
    if fallback:
        votes, _ = recognize([p for _,p in fallback])
        for (i,_), (s,q) in zip(fallback, votes):
            if s in tuple('012345678') and q >= .96:
                observed[i] = (int(s), *observed[i][1:])
    return observed

