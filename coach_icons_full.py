"""Read every status icon above the health bars at the window's own size, from numeric signatures only.

state-icon-signatures.npz holds quantised PCA scores of the icons (no picture). The icons are 32 pixels wide in a
2560x1440 picture; a patch of any other size is brought to 32 first. Without the file nothing is read and nothing fails.
"""
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path
import threading

import cv2 as cv
import numpy as np

from duel_bridge import APP

FILE = APP / "state-icon-signatures.npz"
SIZE = 520210
DIGEST = "d1c0c65b50bbaae0a3dcd2b09aedc8539c18928343968d4ba4097191b956ce27"
PITCH = 19.5            # between icons, on the working canvas
FIRST = (-29, -14)      # first icon's centre, from the health bar's position
FLOOR, GAP = .80, .045  # correlation with the best icon, and its lead over the second
AT_ONCE = 4             # seats read in one ordinary frame
CLEAR = .865            # an icon must be this clear once in a match before weaker sightings of it count


@lru_cache(maxsize=1)
def data():
    try:
        if not FILE.is_file() or FILE.is_symlink() or FILE.stat().st_size != SIZE:
            return {}
        blob = FILE.read_bytes()
        if hashlib.sha256(blob).hexdigest() != DIGEST:
            return {}
        with np.load(io.BytesIO(blob), allow_pickle=False) as f:
            return dict(f)
    except (OSError, ValueError, EOFError, RuntimeError):
        return {}


@lru_cache(maxsize=1)
def meanings():
    """Icon key -> the state names that use it, commonest first where known."""
    d = data()
    return {k: json.loads(v) for k, v in zip(d["icons_keys"].tolist(), d["icons_names"].tolist())} if d else {}


@lru_cache(maxsize=1)
def counts():
    """State name -> how often it was seen in recorded games. A state never seen is missing here."""
    d = data()
    return dict(zip(d["states"].tolist(), d["states_count"].tolist())) if d else {}


def unit_rows(v):
    v = v - v.mean(1, keepdims=True)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-3)


class Bank:
    """Two stages: every second pixel against all icons, then all pixels against the best sixteen."""
    def __init__(self, size):
        d = data()
        self.size, self.side, self.keys = size, int(d["icons_size"][0]), d["icons_keys"].tolist()
        self.fine = d["icons_pixels"].astype(int)       # which of the 32x32x3 values count
        self.F = unit_rows(((d["icons_scores"]*d["icons_scores_unit"])
                            @ (d["icons_basis"]*d["icons_basis_unit"]).T).astype(np.float32))
        half = np.zeros((self.side, self.side, 3), bool)
        half[1::2, 1::2] = True
        at = np.flatnonzero(half.reshape(-1)[self.fine])
        self.rough, self.R = self.fine[at], unit_rows(self.F[:, at])

    def patches(self, img, corners):
        s, side = self.size, self.side
        h, w = img.shape[:2]
        out = np.zeros((len(corners), side*side*3), np.float32)
        for n, (a, b) in enumerate(corners):
            if 0 <= a <= w-s and 0 <= b <= h-s:
                p = img[b:b+s, a:a+s]
                if s != side:
                    p = cv.resize(p, (side, side), interpolation=cv.INTER_AREA if s > side else cv.INTER_LINEAR)
                out[n] = p.reshape(-1)
        return out

    def rough_scores(self, p):
        return unit_rows(p[:, self.rough]) @ self.R.T

    def cell(self, img, x, y):
        at = [(x+i, y+j) for j in (-1, 0, 1) for i in (-1, 0, 1)]
        p = self.patches(img, at)
        s = self.rough_scores(p).max(0)
        if s.max() < FLOOR-.10:
            return None
        top = np.argpartition(-s, 15)[:16]
        f = unit_rows(p[:, self.fine]) @ self.F[top].T
        r = f.max(0)
        order = np.argsort(-r)
        best, second = float(r[order[0]]), float(r[order[1]])
        if best < FLOOR:
            return None
        return self.keys[int(top[order[0]])] if best-second >= GAP else None, best, at[int(f[:, order[0]].argmax())]

    def shift(self, img, x, y, pitch, reach=8):
        """Common offset of one seat's icons, in steps of two and then exactly.
        The whole first row votes, so one lucky cell cannot tilt it."""
        s, base, (top, dx, dy) = self.size, None, (0., 0, 0)
        for moves in ([(i, j) for j in range(-reach, reach+1, 2) for i in range(-reach, reach+1, 2)],
                      [(i, j) for j in range(-1, 2) for i in range(-1, 2)]):
            if base is not None:
                moves = [(base[0]+i, base[1]+j) for i, j in moves]
            total, peak = np.zeros(len(moves)), np.zeros(len(moves))
            for n in range(4):
                a, b = round(x+pitch*n-s/2), round(y-s/2)
                v = self.rough_scores(self.patches(img, [(a+i, b+j) for i, j in moves])).max(1)
                total += np.maximum(0, v-.55)
                peak = np.maximum(peak, v)
            k = int(total.argmax())
            base = dx, dy = moves[k]
            top = float(peak[k])
        return top, dx, dy


@lru_cache(maxsize=1)
def digit_bank():
    d = data()
    if not d:
        return None
    tiles, labels = d["digits_tiles"].astype(np.float32), d["digits_labels"].astype(int)
    return unit_rows(tiles.reshape(len(tiles), -1)), labels, tiles.shape[1:]


def number(img, x, y, size, corner):
    """One digit in a corner of the icon at (x, y), or None. Cream strokes inside a dark rim."""
    bank = digit_bank()
    if bank is None:
        return None
    k = size/32
    a, b = dict(top=(17, -4), bottom=(17, 15), left=(-5, -4))[corner]
    a, b = x+round((a+1)*k), y+round(b*k)
    w, h = round(17*k), round(20*k)
    if a < 0 or b < 0 or a+w > img.shape[1] or b+h > img.shape[0]:
        return None
    p = img[b:b+h, a:a+w]
    if p.max() < 165 or p.mean(-1).min() > 95:
        return None
    g = p.astype(np.float32).mean(-1)
    if k != 1:
        g = cv.resize(g, (17, 20), interpolation=cv.INTER_AREA)
    tiles, labels, shape = bank
    v = np.lib.stride_tricks.sliding_window_view(g, shape)
    s = unit_rows(v.reshape(-1, shape[0]*shape[1])) @ tiles.T
    j = int(s.max(0).argmax())
    return int(labels[j]) if s[:, j].max() >= .74 and labels[j] >= 0 else None


_banks, _loading = {}, threading.Lock()


def bank_of(size):
    """One bank for each icon size, shared by all matches: unpacking takes a moment."""
    with _loading:
        if 0 not in _banks:
            _banks[0] = Bank(size)
        # Geometry changes only the size of the source patch. All PCA rows are shared.
        import copy
        view = copy.copy(_banks[0])
        view.size = size
        return view


def warm(size=32):
    """Load the signatures while the window opens, not at the first blow of a fight."""
    if not FILE.is_file():
        return
    def work():
        try:
            bank_of(size)
            digit_bank()
        except Exception:
            import traceback
            traceback.print_exc()
    threading.Thread(target=work, name="icon-signatures", daemon=True).start()


class FullIcons:
    def __init__(self, every=1.):
        self.every = every
        self.bank = None
        self.shifts, self.seen, self.last, self.turn, self.clear = {}, {}, -100., None, set()
        self.missed, self.now = {}, 0.

    @staticmethod
    def native(point, rect, shape):
        x, y, w, h = rect
        return (x+point[0]*w/852)*shape[1]/852, (y+point[1]*h/480)*shape[0]/480

    def seat(self, img, key, x, y, pitch):
        if self.bank is None:
            return []
        s, b = self.bank.size, self.bank
        for trial in ("known", "search"):
            if trial == "known":
                if key not in self.shifts:
                    continue
                dx, dy = self.shifts[key]
            else:
                if self.now-self.missed.get(key, -9.) < 3.:
                    return []       # a row that could not be found is not looked for again at once
                score, dx, dy = b.shift(img, x, y, pitch)
                if score < FLOOR-.06:
                    self.missed[key] = self.now
                    return []
                self.missed.pop(key, None)
            out, sure, sharp = [], 0, 0.
            for row in range(3):
                hit = 0
                for col in range(4):
                    z = b.cell(img, round(x+pitch*col-s/2)+dx, round(y-pitch*row-s/2)+dy)
                    if z is None:
                        continue
                    hit += 1
                    sure += z[0] is not None
                    sharp = max(sharp, z[1])
                    left, top = z[2]
                    many = number(img, left, top, s, "top") or number(img, left, top, s, "left")
                    out.append(dict(key=z[0], score=round(z[1], 3), stacks=many, turns=number(img, left, top, s, "bottom")))
                if not hit:
                    break
            if trial == "known" and (not sure or sharp < .84):
                continue        # the camera moved: find the row again
            if sure:
                self.shifts[key] = dx, dy
                break
        self.clear.update(v["key"] for v in out if v["key"] and v["score"] >= CLEAR)
        for v in out:
            if v["key"] not in self.clear:
                v["key"] = None
        return out

    def fit(self, img, rect):
        scale = img.shape[1]/852*rect[2]/852
        size = round(17.32*scale)
        if not data():
            return scale
        if self.bank is None or self.bank.size != size:
            self.bank = bank_of(size)
            self.shifts.clear()
        return scale

    def wears(self, img, rect, x, y, key):
        """Whether the bar whose left edge is at canvas (x, y) carries this icon. None: no icon could be read."""
        scale = self.fit(img, rect)
        if self.bank is None:
            return None
        b, size, pitch = self.bank, self.bank.size, PITCH*scale
        cx, cy = self.native((x+33+FIRST[0], y+FIRST[1]), rect, img.shape)
        want = b.F[b.keys.index(key)]
        around = [(i, j) for j in range(-8, 9) for i in range(-8, 9)]
        for col in range(4):        # this one icon first: cheap
            u, v = round(cx+pitch*col-size/2), round(cy-size/2)
            if float((unit_rows(b.patches(img, [(u+i, v+j) for i, j in around])[:, b.fine]) @ want).max()) >= FLOOR:
                return True
        return False if b.shift(img, cx, cy, pitch)[0] >= FLOOR-.02 else None

    def revival(self, img, key, x, y, scale):
        """Test the counter on a verified Phoenix only. Enforce full-bank competition.

        The native capture is BGR. Only this counter uses the RGB view of the
        same cells. Do not reverse the channels of health bars or other marks.
        """
        size = round(17.84*scale)
        pitch = PITCH*scale
        left, top = max(0,round(x-pitch)), max(0,round(y-3*pitch))
        right = min(img.shape[1], round(x+4*pitch))
        bottom = min(img.shape[0],round(y+pitch))
        if min(right-left,bottom-top)<size:
            return None
        reader = getattr(self, '_counter', None)
        if reader is None or reader.bank.size!=size:
            self._counter = reader = FullIcons()
            reader.bank = bank_of(size)
        reader.now = self.now
        local = cv.cvtColor(img[top:bottom,left:right],cv.COLOR_BGR2RGB)
        hits = reader.seat(local,key,x-left,y-top,pitch)
        found = [a for a in hits if a['key']=='buf567']
        if (len(found)==1 and type(found[0].get('stacks')) is int
                and 1<=found[0]['stacks']<=3):
            return found[0]

    def observe(self, img, rect, row):
        """Attach the newest reading of every visible seat. Never raises into the reader."""
        now = row["timestamp"]
        if img is None or img.shape[0] < 650 or not data():
            return
        if now < self.last or row.get("match_id") != getattr(self, "match", None):
            self._counter = None
            self.shifts.clear()
            self.seen.clear()
            self.clear.clear()
            self.missed.clear()
            self.turn = None
            self.last, self.match = -100., row.get("match_id")
        fresh = row.get("panel") and row.get("turn") != self.turn
        self.last = self.now = now
        if fresh:
            self.turn = row.get("turn")
            self.missed.clear()
        # Oldest readings first and a few seats a frame, so that no single frame stalls. All at once for a new turn.
        due = [s for s in row["slots"] if s.get("registered") and s.get("position") and not s.get("conflict")
               and s.get("life") != "dead" and (fresh or now-self.seen.get(s["slot"], (None, -100.))[1] >= self.every)]
        due.sort(key=lambda s: self.seen.get(s["slot"], (None, -100.))[1])
        if due:
            scale = self.fit(img, rect)
            for s in due if fresh else due[:AT_ONCE]:
                x, y = self.native((s["position"][0]+FIRST[0], s["position"][1]+FIRST[1]), rect, img.shape)
                hits = self.seat(img, s["slot"], x, y, PITCH*scale)
                if (s.get("unit") == "百羽凤凰火" and not (s.get("obscured") or s.get("foreign_bar")
                        or s.get("entombed") or s.get("merged"))
                        and not any(v.get("key") == "buf567" and v.get("stacks") for v in hits)):
                    counter = self.revival(img, s["slot"], x, y, scale)
                    if counter is not None:
                        hits = [v for v in hits if v.get("key") != "buf567"] + [counter]
                self.seen[s["slot"]] = s.get("unit"), now, hits
        for s in row["slots"]:
            unit, when, icons = self.seen.get(s["slot"], (None, -100., None))
            if icons is not None and now-when <= 3. and unit in (None, s.get("unit")) and s.get("life") != "dead":
                s["icons_full"] = icons
                s["icons_age"] = round(now-when, 2)
