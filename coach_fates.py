import cv2 as cv
import numpy as np
from coach_capsules import LAYOUTS, Formation, capsules
SEATS = tuple(f"{s}-{i}" for s in ("ally", "enemy") for i in range(1, 7))
COLUMN = dict(ally=32, enemy=17)    # a bar's left edge may stray this far from its column; it follows the model
MASTER = 44         # our commander stands alone in front, and a small one like 神乐 carries it well to the left
STAND, SEAL = 2, 3  # sightings needed: a bar of its own colour, a red one in our half
MERGE, FALL, TOLD = 1., 2.5, 1.   # seconds without any bar: beside 葛叶, in general, after a KO notice
CROWDED = 1.5       # the two central rows and the seat behind the acting portrait wait this much longer
SHADE_GRACE = .85   # stale violet readings must expire during cut-ins too
TOMB_GRACE = 1.5    # maximum age of the evidence, including time spent under a cut-in
VEIL = 4.           # seconds an effect may hide most of a side
CORNER = (690, 120, 765, 225)   # stairs behind our seat 6: bare unless a portrait stands in front
COVERED = 10.       # mean grey difference from the bare corner that means something stands there
BLIND = 90.         # seconds after which a corner that never clears is no longer believed
SHADE = .13         # share of violet pixels under the missing bar
BAR, WORK = 125, 1576/852   # a bar's length in pixels when one canvas unit is WORK pixels



def reds_below(frame):
    """Enemy-coloured bars in our half. The shared detector stops at row 224."""
    out = []
    for off in (84, 178):
        z = np.zeros((230, 852, 3), np.uint8)
        c = frame[off:off+230]
        z[:len(c)] = c
        for x, y, h, q in capsules(z, "enemy"):
            if not any(abs(x-a) < 18 and abs(y+off-b) < 6 for a, b, _, _ in out):
                out.append((x, y+off, h, q))
    return out



def golds_low(frame):
    """Our bars beneath row 398: the commander in the wide view."""
    z = np.zeros((410, 852, 3), np.uint8)
    c = frame[60:470]
    z[:len(c)] = c
    return [(x, y+60, h, q) for x, y, h, q in capsules(z, "ally") if y+60 > 398]



def corner(frame):
    x, y, a, b = CORNER
    return cv.resize(cv.cvtColor(frame[y:b, x:a], cv.COLOR_BGR2GRAY), (15, 21), interpolation=cv.INTER_AREA).astype(np.float32)



def violet(frame, x, y):
    c = frame[max(0, y+10):y+64, max(0, x+4):x+58]
    if c.size < 900:
        return None
    h, s, v = cv.split(cv.cvtColor(c, cv.COLOR_BGR2HSV))
    return round(float(((h >= 120) & (h <= 155) & (s > 30) & (v > 60)).mean()), 3)



def working(native, rect):
    """The game's own picture at the size these measurements were taken from, or None if the window is too small."""
    if native is None or rect is None:
        return None
    H, W = native.shape[:2]
    x0, y0, w, h = rect
    img = native[round(y0*H/480):round((y0+h)*H/480), round(x0*W/852):round((x0+w)*W/852)]
    if img.shape[1] < 1.2*852:
        return None
    if abs(img.shape[1]/852-WORK) > .02:
        img = cv.resize(img, (round(852*WORK), round(480*WORK)), interpolation=cv.INTER_AREA)
    return img



def paints(z):
    """Masks of what a health bar is painted with: dark groove, scorched edge, red and gold filling, white tip."""
    B, G, R = cv.split(z)
    diff = cv.merge((cv.subtract(R, G), cv.subtract(G, B), cv.subtract(R, B)))    # negative differences read 0
    tone = cv.merge((R, G, B))
    def shade(lo, hi, dlo, dhi=(255, 255, 255)):
        return cv.bitwise_and(cv.inRange(tone, lo, hi), cv.inRange(diff, dlo, dhi))
    return (shade((39, 25, 11), (83, 59, 47), (9, 0, 20), (255, 255, 49)),
            shade((80, 0, 0), (189, 109, 59), (29, 9, 0)),
            shade((119, 0, 0), (255, 99, 99), (61, 0, 0), (255, 23, 255)),
            shade((166, 101, 0), (255, 255, 134), (15, 39, 0)),
            shade((186, 121, 86), (255, 255, 255), (5, 0, 19)))



def remnant(img, x, y):
    """Filled share of a wounded bar at a place where one stood, even if icons cover part of it. None: not there.

    The scorched stretch between the white tip and the groove is found on nothing else."""
    if img is None:
        return None
    left, mid = round(x*img.shape[1]/852), round(y*img.shape[0]/480)
    if left < 12 or mid < 12:
        return None
    best = None
    z = img[mid-7:mid+8, left-10:left+BAR+20]
    if z.shape[0] < 15 or z.shape[1] < BAR+30:
        return None
    soft = cv.blur(z, (3, 1))
    groove, burnt, *_ = paints(soft)
    # lost maximum health is drawn as a grey stretch at the far end
    R, G, B = (soft[..., i].astype(np.int16) for i in (2, 1, 0))
    groove = groove | ((abs(R-G) < 14) & (abs(G-B) < 28) & (R > 78) & (R < 138)).astype(np.uint8)*255
    for r in range(3, 12):
        g = groove[r-1:r+2].min(0) > 0
        b = np.convolve(burnt[r-1:r+2].min(0) > 0, np.ones(6), "valid") >= 5
        for n in np.flatnonzero(b):
            rest = g[n+24:min(n+84, BAR+6+4)]
            if len(rest) < 12 or rest.mean() < .85 or n < 5:
                continue
            edge = z[r-1:r+2].mean(0)
            before, after = edge[max(0, n-5):n].max(0), edge[n+2:n+8].mean(0)     # blue, green, red
            if (before.min() < 105 or before[2] < 175 or not 100 < after[2] < 178 or after[1] > 78 or after[0] > 45
                    or np.abs(np.diff(edge[n+26:n+26+len(rest)-2], axis=0)).max(1).mean() > 7):
                continue
            score = rest.mean()
            if best is None or score > best[0]:
                best = score, max(.01, min(1., (n-10)/BAR))
            break
    return float(best[1]) if best else outlined(soft.astype(np.int16))



def outlined(z):
    """The same for a bar of any filling: every column is flat inside, framed above and below, and starts in colour."""
    for r in range(5, 10):
        inside = z[r-1:r+2]
        for left in (10, 13, 16, 19, 22, 25, 7):     # the canvas reader places a bar a little to the left
            cols = slice(left+5, left+BAR-6)
            if left+BAR > z.shape[1]:
                continue
            flat = (inside[:, cols].max(0)-inside[:, cols].min(0)).max(1) < 22
            if flat.mean() < .7:
                continue
            core = inside[:, cols].mean(0)
            above = np.abs(z[max(0, r-6):r-3, cols]-core).max(2).max(0) > 20
            below = np.abs(z[r+3:r+6, cols]-core).max(2).max(0) > 20
            if above.mean() < .85 or below.mean() < .85:
                continue
            b, g, red_ = inside[:, left+5:left+14].reshape(-1, 3).mean(0)
            if not (red_ > 118 and g < 95 and red_-g > 65 or red_ > 160 and b < 80 and red_-b > 110 and g > 90):
                continue
            row = inside[:, left+3:left+BAR-3].mean(0)
            lit = (row[:, 2] > 150) & ((row[:, 2]-row[:, 0] > 60) | (row[:, 0] > 110))
            lit[:16] = True         # the rounded end and its rim
            end = int(np.argmin(lit)) if not lit.all() else BAR-6
            return max(.01, min(1., (end+3)/BAR))
    return None



def native_bars(native, rect):
    """Every health bar, found at the window's own size as one flat capsule: colour, white tip, dark groove.

    Returns canvas x, y, filled share and tint: red, gold or pale (only the white tip is left)."""
    img = working(native, rect)
    if img is None:
        return []
    sx, sy = 852/img.shape[1], 480/img.shape[0]
    top, side = round(60/sy), round(66/sx)
    z = img[top:round(446/sy), side:round(780/sx)]
    groove, burnt, red, gold, tip = paints(cv.blur(z, (5, 1)))
    body = cv.bitwise_or(cv.bitwise_or(cv.bitwise_or(groove, burnt), cv.bitwise_or(red, gold)), tip)
    body = cv.morphologyEx(cv.morphologyEx(body, cv.MORPH_CLOSE, np.ones((1, 9), np.uint8)), cv.MORPH_OPEN, np.ones((5, 104), np.uint8))
    n, marks, stats, _ = cv.connectedComponentsWithStats(body, connectivity=4)
    out = []
    for i in range(1, n):
        x, y, wide, tall, _ = stats[i]
        if not 5 <= tall <= 14 or not 104 <= wide <= BAR+26:
            continue
        # the capsule's own rows: the darkest rim lies just outside them
        rows = marks[y:y+tall, x+wide//2] == i
        mid = y+(int(np.flatnonzero(rows).mean()) if rows.any() else tall//2)
        if mid < 8 or mid+8 >= z.shape[0]:
            continue
        g = groove[mid-1:mid+2, x:x+wide].mean(0) > 127
        dark = np.flatnonzero(g)
        full = len(dark) < 8
        right = x+wide if full else x+int(dark[-1])+1
        left = max(0, right-BAR)
        if full and wide > BAR+10:
            continue
        # colour of the first stretch, away from the rounded end
        line = z[mid-1:mid+2, left+3:left+3+(BAR if full else max(4, x+int(dark[0])-left))].mean(0)
        blue, green, red_ = line[:14].mean(0)
        length = BAR if full else max(1, x+int(dark[0])-left-22)
        if full or length > 18:
            tint = "red" if red_-green > 60 and green-blue < 26 else "gold" if green-blue > 36 and red_-green < 110 else None
        else:
            tint = "red" if red_-green > 45 and green-blue < 26 else "gold" if green-blue > 48 else "pale"
        if tint is None or max(red_, green) < 105 or tint != "red" and len(dark) < .45*BAR:
            continue        # golden scenery can look like a full bar of ours; the canvas reader vouches for those
        # a bar has a rim: the picture just above and below it is not the same flat colour
        inside = z[mid, left+6:right-6].astype(int)
        if min(np.abs(z[mid+d, left+6:right-6].astype(int)-inside).sum(1).mean() for d in (-8, 8)) < 22:
            continue
        out.append(((left+side)*sx, (mid+top)*sy, max(.01, min(1., float(length)/BAR)), tint))
    return out



class Lanes:
    """Bars -> seats, by column. Only the two central rows need their height."""
    def __init__(self):
        self.pair = {}      # (layout, side) -> heights of the front and the rear central bar, last seen together
        self.home = {}      # (layout, seat) -> where its own bar was last seen

    def assign(self, layout, gold, red, pale=(), stone=None):
        """seat -> own bar, seat -> tomb, seat -> enemy creature in a friend's place, and the seats that stay unclear.
        stone(seat, bar) says whether a bar in our half wears the tomb's emblem."""
        own, sealed, taken, unsure = {}, {}, {}, set()
        border = max(y for _, y in LAYOUTS[layout]["enemy"])+29
        def at_home(k, p, far):
            home = self.home.get((layout, k))
            return home is not None and abs(home[1]-p[1]) <= far
        columns, side = LAYOUTS[layout]["enemy"], COLUMN["enemy"]
        # The central friend's row and our commander's. In between, whoever was seen nearer keeps the bar.
        third, master = LAYOUTS[layout]["ally"][2][1], LAYOUTS[layout]["ally"][3][1]
        homes = [self.home.get((layout, f"ally-{i}"), (0, y))[1] for i, y in ((3, third+15), (4, master+(50 if layout == 0 else 0)))]
        def is_master(p): return abs(p[1]-homes[1]) < abs(p[1]-homes[0])
        # bars seen only at full size (quality 100) may be scenery: they need a place where one stood before
        red = [p for p in red if p[1] > border or p[3] != 100 or any(
            abs(p[0]-columns[i-1][0]) <= side and at_home(f"enemy-{i}", p, 14) for i in range(1, 7))]
        theirs = [p for p in red if p[1] <= border]+[p for p in pale if p[1] <= border and any(
            abs(p[0]-columns[i-1][0]) <= side and at_home(f"enemy-{i}", p, 14) for i in range(1, 7))]
        gold = list(gold)
        for p, colour in [(p, "red") for p in red if p[1] > border]+[(p, "pale") for p in pale if p[1] > border]:
            near = [i for i in range(1, 7) if abs(p[0]-LAYOUTS[layout]["ally"][i-1][0]) <= (MASTER if i == 4 else COLUMN["ally"])
                    and (i != 4 or is_master(p)) and (i != 3 or not is_master(p))]
            if not near:
                continue
            k = f"ally-{near[0]}"
            mark = stone(k, p) if stone else None
            if mark:
                sealed[k] = p
            elif colour == "pale":
                if mark is False or at_home(k, p, 22) or (p[2]<=.06 and
                        abs(p[1]-LAYOUTS[layout]['ally'][near[0]-1][1])<=60):
                    gold.append(p)      # so little is left that the tint cannot be trusted
            elif mark is False:
                taken[k] = p        # an enemy creature on a fallen friend's place
            else:
                unsure.add(k)
        for side, points in (("ally", gold), ("enemy", theirs)):
            columns = LAYOUTS[layout][side]
            for i in (1, 2, 5, 6):
                near = [p for p in points if abs(p[0]-columns[i-1][0]) <= COLUMN[side]]
                if near:
                    k = f"{side}-{i}"
                    home = self.home.get((layout, k))
                    own[k] = max(near, key=lambda p: p[3]-(min(80, abs(p[1]-home[1])) if home else 0))
            front, rear = f"{side}-3", f"{side}-4"
            if side == "ally":
                # Two separate rows: the friend in the centre, our commander far below him.
                centre = sorted((p for p in points if abs(p[0]-columns[2][0]) <= MASTER), key=lambda p: p[1])
                if len(centre) >= 2 and centre[-1][1]-centre[0][1] >= 40:
                    rows = {front: [p for p in centre if centre[-1][1]-p[1] >= 40], rear: [p for p in centre if centre[-1][1]-p[1] < 40]}
                else:
                    rows = {front: [p for p in centre if not is_master(p)], rear: [p for p in centre if is_master(p)]}
                for k, reach in ((front, COLUMN[side]), (rear, MASTER)):
                    near = [p for p in rows[k] if abs(p[0]-columns[2][0]) <= reach]
                    if near:
                        home = self.home.get((layout, k))
                        own[k] = max(near, key=lambda p: p[3]-(min(80, abs(p[1]-home[1])+abs(p[0]-home[0])) if home else abs(p[0]-columns[2][0])))
                continue
            middle = sorted((p for p in points if abs(p[0]-columns[2][0]) <= COLUMN[side]), key=lambda p: p[1])
            key = layout, side
            if len(middle) >= 2 and middle[-1][1]-middle[0][1] >= 6:
                own[front], own[rear] = middle[-1], middle[0]       # their commander stands behind
                self.pair[key] = middle[-1][1], middle[0][1]
            elif middle and key in self.pair:
                f, r = self.pair[key]
                a, b = abs(middle[0][1]-f), abs(middle[0][1]-r)
                if abs(a-b) < 3:
                    unsure |= {front, rear}
                else:
                    own[front if a < b else rear] = middle[0]
            elif middle:
                unsure |= {front, rear}
        for k, p in own.items():
            self.home[layout, k] = p[0], p[1]
        return own, sealed, taken, unsure



class Fates:
    def __init__(self):
        self.formation = Formation()
        self.reset(None)

    def reset(self, mid):
        self.mid = mid
        self.lanes = Lanes()
        self.track = {}
        self.veil = {}
        self.last = None
        self.menu_until = -1.
        self.bare = {}          # layout -> how the corner has looked while our seat 6 showed its bar
        self.blind = None
        self.thunder = True     # look for red bars in our half until the enemy five are known not to include 须佐之男

    # ---- picture -> evidence
    def look(self, frame, native=None, rect=None):
        _, ready = self.formation.observe(frame)
        f = self.formation
        if not ready or f.layout is None or f.tinted:
            return None
        found = native_bars(native, rect)
        red = [tuple(p) for p in f.points["enemy"]]
        red += [p for p in (reds_below(frame) if self.thunder else ()) if not any(abs(p[0]-a[0]) < 18 and abs(p[1]-a[1]) < 6 for a in red)]
        gold = [tuple(p) for p in f.points["ally"]]
        gold += [p for p in golds_low(frame) if not any(abs(p[0]-a[0]) < 18 and abs(p[1]-a[1]) < 6 for a in gold)]
        pale = []
        for x, y, hp, tint in found:
            if not any(abs(x-a[0]) < 18 and abs(y-a[1]) < 7 for a in (*gold, *red)):
                (gold if tint == "gold" else red if tint == "red" else pale).append((round(x), round(y), hp, 100))
        full = working(native, rect)
        return dict(layout=f.layout, gold=gold, red=red, pale=pale, corner=corner(frame), shade=lambda x, y: violet(frame, x, y),
                    remnant=lambda x, y: remnant(full, x, y))

    # ---- evidence over time -> fate
    def step(self, t, seen, row):
        """row: slots, picks, panel, auto, detail, motion, told (seats named by a KO notice)."""
        if self.last is not None and t < self.last:
            self.reset(self.mid)
        dt = 0. if self.last is None else t-self.last
        self.last = t
        if (row.get("panel") or row.get("side") == "ally") and not row.get("auto"):
            self.menu_until = t+3.
        # Animation, menus and ambiguous bars can suspend the calm-frame clock.
        # An old tomb must not remain selectable throughout that blind interval.
        for q in self.track.values():
            if q["fate"] == "sealed" and t-q.get("stone_at", t) >= TOMB_GRACE:
                q.update(fate="obscured", tomb=None, told=False, seals=0, gap=0.)
            elif q['fate'] == 'merged' and t-q.get('last_shade', -10.) > SHADE_GRACE:
                q.update(fate='obscured', told=False)
        if seen is None or row.get("detail"):
            return
        emblem = row.get("emblem")
        names = {s["slot"]: s.get("unit") for s in row["slots"]}
        enemy = [n for k, n in names.items() if k.startswith("enemy-") and not k.endswith("-4")]
        self.thunder = len(enemy) < 5 or None in enemy or "须佐之男" in enemy
        thunder = "须佐之男" in {n for k, n in names.items() if k.startswith("enemy-")}
        def stone(seat, p):
            known = emblem(seat, p) if emblem and thunder else None if thunder else False
            q = self.track.get(seat, {})
            q["bare"] = q.get("bare", 0)+1 if known is None else 0
            if known is not None:
                if known:
                    q["stone_xy"] = p[:2]
                    q["stone_at"] = t
                return known
            # Never attach an old emblem to the newly freed unit's bar.
            last = q.get("stone_xy")
            if (q.get("fate")=="sealed" and last and q["bare"]<=8
                    and abs(last[0]-p[0])<=9 and abs(last[1]-p[1])<=6):
                return True
            return None
        own, sealed, taken, unsure = self.lanes.assign(seen["layout"], seen["gold"], seen["red"], seen.get("pale", ()), stone)
        behind = self.hidden(t, seen, own.get("ally-6"))
        dt = dt if 0 < dt <= 1.25 else 0.
        calm = len(own)+len(sealed)+len(taken) >= 2 and row.get("motion") != "camera_pan"
        fox = {k.split("-")[0]: k for k, n in names.items() if n == "葛叶"
               and (k in own or self.track.get(k, {}).get("fate") == "alive")}
        for k in SEATS:
            if not names.get(k) and not k.endswith("-4"):
                continue
            q = self.track.setdefault(k, dict(fate=None, hits=0, seals=0, gap=0., told=False, bar=None, tomb=None))
            q["bar"], q["tomb"] = own.get(k), sealed.get(k)
            if k in own:
                q["hits"] += 1
                q.update(seals=0, gap=0., foes=0, violet=0, present=t, bare=0)
                # A returning bar rules out the shade before it settles the unit's identity.
                if q['fate'] == 'merged':
                    q.update(fate='obscured', told=False)
                if q["hits"] >= STAND:
                    if q["fate"] not in (None, "alive"):
                        q["back"] = t
                    q.update(fate="alive", told=False)
                continue
            q["hits"] = 0
            if k in row.get("told", ()):
                q["told"] = True
            if behind and k == "ally-6" and k not in sealed and k not in taken:
                # Red ornaments of the portrait look like an enemy bar on his place: nothing seen there counts.
                q.update(seals=0, foes=0, gap=0.)
                continue
            if k in sealed:
                q["seals"] += 1
                q.update(gap=0., foes=0, violet=0)
                if q["seals"] >= SEAL:
                    q.update(fate="sealed", told=False)
                continue
            q["seals"] = 0
            q["foes"] = q.get("foes", 0)+1 if k in taken else 0
            if q["foes"] >= SEAL:
                # A confirmed opposing bar in a friendly lane, without a
                # tomb emblem, is not a reading of that unit's remaining hp.
                q.update(fate="foreign", tomb=None)
                continue
            if q["fate"] == "foreign":
                continue
            # an effect that hides most of a side says nothing about one member of it
            side = k.split("-")[0]
            mates = [m for m, w in self.track.items() if m != k and m.startswith(side) and w["fate"] == "alive"]
            if sum(m in own for m in mates) < len(mates)/2 and calm:
                if t-self.veil.setdefault(side, t) < VEIL:
                    continue        # but a side that stays empty this long was wiped out
            else:
                self.veil.pop(side, None)
            shaded = fox.get(k.split("-")[0]) not in (None, k) and not k.endswith("-4")     # may be merged already
            if behind and k in ("ally-5", "enemy-1"):
                q["gap"] -= .6*dt       # a portrait hides seat 6 and may reach these two
            if not calm or k in unsure or q["fate"] is None and not shaded:
                if k == "ally-6":
                    q["gap"] = 0.
                continue
            at = self.lanes.home.get((seen["layout"], k))
            if q["fate"] == "alive" and at and seen.get("remnant"):
                left = seen["remnant"](*at)
                if left is not None:
                    q.update(gap=0., present=t)
                    q["bar"] = at[0], at[1], left, 90
                    continue
            q["gap"] += dt
            wait = CROWDED if k[-1] in "34" or k == "ally-6" and not self.bare.get(seen["layout"]) else 0.
            if names.get(k) == "百羽凤凰火":
                wait += 2.      # his embers take a moment to appear
            den = fox.get(k.split("-")[0])
            if q['fate'] == 'sealed':
                # When the tomb disappears its prisoner can be back with
                # almost no health. Never turn that delay into a knockout.
                if q['gap'] >= TOMB_GRACE:
                    q.update(fate='obscured', told=False)
                continue
            if den and k != den and not k.endswith("-4") and q["fate"] != "dead":
                present = den in own or t-self.track.get(den, {}).get('present', -10.) <= 1.
                q["shade"] = shade = seen["shade"](*(at or LAYOUTS[seen["layout"]][side][int(k[-1])-1]))
                strong = present and shade is not None and shade >= SHADE
                q["violet"] = q.get("violet", 0)+1 if strong else 0
                if q["violet"] >= 3 and q["gap"] >= MERGE:
                    q.update(fate="merged", told=False, gap=MERGE, last_shade=t)
                    continue
                if q['fate'] == 'merged' and present:
                    continue
                if q['gap'] >= MERGE:
                    q.update(fate='obscured', told=False)
                continue
            if q["fate"] in ("merged", "obscured"):
                q.update(fate="obscured", told=False)
                continue
            if q["fate"] not in (None, "dead") and q["gap"] >= (TOLD if q["told"] else FALL+wait):
                q["fate"] = "dead"

    def hidden(self, t, seen, bar):
        """Whether a portrait stands before our seat 6: the acting friend's, a cut-in, 源赖光's 鬼兵部."""
        now, bare = seen.get("corner"), self.bare.get(seen["layout"], [])
        if now is None:
            return t <= self.menu_until
        far = min((float(np.abs(now-v).mean()) for v in bare), default=99.)
        if bar and bar[3] != 90 and t > self.menu_until:
            # An uncovered bar vouches for the corner as it looks right now, in whatever arena.
            if far > 3.:
                self.bare[seen["layout"]] = [*bare[-23:], now]
            self.blind = None
            return False
        if not bare:
            return t <= self.menu_until
        if far < COVERED:
            self.blind = None
            return False
        self.blind = t if self.blind is None else self.blind
        return t-self.blind < BLIND or t <= self.menu_until

    def fates(self):
        return {k: q["fate"] for k, q in self.track.items() if q["fate"]}

    # ---- fate -> the row the coach reads
    def apply(self, row, friendly=None, *, special_only=False):
        for s in row["slots"]:
            k, q = s["slot"], self.track.get(s["slot"])
            if not q or not q["fate"]:
                continue
            if special_only and q["fate"] not in ("foreign","obscured","merged","sealed"):
                continue
            s.pop("entombed", None)
            s.pop("tomb_hp", None)
            s.pop("merged", None)
            s.pop("foreign_bar", None)
            if s.pop("obscured", None):
                s.pop("unavailable", None)
            if q["fate"] in ("foreign", "obscured"):
                s.update(foreign_bar=q["fate"]=="foreign", obscured=True, unavailable=True,
                         registered=False, life=None, life_proof=None, hp=None, shield=None)
                continue
            fallen = q["fate"] in ("dead", "sealed")
            if fallen:
                s.update(life="dead", life_proof="lane", hp=None, shield=None, registered=False)
                if q["fate"] == "sealed":
                    s["entombed"] = True
                    if q["tomb"]:
                        s["tomb_hp"] = round(q["tomb"][2], 3)
            else:
                s.update(life="alive", life_proof="lane")
                if q["fate"] == "merged":
                    s.update(merged=True, hp=None, shield=None, registered=False)
                elif q["bar"] and not s.get("conflict") and not s.get("registered"):
                    x, y, hp, _ = q["bar"]
                    s.update(registered=True, position=[x+33, y], hp=round(hp, 3), shield=None)
            if friendly is not None:
                item = friendly.state.get(k)
                if item is not None and bool(item.get("dead")) != fallen:
                    item.update(dead=fallen, gap=0., hits=0)
                    item.pop("rail_dispute", None)
                if not fallen:
                    friendly.announced.pop(k, None)

    def observe(self, frame, row, friendly=None, native=None, rect=None, emblem=None):
        if row.get("match_id") != self.mid:
            self.reset(row.get("match_id"))
        if row.get("scene") != "battle":
            return
        told = set(row.get("ko_badges") or ())
        if row.get("ko_pair"):
            told.add(row["ko_pair"][1])
        self.step(row["timestamp"], self.look(frame, native, rect),
                  dict(slots=row["slots"], panel=row.get("panel"), side=row.get("side"), auto=row.get("auto"), detail=row.get("detail"),
                       motion=(row.get("scene_motion") or {}).get("kind"), told=told, emblem=emblem))
        self.apply(row, friendly)
