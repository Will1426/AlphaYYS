"""Bound the work done between two live observations. Caches last for one process in RAM."""
from collections import OrderedDict
import cv2 as cv
import numpy as np

from cast_lifecycle import HudReader
from draft_nameplates import Nameplates
from draft_plate_geometry import Plate, locate
from replay_vision import cjk
from duel_book import HEROES


def similarity(a, b):
    if b is None or a.shape != b.shape:
        return -1.
    return float(cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED)[0, 0])


class Pair(Plate):
    def crops(self, image):
        return super().crops(image)[:2]


class Alternate(Plate):
    def crops(self, image):
        return super().crops(image)[2:4]


class Plaques(Nameplates):
    """The plaques are static between hovers. Match the inscription, not the surrounding animation."""
    def __init__(self, rec):
        super().__init__(rec, HEROES)
        self.patches = {}
        self.native = None

    def confirmed_face(self, tracker, frame, side, ordinal, candidate):
        """A revealed top portrait can corroborate a plaque, never originate a pick."""
        from draft_card_rows import card_row
        group = card_row(frame)
        if not group or not 1 <= ordinal <= group['count'] or candidate not in HEROES:
            return False
        x,y,w,h = group[side][ordinal-1]
        # Keep the global competition and the original icon-index thresholds.
        # A mismatched skin or a pose absent from the bank yields no vote.
        hits = []
        for scale in (.78, .83, .87):
            edge = round(w*scale)
            a,b = x+(w-edge)//2, y+(h-edge)//2-1
            hit = tracker.icons.read(frame[b:b+edge,a:a+edge])
            if hit:
                hits.append(hit['unit'])
        return bool(hits and set(hits) == {candidate})

    def _short(self, frame, plate):
        """Use a highly distinctive surviving glyph on an otherwise unreadable two-cell label."""
        if plate.count != 2 or not hasattr(self.rec,'session') or not hasattr(self.rec,'postprocess_op'):
            return None
        native = self.native
        x,y,r,b = plate.box
        if native is not None and abs(native.shape[1]/native.shape[0]-16/9) <= .02:
            sy,sx = (native.shape[i]/frame.shape[i] for i in (0,1))
            x,y,r,b = round(sx*x),round(sy*y),round(sx*r),round(sy*b)
            frame = native
        w,h = r-x,b-y
        if not 3.2 < h/w < 6.5:
            return None
        inset = max(2,round(w*.16))
        top,bot = y+round(.25*h), y+round(.77*h)
        ink = cv.cvtColor(frame[top:bot,x+inset:r-inset],cv.COLOR_BGR2GRAY)
        dark,paper = np.percentile(ink,(5,85))
        if paper-dark < 25:
            return None
        occupied = np.flatnonzero((ink < (paper+dark)*.5).mean(axis=1)>.13)
        if len(occupied)<8 or occupied[0]<2 or occupied[-1]>len(ink)-3:
            return None
        span = occupied[-1]-occupied[0]+1
        if not 1.05 < span/w < 1.65:
            return None
        mid = top+(occupied[-1]+occupied[0]+1)/2
        tiles = []
        for pitch,dx in ((w*.69,0),(h*.152,0),(w*.69,-.055),(h*.167,.04)):
            off = round(dx*w)
            z = Plate(plate.side,(x+off,y,r+off,b),plate.score,pitch,mid-pitch,2).crops(frame)[0]
            tiles.extend((z,cv.copyMakeBorder(z,4,4,8,8,cv.BORDER_REPLICATE)))
        shape = self.rec.rec_image_shape
        try:
            self.rec.rec_image_shape = [3,48,128]
            batch = np.stack([self.rec.resize_norm_img(im,128/48) for im in tiles])
            prob = self.rec.session(batch)[0]
        finally:
            self.rec.rec_image_shape = shape
        return self._fragment(prob, self.rec.postprocess_op.dict)

    def _fragment(self, prob, vocabulary):
        # Names outside the supplied catalog cannot become candidates. A glyph
        # shared by two names of this length is not sufficient evidence.
        keys = [n for n in self.known if len(n)==2]
        matches = []
        pitch = prob.shape[1]*48/128
        for j in range(2):
            first = round((j+.12)*pitch)
            last = min(prob.shape[1],round((j+.92)*pitch)+1)
            for ch in {k[j] for k in keys}:
                if ch not in vocabulary:
                    continue
                votes = prob[:,first:last,vocabulary[ch]].max(axis=1)
                if np.count_nonzero(votes >= .92) < 2 or float(votes.max()) < .97:
                    continue
                choices = [n for n in keys if ch in n]
                if len(choices) == 1:
                    matches.append((self.known[choices[0]],float(votes.max())))
        if not matches or len({n for n,_ in matches}) != 1:
            return None
        return dict(name=matches[0][0], score=round(max(q for _,q in matches),3), reads=1,
                    method='localized_vertical_ocr',decoder='unique_fragment')

    def _bounded_read(self, frame, plate):
        initial = getattr(self.rec, 'rec_image_shape', None)
        if not initial:
            return self._read(frame, plate)
        # Horizontal glyph cells use their entire width. Unused trailing
        # padding is particularly expensive for one- or two-character names.
        try:
            width = min(initial[2], max(128, initial[1]*plate.count+16))
            self.rec.rec_image_shape = [*initial[:2], width]
            return self._read(frame, plate)
        finally:
            self.rec.rec_image_shape = initial

    def read_frame(self, frame):
        if self.last_frame is frame:
            return self.last
        self.last_frame = frame
        self.last = {}
        self.present.clear()
        h, w = frame.shape[:2]
        for side, plates in locate(frame).items():
            candidates = []
            for p in plates:
                x, y, r, b = p.box
                if .018 < (r-x)/w < .04 and .122 < (b-y)/h < .39 and 2.65 < (b-y)/(r-x) < 8:
                    candidates.append(p)
            if not candidates:
                continue
            p = max(candidates, key=lambda p: (p.box[3]-p.box[1]) * p.score)
            x, y, r, b = p.box
            crop = cv.cvtColor(frame[y:b, x+2:r-2], cv.COLOR_BGR2GRAY)
            glyphs = cv.resize(crop, (22, 111))
            old, hit, misses = self.patches.get(side, (None, None, 0))
            same = similarity(glyphs, old) > .969
            fragment = hit and hit.get('decoder') == 'unique_fragment'
            if not same or not hit or fragment:
                if not same or fragment:
                    misses = 0
                # Try a narrow batch first, then vary sampling for faint glyphs.
                if misses > 2:
                    continue
                plate = (Alternate if misses == 1 else Pair)(**vars(p))
                if misses:
                    patch = frame[y:b, x:r]
                    self.cache.pop((cv.resize(patch, (12, 48), interpolation=cv.INTER_AREA)//8).tobytes(), None)
                hit = self._bounded_read(frame, plate)
                if not hit and p.count == 2 and (same or side == 'right'):
                    hit = self._short(frame, plate)
                self.patches[side] = glyphs, hit, misses+1
            if hit and hit.get('name') in HEROES:
                self.last[side] = dict(hit, plate_box=list(p.box))
                self.present.add(side)
        return self.last


class HudCache:
    """Collapse near-identical text tiles. A changed digit invalidates a counter independently."""
    def __init__(self, read):
        self.read = read
        self.tiles = OrderedDict()
        self.sequence = 0

    def __call__(self, images):
        answers, seen, need = [], [], []
        for i, image in enumerate(images):
            thumb = cv.resize(cv.cvtColor(image, cv.COLOR_BGR2GRAY), (32, 20), interpolation=cv.INTER_AREA)
            key = image.shape[:2]
            match = None
            for j, (shape, ref, value) in reversed(self.tiles.items()):
                if shape == key and cv.norm(thumb, ref, cv.NORM_INF) <= 12 and similarity(thumb, ref) >= .993:
                    match = j
                    break
            if match is not None:
                self.tiles.move_to_end(match)
                answers.append(self.tiles[match][2])
            else:
                answers.append(('', 0.))
                need.append(image)
                seen.append((i, key, thumb))
        if need:
            values, _ = self.read(need)
            for (idx, shape, thumb), v in zip(seen, values):
                answers[idx] = v
                self.sequence += 1
                self.tiles[self.sequence] = shape, thumb, v
            while len(self.tiles) > 100:
                self.tiles.popitem(last=False)
        return answers, 0.


class LiveHud(HudReader):
    """No full row of five auto-play labels when the player isn't choosing a spell."""
    def __init__(self, rec):
        super().__init__(HudCache(rec))
        self.was_menu = False
        self.toggle = None
        self.prompt = None

    def sample(self, n, image, seats, coarse, event=None):
        super().sample(n, image, seats, coarse, event)
        row = self.frames[n]
        menu = row.get('panel') is True
        todo = []
        for r, k, patch in self.pending:
            if k == 'timer' and not menu:
                continue
            if k.startswith('card'):
                continue
            if k == 'possession' and not menu:
                continue
            if k == 'toggle' and not menu and not self.was_menu and self.toggle:
                row['toggle'] = self.toggle
                continue
            todo.append((r, k, patch))
        if menu and not self.was_menu and not coarse:
            todo.append((row, 'toggle', cv.resize(image[419:454, 14:76], (124, 70), interpolation=cv.INTER_CUBIC)))
            todo.append((row, 'possession', cv.resize(image[366:423, 640:844], (408, 114), interpolation=cv.INTER_CUBIC)))
        if self.was_menu and menu and not coarse and self.prompt:
            row['controlled_enemy'] = True
        self.was_menu = menu
        self.pending = todo

    def flush(self):
        super().flush()
        if self.frames:
            row = next(reversed(self.frames.values()))
            if 'toggle' in row:
                self.toggle = row['toggle']
            if row.get('toggle') == '自动':
                row['auto_cards'] = [True]
            self.prompt = row.get('controlled_enemy')


class SparseCaptions:
    """Sample costly transient banners separately from health and button state."""
    def __init__(self, reads, hz):
        self.reads = reads
        self.period = max(1, round(.65 * hz))
        self.last = -1000

    def __call__(self, frame_no, image, seats, opening, fps, *, banner_limit=None):
        self.reads.banner_text = []
        if 0 <= frame_no - self.last < self.period:
            return
        self.last = frame_no
        self.reads.full_sample(frame_no, image, seats, opening, fps, banner_limit=banner_limit)
        self.reads.pending = self.reads.pending[:2]


class ShortText:
    """Use dynamic width for HUD digits. Leave the nameplate recognizer unchanged."""
    def __init__(self, vision):
        self.vision = vision

    def __call__(self, images):
        engine = getattr(self.vision.ocr, 'engine', None)
        rec = getattr(engine, 'text_rec', None)
        initial = getattr(rec, 'rec_image_shape', None)
        if not initial or not images:
            return self.vision.rec(images)
        if self.vision.ocr.backend != 'CPU':
            # DirectML reuses the exact tensor shape primed by verify_digits.
            # Keep the original padding for wider captions and the CPU decoder.
            if any(im.shape[1]*initial[1] > im.shape[0]*initial[2] for im in images):
                return self.vision.rec(images)
            result = []
            elapsed = 0.
            for offset in range(0, len(images), 3):
                group = list(images[offset:offset+3])
                padded = group + [group[-1]]*(3-len(group))
                values, seconds = self.vision.rec(padded)
                result.extend(values[:len(group)])
                elapsed += seconds
            return result, elapsed
        # The model scales the batch up for wider labels. After recognition
        # restore the default padding for the independent roster decoder.
        try:
            rec.rec_image_shape = [*initial[:2], 96]
            return self.vision.rec(images)
        finally:
            rec.rec_image_shape = initial


def streamline(vision):
    vision.draft.names = Plaques(vision.roster_rec)
    vision.draft.known = {cjk(name):name for name in HEROES}
    vision.hud = LiveHud(ShortText(vision))
    if vision.reads:
        vision.reads.rec = vision.hud.recognize
        vision.reads.full_sample = vision.reads.sample
        vision.reads.sample = SparseCaptions(vision.reads, vision.hz)


def accept_reveal(vision, row):
    """The opposing plaque is exposed together with our committed pick.

    Both inscriptions must agree on two distinct, recent frames. A hover on
    our side alone and a single fragmented read still wait for the upper row.
    Never use a guessed portrait to originate a pick.
    """
    draft = vision.draft
    if (row.get('scene')!='draft' or row.get('ban_phase') or not draft
            or draft.match_id!=row.get('match_id') or draft.last_count not in range(5)):
        return
    n = draft.last_count
    ordinal = n+1
    sides = ('ally','enemy')
    if not all((ordinal,side) in draft.confirmed for side in sides):
        reads = draft.history.get(n,{})
        stamp = row['timestamp']
        if not reads or not all(reads.get(side) and reads[side][-1][0]==stamp for side in sides):
            return
        pair = {side:reads[side][-1][1] for side in sides}
        if any(name not in HEROES for name in pair.values()):
            return
        # Require a second simultaneous observation of the same pair.
        # A single time stamp or an isolated hover cannot cast two votes.
        witness = None
        for side in sides:
            seen = set()
            for when,name in reversed(reads[side]):
                if name!=pair[side] or stamp-when>1.9:
                    break
                if .16<=stamp-when and when<stamp:
                    seen.add(when)
            witness = seen if witness is None else witness & seen
            if not witness:
                return
        if any(draft.confirmed.get((ordinal,side),name)!=name for side,name in pair.items()):
            return
        for side,name in pair.items():
            if vision.tracker.lock_pick(side,ordinal,name):
                draft.confirmed[ordinal,side] = name
    if all((ordinal,side) in draft.confirmed for side in sides):
        for side in sides:
            row['picks'][side].setdefault(ordinal,draft.confirmed[ordinal,side])
        row['revealed_rounds'] = ordinal

