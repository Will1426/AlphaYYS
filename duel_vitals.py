"""Reconcile uncertain lane tracks with independent evidence on a manual turn."""
from collections import deque
from functools import lru_cache
from statistics import median

import cv2 as cv
import numpy as np

from coach_capsules import LAYOUTS


class Columns:
    """Learn the depth of each enemy from concurrent real bars, separate for each camera.

    HUD announcements can pass the colour test and appear between the two middle
    seats. Neither those nor a new particle may move a known home on their own.
    """
    def __init__(self):
        self.samples = {}
        self.fixed = {}

    def ref(self, layout, key):
        return self.fixed.get((layout,key))

    def learn(self, seen, formation):
        layout = seen['layout']
        expected = LAYOUTS[layout]['enemy']
        if getattr(formation,'relocated',False):
            for i in range(6):
                slot = layout,f'enemy-{i+1}'
                self.samples.pop(slot,None)
                self.fixed.pop(slot,None)
        # Native-only bars (100) and carried remnants (90) can confirm an
        # anchor but never establish it. Reject bursts of parallel red streaks.
        visible = [p for p in seen['red'] if p[3]>=136 and 78<=p[1]<=218]
        by = {}
        if 3<=len(visible)<=8:
            for index in (0,1,4,5):
                nearby = [p for p in visible if abs(p[0]-expected[index][0])<=17]
                if len(nearby)==1:
                    by[index] = nearby[0]
            center = sorted((p for p in visible if abs(p[0]-expected[2][0])<=17),key=lambda p:p[1])
            if len(center)==2 and 10<=center[1][1]-center[0][1]<=68:
                by[3],by[2] = center
        if len(by)>=3 and sum(i not in (2,3) for i in by)>=2:
            for i,(x,y,*_) in by.items():
                slot = layout,f'enemy-{i+1}'
                if slot in self.fixed:
                    continue
                samples = self.samples.setdefault(slot,deque(maxlen=10))
                samples.append((x,y))
                cluster = [(a,b) for a,b in samples if abs(x-a)<=12 and abs(y-b)<=6]
                if len(cluster)>=3:
                    self.fixed[slot] = tuple(round(median(c)) for c in zip(*cluster))
        front,back = self.ref(layout,'enemy-3'),self.ref(layout,'enemy-4')
        if front and back:
            return front[1],back[1]

    def accept(self, layout, key, point):
        home = self.ref(layout,key)
        if not home or not point:
            return True
        return abs(point[0]-home[0])<=18 and abs(point[1]-home[1])<=(9 if key[-1] in '34' else 12)

    def filter(self, seen, fates):
        layout = seen['layout']
        pair = self.learn(seen,fates.formation)
        if pair:
            fates.lanes.pair[layout,'enemy'] = pair
        columns = LAYOUTS[layout]['enemy']
        bottom = max(y for x,y in columns)+29
        def allowed(p):
            if p[1]>bottom:
                return True  # a tomb or a visitor can stand on our side
            nearby = [f'enemy-{i+1}' for i,(x,y) in enumerate(columns) if abs(p[0]-x)<=17]
            return not nearby or any(self.accept(layout,k,p) for k in nearby)
        for color in ('red','pale'):
            seen[color] = [p for p in seen.get(color,()) if allowed(p)]
        for (camera,k),home in self.fixed.items():
            if camera==layout and not self.accept(layout,k,fates.lanes.home.get((camera,k))):
                fates.lanes.home[camera,k] = home


@lru_cache(maxsize=1)
def annulus():
    y,x = np.indices((23,23))-11
    r = x*x+y*y
    return (r>=25)&(r<121)


def medallion(image, x, y):
    """The ochre badge left of a health bar is not a selectable circle below it."""
    if x < 11 or x >= 841 or y < 65 or y >= 220:
        return False
    tile = image[y-11:y+12,x-11:x+12]
    hue,sat,v = cv.split(cv.cvtColor(tile, cv.COLOR_BGR2HSV))
    gold = (hue>=15)&(hue<=25)&(sat>74)&(v>=132)
    return bool(gold[annulus()].mean() >= .48)


def medallions(image, points, fates):
    """Link only the non-overlapping badge to its own column. Middle lanes share an x coordinate."""
    result = {}
    layout = fates.formation.layout
    expected = (LAYOUTS[layout],) if layout is not None else LAYOUTS
    for x,y,score,hits in points:
        if hits < 20 or score < 29 or not medallion(image,x,y):
            continue
        matches = []
        for i in range(6):
            key = f'enemy-{i+1}'
            cal = getattr(fates,'columns',None)
            anchor = cal.ref(layout,key) if cal else None
            if anchor:
                delta,height = abs(x+21-anchor[0]),abs(y+2-anchor[1])
                if delta<=12 and height<=9:
                    matches.append((delta+height*.4,key))
                continue
            home = fates.lanes.home.get((layout,key))
            places = [g['enemy'][i] for g in expected]
            if home:
                places.insert(0,home)
            delta = min(abs(x+21-a) for a,_ in places)
            height = abs(y+2-home[1]) if home else min(abs(y+2-b) for _,b in places)
            if delta <= 14 and height <= (12 if home else 50):
                matches.append((delta + min(height,50)*.4,key))
        matches.sort()
        if not matches or (len(matches)>1 and matches[1][0]-matches[0][0]<2):
            continue
        result.setdefault(matches[0][1],(x+55,y+2))
    return result


def fresh_bar(s, fates):
    lane = fates.track.get(s['slot'], {})
    if lane.get('bar') and lane['bar'][2] > 0:
        return True
    if not s.get('registered') or not (s.get('hp') or 0)>0:
        return False
    return not lane or not lane.get('fate')


class VitalSigns:
    """A visual gap is distinct from a defeat. Accumulate independent turns, not frame counts."""
    def __init__(self):
        self.mid = None
        self.names = {}
        self.dead = set()
        self.seen = set()
        self.absent = {}
        self.last_panel = None
        self.round = 0
        self.closed = True
        self.returns = 0

    @staticmethod
    def confirm_actor(row, fates, friendly):
        """A confirmed personal menu supersedes a stale tomb or disappearance."""
        if (row.get('side') != 'ally' or not row.get('panel_owner') or not row.get('panel')
                or row.get('auto') or row.get('detail') or row.get('nonstandard')):
            return
        key = row.get('actor_slot')
        if not key or not key.startswith('ally-'):
            return
        s = next((s for s in row['slots'] if s['slot']==key), None)
        if (not s or not s.get('identity') or s.get('conflict') or not row.get('actor')
                or s.get('unit') != row['actor'] or s.get('life_proof') != 'menu'):
            return
        lane = fates.track.get(key, {})
        if (s.get('entombed') or s.get('merged') or s.get('foreign_bar') or s.get('obscured')
                or lane.get('fate') in ('dead','sealed','merged','foreign','obscured')):
            for flag in ('entombed','tomb_hp','merged','foreign_bar','obscured','unavailable'):
                s.pop(flag,None)
            s.update(life='alive', hp=None, shield=None, registered=False)
            lane.update(fate='alive', tomb=None, bar=None, hits=0, seals=0, gap=0., told=False,
                        foes=0, back=row['timestamp'])
            if friendly and key in friendly.state:
                friendly.state[key].update(dead=False, gap=0., hits=0)

    def marker_positions(self, image, row, fates, points):
        if self.mid != row.get('match_id'):
            self.__init__()
            self.mid = row.get('match_id')
        manual = bool(row.get('panel') and row.get('panel_owner') and row.get('side')=='ally'
                      and not row.get('auto') and not row.get('nonstandard') and not row.get('detail'))
        if not manual:
            if not row.get('panel') and not row.get('detail'):
                self.closed = True
            return {}
        stamp = row['timestamp']
        ident = row.get('actor_slot')
        if (not self.last_panel or stamp-self.last_panel[0]>1.65 or self.last_panel[1]!=ident or
                self.closed and stamp-self.last_panel[0]>.60):
            self.round += 1
        self.closed = False
        self.last_panel = stamp,ident
        badges = medallions(image, points or (), fates)
        for s in row['slots']:
            k = s['slot']
            if k not in badges or s.get('conflict') or not s.get('identity') or s.get('entombed'):
                continue
            s.update(life='alive', life_proof='marker')
            if not s.get('registered'):
                s.update(position=badges[k])
        return badges

    def reconcile(self, row, fates, badges):
        # Do not treat a dense set of transient red effect strokes as a row of resurrected players.
        crowded = len(fates.formation.points.get('enemy', ())) > 8
        manual = bool(badges and self.last_panel and self.last_panel[0]==row['timestamp'])
        for s in row['slots']:
            k = s['slot']
            name = s.get('unit')
            if name and self.names.get(k) != name and not s.get('conflict'):
                self.names[k] = name
                self.seen.discard(k)
                self.dead.discard(k)
                self.absent.pop(k,None)
            if s.get('conflict') or not s.get('identity') or not name:
                # An anonymous commander's lane can be seen, but an intermittent
                # registration in an empty slot must not announce a KO or return.
                if k in self.dead:
                    s.update(life='dead',life_proof='defeat',registered=False,hp=None,shield=None)
                elif not s.get('entombed') and s.get('life')=='dead':
                    s.update(life=None,life_proof=None,registered=False,hp=None,shield=None)
                continue
            if s.get('entombed') or s.get('merged'):
                self.absent.pop(k,None)
                self.dead.discard(k)
                continue
            icons = {i.get('key') for i in s.get('icons_full',())} if s.get('icons_age',0) <= .5 else set()
            if s.get('foreign_bar') or s.get('obscured'):
                self.dead.discard(k)
                self.absent.pop(k, None)
                s.update(hp=None, shield=None, registered=False, unavailable=True, life=None, life_proof=None)
                continue
            foe = k.startswith('enemy-')
            direct = (s.get('life_proof') in ('marker','menu','emblem') or bool(s.get('ring'))
                      or 'buf567' in icons and name == '百羽凤凰火')
            bar = fresh_bar(s,fates) and not (foe and crowded)
            col = getattr(fates,'columns',None)
            layout = getattr(fates.formation,'layout',None)
            point = fates.track.get(k,{}).get('bar')
            if foe and col and point and not col.accept(layout,k,point):
                bar = False
            if foe and col and s.get('registered') and s.get('position'):
                px,py = s['position']
                if not col.accept(layout,k,(px-33,py)):
                    s.update(registered=False,hp=None,shield=None)
                    if not point:
                        bar = False
            # A stray geometric registration can coincide with a banner or
            # names in the upper HUD. A cleared lane needs a genuine bar.
            if bar and foe and k in self.dead:
                lane = fates.track.get(k,{})
                point = lane.get('bar')
                if (not point or point[1]<78 or point[3]==90 or
                        not manual and lane.get('hits',0)<2):
                    bar = False
                if s.get('life_proof')=='marker' and not (bar or 'buf494' in icons):
                    direct = False
            if bar or direct:
                if k in self.dead:
                    self.returns += 1
                self.absent.pop(k,None)
                self.dead.discard(k)
                self.seen.add(k)
                s['life'] = 'alive'
                if bar and not s.get('registered') and (point := fates.track.get(k,{}).get('bar')):
                    s.update(hp=round(float(point[2]),3), position=[point[0]+33,point[1]], registered=True)
                continue
            if s.get('registered') and s.get('hp') == 0:
                self.dead.add(k)
            elif foe and manual and k in self.seen and not crowded:
                # Wait through effects and movement. Each exposed manual turn
                # can add at most one observation to a missing lane.
                expected = fates.track.get(k,{})
                gone = expected.get('fate') == 'dead'
                if gone or k in self.absent:
                    first, recent, n = self.absent.get(k,(row['timestamp'],None,0))
                    if recent != self.round:
                        n += 1
                    self.absent[k] = first,self.round,n
                    if n>=2 and row['timestamp']-first>=1.5:
                        self.dead.add(k)
                    elif gone:
                        s['unavailable'] = True
            if k in self.dead:
                s.update(life='dead',life_proof='defeat',registered=False,hp=None,shield=None)
                s.pop('embers',None)
            else:
                # A lost friendly lane, a camera pan or a portrait is never
                # evidence of a death. Keep its previous confirmed identity.
                if s.get('life') == 'dead' or foe and (crowded or k in self.absent):
                    s.update(life=None, life_proof=None, registered=False, hp=None, shield=None)
                if k in self.absent:
                    s['unavailable'] = True
                    s.update(registered=False,hp=None,shield=None)
        row['corrected_defeats'] = self.returns


class Phoenix:
    """Distinguish a low, isolated flame from a complete winged silhouette.

    Measure only the body below a verified bar. The revival counter and the
    height of the bar do not classify the current form.
    """
    def __init__(self):
        self.last = {}
        self.match = None

    @staticmethod
    def silhouette(frame, x, y, scale=1.):
        radius = round(40*scale)
        a,b = round(x),round(y+4*scale)
        if a<radius or b<0 or a+radius>frame.shape[1] or b+round(96*scale)>frame.shape[0]:
            return None
        body = frame[b:b+round(96*scale),a-radius:a+radius]
        if scale!=1.:
            body = cv.resize(body,(80,96),interpolation=cv.INTER_LINEAR)
        h,s,v = cv.split(cv.cvtColor(body,cv.COLOR_BGR2HSV))
        hot = ((h<27)|(h>=171)) & (s>=118) & (v>=175)
        upper = int(hot[24:48].sum())
        lower = int(hot[48:].sum())
        if upper >= 168:
            return False
        if upper > 75 or not 270 <= lower <= 2260:
            return None
        # The centre of a fire is low and compact. Ignore isolated sparks,
        # an edge occupied by a neighbour and a wash of spell particles.
        lower_mask = hot[45:].astype(np.uint8)
        core = cv.morphologyEx(lower_mask,cv.MORPH_CLOSE,np.ones((3,3),np.uint8))
        for a,b,w,height,area in cv.connectedComponentsWithStats(core)[2][1:]:
            if a<49 and a+w>33 and b<=26 and b+height>=18 and w>=15 and height>=10 and area>=145:
                return True
        return None

    def observe(self, frame, row, fates):
        t = row['timestamp']
        if self.match != row.get('match_id'):
            self.last.clear()
            self.match = row.get('match_id')
        for seat in row['slots']:
            key = seat['slot']
            seat.pop('embers',None)
            if (seat.get('unit')!='百羽凤凰火' or not seat.get('identity') or seat.get('conflict')
                    or seat.get('life')=='dead' or seat.get('entombed') or seat.get('merged')
                    or seat.get('unavailable')):
                self.last.pop(key,None)
                continue
            before,hits = self.last.get(key,(-10.,0))
            if not 0 <= t-before <= 1.15:
                hits = 0
            result = None
            point = seat.get('position')
            if point and seat.get('registered') and not row.get('detail'):
                layout = fates.formation.layout
                scale = (.68 if key.startswith('enemy-') else 1.) * (.8 if layout==1 else 1.)
                result = self.silhouette(frame,*point,scale)
            if result is False:
                self.last.pop(key,None)
                continue
            if result is True and t!=before:
                hits += 1
                self.last[key] = t,hits
            if hits>=2:
                seat['embers'] = True

