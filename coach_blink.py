"""Identity evidence from a stationary, disappearing and reappearing waiting portrait.

Only small portrait interiors enter the temporal buffer. A missing disk is
never a death and a pulse is never, by itself, a command.
"""
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from coach_queue import disk, client_faces, local_faces, unique, _RIM, _MASK
from match_tracker import FLOOR_PICK

CENTRES = (99, 126, 154, 181, 209, 236, 264, 291)


def rail_crop(frame):
    """Only use a registered game viewport. No OCR or full-frame resize here."""
    h, w = frame.shape[:2]
    if w < 426 or h < 240 or abs(w / h - 16/9) > .025:
        return None
    region = frame[round(h*62/480):round(h*312/480), round(w*798/852):round(w*843/852), :3]
    return cv.resize(region, (45, 250), interpolation=cv.INTER_AREA)


@lru_cache(maxsize=1)
def commander_faces():
    out = {n: v[None] for n, v in local_faces().items() if n == '神乐'}
    ref = Path(__file__).parent / 'private' / 'commander-disks.npz'
    if ref.is_file():
        with np.load(ref, allow_pickle=False) as f:
            out.update({n: f[n] for n in f.files if f[n].ndim == 2 and
                        f[n].shape[1] == int(_MASK.sum())*3 and len(f[n])})
    else:
        from vision_reference import bank as references
        if references():
            out["源赖光"] = references()["commander_refs"].astype(np.float32) / 512
    bank=client_faces()
    if bank is not None:
        labels, refs=bank
        for name in ("源赖光","神乐","晴明","藤原道长","源博雅","八百比丘尼"):
            if np.any(labels==name):
                extra=refs[labels==name]
                out[name]=np.vstack((out[name],extra)) if name in out else extra
    return out


def side_at(strip, i):
    y = CENTRES[i]-62
    b, g, r = strip[y-15:y+15, 7:37][_RIM].mean(axis=0)
    if abs(r-b) < 62:
        return None
    part = (g-min(b,r))/abs(r-b)
    if part > .54:
        return "ally"
    if part < .32:
        return "enemy"


def identify(views, faces, side, row, *, large=False, corroborate=None):
    """Unique face across the entire draft, or a separately reviewed commander."""
    scores = {k: float((refs @ views.T).max()) for k, refs in faces.cards.items()}
    heroes = {n: float((refs @ views.T).max()) for n, refs in commander_faces().items()}
    key = unique(scores, .80, .085)
    master = unique(heroes, .78 if large else .85, .10)
    if not master and large and corroborate:
        # Only confirm an independently recognised full-strength disk
        # from the same picker. A pointer covers part of the earlier view.
        candidate=unique(heroes,.75,.18)
        if candidate==corroborate:
            master=candidate
    if key and scores[key] > max(heroes.values(), default=0) + .06:
        if side and not key.startswith(side + "-"):
            return None
        camp, seat = key.split("-")
        order = FLOOR_PICK[int(seat)]
        picks = row.get("picks", {}).get(camp, {})
        name = picks.get(order) or picks.get(str(order)) or faces.identity(row, key)
        return key, name
    if side and master and heroes[master] > max(scores.values(), default=0) + .075:
        key = side + "-4"
        seat = next((s for s in row.get("slots", ()) if s["slot"] == key), {})
        if seat.get("unit") in (None, master) and not seat.get("conflict"):
            return key, master


def _pulses(times, crops):
    """Find one local gap train with unchanged neighbours and a returning face."""
    if len(times) < 5:
        return None
    dense = np.median(np.diff(times)) <= .10
    texture = crops.std(axis=(2,3)).mean(-1)
    high = np.percentile(texture, 85, axis=0)
    missing = texture < high*.52
    results = []
    for i in range(8):
        if high[i] < 24 or missing[:, i].sum() < 2:
            continue
        edges = np.flatnonzero(np.diff(np.r_[0, missing[:,i], 0])).reshape(-1,2)
        runs = []
        for lo, hi in edges:
            if not lo or hi == len(times):
                continue
            duration = times[hi] - times[lo]
            if dense and not .060 <= duration <= .235:
                continue
            if not dense and duration > .53:
                continue
            a, b = max(0, lo-(2 if dense else 1)), min(len(times)-1, hi+int(dense))
            if min(texture[a,i], texture[b,i]) < .74*high[i]:
                continue
            before, hole, after = crops[a], crops[(lo+hi-1)//2], crops[b]
            delta = np.abs(hole-before).mean((1,2,3))
            moved = np.abs(after-before).mean((1,2,3))
            if delta[i] < 23 or np.count_nonzero(delta>20) != 1 or np.count_nonzero(moved>20) > 1:
                continue
            # Two isolated blanks with a long gap may be different selections.
            if runs and not ((.21 if dense else .36) <= times[lo]-runs[-1][0] <= (.41 if dense else 1.05)):
                runs.clear()
            runs.append((times[lo], b))
            if (len(runs) >= 2 and times[-1]-times[hi] <= .85
                    and np.abs(crops[runs[-2][1],i]-after[i]).mean() <= 11):
                results.append((i, len(runs), times[hi]))
    if results and len({r[0] for r in results}) == 1:
        return results[-1]


def release_gap(samples, stamp):
    """One short gap is corroboration only, restricted to the edge of a real release.

    The flag under a hidden disk can itself be textured. Compare to the
    returned face, including both neighbours, not just to a flat-colour mask.
    """
    recent = [(ts, a) for ts, a in samples if -.02 <= stamp-ts <= 1.38]
    if len(recent)<8:
        return None
    ts = np.array([p[0] for p in recent])
    if stamp-ts[-1]>.11 or np.diff(ts).max()>.11:
        return None
    tiles = np.asarray([p[1] for p in recent],np.float32)
    change = np.abs(tiles[1:]-tiles[:-1]).mean((2,3,4))
    # Queue motion means all disks have advanced. Ignore anything after it.
    motion = np.flatnonzero((change>24).sum(1)>=2)
    if motion.size:
        end=int(motion[0])+1
        if stamp-ts[end-1]>.23:
            return None
        ts, tiles = ts[:end],tiles[:end]
    if len(ts)<7:
        return None
    found=[]
    diff = np.abs(tiles-tiles[-1]).mean((2,3,4))
    for i in np.flatnonzero(diff.max(0)>32):
        spans = np.flatnonzero(np.diff(np.r_[0,diff[:,i]>26,0])).reshape(-1,2)
        for lo,hi in spans:
            if lo<2 or hi>=len(ts) or stamp-ts[hi]>.8:
                continue
            if not .055<=ts[hi]-ts[lo]<=.31:
                # During selection the intervening face can be magnified.
                # Both blank intervals need a textured image between them.
                if not .32<=ts[hi]-ts[lo]<=.58:
                    continue
                detail = tiles[lo:hi,i].std((1,2)).mean(1)
                blank = detail < .45*tiles[-1,i].std((0,1)).mean()
                breaks = np.flatnonzero(np.diff(np.r_[False,blank,False])).reshape(-1,2)
                if (len(breaks)!=2 or not blank[0] or not blank[-1] or
                        any(not .055<=ts[lo+y]-ts[lo+x]<=.235 for x,y in breaks) or
                        not .21<=ts[lo+breaks[1,0]]-ts[lo]<=.41):
                    continue
            if diff[lo-2:lo,i].max()>13 or diff[hi:,i].max()>18:
                continue
            if np.delete(diff[lo-2:hi+1],i,axis=1).max()>17:
                continue
            base = tiles[-1,i]
            gap = tiles[lo:hi,i]
            if base.std((0,1)).mean()<23 or gap.std((1,2)).mean(1).min()>.91*base.std((0,1)).mean():
                continue
            found.append((int(i),float(ts[hi])))
    return found[0] if len(found)==1 else None


class RailWitness:
    def __init__(self):
        self.samples = deque(maxlen=110)
        self.history = deque(maxlen=12)
        self.owner = None
        self.started = None

    def push(self, strip, stamp):
        if strip is None or strip.shape != (250,45,3):
            return
        if self.samples and stamp <= self.samples[-1][0]:
            return
        tiles = np.stack([strip[y-72:y-52,12:32] for y in CENTRES])
        self.samples.append((stamp, tiles))

    def closing(self, stamp):
        """Read the rail through the closing frame without changing previous rows."""
        if not self.history or not 0 < stamp-self.history[-1][0] <= .52:
            return None
        gap = release_gap(((ts,c) for ts,c in self.samples if ts>=self.started), stamp)
        if gap is None:
            return None
        i,returned = gap
        names = [votes[i] for ts,votes in self.history if stamp-ts<=1.5 and i in votes]
        if not names:
            # Preserve the gap as an anonymous observation, never a named ID.
            return dict(slot="",unit=None,index=i+1,returned=round(returned,3))
        if len(names)<2 or len(set(names))!=1:
            return None
        key,name = names[-1]
        return dict(slot=key,unit=name,index=i+1,returned=round(returned,3))

    def observe(self, frame, row, faces):
        t = row["timestamp"]
        if (row.get("scene") != "battle" or not (row.get("panel_owner") or row.get("release_owner"))
                or not row.get("panel")
                or row.get("side") != "ally" or not row.get("actor") or row.get("auto")
                or row.get("nonstandard") or row.get("skill_conflict") or frame.shape[:2] != (480,852)):
            if (self.owner and self.owner[0]==row.get("match_id") and not row.get("panel")
                    and row.get("scene")=="battle" and not row.get("auto") and not row.get("nonstandard")):
                closing = self.closing(t)
                if closing:
                    row["release_gap"] = closing
            self.owner = None
            self.history.clear()
            return
        owner = row.get("match_id"), row["actor"], row.get("turn")
        if owner != self.owner or (self.history and not 0 < t-self.history[-1][0] <= .55):
            self.history.clear()
            self.started = t
            self.owner = owner
        strip = frame[62:312,798:843]
        if not self.samples or t-self.samples[-1][0] > .09:
            self.push(strip,t)
        seen = {}
        for i, y in enumerate(CENTRES):
            side = side_at(strip,i)
            tags = [(p.get("side"),p.get("unit")) for p in row.get("rail", ())
                    if p.get("unit") and abs(p["y"]*480-y) < 6]
            if not side and len(tags)==1:
                side = tags[0][0]
            views = np.stack([disk(frame,820,y+d,11) for d in (-1,0,1,2)])
            identity = identify(views, faces, side, row)
            if not identity and not faces.cards and side:
                # No draft on a mid-game recording. An independent portrait
                # may corroborate a beam but cannot invent a floor position.
                name = unique({n:float((views@v).max()) for n,v in local_faces().items()}, .86, .11)
                if name and name not in commander_faces():
                    matches = [s["slot"] for s in row.get("slots",()) if s["slot"].startswith(side+"-")
                               and s.get("unit")==name and s.get("identity") and not s.get("conflict")]
                    if len(matches)<=1:
                        identity = (matches[0] if matches else side+"-?",name)
            if not identity:
                continue
            key, name = identity
            if tags and any(camp!=key.split("-")[0] or (name and n!=name) for camp,n in tags):
                continue
            seen[i] = identity
        self.history.append((t,seen))
        votes = [m for stamp,m in self.history if 0 <= t-stamp <= 2.6]
        # Keep raw facts separate from HP. A pending KO, visible zero HP or a
        # different portrait at this seat must never be overwritten here.
        visible = []
        for i, ident in seen.items():
            key, name = ident
            if name and not key.endswith('?') and len(votes)>=2 and votes[-2].get(i)==ident:
                visible.append(key)
        if visible:
            row["rail_witness"] = visible
        use = [(ts,c) for ts,c in self.samples if max(self.started,t-2.6) <= ts <= t+.020]
        if len(use)<5:
            return
        times = np.array([ts for ts,_ in use])
        step = np.diff(times)
        if np.any(step > (.13 if np.median(step) < .1 else .53)):
            return
        pulse = _pulses(times, np.asarray([c for _,c in use],dtype=np.float32))
        if pulse is None:
            return
        i, count, back = pulse
        ballot = Counter(m[i] for m in votes if i in m)
        if len(ballot)!=1:
            return
        (key, name), n = next(iter(ballot.items()))
        if key.endswith('?') or n < 2 or not any(m.get(i)==(key,name) for ts,m in self.history if ts>=back-.18):
            return
        row["rail_blink"] = dict(index=i+1,slot=key,unit=name,cycles=count,returned=round(float(back),3))
