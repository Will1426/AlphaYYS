"""Colour and geometry of the game's manual target highlights, in client coordinates."""
from functools import lru_cache

import cv2 as cv
import numpy as np

from coach_release import button_centres
from duel_vitals import medallion
from decision_preclick_panel import _flare, _flank_light


@lru_cache(maxsize=1)
def sectors():
    # Each radial sample must match around the circle, not just on a health bar.
    a = np.arange(24) * (np.pi/12)
    d = np.arange(4, 18)
    return (np.rint(d[:,None]*np.sin(a)).astype(np.int32),
            np.rint(d[:,None]*np.cos(a)).astype(np.int32))


def candidates(frame, side):
    y0, y1 = (61, 294) if side == 'enemy' else (140, 455)
    region = frame[y0:y1, 68:784]
    b, g, r = (a.astype(np.float32) for a in cv.split(region))
    if side == 'enemy':
        value = np.minimum(r-b, (r+g)*.5 - b)*.82 + (g-b)*.18
        value = np.minimum(value, (r-96)*1.45)
    else:
        value = np.minimum(b-r, g-.89*r)*.78 + (b-r)*.22
        value = np.minimum(value, (b-91)*1.45)
    value = value.clip(0., 145.)
    core = cv.blur(value, (17,17))
    outer = cv.blur(value, (35,35))
    vote = core - outer*.84
    above = (vote >= 12) & (vote == cv.dilate(vote, np.ones((17,17), np.uint8)))
    iy, ix = np.where(above)
    if not iy.size:
        return []
    j = np.argsort(vote[iy,ix])[::-1][:36]
    iy, ix = iy[j], ix[j]
    dy, dx = sectors()
    offsets = np.array([-3, 0, 3])
    yy = np.repeat(iy,9) + np.tile(np.repeat(offsets,3),len(iy))
    xx = np.repeat(ix,9) + np.tile(np.tile(offsets,3),len(ix))
    ok = (yy>=18) & (yy<value.shape[0]-18) & (xx>=18) & (xx<value.shape[1]-18)
    yy, xx = yy[ok],xx[ok]
    if not yy.size:
        return []
    rings = value[yy[:,None,None]+dy, xx[:,None,None]+dx]
    strength = rings[:,4:10].max(1)
    outside = rings[:,11:].mean(1)
    prominence = strength - outside
    consistent = (strength>42) & (prominence>18)
    sectors_hit = consistent.sum(1)
    score = sectors_hit + np.minimum(prominence,75).mean(1)*.13 + strength.mean(1)*.05
    found = []
    for j in np.argsort(score)[::-1]:
        x, y = int(xx[j])+68, int(yy[j])+y0
        if x > 585 and y > 397 or any((u-x)**2+(v-y)**2 < 24**2 for u, v, *_ in found):
            continue
        found.append((x, y, round(float(score[j]),2), int(sectors_hit[j])))
    return found


def selected(frame, row):
    glow = _flank_light(frame)
    lights = [_flare(glow, x) for x in button_centres(row.get('command_count') or 3)]
    slot = int(np.argmax(lights))
    if (lights[slot] < 34 or lights[slot] - max([0]+lights[:slot]+lights[slot+1:]) < 22
            or slot+1 in row.get('disabled_buttons', ())):
        return None
    return slot+1


def observe(frame, row, fates):
    if not row.get('panel_owner') or not row.get('button_check'):
        return
    layout = fates.formation.layout
    marks = {}
    emblems = candidates(frame, 'enemy')
    for side in ('enemy', 'ally'):
        positions = {}
        for seat in row['slots']:
            key = seat['slot']
            if not key.startswith(side+'-') or not seat.get('identity') or seat.get('conflict'):
                continue
            if seat.get('registered') and seat.get('position'):
                positions[key] = seat['position']
            elif (layout, key) in fates.lanes.home:
                x,y = fates.lanes.home[layout,key]
                positions[key] = x+33, y
        if not positions:
            continue
        for x,y,score,n in (emblems if side == 'enemy' else candidates(frame, side)):
            if n < 20 or score < 29:
                continue
            # Exclude the visible status medallion to the left of a bar.
            if side == 'enemy' and (medallion(frame,x,y) or any(
                    abs(px-x-55)<16 and abs(py-y)<9 for px,py in positions.values())):
                continue
            nearby = [k for k,(px,py) in positions.items() if abs(px-x)<=31 and 12<=y-py<=87]
            if len(nearby) == 1:
                marks[nearby[0]] = (x,y)
    if not marks:
        return emblems
    row['selected_button'] = selected(frame, row)
    for seat in row['slots']:
        k = seat['slot']
        if k not in marks or seat.get('merged') or seat.get('entombed') or seat.get('life') == 'dead':
            continue
        seat['ring'] = marks[k]
        seat['marked_button'] = row['selected_button']
    return emblems

