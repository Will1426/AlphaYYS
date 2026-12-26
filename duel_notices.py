"""Small readings around the health bar and under an inactive skill button."""
import cv2 as cv
import numpy as np
from coach_capsules import shield_strip


def patch(image, rect, x, y, w, h):
    if image is None or rect is None:
        return None
    left,top,width,height = rect
    ix,iy = image.shape[1]/852,image.shape[0]/480
    def point(a,b):
        return round((left+a*width/852)*ix),round((top+b*height/480)*iy)
    l,t = point(x,y)
    r,b = point(x+w,y+h)
    if l<0 or t<0 or r>image.shape[1] or b>image.shape[0] or b-t<10 or r-l<10:
        return None
    return image[t:b,l:r,:3]


def native_shield(image, rect, x, y):
    """Confirm a mint strip in adjacent native rows when scaling broke the thin line."""
    band = patch(image, rect, x, y, 68, 12)
    if band is None or band.shape[1] < 100:
        return None
    height, width = band.shape[:2]
    b, g, r = band.astype(np.int16).transpose(2, 0, 1)
    mint = ((g >= 146) & (b >= 126) & (g-r >= 5) & (g-b >= -9) & (g-b <= 53)
            & (b-r >= -20))
    top, end = round(height*.31), round(height*.72)
    paired = mint[top:end] & mint[top+1:end+1]
    if not paired.any():
        return None
    # Accept at most one compression gap in a run. A neighbouring spell
    # effect does not have the two dark or warm borders of a shield.
    paired[:, 1:-1] |= paired[:, :-2] & paired[:, 2:]
    amount = 0
    margin = round(width*.13)
    for offset, line in enumerate(paired, top):
        hits = np.flatnonzero(line[:margin])
        if not hits.size:
            continue
        left = int(hits[0])
        gaps = np.flatnonzero(~line[left:])
        right = left + int(gaps[0]) if gaps.size else width
        if right-left < .105*width:
            continue
        span = slice(left, right)
        upper = mint[offset-round(.22*height), span]
        lower = mint[offset+round(.24*height), span]
        if upper.mean() > .33 or lower.mean() > .33:
            continue
        amount = max(amount, right-min(left, round(.05*width)))
    return round(min(1., amount/width), 3) if amount else None


def bars(frame, row, fates, native=None, rect=None):
    """Supplement calibrated bars, never assign one seat's shield to its neighbour."""
    for seat in row.get('slots',()):
        k = seat['slot']
        if (not seat.get('identity') or seat.get('conflict') or seat.get('life')=='dead'
                or seat.get('merged') or seat.get('entombed') or not seat.get('registered')):
            continue
        point = fates.track.get(k,{}).get('bar')
        if point and point[2] and seat.get('position'):
            x,y = map(round,point[:2])
            px,py = seat['position']
            if abs(px-x-33)<=15 and abs(py-y)<=7:
                amount = shield_strip(frame,x,y)
                if row.get('panel') and k.startswith('ally-'):
                    full = native_shield(native, rect, x, y)
                    if full is not None and (amount is None or full > amount+.04):
                        amount = full
                if amount is not None:
                    seat['shield'] = amount


def blocked_art(frame,x):
    """A diagonal red prohibition stroke must cross both halves of a darkened icon."""
    z = frame[427:464,x-18:x+19]
    if z.shape[:2]!=(37,37):
        return False
    h,s,v = cv.split(cv.cvtColor(z,cv.COLOR_BGR2HSV))
    hot = ((h<=7)|(h>=171)) & (s>=108) & (v>=136)
    if not 42<=hot.sum()<=392:
        return False
    for a in (hot,hot[:,::-1]):
        # Distinguish a continuous ban stroke from naturally red spell artwork.
        hit = np.array([a[i,i-2:i+3].any() for i in range(3,34)])
        if hit[:11].sum()>=9 and hit[-11:].sum()>=9 and hit.sum()>=27:
            return True
    return False


class Notices:
    def __init__(self):
        self.last = {}

    def menu(self, image, native, rect, xs, row, off, recognize):
        cooldowns, sealed = {}, []
        key = (row.get('match_id'),row.get('actor'),row.get('turn'),len(xs))
        next_reads = {}
        todo = []
        for i,x in enumerate(xs,1):
            if i not in off or i in row.get('passive_slots',()):
                continue
            if blocked_art(image,x):
                sealed.append(i)
                continue
            center = image[424:465,x-19:x+20]
            h,s,v = cv.split(cv.cvtColor(center,cv.COLOR_BGR2HSV))
            white = ((s<=115)&(v>=163)).astype(np.uint8)
            if not 14<=white.sum()<=165:
                continue
            parts = cv.connectedComponentsWithStats(white)[2][1:]
            if not any(3<=w<=13 and 10<=d<=17 and n>=14 and abs(a+w*.5-19)<3.6
                       and abs(b+d*.5-21)<3.2 for a,b,w,d,n in parts):
                continue
            crop = patch(native,rect,x-9.75,436.25,19.5,19.5)
            if crop is None:
                crop = center[12:32,9:29]
            prev = self.last.get((key,i))
            if prev and prev[0].shape==white.shape and np.count_nonzero(white!=prev[0])<9:
                if prev[1]:
                    cooldowns[i] = prev[1]
                next_reads[key,i] = prev
                continue
            todo.append((i,white,crop))
        if todo:
            items = recognize([v for _,_,v in todo])[0]
            for (i,white,_),(value,score) in zip(todo,items):
                value = value.strip()
                n = (int(value) if score>=.90 and value.isascii() and value.isdigit()
                     and 1<=len(value)<=2 and 0<int(value)<=20 else None)
                if n:
                    cooldowns[i] = n
                next_reads[key,i] = white,n
        row['cooldowns'],row['sealed_buttons'] = cooldowns,tuple(sealed)
        self.last = next_reads

