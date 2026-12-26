"""Recover the identity of a nearly empty bar from the unit's own visible status row."""
from coach_capsules import LAYOUTS
from coach_icons_full import CLEAR, FIRST, PITCH


def corroborate(native, rect, row, icons, points):
    # The ornament by the health bar is in the same plane as the icons.
    # Use it only as a locator. It is not the current skill's target ring.
    if native is None or native.shape[0] < 650 or not points:
        return
    enemies = [s for s in row['slots'] if s['slot'].startswith('enemy-') and
               s.get('identity') and not s.get('conflict')]
    locked = [s for s in enemies if s.get('unit') == '平将门']
    if len(locked) != 1 or locked[0].get('entombed') or locked[0].get('merged'):
        return
    owner = locked[0]
    k = owner['slot']
    index = int(k[-1])-1
    if index == 3:
        return
    familiar = [layout['enemy'][index] for layout in LAYOUTS]
    scale = icons.fit(native, rect)
    if icons.bank is None:
        return
    seen = set()
    confirmed = owner.get('icons_full', ()) if owner.get('icons_age') == 0 else ()
    def distinctive(entries):
        return any(item.get('key') == 'buf494' and item['score'] >= CLEAR for item in entries)
    if not confirmed or not distinctive(confirmed):
        # Lack of hp fill alone can make the ordinary capsule detector
        # lose this lane. Search only locally, with full-bank competition.
        for x,y,score,n in points:
            if n < 21 or score < 31 or len(seen) >= 2 or not any(
                    abs(x+21-a) <= 22 and abs(y-b) <= 59 for a,b in familiar):
                continue
            cell = ('ornament',k,round(x/20),round(y/20))
            if cell in seen:
                continue
            seen.add(cell)
            px,py = x+55, y+2
            cx,cy = icons.native((px+FIRST[0],py+FIRST[1]), rect, native.shape)
            entries = icons.seat(native, cell, cx, cy, PITCH*scale)
            if distinctive(entries):
                owner.update(icons_full=entries, icons_age=0., position=(px,py))
                confirmed = entries
                break
    if not distinctive(confirmed):
        return
    owner.update(life='alive', life_proof='emblem')
    # Do not infer a numerical hp value from the size of the ornament.
    # 附身 is a status on the host. It does not take 入内雀 out of play.
