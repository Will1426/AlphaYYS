"""Causal observations used by both the live sidebar and the replay audit."""
from collections import defaultdict, deque
from functools import lru_cache
import cv2 as cv
import numpy as np

from alpha_catalog import ensure_offline
from coach_command_menu import button_patches, command_menu, same_buttons
from coach_fates import Fates, SHADE
from coach_icons_full import FullIcons, data as icon_data, bank_of, digit_bank
from coach_skills import SkillMenu, unavailable_buttons
from coach_vision import CoachReads
from decision_public_icons import _vector
from decision_state import hud_balance, read_orbs
from duel_advisor import PICK, gear_map
from duel_readers import streamline, accept_reveal
from duel_prices import Meter, resolve
from duel_badges import Band, read_badges, seal, weights
from duel_disks import tip, exposed, matches, red_rim, illumination, same_leader
from duel_field import Field
from duel_rings import observe as observe_rings
from duel_witness import corroborate
from duel_vitals import VitalSigns, Columns, Phoenix
from duel_notices import bars, Notices
from duel_options import Popups, COSTS, SWAPS, auxiliary
from duel_book import HEROES, LEADERS, clean, lookup, skills_of
from live_manual import player_menu
from live_pipeline import Vision
from panel_profile import BUTTON_X, BUTTON_Y, BUTTON_PITCH, BUTTON_RADIUS
from decision_panel_fit import coverage, edges_for
from replay_viewport import FULL
from vision_reference import bank

HZ = 5


def _lit(crop, ref):
    """An icon shape can remain recognizable during a cooldown. Check the disk, too."""
    if crop.size == 0 or crop.std() < 12:
        return False
    return (crop.mean() >= .69 * ref['mean_level']
            and np.percentile(crop, 90) >= .66 * ref['bright_level'])


@lru_cache(maxsize=256)
def fixed_slots(owner):
    """Only unambiguous, actually playable slots. Commanders equip different spells."""
    if owner not in HEROES:
        return {}
    choices = defaultdict(list)
    for item in skills_of(owner):
        if item['kind'] != 'passive' and item['slot'] in (1, 2, 3):
            choices[item['slot']].append(item)
    return {slot: group[0] for slot, group in choices.items() if len(group) == 1}


FORMS = {
    '平将门': (('5923.guard', '防守架势'), ('5923.attack', '攻击架势')),
    '市加美': (('6003.mercy', '垂悯之刃'),),
}


def button_form(owner, image, x):
    """Pooled gradients of the third button. Never infer a form from a suggested cast."""
    if owner not in FORMS:
        return None
    feature = seal(image, x)
    refs = weights()
    ratings = [(float((refs[key] @ feature).max()), label)
               for key, label in FORMS[owner] if key in refs]
    if not ratings:
        return None
    if 'stand_in' in refs:
        ratings.append((float((refs['stand_in'] @ feature).max()), ''))
    ratings.sort(reverse=True)
    score, form = ratings[0]
    if form and score >= .919 and (len(ratings) == 1 or score-ratings[1][0] >= .035):
        return form
    return None


class CurrentMenu(SkillMenu):
    """Do not run a second eight-patch OCR scan before the live three-icon verifier."""

    def identify(self, vision, frame, seats, badge=None, loadouts=None):
        if any(n in ('朽木露琪亚', '刻世命') for n in seats.values()):
            return super().identify(vision, frame, seats, badge, loadouts)
        return None

    def observe(self, vision, frame, stamp, key, owner):
        if owner in ('朽木露琪亚', '刻世命', '泷夜叉姬', '八百比丘尼'):
            return super().observe(vision, frame, stamp, key, owner)
        return {}


class Panel:
    """Recheck button positions on every fresh manual menu, including transformed units."""
    def __init__(self):
        self.last = None
        self.indices = None
        self.meter = Meter()
        self.notices = Notices()
        self.labels = {}
        self.form = None
        self.foreign = set()
        self.known_menu, self.paths = None, {}
        self.menu_form = None
        self.menu_timer = None
        self.verified_prices = {}
        self.command_key = None
        self.command_paths = {}

    def _index(self, art):
        self.indices = defaultdict(list)
        for i, ref in enumerate(art.rows):
            if not ref.get('owner') or not ref.get('name'):
                continue
            s = lookup(ref['owner'], ref['name'])
            if s:
                self.indices[ref['owner']].append((i, s))

    def identify(self, art, image, known, *, shift=False):
        if not self.indices:
            self._index(art)
        # The complete bank competes first. A familiar team must not coerce an
        # unrelated set of three images into the closest of just five candidates.
        crops = [cv.cvtColor(image[433:464, x-15:x+16], cv.COLOR_BGR2GRAY) for x in (BUTTON_X[:3] if shift else BUTTON_X[1:])]
        queries = np.stack([_vector(c) for c in crops])
        refs = art.references
        # Compare all three disks in one pass over the contiguous reference bank.
        # The hypotheses and acceptance margins are unchanged.
        scores = (refs.reshape(-1, queries.shape[1]) @ queries.T).reshape(len(refs), -1, 3).max(axis=1)
        maxes = scores.max(axis=0)
        ranked, forms = [], {}
        self.form = None
        self.foreign.clear()
        for owner, group in self.indices.items():
            hits = {}
            for i, s in group:
                col = s['slot']-1
                if owner in LEADERS:
                    if s['kind'] == 'passive':
                        continue
                    col = 0 if s['kind'] == 'basic' else int(scores[i, 1:].argmax()) + 1
                score = float(scores[i, col])
                if score < .695 or score < maxes[col]-.115:
                    continue
                if col not in hits or score > hits[col][0]:
                    hits[col] = (score, i, s)
            # Require an independent owner match before trying any alternate.
            # A different illustration does not make a different command.
            if owner in FORMS and (0 in hits or 1 in hits):
                form = button_form(owner, image, BUTTON_X[2 if shift else 3])
                if form:
                    forms[owner] = form
                    if 2 not in hits:
                        for i, s in group:
                            if s['slot'] == 3 and s['kind'] == 'active':
                                hits[2] = (.9, i, s)
                                break
            if len(hits) < 2:
                continue
            strength = sorted([z[0] for z in hits.values()], reverse=True)
            if strength[0] < .8 or sum(strength[:2]) < (1.53 if owner in known else 1.59):
                continue
            if owner in LEADERS and 0 not in hits:
                continue
            rank = sum(strength[:2]) + .2 * sum(strength[2:])
            ranked.append((rank, owner, hits))
        ranked.sort(reverse=True)
        if not ranked and not shift and known:
            # When both special moves are veiled, a locked and unambiguous
            # illuminated first button is still a real basic attack. Require a
            # separate margin over every other owner's first-button artwork.
            i = int(scores[:, 0].argmax())
            ref = art.rows[i]
            owner = ref['owner']
            value = float(scores[i, 0])
            basic = lookup(owner, ref['name']) if owner in known else None
            if (basic and basic['kind'] == 'basic' and basic['slot'] == 1
                    and value >= .785 and _lit(crops[0], ref)
                    and all((c.mean() < 69 and np.mean(c < 92) > .82)
                            or ('stand_in' in weights() and
                                float(np.max(weights()['stand_in'] @ seal(image,x))) >= .945)
                            for c,x in zip(crops[1:], BUTTON_X[2:]))):
                other = max((float(scores[j, 0]) for j,r in enumerate(art.rows) if r['owner'] != owner), default=0.)
                if value - other >= .07:
                    return owner, {basic['name']:'1'}, {2,3}, 1
        if not ranked or len(ranked) > 1 and ranked[0][0] - ranked[1][0] < .075:
            return None
        _, owner, hits = ranked[0]
        self.form = forms.get(owner)
        # A strong, different title is not a license to restore an ordinary slot.
        for col in range(3):
            if col not in hits and maxes[col] >= .84:
                ref = art.rows[int(scores[:, col].argmax())]
                if ref.get('owner') and ref['owner'] != owner:
                    self.foreign.add(col+1)
        self.labels = {j+1: s["name"] for j,(_,_,s) in hits.items()}
        active, dark = {}, set()
        for col, (score, i, s) in hits.items():
            if s['kind'] == 'passive':
                continue
            if _lit(crops[col], art.rows[i]):
                active[s['name']] = str(col + 1)
            else:
                dark.add(col+1)
        return owner, active, dark, len(hits)

    def preview(self, vision, image, known):
        if (known & {'朽木露琪亚', '刻世命'} or command_menu(button_patches(image))
                or self.identify(vision.coach.menu.art, image, known)):
            return True
        return bool(self.identify(vision.coach.menu.art, image, known, shift=True))

    @staticmethod
    def lit_disk(image, x):
        disk = cv.cvtColor(image[433:464, x-15:x+16], cv.COLOR_BGR2GRAY)
        return bool(disk.mean() >= 73 and disk.std() >= 18 and np.percentile(disk, 88) >= 110)

    def restore(self, art, image, menu, xs, off, raw, labels, paths, badges):
        """Resolve a confirmed owner's bright disks. A replacement always wins over the slot."""
        if self.known_menu != menu:
            self.known_menu, self.paths = menu, {}
            self.menu_form = None
        owner = menu[3]
        fixed = fixed_slots(owner)
        prior = self.paths
        point = None
        positional = []
        for i, (x, tag) in enumerate(zip(xs, raw), 1):
            price, colour, claw = tag
            amount, tint, replaced = badges[i-1]
            if (i in off or i in self.foreign or claw or replaced or colour == 'red' or tint == 'red'
                    or price == '被动' or amount == '被动' or labels[i-1] in COSTS):
                prior.pop(i, None)
                continue
            if labels[i-1]:
                if paths.get(labels[i-1]) == str(i):
                    prior[i] = labels[i-1]
                continue
            if colour != 'gold' or not self.lit_disk(image, x):
                prior.pop(i, None)
                continue
            if owner in LEADERS:
                if i in prior and self.command_paths.get(i) == prior[i]:
                    labels[i-1] = prior[i]
                    paths[prior[i]] = str(i)
                continue
            if i not in fixed:
                continue
            name = fixed[i]['name']
            # A masked comparison is positive evidence, not a prerequisite for
            # positional recovery. A fourth button may have moved the other three.
            point = point or tip(image)
            if exposed(x, point) is not None:
                refs = [j for j,s in (self.indices or {}).get(owner, ()) if s['name'] == name]
                if refs and matches(image, x, point, art.references[refs]):
                    prior[i] = name
            if prior.get(i) != name:
                if len(xs) != 3 or not any(type(v) is int and 0 <= v <= 8 for v in (price, amount)):
                    continue
                positional.append(i)
            labels[i-1] = name
            paths[name] = str(i)
        return tuple(positional)

    def open_menu(self, menu, timer, repeated):
        # The round counter can catch up while the same countdown and row
        # are on screen. Retain only icon evidence, never an old price.
        previous = self.known_menu
        ticking = (type(timer) is int and type(self.menu_timer) is int
                   and 0 < timer <= self.menu_timer)
        reset = (type(timer) is int and type(self.menu_timer) is int and timer > self.menu_timer+2)
        self.menu_timer = timer
        if not repeated or not previous or not ticking:
            if previous and (not repeated or reset):
                self.paths.clear()
                self.menu_form = None
            return menu
        mid, turn, *identity = menu
        if (mid == previous[0] and tuple(identity) == previous[2:] and type(turn) is int
                and type(previous[1]) is int and turn == previous[1]+1):
            return previous
        return menu

    def covered_prices(self, image, xs, row, menu, repeated, live, labels, raw, badges):
        """Hold a verified digit through compression noise or a passing pointer."""
        prior = self.verified_prices if repeated else {}
        self.verified_prices = {}
        total = row.get('orbs', {}).get('ally')
        if type(total) is not int or row.get('fire_pending') or menu[1] is None:
            return
        key = menu + (total, row.get('false_fire') or 0, row.get('wish_orbs') or 0)
        point = None
        for i, label in enumerate(labels):
            amount, colour, claw = raw[i]
            value, tint, tile = badges[i]
            if (i+1 not in live or not label or label in COSTS or claw or tile
                    or colour != 'gold' or tint == 'red' or amount == '被动'):
                continue
            identity = key + (i, label)
            if type(value) is int and tint == 'gold':
                # Keep only the tiny digit patch in memory for this open menu.
                # A thin stroke can lose a few bright pixels in the next frame.
                chip = None
                if image is not None and i:
                    chip = image[464:478, xs[i]:xs[i]+10].copy()
                self.verified_prices[identity] = (value, chip)
                continue
            previous, chip = prior.get(identity, (None, None))
            if previous is None or amount not in (None, previous):
                continue
            if amount is None:
                same = (chip is not None and image is not None and chip.shape[:2] == (14, 10)
                        and max(cv.meanStdDev(chip)[1].ravel()) >= 12
                        and cv.matchTemplate(image[464:478, xs[i]:xs[i]+10], chip,
                                             cv.TM_CCOEFF_NORMED)[0, 0] >= .985)
                if not same:
                    point = point or tip(image)
                    if not point or abs(point[0]-xs[i]) > 18 or not 439 <= point[1] <= 477:
                        continue
            badges[i] = (previous, 'gold', False)
            self.verified_prices[identity] = (previous, chip)

    def update(self, vision, image, row, hud):
        stamp = row['timestamp']
        self.labels = {}
        self.form = None
        self.foreign.clear()
        if (row['scene'] != 'battle' or not player_menu(hud) or row.get('nonstandard') or
                row.get('detail') or row.get('auto') or not vision.coach.menu.art):
            self.last = None
            self.known_menu, self.paths = None, {}
            self.menu_form = self.menu_timer = None
            self.verified_prices.clear()
            self.meter.reset()
            return
        patches = button_patches(image)
        ally = {s['slot']: s for s in row['slots'] if s['slot'].startswith('ally-')}
        names = {k: s['unit'] for k, s in ally.items() if s.get('unit') and s.get('identity') and not s.get('conflict')}
        names.update({f'ally-{PICK[int(i)-1]}': n for i, n in row.get('picks', {}).get('ally', {}).items()
                      if n in HEROES and 1 <= int(i) <= 5})
        cmd = command_menu(patches)
        prior_master = vision.coach.seen_commander
        reuse = False
        if cmd:
            owner, paths, count = cmd
            key = (row.get('match_id'),owner)
            if self.command_key != key:
                self.command_key, self.command_paths = key, {}
            for label,position in paths.items():
                if position.isdigit() and 1 <= int(position) <= 3:
                    self.command_paths[int(position)] = label
        elif (prior_master and self.command_key == (row.get('match_id'),prior_master)
              and 1 in self.command_paths and row.get('countdown') and same_leader(patches, prior_master)):
            cmd = prior_master, {self.command_paths[1]:'1'}, 1
            reuse = True
        if cmd and self.command_paths:
            owner, paths, count = cmd
            paths = dict(paths)
            # The chosen pair stays fixed for the match. Recheck readiness
            # separately on every fresh menu, including after the cursor moves.
            for n,title in self.command_paths.items():
                if n>1 and illumination(image,BUTTON_X[n]) is True:
                    paths[title] = str(n)
            count = max(count,max(self.command_paths))
            cmd = owner,paths,count
            row['remembered_leader'] = reuse
        _, edge = edges_for(image)
        rims = coverage(edge, (BUTTON_X[-1], BUTTON_PITCH, BUTTON_Y, BUTTON_RADIUS))
        if cmd:
            owner, paths, count = cmd
            # A cool-down can hide the last icon, without changing its position.
            if count<3 and rims[3]>=.65:
                count = 3
            elif count<2 and rims[2]>=.65:
                count = 2
            answer = owner, paths, set(), 2
        else:
            count = 3
            answer = self.identify(vision.coach.menu.art, image, set(names.values()))
            if not answer and min(rims[:2]) >= .71:
                answer = self.identify(vision.coach.menu.art, image, set(names.values()), shift=True)
                if answer:
                    count = 4
        prior = self.last
        repeated = bool(prior and 0 < stamp-prior[0] <= .65 and same_buttons(patches, prior[1]))
        if (not answer and repeated and prior[2] and row.get('countdown') and
                prior[4] == (row.get('match_id'), row.get('turn')) and
                prior[2][0] in LEADERS and stamp-prior[5] <= 1.1):
            # A moving pointer may cover the only other recognizable commander spell.
            # Keep the proof of ownership. Revalidate each actual button below.
            count = prior[3]
            answer = prior[2][0], {}, set(), 1
        if not answer:
            # Even with no matching illustration, a separately verified owner
            # may still have a readable standard three-button menu.
            owner = row.get('actor')
            paths = row.get('skill_paths') or {}
            if (owner in ('朽木露琪亚', '刻世命') and row.get('countdown')
                    and names.get(row.get('actor_slot')) == owner and row.get('side') == 'ally'):
                # There is no public icon fingerprint for these two units. Require an identified
                # actor, a matching locked pick, an actual manual menu and a lit, non-passive disk.
                known = {s['name']: str(s['slot']) for s in skills_of(owner) if s['kind'] != 'passive'
                         and rims[s['slot']] >= .69 and self.lit_disk(image, BUTTON_X[s['slot']])}
                if known:
                    answer = owner, known, set(), 1
            elif (owner in HEROES and names.get(row.get('actor_slot')) == owner and row.get('panel_owner')
                  and row.get('side') == 'ally' and row.get('countdown')):
                answer = owner, {clean(k): v for k, v in paths.items()
                                 if str(v).isdigit() and lookup(owner, k) and
                                 1 <= int(v) <= count and
                                 vision.coach.menu.lit_button(image, owner, k, int(v))}, set(), 1
        self.last = (stamp, patches, answer, count, (row.get('match_id'), row.get('turn')),
                     stamp if answer and answer[3] >= 2 or not prior else prior[5])
        if not answer:
            return
        owner, paths, dark, count_hits = answer
        if count_hits == 1 and not (row.get('panel_owner') and owner == row.get('actor')) and not (
                repeated and prior[2] and prior[2][0] == owner):
            return
        if row.get('side') == 'enemy' and not row.get('countdown'):
            return
        if not row.get('countdown') and not (repeated and prior[2] and prior[2][0] == owner):
            return
        row['command_count'] = count
        if owner in LEADERS:
            key = 'ally-4'
        else:
            keys = [key for key, name in names.items() if name == owner and key != 'ally-4']
            key = keys[0] if len(keys) == 1 else None
            if (not key and row.get('actor') == owner and row.get('actor_slot') in keys
                    and row.get('panel_owner')):
                key = row['actor_slot']
            if not key and owner not in names.values():
                unknown = [k for k in ally if k not in names and k != 'ally-4']
                if len(unknown) == 1 and count_hits >= 2 and repeated:
                    key = unknown[0]
        if not key or key not in ally:
            row.update(actor=owner, side='ally', actor_slot=None)
            return
        seat = ally[key]
        if seat.get('conflict') or seat.get('unit') not in (None, owner):
            # The menu and the unique locked card agree, but a different
            # portrait drifted through this lane. Don't transfer its vitals.
            seat.update(registered=False, hp=None, shield=None)
        seat.update(unit=owner, identity=True, conflict=False, life='alive', life_proof='menu')
        orbs = row.setdefault('orbs', {})
        if orbs.get('ally') is None:
            fresh = read_orbs(image, vision.hud.recognize)
            if fresh.get('current') is None:
                fresh = hud_balance(image, vision.hud.recognize)
            if fresh and fresh.get('current') is not None:
                orbs['ally'] = fresh['current']
        xs = BUTTON_X if count == 4 else BUTTON_X[1:1+count]
        # The newest lower-HUD sample can still be obscured by a pointer.
        # Look a little farther back, never across a changed disk or menu.
        raw = read_badges(vision.coach.native, vision.viewport.rect, image, xs, vision.hud.recognize)
        witnesses = []
        for when, band in reversed(vision.coach.bands):
            if stamp-when < .034:
                continue
            if stamp-when > .235:
                break
            sample = band.previous(vision.coach.native, vision.viewport.rect, image, xs,
                                   vision.hud.recognize if not witnesses else None)
            if sample is None:
                break
            earlier, values = sample
            if not witnesses and cv.matchTemplate(image[429:466,405:625], earlier[429:466,405:625],
                                               cv.TM_CCOEFF_NORMED)[0,0] >= .91:
                self.meter.count(earlier, dict(row,timestamp=when))
            witnesses.append(values)
            if all(a[0] is not None and a==b for a,b in zip(raw, values)):
                break
        self.meter.count(image, row)
        off = dark | set(unavailable_buttons(image, count)) | set(hud.get('passive_slots', ()))
        for slot,x in enumerate(xs,1):
            ready = illumination(image,x)
            if ready is False:
                off.add(slot)
            elif ready and owner in LEADERS and slot not in hud.get('passive_slots', ()):
                off.discard(slot)
        lit = {i for i,x in enumerate(xs, 1) if i not in off and self.lit_disk(image, x)}
        # A verified button can be naturally dark. Its own reference is the
        # brightness threshold, with the separate cooldown veto still applied.
        lit.update(int(p) for p in paths.values() if str(p).isdigit() and int(p) not in off)
        row['passive_slots'] = tuple(hud.get('passive_slots', ()))
        self.notices.menu(image,vision.coach.native,vision.viewport.rect,xs,row,off,vision.hud.recognize)
        labels = [self.labels.get(i) for i in range(1,count+1)]
        for title,p in paths.items():
            if str(p).isdigit() and 0 < int(p) <= count:
                labels[int(p)-1] = title
        if row.get('panel_owner') and row.get('actor') == owner and row.get('actor_slot') == key:
            for name, path in (row.get('skill_paths') or {}).items():
                if name in COSTS and str(path).isdigit() and 1 < int(path) <= count:
                    labels[int(path)-1] = name
        menu = (row.get('match_id'), row.get('turn'), key, owner, count)
        paths = dict(paths)
        badges = self.meter.confirm(stamp, menu, raw, witnesses[0] if witnesses else None, witnesses[1:])
        # A slow capture can miss a few frames while a pointer covers one disk.
        # Require two fresh matches, an unchanged turn and a running clock.
        timer = row.get('countdown')
        if (not repeated and prior and .65 < stamp-prior[0] <= 1.6
                and menu == self.known_menu and count_hits >= 2
                and timer and self.menu_timer and 0 <= self.menu_timer-timer <= 2):
            repeated = same_buttons(patches, prior[1])
        keep_prices = repeated and not (timer and self.menu_timer and timer > self.menu_timer)
        identity = self.open_menu(menu, timer, repeated)
        row['by_position'] = self.restore(vision.coach.menu.art, image, identity, xs, off, raw, labels, paths, badges)
        self.covered_prices(image, xs, row, menu, keep_prices, lit-off, labels, raw, badges)
        # A red rim with a GOLD price is a partial deduction. Unlike a
        # dark disk with a prohibition mark, the original skill still works.
        partial = {i for i,(price,colour,claw) in enumerate(badges,1)
                   if row.get('false_fire') and colour == 'gold' and not claw
                   and type(price) is int and price > 0 and red_rim(image,xs[i-1])}
        row['partial_fire'] = tuple(sorted(partial))
        # A freshly observed passive badge can never represent an extra action.
        for i, (price, colour, claw) in enumerate(raw, 1):
            if (price == '被动' and not claw and colour != 'red' and not labels[i-1]
                    and owner in HEROES and i <= 3 and i not in fixed_slots(owner)):
                labels[i-1] = '被动'
                off.add(i)
        labels, prices, blocked, guesses, unsure = resolve(labels, badges, owner, row.get('false_fire'), lit)
        off.update(blocked)
        # Do not present the old spell while a new red tile is being verified.
        for i,(_,colour,claw) in enumerate(raw,1):
            if (claw or colour == 'red') and labels[i-1] != '诳默':
                off.add(i)
                unsure.add(i)
        row['button_titles'] = tuple(n or (self.command_paths.get(i) if owner in LEADERS else None)
                                     for i,n in enumerate(labels,1))
        row['estimated_slots'] = tuple(sorted(guesses))
        row['prices'] = {i: price for i, price in enumerate(prices, 1) if price is not None}
        # One visible digit can conflict with a rule estimate at the moment
        # the menu opens. It is evidence to wait, never a confirmed price.
        row['first_price_read'] = self.meter.first_read
        row['pending_prices'] = {i:n for i,(n,c,claw) in enumerate(raw,1)
                                 if type(n) is int and c=='gold' and not claw
                                 and i in lit-off and prices[i-1] is None}
        row['auxiliary'] = auxiliary(labels, lit-off, prices)
        replaced = {i for i, s in enumerate(labels, 1) if s in COSTS}
        # A pointer can hide the form for several frames without closing the
        # menu. Never bridge a change in owner, countdown, button row or stand-in.
        form_slot = fixed_slots(owner).get(3) if owner in FORMS else None
        if (form_slot and count >= 3 and labels[2] == form_slot['name']
                and 3 not in replaced | unsure | self.foreign):
            if self.form or not repeated:
                self.menu_form = self.form
            if self.menu_form:
                seat['button_form'] = self.menu_form
        else:
            self.menu_form = None
        row['ambiguous_aux'] = bool(unsure or replaced - {int(v) for _,v in row['auxiliary']})
        paths = {k: p for k,p in paths.items() if not str(p).isdigit() or int(p) not in replaced}
        available = {clean(title): str(path) for title, path in paths.items()
                     if str(path).isdigit() and int(path) not in off and lookup(owner, title)
                     and lookup(owner, title)['kind'] != 'passive'}
        known = {int(v) for v in available.values()} | {int(v) for _,v in row['auxiliary']}
        # A bright unreadable command must not turn an incomplete menu into a
        # definite recommendation. These indices feed the existing waiting view.
        row['unread_lit'] = tuple(sorted(i for i in lit-known if
            (i not in off or i in unsure) and i not in row.get('sealed_buttons', ())
            and not row.get('cooldowns', {}).get(i) and labels[i-1] != '被动'
            and (i not in range(1, 4) or owner in LEADERS or i in fixed_slots(owner)
                 or i in replaced or i in unsure)))
        row.update(side='ally', actor=owner, actor_slot=key, panel_owner=True, button_check=True,
                   available=available, disabled_buttons=tuple(sorted(off)), menu_hits=count_hits)
        row['lit_active'] = tuple([int(p) for t, p in available.items() if lookup(owner, t)['kind'] == 'active']
                                  + [int(p) for _, p in row['auxiliary']])
        if owner in LEADERS:
            vision.coach.seen_commander = owner


class FreshFates(Fates):
    def reset(self, mid):
        super().reset(mid)
        self.columns = Columns()

    @staticmethod
    def faint_shade(image, x, y, held=False):
        # A target ring can cover the head. Look for a vertical, translucent
        # violet body below it, rather than a few bright purple decorations.
        body = image[y+17:y+77, x+11:x+55]
        if body.shape[:2] != (60, 44):
            return False
        b, g, r = body.astype(np.int16).transpose(2, 0, 1)
        hue = (b >= g+6) & (r >= g+2) & (r <= b+10) & (b <= r+33) & (b > 57) & (b < 205)
        opaque = (b >= g+9) & (r >= g+5) & (r <= b+4) & (b <= r+20) & (b > 63) & (b < 188)
        if held:
            return hue[22:].sum() >= 48 and opaque.sum() >= 22 and hue.any(axis=1).sum() >= 19
        return (hue.sum() >= 132 and opaque.sum() >= 75 and hue.any(axis=1).sum() >= 35
                and hue[22:].sum() >= 54)

    def look(self, frame, native=None, rect=None):
        seen = super().look(frame, native, rect)
        if not seen:
            return seen
        plain = seen['shade']

        def shade(x, y):
            value = plain(x, y)
            if value is None or value >= SHADE:
                return value
            # Called for a missing bar only. The base tracker additionally
            # requires the host, three observations, and a settled formation.
            key = next((k for (layout, k), pos in self.lanes.home.items()
                        if layout == seen['layout'] and pos == (x, y)), None)
            lane = self.track.get(key, {})
            held = lane.get('fate') == 'merged'
            if (not lane.get('told') and 'present' in lane and self.last is not None
                    and (held or self.last-lane['present'] <= 3.)
                    and self.faint_shade(frame, x, y, held)):
                return SHADE
            return value
        seen['shade'] = shade
        return seen

    def step(self, t, seen, row):
        # No usable formation in this frame. Keep the previous conclusion
        # about life, but never project that frame's bar as freshly observed.
        if seen is None or row.get('detail'):
            for lane in self.track.values():
                lane['bar'] = lane['tomb'] = None
        else:
            self.columns.filter(seen,self)
        return super().step(t, seen, row)


class Observations(CoachReads):
    capture_band = Band

    def push_band(self, band, stamp):
        self.bands.append((stamp, band))

    def __init__(self, loadouts=None, corrections=None):
        super().__init__(loadouts, corrections)
        self.menu = CurrentMenu()
        self.fates = FreshFates()
        self.vitals = VitalSigns()
        self.phoenix = Phoenix()
        self.icons = FullIcons()
        self.tombs = {}
        self.panel_reader = Panel()
        self.bands = deque(maxlen=5)
        self.popups = Popups()
        self.native = None

    def scan_ban(self, vision, frame, stamp, scene, face):
        if scene not in ('draft', 'other') or scene == 'other' and face:
            return False
        ban = self.ban
        if vision.draft and vision.draft.last_count and ban.last_prompt < 0:
            return False
        # Once a real pick has been revealed, the prompt cannot be a ban in this match.
        if stamp-ban.last >= (.38 if ban.last_prompt >= 0 else 1.):
            ban.last = stamp
            if ban.duel_prompt(frame, vision.hud.recognize, HEROES,
                               vision.draft.read_frame if vision.draft else None):
                ban.last_prompt = ban.last_marker = stamp
            elif ban.last_prompt >= 0:
                ban.last_marker = ban.last_prompt = -10.
                ban.previous.clear()
        return ban.last_marker == stamp or 0 <= stamp-ban.last_prompt < .4

    def settlement(self, vision, frame, stamp, scene):
        # A result can only confirm a finish. Never run full-screen text
        # detection on a battle cut-in or a transient absence of the rail.
        if scene == 'result' or scene in ('battle', 'draft'):
            return super().settlement(vision, frame, stamp, scene)
        return None

    def read_resources(self, vision, frame, row, turn, stamp, open_menu):
        if row.get('panel') or stamp - self.last_orbs[0] >= 1.6:
            super().read_resources(vision, frame, row, turn, stamp, open_menu)
        elif 0 <= stamp-self.last_orbs[0] < .8 and self.last_orbs[1]:
            row['orbs']['ally'] = self.last_orbs[1].get('current')
            row['orb_progress'] = self.last_orbs[1].get('progress')

    def enrich(self, vision, frame, row, snap, seats, points, face, hud, reads=()):
        super().enrich(vision, frame, row, snap, seats, points, face, hud, reads)
        if row.get('scene')=='draft':
            accept_reveal(vision,row)
        self.observe_field(vision, frame, row, hud)

    def observe_field(self, vision, frame, row, hud):
        if row['scene'] == 'battle':
            rect = vision.viewport.rect
            if self.fates.mid!=row.get('match_id'):
                self.tombs.clear()
            def emblem(key, bar):
                when, seen, x, y = self.tombs.get(key, (-10., None, 0, 0))
                now = row['timestamp']
                # The freed unit and the tomb can appear at different heights
                # within the same second. A cached verdict follows its bar only.
                if 0<=now-when<1. and abs(x-bar[0])<=7 and abs(y-bar[1])<=5:
                    return seen
                if self.native is not None and self.native.shape[0]>=650:
                    seen = self.icons.wears(self.native, rect, bar[0], bar[1], 'buf304')
                    self.tombs[key] = now, seen, bar[0], bar[1]
                    return seen
                return None
            self.fates.observe(frame, row, self.friendly, self.native, rect, emblem)
            self.panel_reader.update(vision, frame, row, hud)
            self.vitals.confirm_actor(row, self.fates, self.friendly)
            landmarks = observe_rings(frame, row, self.fates)
            badges = self.vitals.marker_positions(frame, row, self.fates, landmarks)
            self.icons.observe(self.native, rect, row)
            corroborate(self.native, rect, row, self.icons, landmarks)
            self.vitals.reconcile(row, self.fates, badges)
            self.phoenix.observe(frame,row,self.fates)
            bars(frame, row, self.fates, self.native, rect)
            self.popups.check(vision, frame, row)


class Reader:
    def __init__(self, match, home, hz=HZ, device='cpu'):
        cv.setNumThreads(1)
        cv.ocl.setUseOpenCL(False)
        self.match = match
        db = ensure_offline(home)
        if device == 'auto':
            import json
            from alpha_catalog import ROOT
            defaults = json.loads((ROOT/'public-defaults.json').read_text('utf8'))
            if defaults.get('ocr_device') == 'cpu':
                device = 'cpu'
        if not bank():
            raise ValueError('识别特征不完整（G03）')
        if icon_data():
            bank_of(32)
            digit_bank()
        self.coach = Observations(gear_map(match.ours), match.corrections)
        self.vision = Vision(hz, rect=FULL, coach=self.coach, ocr_device=device, catalog_path=db)
        self.coach.menu.prepare(self.vision.catalog)
        if not self.vision.tracker or not self.vision.draft or not self.vision.ocr or not self.coach.menu.art:
            raise ValueError('识别组件未能初始化（G02）')
        self.vision.ocr.warmup()
        streamline(self.vision)
        self.field = Field(self)

    def read(self, image, seconds):
        self.coach.native = self.vision.draft.names.native = image
        try:
            row = self.field.read(image, seconds)
            if row is None:
                row = self.vision.step(image, seconds)
                self.field.bind(row)
            return row
        finally:
            self.coach.native = self.vision.draft.names.native = None

    def step(self, image, seconds):
        row = self.read(image, seconds)
        return row, self.match.step(row)

