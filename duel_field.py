"""Track the active battlefield independently of the expensive capture/draft search."""
import cv2 as cv
import numpy as np

from arena_seats import track_bands
from attention_clock import rail_sample
from battle_hud import orb_counter
from coach_field import detail_overlay
from coach_gust import read_queue
from decision_viewport import panel_strength
from duel_advisor import ORDER, PICK
from duel_book import NAMES, HEROES
from live_manual import player_menu, themed_countdown
from duel_readers import similarity
from cast_lifecycle import exit_dialog
from panel_profile import OPEN_RIM


class Field:
    """Fast, causal path for the time-critical skill menu. Exit on a lost HUD anchor."""
    def __init__(self, reader):
        self.reader = reader
        self.cached = {}
        self.faces = {}
        self.last_toggle = None
        self.last_check = self.last_idle = self.last_counter = -10.
        self.open = False
        self.timer = None
        self.mid = None
        self.mode = None
        self.preview = -10.
        self.released = -10.

    def bind(self, row):
        if row.get('match_id') != self.mid:
            self.__init__(self.reader)
            self.mid = row.get('match_id')
        if row['scene'] == 'battle' and not row.get('detail'):
            for s in row.get('slots', ()):
                key = s.get('slot')
                if (key in ORDER and s.get('identity') and not s.get('conflict')
                        and s.get('unit') in NAMES):
                    self.cached[key] = s['unit']

    def seats(self, v, image, stamp, active):
        match = self.reader.match
        picks = {'ally':{},'enemy':{}}
        slots = {}
        for i,key in enumerate(ORDER):
            team = key[:-2]
            j = i % 6
            token = match.manual.get(key)
            if not token and j < 5:
                token = match.picks[team][j]
            owner = match._name(token) or self.cached.get(key)
            if j == 5 and team == 'ally':
                owner = token or v.coach.seen_commander or owner
            if owner not in NAMES:
                owner = None
            if owner in HEROES and j < 5:
                picks[team][j+1] = owner
            slots[key] = dict(slot=key, unit=owner, identity=bool(owner), registered=False,
                              life=None, hp=None, shield=None, conflict=False)
        seats = []
        if active or stamp-self.last_idle >= .8:
            bands = track_bands(image)
            snap = v.tracker.snapshot()
            seats = v.geom.read(image,bands,snap,stamp)
            for s in seats:
                key = s.get('slot_id')
                if key not in slots or not s.get('registered') or not s.get('xy'):
                    continue
                slots[key].update(registered=True, position=s['xy'], hp=s.get('hp_ratio'),
                                  shield=s.get('shield_ratio'), life='alive')
            self.last_idle = stamp
        return list(slots.values()), picks, seats

    def hud(self, v, image, stamp, n, strength):
        menu = strength >= OPEN_RIM
        row = dict(panel=menu, frame=n)
        toggle = cv.cvtColor(image[419:454,14:76],cv.COLOR_BGR2GRAY)
        # Count only positive evidence of auto mode. Measure again immediately at a change.
        stale = stamp-self.last_check > 3.5
        changed = similarity(toggle,self.last_toggle) < .90
        if changed or stale or menu and not self.mode:
            self.last_check = stamp
            self.last_toggle = toggle
            text, conf = v.hud.recognize([cv.resize(image[419:454,14:76],(124,70),interpolation=cv.INTER_CUBIC)])[0][0]
            label = text.strip().replace(' ', '')
            if conf >= .75 and label in ('手动','自动'):
                self.mode = label
            elif changed:
                self.mode = None
        if self.mode:
            row['toggle'] = self.mode
            if self.mode == '自动':
                row['auto_cards'] = [True]
        if not menu:
            self.timer = None
            return row
        if self.mode == '自动':
            return row
        # Read the same timer only once. Don't use a previous numeral to approve another menu.
        digit = image[315:369,640:707]
        if self.timer and similarity(digit,self.timer[0]) > .98:
            timer = self.timer[1]
        else:
            timer = themed_countdown(image, v.hud.recognize)
            if not timer:
                s, score = v.hud.recognize([cv.resize(digit,(134,108),interpolation=cv.INTER_CUBIC)])[0][0]
                if score >= .72 and s.isascii() and s.isdecimal() and 1 <= int(s) <= 20:
                    timer = int(s)
            self.timer = digit.copy(), timer
        if timer:
            row['countdown'] = timer
        # A possession prompt changes the legal side of the action.
        if not self.open or stamp-self.last_counter >= 1.:
            self.last_counter = stamp
            word, conf = v.hud.recognize([cv.resize(image[366:423,640:844],(408,114))])[0][0]
            self.controlled = bool(conf >= .70 and ('控制敌方' in word or '控制对方' in word))
        row['controlled_enemy'] = getattr(self, 'controlled', False)
        return row

    @staticmethod
    def banners(v, image, n, seats):
        if not v.reads or not seats:
            return []
        from live_pipeline import active_banner
        reader = v.reads
        reader.sample(n, image, seats, False, v.hz, banner_limit=2)
        reader.pending = [pair for pair in reader.pending if pair[1]['channel'] == 'banner'][:2]
        reader.flush()
        result = []
        for label in reader.observations:
            if label['kind'] != 'skill' or label['channel'] != 'banner':
                continue
            active = [s for s in reader.words.get(label['name'], ())
                      if s[2] not in {'御魂', '被动', '幻境触发', '印记'}]
            if active:
                title = active_banner(label, active, n)
                result.append(v.turns.resolve_banner(title, n))
        reader.observations.clear()
        reader.scans.clear()
        return result

    def read(self, native, stamp):
        v = self.reader.vision
        coach = v.coach
        if v.presence.stage != 'battle' or v.mid != self.mid or self.reader.match.mid != v.mid:
            return None
        image = v.viewport.frame(native, stamp)
        af = orb_counter(cv.cvtColor(image,cv.COLOR_BGR2GRAY), v.templates) if 'battle_orbs' in v.templates else 0.
        if af < .71 or detail_overlay(image) or exit_dialog(image):
            self.open = False
            return None
        v.scene = 'battle'
        v.since_battle = coach.last_battle = stamp
        v.presence.observe(stamp, 'battle')
        v.presence.next_draft.clear()
        strength = panel_strength(image)
        n = round(stamp*v.hz)
        # During the slide-in the timer can precede the skill disks. A
        # single inexpensive sample avoids blocking the completed menu
        # on OCR of a moving image. Never delay an identifiable button row.
        if (not self.open and OPEN_RIM <= strength < .94 and stamp-self.preview > .8
                and not coach.panel_reader.preview(v, image, set(self.cached.values()))):
            self.preview = stamp
            self.timer = None
            transient = dict(scene='battle', match_stage='battle', match_id=v.mid, timestamp=stamp,
                        turn=v.turns.turn, panel=True, side='ally', actor=None, actor_slot=None,
                        slots=self.seats(v, image, stamp, False)[0], orbs={}, transitioning=True)
            coach.fates.apply(transient, special_only=True)
            return transient
        hud = self.hud(v,image,stamp,n,strength)
        manual = player_menu(hud)
        if self.open and not manual:
            self.released = stamp
        after = 0 <= stamp-self.released <= 1.25
        slots,picks,seats = self.seats(v,image,stamp,manual or after)
        roster = {s['unit'] for s in slots if s['unit']}
        face,points = rail_sample(image, v.icons, roster, refine_rim=True)
        if face and not face.get('action_class'):
            coach.identify_portrait(v.mid,face)
        turns = v.turns
        sample = dict(frame=n, seats=seats, scene_motion={}, target_beam=None)
        captions = self.banners(v, image, n, seats) if not manual else []
        turns.step(n,face,points,hud,sample,captions,v.mid)
        rail,front = read_queue(image,points,face,slots)
        row = dict(scene='battle', match_stage='battle', match_id=v.mid, timestamp=stamp, turn=turns.turn,
                   phase=turns.phase, panel=hud['panel'], countdown=hud.get('countdown'),
                   side='ally' if manual and hud.get('countdown') else turns.side,
                   actor=turns.actor if turns.actor in NAMES else None, actor_slot=None,
                   battle_confirmed=True, auto=self.mode=='自动', nonstandard=bool(hud.get('controlled_enemy')),
                   camera=v.geom.view, slots=slots, picks=picks, bans=dict(coach.ban.bans),
                   revealed_rounds=v.draft.last_count, rail=rail, rail_front=front,
                   orbs={}, orb_progress=None, soul_seals={}, actions=[dict(e) for e in turns.events])
        if row['actor'] and row['side']:
            keys = [s['slot'] for s in slots if s['unit'] == row['actor'] and s['slot'].startswith(row['side']+'-')]
            if len(keys) == 1:
                row['actor_slot'] = keys[0]
        if manual and (not self.open or not coach.last_menu):
            coach.last_orbs = (-10.,None)
            coach.wish_probe = None
        coach.last_menu = manual
        if manual or after:
            coach.read_resources(v,image,row,(v.mid,turns.turn),stamp,manual)
        # The lane tracker keeps a second, independent proof of life through occlusions.
        coach.observe_field(v,image,row,hud)
        if getattr(getattr(v,'gear',None),'art',None) is not None:
            coach.reactive.observe(image,row,v.gear.art)
        if row.get('panel_owner'):
            row['skill_paths'] = row.get('available',{})
            turns.actor = turns.player_actor = row['actor']
            if row.get('actor_slot'):
                self.cached[row['actor_slot']] = row['actor']
        coach.queue_faces.observe(image, row)
        coach.rail_witness.observe(image, row, coach.queue_faces)
        coach.observe_casts(v, image, row, captions)
        coach.manual_release.observe(image, row, turns, v.catalog, coach.queue_faces)
        turns.remember_panel(n,row)
        # Only confirmed captions or witnessed manual releases can enter
        # the ledger. No chosen recommendation is an observation.
        row['actions'] = [dict(e) for e in turns.events]
        self.open = manual
        v.previous = v.bands = None
        return row

