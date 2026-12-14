"""Compare a live turn portrait to the confirmed pick cards from this match only."""
from collections import defaultdict

import cv2 as cv
import numpy as np

from draft_card_rows import card_row
from match_tracker import rail_face


class DraftPortraits:
    def __init__(self):
        self.match = None
        self.cards = defaultdict(list)

    def observe(self, match, stamp, frame):
        if self.match != match:
            self.match = match
            self.cards.clear()
        board = card_row(frame)
        if not board or not board["count"]:
            return
        for side in ("ally", "enemy"):
            for ordinal, (x, y, w, h) in enumerate(board[side][:board["count"]], 1):
                bank = self.cards[side, ordinal]
                if bank and (stamp-bank[-1][0] < .75 or len(bank) >= 4):
                    continue
                # Exclude gold frame and bottom rarity stars. Keep opponent and
                # unnamed portraits in the competition even without a label.
                margin = round(w*.05)
                crop = frame[y+margin:y+round(h*.88), x+margin:x+w-margin]
                if not crop.size:
                    continue
                gray = cv.cvtColor(crop,cv.COLOR_BGR2GRAY)
                if gray.std() < 18:
                    continue
                views = [cv.resize(gray,(s,s),interpolation=cv.INTER_LINEAR)
                         for s in (34,38,42,46,52,58)]
                bank.append((stamp,views))

    def identify(self, match, time, frames, locked):
        if match != self.match or not self.cards:
            return None
        votes = []
        # Distinct source frames; nearest-frame aliases may share an array.
        distinct = list({id(frame):frame for frame in frames}.values())
        for frame in distinct:
            portrait, kind = rail_face(frame)
            if portrait is None or kind != "enlarged":
                continue
            query = cv.resize(cv.cvtColor(portrait,cv.COLOR_BGR2GRAY),(48,48))[12:36,12:36]
            if query.std() < 18:
                continue
            ranks = []
            for key, gallery in self.cards.items():
                readings = []
                for stamp, views in gallery:
                    if stamp >= time-.25:
                        continue
                    score = max(cv.minMaxLoc(cv.matchTemplate(view,query,cv.TM_CCOEFF_NORMED))[1]
                                for view in views)
                    readings.append((score,stamp))
                if len(readings) >= 2:
                    # An obscured or transient preview cannot supply the
                    # second independent timestamp supporting a card match.
                    readings.sort(reverse=True)
                    ranks.append((readings[1][0],key,[t for _,t in readings[:2]]))
            ranks.sort(reverse=True)
            if len(ranks) < 3:
                continue
            best, key, sources = ranks[0]
            runner = ranks[1][0]
            if best >= .86 and best-runner >= .11:
                votes.append((key,best,runner,sources))
        if len(votes) < max(2,(len(distinct)+1)//2) or len({v[0] for v in votes}) != 1:
            return None
        (side, ordinal), score, runner, times = min(votes,key=lambda v:v[1]-v[2])
        picks = locked.get(side,{})
        name = picks.get(ordinal, picks.get(str(ordinal)))
        if side != "ally" or not name:
            return None
        return {"unit":name,"side":side,"ordinal":ordinal,"method":"confirmed_pick_card_to_enlarged_rail",
                "draft_frame_times_s":sorted(times),"support_frames":len(votes),"score":round(score,3),
                "next_card_score":round(runner,3)}
