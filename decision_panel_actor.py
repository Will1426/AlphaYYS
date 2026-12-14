"""Short-lived panel fingerprints linked to independent title OCR within one battle."""
from math import isfinite

import cv2 as cv
import numpy as np

from decision_evidence import repeated_banner, title_owners
from panel_profile import button_art_crop
from replay_vision import cjk


def panel_signature(frames, panel):
    """Describe two ordinally verified buttons using only their pre-click interiors."""
    by_slot = {b["slot"]: b for b in panel if b.get("slot")}
    frames = [f for f in frames if f is not None and f.shape[:2] == (480, 852)]
    if len(frames) < 2 or not {1, 2} <= by_slot.keys():
        return None
    vectors = []
    for ordinal in (1, 2):
        button = by_slot[ordinal]
        vectors_for_frames = []
        for f in frames:
            interior = cv.cvtColor(button_art_crop(f,button), cv.COLOR_BGR2GRAY)
            cells = cv.resize(interior.astype(np.float32), (10, 10), interpolation=cv.INTER_AREA).ravel()
            if cells.std() < 8:
                continue
            cells -= cells.mean()
            vectors_for_frames.append(cells / np.linalg.norm(cells))
        if len(vectors_for_frames) < 2:
            return None
        average = np.median(vectors_for_frames, axis=0)
        norm = np.linalg.norm(average)
        if norm < .75:
            return None
        average /= norm
        if sum(np.dot(frame, average) >= .92 for frame in vectors_for_frames) < 2:
            return None
        vectors.append(average)
    return tuple(vectors)


class PanelActorMemory:
    """Neither fingerprints nor skill choices are transferred between matches."""

    def __init__(self, catalog):
        self.catalog = catalog
        self.match_id = None
        self.anchors = {}

    def _use_match(self, match_id):
        if self.match_id != match_id:
            self.match_id = match_id
            self.anchors.clear()

    def remember(self, match_id, time_s, signature, owner, skill, method, selected, observations, fps=30.,
                 visual_evidence=None):
        self._use_match(match_id)
        if (match_id is None or signature is None or not owner or not skill or not selected
                or title_owners(self.catalog).get(cjk(skill)) != {owner}):
            return
        # Two native samples of the same unique banner must corroborate this turn.
        matched = [o for o in observations if o.get("text") == cjk(skill) and o.get("score", 0) >= .75
                   and o.get("box") and isfinite(o.get("offset", float("nan"))) and o["offset"] > 0]
        cut_in=(visual_evidence or {}).get("draft_to_cut_in",{}).get("unit")
        if method=="selected_button_and_scope" and cut_in==owner:
            origin="draft_cut_in_and_selected_skill"
            available=time_s
        elif method=="native_title" and any(o["score"]>=.85 for o in matched) and repeated_banner(matched,fps):
            origin="native_title"
            available=time_s+max(o["offset"] for o in matched)
        else:
            return
        history = self.anchors.setdefault(owner, [])
        history.append((time_s, available, signature,origin))
        del history[:-12]

    def identify(self, match_id, time_s, signature, candidates):
        self._use_match(match_id)
        if signature is None or match_id is None:
            return None
        ranking = []
        for owner, history in self.anchors.items():
            if owner not in candidates:
                continue
            matches = []
            for action_s, available_s, previous,origin in history:
                if available_s >= time_s - .25:
                    continue
                similarities = [float(np.clip(a @ b, -1., 1.)) for a, b in zip(signature, previous)]
                matches.append((sum(similarities)/len(similarities), min(similarities), action_s, similarities,origin))
            if matches:
                ranking.append((*max(matches), owner))
        if not ranking:
            return None
        ranking.sort(reverse=True)
        best, weaker, anchor_s, scores, origin, name = ranking[0]
        runner = ranking[1][0] if len(ranking) > 1 else None
        if best < .91 or weaker < .85 or (runner is not None and best-runner < .10):
            return None
        method=("prior_same_match_title_and_two_preclick_buttons" if origin=="native_title" else
                "prior_same_match_draft_cut_in_and_two_preclick_buttons")
        return {"unit": name, "method": method,"anchor_evidence":origin,
                "source_time_s": anchor_s, "score": round(best, 3), "source_slots": [1, 2],
                "slot_similarities": [round(s, 3) for s in scores],
                "next_owner_score": None if runner is None else round(runner, 3)}
