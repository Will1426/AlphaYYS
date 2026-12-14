"""Boundaries measured in capture time; zero confirmed cards is a valid draft row."""

DRAFT_GRACE = 4.0
LOADING_GRACE = 12.0
BATTLE_GRACE = 2.5


def visible_stage(scene, count=None, ban=False):
    if scene == "battle":
        return "battle"
    if scene == "draft" or count is not None or ban:
        return "draft"
    return None


class MatchPresence:
    def __init__(self):
        self.stage = "waiting"
        self.last_seen = None
        self.card_count = None
        self.exit_dialog = False
        self.next_draft = []

    def admit_draft(self, stamp, candidate, *, arena=False):
        """Require a sustained new selection screen before discarding a live battle."""
        if self.stage != "battle" or not candidate or arena:
            self.next_draft.clear()
            return self.stage != "battle" or not candidate
        if self.next_draft and stamp-self.next_draft[-1] > 1.:
            self.next_draft.clear()
        if not self.next_draft or stamp > self.next_draft[-1]:
            self.next_draft.append(stamp)
        return len(self.next_draft)>=3 and stamp-self.next_draft[0]>=.45

    def observe(self, stamp, scene, count=None, ban=False, *, dialog=False, settled=False):
        stage = visible_stage(scene, count, ban)
        if self.stage == "draft" and (scene in ("result", "lobby") or settled):
            return "draft_exit"
        if self.stage == "battle":
            if settled or scene in ("result", "lobby") or (self.exit_dialog and not stage and not dialog):
                return "battle_exit"
            if dialog:
                self.exit_dialog = True
                self.last_seen = stamp
                return None
        if stage:
            self.stage, self.last_seen, self.exit_dialog = stage, stamp, False
            if count is not None:
                self.card_count = count
        else:
            return self.expired(stamp)
        return None

    def expired(self, stamp):
        if self.last_seen is None:
            return None
        # The five-card row vanishes several seconds before a usable battlefield.
        grace = LOADING_GRACE if self.card_count == 5 else DRAFT_GRACE
        if self.stage == "draft" and stamp - self.last_seen > grace:
            return "draft_exit"
        if self.stage == "battle" and stamp - self.last_seen > BATTLE_GRACE:
            return "battle_exit"
        return None


class DraftRollback:
    """Three uninterrupted opening-row readings following a confirmed multi-card row."""
    def __init__(self, count=None):
        self.had_multiple = count is not None and count >= 2
        self.opening = []

    def observe(self, stamp, frame, count):
        if self.had_multiple and count in (0, 1):
            self.opening.append((stamp, frame, count))
            return len(self.opening) == 3
        self.opening.clear()
        if count is not None and count >= 2:
            self.had_multiple = True
        return False


class ClearedScreen:
    """After a manual clear, wait for evidence that the old screen has actually changed."""
    def __init__(self, presence, confirmed_count=None):
        self.stage = presence.stage
        self.last_seen = presence.last_seen
        self.outside = False
        self.rollback = DraftRollback(presence.card_count if confirmed_count is None else confirmed_count)

    def still_visible(self, stamp, scene, count, ban, frame):
        stage = visible_stage(scene, count, ban)
        self.outside = stage is None
        if scene in ("result", "lobby") or stage and stage != self.stage:
            self.rollback.opening.clear()
            return False
        reopened = self.rollback.observe(stamp, frame, count if self.stage == "draft" else None)
        if stage:
            self.last_seen = stamp
            return not reopened
        grace = DRAFT_GRACE if self.stage == "draft" else BATTLE_GRACE
        return self.last_seen is not None and stamp - self.last_seen <= grace
