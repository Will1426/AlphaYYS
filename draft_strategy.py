"""Order-aware live drafting using only local builds, visible cards and recorded lines."""
from collections import Counter
from dataclasses import replace

from ladder_profiles import PROFILES
from ladder_recall import orb_provider
from match_actions import bans_of


def continuations(rows, draft, own, available):
    """Match unordered visible multisets but preserve the guide's next unplayed card.

    Matching convention: https://docs.yysrank.win/docs/tool/editor/
    Local wins supply the lines. Repeated games never multiply one opening's bonus.
    """
    seen, rivals = Counter(own), Counter(filter(None, draft.enemy))
    exact, clean = set(), set()
    for row in rows:
        if row.get("result") != "win":
            continue
        bans = bans_of(row.get("bans"))
        same = draft.has_ban and draft.bans[1] and bans.get("enemy") == draft.bans[1]
        if not same and any(bans.values()):
            continue
        picks = row.get("picks") or {}
        line, enemy = picks.get("ally") or (), picks.get("enemy") or ()
        if len(line) != 5 or not all(line) or draft.excluded.intersection((*line, *enemy)):
            continue
        if not seen <= Counter(line) or not rivals <= Counter(enemy):
            continue
        missing = Counter(line) - seen
        if not missing or not missing <= available:
            continue
        skip = seen.copy()
        for name in line:
            if skip[name]:
                skip[name] -= 1
            else:
                (exact if same else clean).add(name)
                break
    return exact or clean


def role(name):
    p = PROFILES.get(name)
    return p.role if p else "other"


# Tactical signals exposed by a reveal. The counter tags themselves live in ladder_profiles.
_SIGNALS = {
    "鬼王酒吞童子": ("推条",), "禅心云外镜": ("拉条", "驱散"),
    "妖琴师": ("拉条",), "阎魔": ("控制",), "大夜摩天阎魔": ("控制",),
    "八岐大蛇": ("拉条",), "神无月": ("续航",), "蝉冰雪女": ("复活", "控制"),
    "祸津神": ("肉队",), "笼梦祸津神": ("肉队",), "白藏主": ("肉队",),
    "梦山白藏主": ("肉队",), "灼华桃花妖": ("复活",),
    "龙珏": ("群攻", "爆发"), "百羽凤凰火": ("群攻", "控制"),
    "天照": ("群攻", "爆发"), "平将门": ("爆发", "单体"),
    "茨木童子": ("爆发", "单体"), "须佐之男": ("爆发", "单体"),
}


def signals(name):
    return _SIGNALS.get(name, {"damage": ("爆发",), "control": ("控制",),
                               "fast": ("拉条",)}.get(role(name), ()))


def supply(w):
    return w.species == "神无月" or orb_provider(w.species, "")


def counters(name, threats):
    profile = PROFILES.get(name)
    return tuple(t for t in profile.counters if t in threats) if profile else ()


class PickPlan:
    """One simultaneous pick. Opponent replies can only occupy later free seats."""
    def __init__(self, advisor, draft):
        self.draft = draft
        self.pos = draft.ally.index(None)
        self.slots = [i for i, token in enumerate(draft.ally) if token]
        self.known = advisor.resolve(draft.ally)
        self.own = [w.species for w in self.known]
        used = {w.key for w in self.known}
        self.pool = [w for w in advisor.live_pool if w.key not in used and
                     w.species not in draft.excluded and w.soul != "待配御魂"]
        if any(n in draft.excluded or not advisor.model_for(n) for n in self.own):
            self.pool.clear()
        self.lines = continuations(advisor.experience.rows, draft, self.own,
                                   Counter(w.species for w in self.pool))
        self.pool.sort(key=lambda w: advisor.preference(w.key))
        self.threats = {t for n in draft.enemy if n for t in signals(n)}
        self.later = [i for i in range(self.pos+1, 5) if not draft.enemy[i]]
        self.replies = Counter(n for _, team in advisor.templates for n in team
                               if n not in draft.excluded and n not in draft.enemy and advisor.model_for(n))
        self.cover = {w.species: self._responses(w.species) for w in self.pool}
        self.needs_fire = not any(map(supply, self.known))
        self.needs_damage = not any(role(n) == "damage" for n in self.own)
        self.has_speed = any(role(n) == "fast" for n in self.own)
        self.base = set(advisor.base) - draft.excluded

    def _responses(self, name):
        if not self.later:
            return ()
        exposure = signals(name)
        return tuple(n for n, _ in self.replies.most_common() if counters(n, exposure))[:3]

    def policy(self, w):
        """Small-sample ordering prior in score units, never added to the displayed result."""
        name, kind = w.species, role(w.species)
        reactive = counters(name, self.threats)
        early = (1., .78, .35, 0., 0.)[self.pos]
        risk = early * (1. if self.draft.has_ban else .72)
        bias = 0.
        reason = "看对位"
        if kind == "damage" and risk:
            bias -= risk * (.16 + .035 * len(self.cover[name]))
            reason = "提前亮输出"
        elif kind in ("support", "fast") and early:
            bias += risk * (.09 + .04 * (name in self.base))
            reason = "保留变阵空间"
            if kind == "fast" and not self.has_speed:
                bias += .035 * early
            if w.soul == "火灵" and not any(v.soul == "火灵" for v in self.known):
                bias += .035 * early
        if self.needs_fire and supply(w):
            bias += (.015, .055, .12, .08, .10)[self.pos]
            reason = "补供火或减耗"
        if self.needs_damage and kind == "damage" and self.pos >= 2:
            bias += (.03, .06, .18)[self.pos-2]
            reason = "补输出"
        if reactive:
            bias += (.025 + .018 * self.pos) * len(reactive)
            reason = "应对" + "、".join(reactive)
        if name in self.lines:
            bias += .025
            reason += "·参考本地胜局"
        if name in self.own:
            bias -= .09
        return bias, reason

    def complete(self, choice, branch):
        by_seat = dict(zip(self.slots, self.known))
        by_seat[self.pos] = choice
        threats = self.threats.copy()
        for i in range(5):
            # The opposing card on this hand is still hidden. Only an earlier
            # simulated reveal can affect our subsequent, as-yet-unlocked picks.
            if i and branch.enemy[i-1] and not self.draft.enemy[i-1]:
                threats.update(signals(branch.enemy[i-1]))
            if i in by_seat:
                continue
            used = {u.key for u in by_seat.values()}
            names = {u.species for u in by_seat.values()}
            roles = {role(n) for n in names}
            fire = any(map(supply, by_seat.values()))
            def fit(w):
                kind = role(w.species)
                return (w.species not in names,
                        kind == "damage" and "damage" not in roles,
                        supply(w) and not fire,
                        kind == "fast" and "fast" not in roles,
                        kind == "control" and "control" not in roles,
                        len(counters(w.species, threats)),
                        w.species in self.base)
            by_seat[i] = max((w for w in self.pool if w.key not in used), key=fit)
        return tuple(by_seat[i] for i in range(5))

    def lineups(self):
        if len(self.pool) + len(self.known) < 5:
            return
        for choice in self.pool:
            yield choice, self.complete(choice,self.draft), self.draft.commander or "神乐", None

    def branch(self, name, j):
        replies = self.cover[name]
        stride = 2 if self.draft.has_ban else 3
        if not replies or j % stride != 1:
            return self.draft
        enemy = list(self.draft.enemy)
        enemy[self.later[0]] = replies[(j // stride) % len(replies)]
        return replace(self.draft, enemy=tuple(enemy))
