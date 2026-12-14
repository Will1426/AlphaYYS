"""Retrospective actor attribution within one battle. No fingerprints leave the replay."""
from collections import defaultdict
from itertools import combinations

import cv2 as cv
import numpy as np

from decision_evidence import active, edits
from panel_profile import BUTTON_Y, BUTTON_RADIUS
from replay_vision import cjk


def feature(image, size):
    small = cv.resize(image, size, interpolation=cv.INTER_AREA).astype(np.float32)
    small -= small.mean(axis=(0, 1), keepdims=True)
    norm = np.linalg.norm(small)
    return (small / norm).ravel() if norm > np.sqrt(small.size) * 5 else None


def fingerprint(frame, aligned, buttons):
    if not buttons:
        return None
    icons = []
    selected = None
    for b in buttons:
        if b.get("appearance") != "visible":
            continue
        x, y = int(b["x"]), int(b.get("y", BUTTON_Y))
        r = int(0.55 * b.get("radius_px", BUTTON_RADIUS))
        crop = aligned[max(0,y-r):y+r+1, max(0,x-r):x+r+1]
        if crop.shape[:2] != (2*r+1, 2*r+1):
            continue
        vec = feature(crop, (14, 14))
        if vec is not None:
            icons.append(vec)
            if b.get("selected"):
                selected = vec
    # Same normalized cut-in region as MatchTracker.actor. Local patches reduce
    # the influence of battlefield pixels outside the standing portrait.
    h, w = frame.shape[:2]
    cut = frame[round(.20*h):round(.60*h), round(.805*w):round(.935*w)]
    tiles = [feature(cell, (12, 12)) for band in np.array_split(cut, 3) for cell in np.array_split(band, 2, axis=1)]
    return (icons, tiles, selected) if len(icons) >= 2 else None


def pair_similarity(a, b):
    if a is None or b is None:
        return None
    icons = np.asarray(a[0]) @ np.asarray(b[0]).T
    # A grant or stance change can insert a slot. Require two different icons
    # to agree one-to-one, independent of their absolute screen positions.
    pairs = [float(icons[i,j]) for i,j in enumerate(icons.argmax(axis=1)) if icons[:,j].argmax()==i]
    stand = [float(x@y) for x,y in zip(a[1],b[1]) if x is not None and y is not None]
    if len(pairs)<2 or len(stand)<3:
        return None
    return sorted(pairs)[-2], float(np.median(stand))


def clusters(keys, scores):
    def sim(i,j):
        return scores.get(tuple(sorted((i,j))))
    def agreed(pair):
        return pair is not None and pair[0]>=.79 and pair[1]>=.55
    groups = [[i] for i in keys]
    for (i,j), pair in sorted(scores.items(),key=lambda entry:min(entry[1]),reverse=True):
        if not agreed(pair):
            continue
        a = next(g for g in groups if i in g)
        b = next(g for g in groups if j in g)
        if a is not b and all(agreed(sim(x,y)) for x in a for y in b):
            a.extend(b)
            groups.remove(b)
    return groups


def title_choices(event, catalog, owners):
    """One vote per turn. Repeated OCR of one animation does not add votes."""
    by_text = defaultdict(set)
    for owner in owners:
        for row in catalog.skills.get(owner, ()):
            if active(row) and row.get("availability") != "granted":
                by_text[cjk(row["name"])].add((owner,row["name"]))
    votes = {}
    for ob in event["decision_evidence"]["native_titles"]:
        text = ob["text"]
        if len(text)<2:
            continue
        scored = [(edits(text, key), key) for key in by_text if abs(len(text)-len(key))<=2]
        if not scored:
            continue
        best = min(d for d,_ in scored)
        if best > min(2,len(text)//2) or (best and (len(text)<3 or ob["score"]<.62)):
            continue
        found = {item for d,k in scored if d==best for item in by_text[k]}
        if len(found)!=1:
            continue
        candidate, = found
        quality = (best, -ob["score"])
        if candidate not in votes or quality<votes[candidate][0]:
            votes[candidate] = (quality, ob)
    return votes


class MatchActorClusters:
    def __init__(self):
        self.features = {}

    def observe(self, mid, time, frame, aligned, buttons):
        self.features[mid,round(time,3)] = fingerprint(frame, aligned, buttons)

    def resolve(self, events, catalog):
        by_match = defaultdict(dict)
        for e in events:
            mid=e["match"].get("match_id")
            if mid is not None:
                by_match[mid][e["time_s"]] = e
        for mid, turns in by_match.items():
            sims = {pair: score for pair in combinations(sorted(turns),2)
                    if (score:=pair_similarity(*(self.features.get((mid,t)) for t in pair))) is not None}
            for group in clusters(turns, sims):
                if len(group)<2:
                    continue
                rows = [turns[t] for t in sorted(group)]
                anchors = {e["actor"] for e in rows if e.get("actor")}
                if any(any((pair:=sims.get(tuple(sorted((t,other))))) is not None
                           and pair[0]>=.79 and pair[1]>=.55
                           for t in group)
                       for other in turns if other not in group):
                    # Non-transitive bridge: the same observation fits two incompatible panels.
                    continue
                allies = {n for e in rows for n in e["match"]["roster"]["ally"]}
                locked = {n for e in rows for n in e["match"].get("locked_picks",{}).get("ally",{}).values()}
                if len(locked)==5:
                    allies = locked | {n for n in allies if catalog.units.get(n,{}).get("role")=="onmyoji"}
                # A draft preview by itself is not an anchor. An unanchored
                # cluster must have title support in two independent turns.
                votes = [title_choices(e,catalog,allies | anchors) for e in rows]
                owners = {n for n in allies if sum(any(k[0]==n and v[0][0]<=1 for k,v in hits.items())
                                                   for hits in votes)>=2}
                candidates = anchors | owners
                if len(candidates)!=1:
                    continue
                name, = candidates
                if len(locked)==5 and name not in allies:
                    continue
                pair_scores=[sims[tuple(sorted(pair))] for pair in combinations(group,2)]
                anchor_times=[e["time_s"] for e in rows if e.get("actor")==name]
                title_times=[e["time_s"] for e,hits in zip(rows,votes)
                             if any(key[0]==name and read[0][0]<=1 for key,read in hits.items())]
                for e,hits in zip(rows,votes):
                    e["decision_evidence"]["actor_cluster"] = {"unit":name,"turns_s":sorted(group),
                        "source":"within_match_portrait_icons_and_titles","retrospective":True,
                        "min_two_icon_similarity":round(min(p[0] for p in pair_scores),3),
                        "min_portrait_similarity":round(min(p[1] for p in pair_scores),3),
                        "anchored_turns_s":anchor_times,"supporting_title_turns_s":title_times}
                    if not e.get("actor"):
                        e["actor"] = name
                        e["retrospective_buttons"] = e.get("pre_turn_alternatives_by_actor",{}).get(name)
                    if e.get("skill") or not hits:
                        continue
                    options = [(v[0],k[1],v[1]) for k,v in hits.items() if k[0]==name]
                    options.sort(key=lambda o:o[:2])
                    if not options or (len(options)>1 and options[0][0][0]==options[1][0][0]):
                        continue
                    rank,skill,ob = options[0]
                    if rank[0]>1:
                        selected=self.features[mid,e["time_s"]][2]
                        corroborating=[self.features[mid,other_event["time_s"]][2] for other,other_event in zip(votes,rows)
                                       if other is not hits and (name,skill) in other and other[name,skill][0][0]<=1]
                        if selected is None or not any(v is not None and selected@v>=.79 for v in corroborating):
                            continue
                    row=next(r for r in catalog.skills[name] if r["name"]==skill)
                    side=e.get("selected_target_side")
                    if side and row["scope"] in {"ally","enemy"} and side!=row["scope"]:
                        continue
                    e["skill"],e["skill_method"] = skill,"within_match_cluster_title"
                    e["decision_evidence"]["matched_title"] = ob
