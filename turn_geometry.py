"""Match-wide fixed commander seats and within-strike physical damage sharing."""
from collections import Counter, defaultdict
from math import dist

from catalog_time_rift import GUARDIAN_TITLES
from replay_vision import cjk


def lock_commanders(raw,report,catalog):
    allowed={name for name,u in getattr(catalog,"units",{}).items() if u.get("role")=="onmyoji"}
    facts=defaultdict(lambda:defaultdict(list))
    def note(mid,side,name,source,frame):
        if side in {"ally","enemy"} and name in allowed:facts[mid,side][name].append((source,frame))
    for match in report.get("matches",()):
        for side,name in (match.get("confirmed_masters") or {}).items():
            note(match["match_id"],side,name,"verified_match_lineup",None)
    for event in report.get("events",()):
        match=event.get("match",{});mid=match.get("match_id")
        for seat in match.get("slots",()):
            side=seat.get("side")
            if seat.get("slot_id")==f"{side}-4" and seat.get("name_source") and seat.get("hp_anchor_observed"):
                note(mid,side,seat.get("unit"),"registered_commander",round(event["time_s"]*raw["fps"]))
    from attention_clock import side_of
    for turn in raw["turns"]:
        side=side_of(turn)
        votes=Counter(turn.get("names",{})).most_common(2)
        if votes and votes[0][1]>=2 and (len(votes)==1 or votes[0][1]>=3*votes[1][1]):
            note(turn["match_id"],side,votes[0][0],"current_rail_portrait",turn["start_frame"])
    owners=defaultdict(set)
    for name,skills in catalog.skills.items():
        for s in skills:owners[cjk(s["name"])].add(name)
    frame_match={s["frame"]:s["match_id"] for s in raw["samples"]}
    title_frames=defaultdict(set)
    for obs in raw["reads"]:
        side=obs.get("side");word=cjk(obs.get("raw") or "")
        if (obs.get("kind")!="skill" or not word or word!=cjk(obs.get("name") or "") or obs.get("score",0)<.90 or
                not obs.get("localized_to_bar") or obs.get("slot_id")!=f"{side}-4" or not obs.get("registered")):continue
        names=owners.get(word,set())
        if word in GUARDIAN_TITLES and (not names or names=={GUARDIAN_TITLES[word][0]}):
            name=GUARDIAN_TITLES[word][0];source="guardian_response"
        elif len(names)==1 and names<=allowed:name=next(iter(names));source="exclusive_commander_title"
        else:continue
        mid=frame_match.get(obs["frame"])
        if mid is not None:title_frames[mid,side,name,source].add(obs["frame"])
    for (mid,side,name,source),frames in title_frames.items():
        if len(frames)>=2:note(mid,side,name,source,sorted(frames)[1])
    locks={}
    for key,names in facts.items():
        if len(names)!=1:continue
        name,observations=next(iter(names.items()))
        anchors=[f for _,f in observations if f is not None]
        locks[key]={"unit":name,"sources":sorted({s for s,_ in observations}),"first_frame":min(anchors,default=None)}
    for sample in raw["samples"]:
        for seat in sample["seats"]:
            side=seat.get("side")
            if seat.get("slot_id")!=f"{side}-4":continue
            if seat.get("unit") and seat["unit"] not in allowed:seat.update(unit=None,name_source=None)
            lock=locks.get((sample["match_id"],side))
            if lock:
                seat.update(unit=lock["unit"],name_source="match_commander_lock",
                            identity_retrospective=lock["first_frame"] is None or sample["frame"]<lock["first_frame"])
    return [{"match_id":mid,"side":side,"slot_id":f"{side}-4",**lock} for (mid,side),lock in sorted(locks.items())]


def guard_intercept(samples,release,actor_side,step,fps):
    camp={"ally":"enemy","enemy":"ally"}.get(actor_side)
    if not camp:return None
    def bars(s):
        return [r for r in s["seats"] if r.get("side")==camp and not r.get("projected") and
                r.get("hp_ratio") is not None and r.get("xy")]
    before=[s for s in samples if release-3*step<=s["frame"]<release]
    after=[s for s in samples if release<=s["frame"]<=release+round(1.45*fps)]
    if len(before)<2 or not after:return None
    old=before[-1]
    early={r["slot_id"]:r for r in bars(before[-2]) if r.get("registered")}
    home={r["slot_id"]:r for r in bars(old) if r.get("registered") and r.get("slot_id") in early and
          dist(r["xy"],early[r["slot_id"]]["xy"])<=5 and
          abs(r["hp_ratio"]-early[r["slot_id"]]["hp_ratio"])<.025}
    if len(home)<3:return None
    def near(rows,xy,r):
        return [v for v in rows if dist(v["xy"],xy)<=r]
    def stationary(seat,rows):
        direct=near(rows,seat["xy"],7)
        return direct[0] if len(direct)==1 else None
    def damaged(base,actual):
        return (base["hp_ratio"]-actual["hp_ratio"]>=.045 and
                abs((base.get("track_px") or 66)-(actual.get("track_px") or 66))<=8)
    results={}
    for i,sample in enumerate(after):
        if sample.get("scene_motion",{}).get("kind") in {"camera_pan","field_motion"}:return None
        rows=bars(sample)
        moved=[k for k,r in home.items() if not near(rows,r["xy"],17)]
        if len(moved)!=1:continue
        source=moved[0];guard=home[source]
        for key,rear in home.items():
            if key==source or dist(rear["xy"],guard["xy"])<47:continue
            stayed=stationary(rear,rows)
            if not stayed or not damaged(rear,stayed):continue
            cluster=[r for r in near(rows,rear["xy"],45) if 8<dist(r["xy"],rear["xy"]) and
                     all(dist(r["xy"],h["xy"])>12 for h in home.values()) and damaged(guard,r)]
            if len(cluster)!=1:continue
            guest=cluster[0]
            if guest.get("registered") and guest.get("slot_id")!=source:continue
            if not any(stationary(v,rows) for k,v in home.items() if k not in (source,key)):continue
            for nxt in after[i+1:]:
                if nxt["frame"]-sample["frame"]>fps:break
                if nxt.get("scene_motion",{}).get("kind") in {"camera_pan","field_motion"}:break
                target=stationary(rear,bars(nxt));returned=stationary(guard,bars(nxt))
                if not target or not returned or not damaged(rear,target) or not damaged(guard,returned):continue
                if abs(guest["hp_ratio"]-returned["hp_ratio"])>.065:continue
                results[source,key]={"kind":"damage_share","mechanism":"薙魂/援护","side":camp,
                    "protector_slot":source,"protector":guard.get("unit"),"primary_slot":key,"primary":rear.get("unit"),
                    "xy":rear["xy"],"name_source":rear.get("name_source"),"approach_xy":guest["xy"],
                    "frames":[old["frame"],sample["frame"],nxt["frame"]]}
                break
    return next(iter(results.values())) if len(results)==1 else None
