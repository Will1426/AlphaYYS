import cv2 as cv
import numpy as np
from coach_capsules import Formation, LAYOUTS, associate, capsules, four_ko, partial, shield_strip



def detail_overlay(frame):
    """Skill inspection is a dark, text-filled card with hard vertical edges."""
    gray=cv.cvtColor(frame[40:426,232:614],cv.COLOR_BGR2GRAY)
    inside=gray[:,24:355]
    dark=(inside<65).mean(axis=1)
    # Require both vertical boundaries and an icon-sized coloured patch
    # or several rows of light text. A dim cut-in is not an overlay.
    edge=((gray[:,24:30].mean(1)<59)&(gray[:,348:355].mean(1)<59)
          & ((gray[:,:13].mean(1)>75)|(gray[:,369:].mean(1)>75)))
    text=((inside>113).sum(1)>18)&(dark>.56)
    starts=np.flatnonzero((dark>.94)&(np.roll(dark,3)<.7))
    return any(i+77<len(gray) and (dark[i:i+76]>.54).sum()>=59
               and edge[i:i+76].sum()>30 and text[i:i+76].sum()>10 for i in starts)



def friendly_bars(frame):
    points=capsules(frame,"ally")
    group=max((associate(points,layout,"ally") for layout in LAYOUTS),key=len)
    return {i:(x,y,round(hp*61),round((1-hp)*61)) for i,(x,y,hp,_) in group.items()}



def critical_tail(frame, xy):
    """A very short enemy bar can lose its red edges on a bright background.

    Require a red taper or a pale end-cap before the long, recessed empty
    run on two adjacent scanlines. Only veto absence at an existing anchor.
    """
    x, y = xy
    if x<0 or y<6 or x+62>frame.shape[1] or y+7>frame.shape[0]:
        return False
    b,g,r = cv.split(frame[y-6:y+7,x:x+62].astype(np.int16))
    red = (r>117)&(r-g>=52)&(r-b>=59)
    cap = (r>=195)&(g>150)&(b>112)&(r-b>=30)
    empty = (r<97)&(g<74)&(b<67)&(r>g+5)
    # A dim patch or a red buff icon above the bar cannot supply this rim.
    gray = (r+2*g+b)//4
    line = gray[3:-3,21:60]
    rim = (gray[:-6,21:60]>line+15)&(gray[6:,21:60]>line+15)
    end = (red[3:-3,1:10].sum(1)>=2)&(cap[3:-3,8:19].sum(1)>=2)
    # At a few pixels of fill, only the tapered start may remain.
    taper = ((red[3:-3,1:10].sum(1)>=2)&(red[3:-3,1:10].sum(1)<=4)
             &(empty[3:-3,11:60].sum(1)>=45)
             &(r[3:-3,1:10].max(1)>r[3:-3,20:56].mean(1)+50))
    hit = (end|taper)&(empty[3:-3,21:60].sum(1)>=35)&(rim.sum(1)>=32)
    return bool((hit[1:]&hit[:-1]).any())



class FriendlyLife:
    """Track both teams on the same calibrated court, independently of rail IDs."""
    def __init__(self):
        self.formation=Formation()
        self.state={}
        self.last=None
        self.held_until=-1.
        self.art_until=-1.
        self.normal_until=-1.
        self.four_until=-1.
        self.ally_four=None
        self.flank_votes={}
        self.last_dream=-100.
        self.extra=None
        self.banner_vote=None
        self.badge_vote=None
        self.badge_history={}
        self.columns={}
        self.survey={}
        self.joint={}
        self.announced={}
        self.pending_lanes=None

    def banner(self,frame,row,cards):
        from coach_capsules import ko_pair,ko_badges
        if row.get("scene")!="battle" or not cards:
            return
        badges=ko_badges(frame)
        if badges:
            t=row["timestamp"]
            prev=self.badge_vote
            self.badge_vote=(t,badges)
            if prev and prev[1]==badges and 0<t-prev[0]<=.55:
                row["ko_badges"]=badges
                for seat in row["slots"]:
                    key=seat["slot"]
                    if (key in badges and seat.get("identity") and not seat.get("conflict")
                            and not seat.get("registered") and key!=row.get("actor_slot")
                            and key not in row.get("rail_witness",())):
                        self.announced[key]=seat["unit"]
                        self.badge_history[key]=(t,seat["unit"])
                        self.state.setdefault(key,dict(seen=False)).update(dead=True,hits=0,gap=0.)
                        seat.update(life="dead",life_proof="ko_banner",hp=None,shield=None,registered=False)
        pair=ko_pair(frame,cards)
        if not pair:
            return
        key=pair[1]
        t=row["timestamp"]
        old=self.banner_vote
        self.banner_vote=(t,pair)
        if not old or old[1]!=pair or not 0<t-old[0]<.6:
            return
        row["ko_pair"]=pair
        seat=next((s for s in row["slots"] if s["slot"]==key),None)
        item=self.state.get(key)
        if (not seat or not seat.get("identity")
                or seat.get("conflict") or seat.get("registered") or row.get("actor_slot")==key
                or key in row.get("rail_witness",())):
            return
        self.announced[key]=seat["unit"]
        self.state.setdefault(key,dict(seen=False)).update(dead=True,hits=0,gap=0.)
        seat.update(life="dead",life_proof="ko_banner",hp=None,shield=None,registered=False)

    def _summon(self,row,bars,stamp):
        owners={"千姬":"海原贝戟","雪御前":"龙胆蓝璃"}
        choices=[s for s in row["slots"] if s["slot"].startswith("enemy-")
                 and s.get("identity") and not s.get("conflict") and s.get("life")!="dead"
                 and s.get("unit") in owners]
        points=[p for p in getattr(self.formation,"points",{}).get("enemy",())
                if 458<=p[0]<=477 and 180<=p[1]<=213 and p not in bars.values()]
        if len(choices)!=1 or len(points)!=1 or len(bars)<2 or self.formation.tinted:
            self.extra=None
            return
        x,y,hp,_=points[0]
        seat=choices[0]
        key=(seat["slot"],seat["unit"])
        old=self.extra
        self.extra=key,stamp,x,y
        if old and old[0]==key and 0<stamp-old[1]<=.55 and abs(x-old[2])<=5 and abs(y-old[3])<=6:
            row["summons"]=[dict(owner=key[0],unit=key[1],name=owners[key[1]],hp=round(hp,3),
                                 position=[x+33,y])]

    def _displaced(self,frame,side,i,xy,bars):
        # A shifted or nearly empty capsule is counterevidence to absence,
        # never a replacement HP measurement. Don't borrow another lane.
        x,y=xy
        for p in getattr(self.formation,"points",{}).get(side,()):
            if p in bars.values() or abs(p[0]-x)>18:
                continue
            if i in (3,4):
                front=(p[1]<300 if side=="ally" else p[1]>141)
                if front!=(i==3):
                    continue
            if abs(p[1]-y)<=(90 if side=="ally" else 39):
                return True
        if side=="ally":
            # A one-pixel orange tip is below the normal fill detector.
            # Look for the complete dark tube and its left rim across a
            # vertical shift, not a bright or dark spot in isolation.
            b,g,r=cv.split(frame[max(0,y-32):y+33,x-7:x+69].astype(np.int16))
            tube=(r<105)&(g<80)&(b<74)&(r>g+4)
            line=(tube[:,18:65].sum(1)>=43)&(g[:,:16].max(1)>145)
            if np.any(line[:-2]&line[1:-1]&line[2:]):
                return True
            for off in (-6,6,-12,12,-18,18):
                if 8<y+off<frame.shape[0]-8 and partial(frame,side,(x,y+off)):
                    return True
        return False

    def _remember_flanks(self, previous, anchors, stamp):
        # A pan during an attack resets the pixel counters. Keep geometry
        # separately for a wounded outside lane. Never carry HP into a row.
        if len(anchors) != 6:
            return
        for i in (1,6):
            item=self.state.get(f"ally-{i}")
            if (item and item["seen"] and not item["dead"] and item.get("hp",1.)<.5
                    and "xy" in item and stamp-item.get("last_ok",-100.)<=5.):
                item["return_view"]=(stamp,previous,anchors.copy(),item["xy"])

    def _returned_flank(self,item,bars,stamp):
        memo=item.get("return_view")
        if not memo or len(bars)!=5:
            return None
        when,layout,anchors,xy=memo
        if layout!=self.formation.layout or not 0<stamp-when<=30:
            return None
        if all(abs(anchors[j][0]-x)<=16 and abs(anchors[j][1]-y)<=9
               for j,(x,y,_,_) in bars.items()):
            return xy

    def _four_missing(self,frame,groups,row,stamp):
        """A count never identifies a victim. Require a previously fixed lane for each loss."""
        if row.get("phase")=="cast_animation" and four_ko(frame):
            self.four_until=stamp+1.5
        if stamp>self.four_until or stamp<=self.held_until or len(groups["ally"])<4:
            return set()
        visible=set(groups["enemy"])
        if len(visible) not in (1,2):
            return set()
        recent={int(k[-1]):v for k,v in self.state.items() if k.startswith("enemy-") and v["seen"]
                and not v["dead"] and 0<=stamp-v.get("last_ok",-100.)<=4.}
        missing=recent.keys()-visible
        if not visible<=recent.keys() or len(missing)!=4:
            return set()
        if any(partial(frame,"enemy",recent[i]["xy"]) for i in missing):
            return set()
        return missing

    def update(self,frame,row,reads):
        stamp=row["timestamp"]
        if stamp==self.last:
            self._apply(row)
            return
        self.pending_lanes=None
        delta=0. if self.last is None else stamp-self.last
        if delta<=0 or delta>1.25:
            for item in self.state.values():
                item.update(gap=0.,hits=0)
            delta=0.
            self.four_until=-1.
        self.last=stamp
        if any(r.get("name") in ("归源术","雷冢","幻化","离殇","川怒") for r in reads):
            self.held_until=stamp+3.
        motion=(row.get("scene_motion") or {}).get("kind")
        clear=row.get("phase")!="exit_dialog" and motion!="camera_pan"
        if row.get("panel") and not row.get("auto"):
            self.art_until=stamp+1.35
        if clear:
            previous=self.formation.layout
            previous_allies=self.formation.anchors["ally"]
            groups,ready=self.formation.observe(frame)
            if previous is not None and (self.formation.layout!=previous or self.formation.relocated):
                self._remember_flanks(previous,previous_allies,stamp)
                for item in self.state.values():
                    item.update(gap=0.,hits=0,seen=False)
                    item.pop("xy",None)
                    item.pop("strip",None)
                self.four_until=-1.
            # The coarse colour detector also sees gold scenery. A normal
            # arrangement of *both* teams overrides a spurious reverse vote.
            if ready and len(groups["ally"])>=2 and len(groups["enemy"])>=2:
                self.normal_until=stamp+.9
            if stamp<=self.normal_until:
                row["camera"]="ally_near"
            clear=ready and row.get("camera")=="ally_near"
        if not clear:
            for item in self.state.values():
                item.update(gap=0.,hits=0)
            self._apply(row)
            return
        self._summon(row,groups["enemy"],stamp)
        missing=self._four_missing(frame,groups,row,stamp) if motion!="field_motion" else set()
        for seat in row["slots"]:
            key=seat["slot"]
            side,_,index=key.partition("-")
            if side not in groups or index not in ("1","2","3","4","5","6"):
                continue
            i=int(index)
            bars=groups[side]
            other=groups["enemy" if side=="ally" else "ally"]
            item=self.state.setdefault(key,dict(hits=0,seen=False,gap=0.,dead=False))
            obstructed=side=="ally" and i==6 and stamp<=self.art_until
            four=side=="enemy" and i in missing
            reliable=(len(bars)>=3 or len(bars)>=2 and len(other)>=3 or four)
            if i in bars:
                x,y,hp,_=bars[i]
                old=item.get("xy")
                consistent=old and abs(x-old[0])<=15 and abs(y-old[1])<=9
                strip=shield_strip(frame,x,y)
                previous_strip=item.get("strip")
                item["strip"]=strip
                item["hits"]=item["hits"]+1 if consistent else 1
                item["xy"]=x,y
                item["gap"]=0.
                if item["hits"]>=3 and reliable and not obstructed:
                    item["seen"]=True
                    item["last_ok"]=stamp
                    item["verified_xy"]=(x,y)
                    item.pop("rail_dispute", None)
                    item.pop("return_view", None)
                    if item["dead"]:
                        item["dead"]=False
                        seat["revival_seen"]=True
                if consistent and not item["dead"] and not seat.get("conflict"):
                    pos=seat.get("position")
                    if not pos or abs(pos[0]-(x+33))>14 or abs(pos[1]-y)>8:
                        seat["shield"]=None
                    if strip is not None and previous_strip is not None and abs(strip-previous_strip)<=.07:
                        seat["shield"]=strip
                    seat.update(registered=True,position=[x+33,y],hp=round(hp,3))
                    item["hp"]=hp
            else:
                item["hits"]=0
                item.pop("strip",None)
                # An unrelated short coloured stripe may have a generic nearest
                # seat. It must not supersede this lane or produce an HP drop.
                if item["seen"]:
                    seat.update(hp=None,shield=None,registered=False)
                # Count a missing lane again only after all five neighbours
                # independently return to their previous screen coordinates.
                xy=item.get("xy") if item["seen"] else self._returned_flank(item,bars,stamp)
                if (self.formation.tinted or obstructed or stamp<=self.held_until or motion=="field_motion"
                        or not xy or seat.get("conflict")):
                    item["gap"]=0.
                    continue
                if side=="enemy" and item.get("hp",1.)<=.35 and critical_tail(frame,item["xy"]):
                    item["gap"]=0.
                    if not item["dead"]:
                        seat["lane_trace"]=[item["xy"][0]+33,item["xy"][1]]
                    continue
                if not four and self._displaced(frame,side,i,xy,bars):
                    item["gap"]=0.
                    if item["dead"] and side!="ally":
                        # A fragment is enough to defer a new KO, but gold
                        # floor lines alone cannot revive a confirmed ally.
                        # A real bar, actor menu or rail witness can.
                        item.update(dead=False,rail_dispute=True)
                        seat.update(life="unknown",life_proof="rail_conflict")
                    continue
                if not reliable or partial(frame,side,xy):
                    item["gap"]=0.
                    continue
                # Losing a full bar under the rear commander, or in a
                # summoner's crowded lane, is not evidence of a lethal hit.
                if (side=="enemy" and not four and len(bars)<3 and item.get("hp",1.)>=.97
                        and (i in (3,4) and (7-i) in bars
                             or seat.get("unit") in ("千姬","雪御前"))):
                    item["gap"]=0.
                    continue
                item["gap"]+=min(.5,delta)
                # A prior wound and four other anchors distinguish a casualty
                # after an area hit from a covered or newly shifted lane.
                wounded=item.get("hp",1.)<.65 and len(bars)>=4
                delay=.55 if four else 2.2 if wounded else 4. if i in (4,6) else 3.
                if item["gap"]>=delay:
                    item["dead"]=True
        if motion!="field_motion":
            self._survey(groups,stamp)
        self.pending_lanes=(groups,stamp,delta,motion)
        self._apply(row)
        if any(s.get("unit")=="神无月" and s["slot"].startswith("ally-") for s in row["slots"]):
            from coach_casts import read_dream
            read_dream(frame,row,groups["ally"])
            if any(s.get("dream_charges") for s in row["slots"]):
                self.last_dream=stamp
        # A cast can outlast the next portrait. Ask for one short settling
        # period, never copy the previous turn's charges into the new snapshot.
        recent_dream=0.<stamp-self.last_dream<5.
        incomplete=any(len(groups[side])+1<sum(
            k.startswith(side+"-") and v["seen"] and not v["dead"] for k,v in self.state.items())
            for side in groups)
        if row.get("panel") and (missing or recent_dream or incomplete):
            row["lane_pending"]=True

    def settle_sparse(self,frame,row,declared=()):
        # update() runs before the hand/holder and the waiting portraits
        # have been read. Do not count the frame twice or use a prior view.
        pending,self.pending_lanes=self.pending_lanes,None
        if not pending or pending[1]!=row["timestamp"] or row.get("scene")!="battle":
            self.ally_four=None
            self.flank_votes.clear()
            return
        self._late_casualties(frame,row,*pending,declared=declared)
        groups,stamp,_,motion=pending
        self._friendly_four(frame,row,groups,stamp,motion,declared)
        self._last_flanks(frame,row,groups,stamp,motion,declared)
        self._joint_losses(frame,row,groups,stamp,motion,declared)

    def _last_flanks(self,frame,row,groups,stamp,motion,declared):
        """Track the last wounded flanks even when nobody gets another menu."""
        previous,self.flank_votes=self.flank_votes,{}
        bars=groups.get("ally",{})
        if (4 not in bars or len(bars)>2 or row.get("panel") or row.get("auto")
                or row.get("detail") or row.get("nonstandard") or row.get("camera")!="ally_near"
                or motion in ("field_motion","camera_pan") or self.formation.tinted
                or stamp<=max(self.art_until,self.held_until) or not row.get("picks",{}).get("ally")
                or sum(bool(self.state.get(f"ally-{n}",{}).get("dead")) for n in (1,2,3,5,6))<3):
            return
        def aligned(side,i):
            anchor=self.formation.anchors[side].get(i)
            x,y,*_=groups[side][i]
            return anchor and abs(x-anchor[0])<=12 and abs(y-anchor[1])<=10
        if (not all(aligned("ally",i) for i in bars)
                or sum(bool(aligned("enemy",i)) for i in groups["enemy"])<4):
            return
        for seat in row["slots"]:
            key=seat["slot"]
            if key not in ("ally-1","ally-6") or int(key[-1]) in bars:
                continue
            item=self.state.get(key,{})
            xy=item.get("verified_xy")
            if (not xy or not item.get("seen") or item.get("dead") or item.get("rail_dispute")
                    or key in declared or key in row.get("rail_witness",()) or key==row.get("actor_slot")
                    or seat.get("registered") or not seat.get("identity") or not seat.get("unit")
                    or seat.get("conflict") or seat.get("life_proof")=="menu"
                    or not 0<stamp-item.get("last_ok",-100.)<=8 or item.get("hp",1.)>=.5
                    or stamp-item.get("last_portrait",-100.)<4
                    or partial(frame,"ally",xy) or self._displaced(frame,"ally",int(key[-1]),xy,bars)):
                continue
            token=(key,seat["unit"],self.formation.layout)
            old=previous.get(token)
            start,n=(old[0],old[2]+1) if old and 0<stamp-old[1]<=.55 else (stamp,1)
            self.flank_votes[token]=start,stamp,n
            if n>=5 and stamp-start>=1.75 and stamp-item["last_ok"]>=2:
                item.update(dead=True,hits=0)
                seat.update(life="dead",life_proof="lane",hp=None,shield=None,registered=False)
                row.setdefault("joint_ko",[]).append(key)

    def _friendly_four(self,frame,row,groups,stamp,motion,declared):
        """Confirm a wipe of the four remaining fighters, even without our turn."""
        old,self.ally_four=self.ally_four,None
        bars=groups.get("ally",{})
        if (set(bars)!={4} or len(groups.get("enemy",{}))<3 or self.formation.tinted
                or stamp<=max(self.held_until,self.art_until) or motion in ("field_motion","camera_pan")
                or row.get("panel") or row.get("detail") or row.get("nonstandard")
                or not four_ko(frame)):
            return
        # The one surviving centre bar must be the same commander as before
        # the hit. Never shift a surviving centre fighter into that seat.
        anchor=self.formation.anchors["ally"].get(4)
        if not anchor or abs(bars[4][0]-anchor[0])>12 or abs(bars[4][1]-anchor[1])>10:
            return
        victims=[]
        for seat in row["slots"]:
            key=seat["slot"]
            if not key.startswith("ally-") or key[-1] not in "12356":
                continue
            item=self.state.get(key,{})
            if item.get("dead"):
                continue
            xy=item.get("verified_xy")
            if (not xy or not item.get("seen") or not 0<=stamp-item.get("last_ok",-100.)<=4.5
                    or not seat.get("identity") or not seat.get("unit") or seat.get("conflict")
                    or key in declared or key in row.get("rail_witness",()) or key==row.get("actor_slot")
                    or partial(frame,"ally",xy) or any(abs(x-xy[0])<=18 and abs(y-xy[1])<=40
                        for x,y,*_ in self.formation.points["ally"])):
                return
            victims.append(seat)
        if len(victims)!=4:
            return
        keys=tuple((s["slot"],s["unit"]) for s in victims)
        self.ally_four=(stamp,keys)
        if not old or old[1]!=keys or not 0<stamp-old[0]<=.55:
            return
        for seat in victims:
            key=seat["slot"]
            self.state[key].update(dead=True,hits=0,gap=0.)
            self.announced[key]=seat["unit"]
            seat.update(life="dead",life_proof="ko_banner",hp=None,shield=None,registered=False)
            row.setdefault("joint_ko",[]).append(key)

    def _survey(self, groups, stamp):
        """Keep geometry across cuts, never copy stale vitals into the battle."""
        anchors=self.formation.anchors
        support={i:(x,y) for i,(x,y,*_) in groups["ally"].items()
                 if i in anchors["ally"] and abs(anchors["ally"][i][0]-x)<=15
                 and abs(anchors["ally"][i][1]-y)<=15}
        if len(support)<3 or self.formation.tinted:
            return
        # Foreground movement can shift the enemy rear line vertically by
        # more than the generic tracker permits. Require a repeat sighting
        # in the same column, plus a completely independent friendly row.
        layout=self.formation.layout
        if layout is None:
            return
        points=self.formation.points["enemy"]
        for i,(x,_) in enumerate(LAYOUTS[layout]["enemy"],1):
            if i==4:
                continue
            hits=[p for p in points if abs(p[0]-x)<=20]
            if len(hits)!=1:
                continue
            a,b,hp,_=hits[0]
            prev=self.columns.get(i)
            consecutive=(prev and prev[1]==layout and 0<stamp-prev[0]<=.55
                         and abs(a-prev[2])<=13 and abs(b-prev[3])<=7)
            self.columns[i]=(stamp,layout,a,b)
            if consecutive:
                self.survey[i]=stamp,layout,(a,b),hp,support

    def _joint_losses(self,frame,row,groups,stamp,motion,declared):
        """Reconfirm a lost flank only with positive anchors on both teams."""
        holder=row.get("actor_slot")
        visible=row.get("rail_witness") or ()
        if (not row.get("panel") or not row.get("panel_owner") or holder not in {f"ally-{i}" for i in range(1,7)}
                or row.get("auto") or row.get("detail") or row.get("nonstandard")
                or row.get("camera")!="ally_near" or self.formation.tinted
                or motion in ("field_motion","camera_pan") or stamp<=self.held_until
                or len(set(visible))<4 or not (row.get("picks") or {}).get("ally")):
            self.joint.clear()
            return
        friendly,hostile=groups["ally"],groups["enemy"]
        def agrees(reference,group):
            return sum(i in reference and abs(reference[i][0]-x)<=14
                       and abs(reference[i][1]-y)<=14 for i,(x,y,*_) in group.items())
        anchors=self.formation.anchors
        home=(1<=len(friendly)<=2 and agrees(anchors["ally"],friendly)==len(friendly)
              and agrees(anchors["enemy"],hostile)>=4 and int(holder[-1]) in friendly)
        # A short central bar is a depth reference only. Never use it to
        # decide which of two stacked units died or to assign their HP.
        middle=self.survey.get(3)
        enemies=[k for k in visible if k.startswith("enemy-")]
        # One surviving commander in the rear is consistent with the sole
        # central bar. It cannot establish the fate of either central seat.
        rear_only=False
        if enemies==["enemy-4"] and middle and len(set(visible))>=5:
            centre=LAYOUTS[middle[1]]["enemy"]
            y=middle[2][1]
            rear_only=abs(y-centre[3][1])<abs(y-centre[2][1])
        away=(not hostile and len(friendly)>=4 and middle
              and middle[1]==self.formation.layout and stamp-middle[0]<=32
              and critical_tail(frame,middle[2]) and len(visible)>len(set(visible))
              and (not enemies or rear_only)
              and not row.get("summons") and (row.get("picks") or {}).get("enemy"))
        votes={}
        for seat in row["slots"]:
            key=seat["slot"]
            item=self.state.get(key)
            # A generic declared defeat may already have been downgraded to
            # unknown by _apply(). It is not evidence of survival. Allow
            # independent geometry to re-prove it; an explicit revival or
            # replacement (or an untyped protected seat) remains a veto.
            protected=key in declared and not (isinstance(declared,dict)
                       and declared[key]=="defeated" and seat.get("life")=="unknown")
            if (not item or protected or key in visible or key==holder or item.get("dead")
                    or seat.get("registered") or seat.get("conflict") or not seat.get("identity")
                    or not seat.get("unit") or seat.get("life_proof")=="menu"
                    or stamp-item.get("last_portrait",-100.)<8 or key[-1:] not in "1256"):
                continue
            i=int(key[-1])
            side=key.split("-")[0]
            if home and side=="ally" and i!=6 and i not in friendly:
                badge=self.badge_history.get(key)
                known=bool(badge and badge[1]==seat["unit"] and
                           max(item.get("last_ok",-1),item.get("last_portrait",-1))<badge[0])
                if not known and (item.get("rail_dispute") or item.get("hp",1.)>=.2
                        or not 10<stamp-item.get("last_ok",-100.)<=25):
                    continue
                xy=item.get("verified_xy")
                delay=.75
            elif away and side=="enemy" and i in self.survey:
                when,layout,xy,hp,support=self.survey[i]
                if (layout!=self.formation.layout or not 5<stamp-when<=30 or hp>.35
                        or agrees(support,friendly)<3 or item.get("rail_dispute")
                        or not item.get("seen") or seat["unit"]=="千姬"):
                    continue
                delay=3.
            else:
                continue
            if (not xy or self._displaced(frame,side,i,xy,groups[side])
                    or partial(frame,side,xy) or (side=="enemy" and critical_tail(frame,xy))):
                continue
            old=self.joint.get(key)
            same=old and old[2]==holder and 0<stamp-old[1]<=.55
            start,count=(old[0],old[3]+1) if same else (stamp,1)
            votes[key]=(start,stamp,holder,count)
            if stamp-start>=delay and count>=4:
                item.update(dead=True,hits=0)
                item.pop("rail_dispute",None)
                seat.update(life="dead",life_proof="lane",hp=None,shield=None,registered=False)
                row.setdefault("joint_ko",[]).append(key)
        self.joint=votes

    def _late_casualties(self,frame,row,groups,stamp,delta,motion,declared=()):
        # A multi-KO may leave too few bars to recalibrate. Only retain a
        # recently wounded, individually registered lane in the SAME view.
        # Independent anchors, a manual holder and an empty rail history
        # are required. A missed reading or a pan restarts the interval.
        bars=groups["ally"]
        for seat in row["slots"]:
            key=seat["slot"]
            if not key.startswith("ally-") or key not in self.state:
                continue
            item=self.state[key]
            old=item.pop("sparse",None)
            if (key in declared or key in row.get("rail_witness",()) or seat.get("life_proof")=="menu"
                    or not item.get("seen") or not item.get("xy") or item.get("dead")
                    or not seat.get("identity") or seat.get("conflict") or not row.get("picks",{}).get("ally")
                    or stamp<=self.held_until or self.formation.tinted or motion=="field_motion"
                    or not 0<delta<=.55 or row.get("actor_slot")==key or key=="ally-6"
                    or not row.get("panel") or row.get("auto") or not row.get("actor_slot")
                    or not 1<=len(bars)<=2 or int(key[-1]) in bars
                    or len(groups["enemy"])<2 or item.get("hp",1.)>=.35
                    or not 2<stamp-item.get("last_ok",-100.)<=25 or item.get("rail_dispute")
                    or stamp-item.get("last_portrait",-100.)<4):
                continue
            xy=item["xy"]
            if self._displaced(frame,"ally",int(key[-1]),xy,bars) or partial(frame,"ally",xy):
                continue
            # A previously fixed friendly lane and two enemies anchor this view.
            # The same hand must account for the entire absence interval.
            aligned=True
            for i,(x,y,_,_) in bars.items():
                known=self.formation.anchors["ally"].get(i)
                peer=self.state.get(f"ally-{i}",{})
                recent=peer.get("verified_xy") if (peer.get("seen") and not peer.get("dead")
                        and stamp-peer.get("last_ok",-100.)<=25) else None
                if not any(p and abs(x-p[0])<=12 and abs(y-p[1])<=10 for p in (known,recent)):
                    aligned=False
                    break
            if not aligned:
                continue
            holder=row["actor_slot"]
            same=bool(old and 0<stamp-old[1]<=.55 and old[2]==holder)
            start=old[0] if same else stamp
            # The shorter confirmation requires a long absence, a critical
            # wound and four opposing bars for the entire confirmation.
            dense=len(groups["enemy"])>=4 and item["hp"]<.2 and stamp-item["last_ok"]>10
            since=(old[3] if same and old[3] is not None else stamp) if dense else None
            item["sparse"]=start,stamp,holder,since
            if stamp-start>=2. or (since is not None and stamp-since>=1.):
                item["dead"]=True
                seat.update(life="dead",life_proof="lane",hp=None,shield=None,registered=False)

    def _apply(self,row):
        for seat in row["slots"]:
            item=self.state.get(seat["slot"])
            if not item or not (item["seen"] or item["dead"]):
                continue
            # A camera shift invalidates pixel anchors, not the locked KO.
            # Three positive registered sightings still reopen the lane.
            if item["dead"]:
                seat.update(life="dead",life_proof="lane",hp=None,shield=None,registered=False)
            elif item["hits"]>=3:
                seat.update(life="alive",life_proof="lane")
            elif seat.get("life")=="dead":
                # A missing portrait is not independent proof of a death.
                seat["life"]="unknown"

    def respect_announcements(self,row):
        # Don't let the generic nearest-colour tracker assign a neighbour's
        # bar to the announced casualty after a cut. Trust a returning actor,
        # a re-registered lane, or repeated rail disagreement.
        for seat in row.get("slots",()):
            key=seat["slot"]
            if key not in self.announced:
                continue
            proof=seat.get("life_proof")
            if (seat.get("unit")!=self.announced[key] or seat.get("conflict") or
                    proof=="menu" or (proof=="lane" and seat.get("life")=="alive")
                    or key in row.get("rail_disputes",())):
                self.announced.pop(key,None)
            elif seat.get("identity"):
                seat.update(life="dead",life_proof="ko_banner",registered=False,hp=None,shield=None)

    def verify_rail(self, row, declared=()):
        """A repeated waiting portrait disputes a missing lane, never supplies HP."""
        visible = set(row.get("rail_witness", ()))
        pulse = row.get("rail_blink")
        if pulse and pulse.get("unit"):
            visible.add(pulse["slot"])
        for seat in row.get("slots", ()):
            key = seat["slot"]
            item = self.state.get(key)
            # The rightmost friendly bar is under the portrait throughout
            # a manual menu. An unanchored tracker's stale label is no KO.
            if (key == "ally-6" and row.get("panel") and not row.get("auto")
                    and key not in declared and seat.get("life") == "dead"
                    and not seat.get("life_proof") and not seat.get("registered")
                    and seat.get("hp") is None and not (item or {}).get("dead")):
                seat.update(life="unknown", life_proof="occluded")
            if item and key in visible:
                item["last_portrait"]=row.get("timestamp",self.last if self.last is not None else -100.)
                item.pop("sparse",None)
            if (not item or key in declared or seat.get("conflict") or seat.get("hp") == 0):
                continue
            if seat.get("registered"):
                # A stray HUD stripe can be "registered" by the generic
                # tracker even after the rail disputed a KO. Wait for the
                # lane reader to corroborate it before restoring any vitals.
                if not item.get("rail_dispute") or item.get("hits",0)>=3:
                    continue
                seat.update(registered=False, position=None)
            if key in visible:
                item["gap"] = 0.
                if item.get("dead") and seat.get("life_proof") == "lane":
                    item.update(dead=False, rail_dispute=True)
            if item.get("hits", 0) >= 3 or item.get("dead"):
                item.pop("rail_dispute", None)
            if item.get("rail_dispute"):
                seat.update(life="unknown", life_proof="rail_conflict", hp=None, shield=None)
                row.setdefault("rail_disputes", []).append(key)
                if row.get("rail_front_slot") == key:
                    # The waiting face remains valid. Its tentative floor
                    # association must not feed progress back to a disputed seat.
                    row["rail_front_slot"] = None
                    row["rail"] = [p for p in row.get("rail", ()) if abs(p["y"]-.608) > .026]

    def actor(self,row):
        if not row.get("panel_owner") or not row.get("actor_slot"):
            return
        for seat in row["slots"]:
            key=seat["slot"]
            if key==row["actor_slot"] and key.startswith("ally-"):
                self.badge_history.pop(key,None)
                item=self.state.get(key)
                if (item and item.get("return_view") and (item["dead"] or item.get("rail_dispute"))
                        and not (row.get("picks") or {}).get("ally") and not seat.get("registered")):
                    # A skill panel identifies the actor, not a guessed seat
                    # in a recording that started after the draft.
                    row["actor_slot"]=None
                    item.update(dead=False,rail_dispute=True,gap=0.)
                    seat.update(life="unknown",life_proof="rail_conflict",hp=None,shield=None)
                    continue
                if item:
                    item.update(dead=False,gap=0.)
                    item.pop("rail_dispute", None)
                seat.update(life="alive",life_proof="menu")
