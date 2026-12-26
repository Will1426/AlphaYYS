from collections import Counter, defaultdict
import hashlib
import cv2 as cv
import numpy as np
import re
from replay_vision import cjk



def _dimmed_shots(frames):
    """A drop in screen luminance proposes OCR. Only native text labels the outcome."""
    previous, group = None, []
    for index, image in frames:
        small = cv.resize(cv.cvtColor(image,cv.COLOR_BGR2GRAY),(64,36),interpolation=cv.INTER_AREA)
        if previous is not None:
            delta = float(np.mean(cv.absdiff(previous,small)))
            # The whole arena darkens when the result overlay opens. A second
            # cut ends the candidate even if the following screen is also dark.
            if delta>=15:
                if group:
                    yield group
                group = [(index,image)] if small.mean() < .80*previous.mean() else []
            elif group:
                group.append((index,image))
        previous = small
    if group:
        yield group



def _star_settlement(frame, ocr):
    """Find the native result heading or a signed star change next to its rank badge and report control."""
    height,width = frame.shape[:2]

    def region(rect,scale):
        left,top,right,bottom = rect
        ox,oy = round(width*left),round(height*top)
        patch = frame[oy:round(height*bottom),ox:round(width*right)]
        patch = cv.resize(patch,None,fx=scale,fy=scale,interpolation=cv.INTER_CUBIC)
        rows,_ = ocr(patch)
        items = []
        for box,raw,conf in rows or ():
            quad = np.asarray(box)/scale+[ox,oy]
            items.append({"text":raw.strip(),"score":round(float(conf),4),"quad":quad.round(2).tolist()})
        return items

    def centre(item):
        return np.mean(item["quad"], axis=0)

    # A continue or surrender dialog alone is insufficient. Confirmation
    # requires a native report button inside the settlement control area.
    buttons = [item for item in region((.84,.70,1,1),2.5)
               if cjk(item["text"]) in {"智能战报","战绩详情","战斗数据"} and item["score"]>=.90]
    if not buttons:
        return None
    words = {"胜利":"win","战斗胜利":"win","失败":"loss","战斗失败":"loss","败北":"loss"}
    titles = [item for item in region((.24,.02,.80,.30),2)
              if cjk(item["text"]) in words and item["score"]>=.90]
    results = {words[cjk(item["text"])] for item in titles}
    left = region((.06,.65,.39,.93),3)
    ranks = [item for item in left if cjk(item["text"]) in {"大名士","名士"} and item["score"]>=.90]
    # A score with its adjacent -1 must be a single reading. Other signed
    # rewards on the same overlay have different spatial anchors.
    stars = [item for item in left if re.fullmatch(r"[1-9]\d{0,2}-1",
             re.sub(r"\s+","",item["text"]).replace("−","-").replace("－","-")) and item["score"]>=.90]
    pairs = [(rank,star) for rank in ranks for star in stars
             if 0 < (centre(star)[0]-centre(rank)[0])/width < .24
             and -.01 < (centre(rank)[1]-centre(star)[1])/height < .11]
    if pairs:
        results.add("loss")
    if len(results)!=1:
        return None
    evidence = [*buttons,*titles]
    if pairs:
        evidence.extend(pairs[0])
    # Preserve whether the recognized fields themselves persisted unchanged
    # across source pictures. Stable UI is duration support, not new semantic evidence.
    fields = hashlib.sha256()
    for item in evidence:
        box = np.asarray(item["quad"])
        x0,y0 = np.floor(box.min(axis=0)).astype(int)
        x1,y1 = np.ceil(box.max(axis=0)).astype(int)
        fields.update(frame[max(0,y0):min(height,y1),max(0,x0):min(width,x1)].tobytes())
    return {"result":results.pop(),"controls":[item["text"] for item in buttons],"ocr":evidence,
            "settlement_card_rows":[],"proof_pixels_sha256":fields.hexdigest(),
            "native_settlement_proof":"native_title_and_report" if titles else "rank_badge_star_loss_and_report"}



def _anchored_settlement(frame, ocr):
    height,width = frame.shape[:2]

    def read(image, zoom=1, origin=(0,0)):
        if zoom!=1:
            image = cv.resize(image,None,fx=zoom,fy=zoom,interpolation=cv.INTER_CUBIC)
        items=[]
        raw,_=ocr(image)
        for box,word,prob in raw or ():
            quad=np.asarray(box)/zoom+list(origin)
            items.append({"text":word.strip(),"score":round(float(prob),4),"quad":quad.round(2).tolist()})
        return items

    def rect(item):
        q=np.asarray(item["quad"])
        return (*q.min(axis=0),*q.max(axis=0))

    def geom(item):
        l,t,r,b=rect(item)
        return ((r+l)/2,(b+t)/2,max(1,b-t),max(1,r-l))

    def zoom(bounds):
        x0,y0,x1,y1=bounds
        x0,y0=max(0,int(np.floor(x0))),max(0,int(np.floor(y0)))
        x1,y1=min(width,int(np.ceil(x1))),min(height,int(np.ceil(y1)))
        if x1<=x0 or y1<=y0:
            return []
        return read(frame[y0:y1,x0:x1],3,(x0,y0))

    def number(item):
        return re.sub(r"\s+","",item["text"]).replace("−","-").replace("－","-")

    def same_row(left,right):
        lx,ly,lh,_=geom(left)
        rx,ry,rh,_=geom(right)
        return lx<rx and abs(ly-ry)<=max(lh,rh)

    def rank_left_of_star(rank,star):
        rx,ry,rh,_=geom(rank);sx,sy,sh,sw=geom(star)
        return 0<sx-rx<8*max(sh,rh,sw/3) and abs(ry-sy)<2.5*max(sh,rh)

    def evidence(result,method,control,items):
        fields=hashlib.sha256()
        for item in items:
            l,t,r,b=rect(item)
            fields.update(frame[max(0,int(t)):min(height,int(np.ceil(b))),max(0,int(l)):min(width,int(np.ceil(r)))].tobytes())
        return {"result":result,"controls":[control["text"]],"ocr":items,"settlement_card_rows":[],
                "proof_pixels_sha256":fields.hexdigest(),"native_settlement_proof":method}

    full=read(frame)
    reports=[i for i in full if cjk(i["text"]) in {"智能战报","战绩详情","战斗数据"} and i["score"]>=.90]
    prompts=[i for i in full if cjk(i["text"]) in {"点击屏幕继续","点击任意位置继续"} and i["score"]>=.92]
    if not (reports or prompts):
        return None
    definitions={"胜利":"win","战斗胜利":"win","失败":"loss","战斗失败":"loss","败北":"loss"}
    titles=[i for i in full if cjk(i["text"]) in definitions and i["score"]>=.90]
    verdicts={definitions[cjk(i["text"])] for i in titles}
    if len(verdicts)>1:
        return None
    for report in reports:
        cx,cy,ch,_=geom(report)
        stars=[i for i in full if re.fullmatch(r"[1-9]\d{0,2}-1",number(i)) and i["score"]>=.90]
        for star in stars:
            sx,sy,sh,sw=geom(star)
            if not (sx<cx and 0<cy-sy<8*max(sh,ch)):
                continue
            badge=lambda row:cjk(row["text"]) in {"名士","大名士"} and row["score"]>=.90 and rank_left_of_star(row,star)
            ranks=[i for i in full if badge(i)]
            if not ranks:
                # One badge and its title occupy a few text widths immediately
                # before the star total, including the animated border.
                l,t,r,b=rect(star)
                region=(l-2.5*sw,t-2*sh,r+1.2*sw,b+2*sh)
                ranks=[i for i in zoom(region) if badge(i)]
            if ranks and "win" not in verdicts:
                return evidence("loss","rank_badge_star_loss_and_report",report,[report,ranks[0],star])
    if len(verdicts)!=1:
        return None
    # The points page has a result heading, a bottom continue prompt, the
    # player's score, a separate reward amount and a rank field on one line.
    rank_columns=[i for i in full if ("世界" in i["text"] or "本服" in i["text"]) and i["score"]>=.75]
    amounts=[i for i in full if re.fullmatch(r"\+?\d{2,7}(?:[+-]\d{1,3})?",number(i)) and i["score"]>=.77]
    for prompt in prompts:
        px,py,ph,_=geom(prompt)
        for title in titles:
            tx,ty,th,_=geom(title)
            if not ty<py or th<=ph:
                continue
            for first in amounts:
                fx,fy,fh,_=geom(first)
                if not (ty<fy<py and 0<py-fy<8*max(ph,fh)):
                    continue
                rewards=[i for i in amounts if same_row(first,i)]
                for reward in rewards:
                    markers=[r for r in rank_columns if same_row(reward,r)]
                    if not markers:
                        continue
                    fl,ft,fr,fb=rect(first);rl,rt,rr,rb=rect(reward)
                    line=max(fb-ft,rb-rt)
                    cells=zoom((fl-3*line,min(ft,rt)-2*line,rr+3*line,max(fb,rb)+2*line))
                    # Read the score separately from its tiny adjacent change.
                    # Associate it to the original first cell, never to the reward cell.
                    values=[v for v in cells+full if re.fullmatch(r"[1-9]\d{2,3}",number(v)) and v["score"]>=.95
                            and fl-line*.35<=geom(v)[0]<=fr+line*.35 and abs(fy-geom(v)[1])<=line]
                    if values:
                        return evidence(definitions[cjk(title["text"])],"native_title_score_and_continue",prompt,
                                        [prompt,title,values[0],reward,markers[0]])
    return None



class MatchResults:
    """Look for a native settlement label together with settlement controls after battle."""
    def __init__(self):
        self.reads = defaultdict(list)
        self.snapshots = {}
        self.lineup_art = None
        self.settlement_ocr = None
        self.settlement_cues = {}
        self.final_pick_reads = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
        self.draft_gear = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))

    def observe_final_pick(self, tracker, draft, stamp, frame):
        if draft.last_count != 4:
            return
        direct = draft.read_frame(frame)
        for side, opposite, column in (("ally", "enemy", "left"), ("enemy", "ally", "right")):
            if direct.get(side) or not direct.get(opposite) or set(tracker.locked_picks[side]) != {1, 2, 3, 4}:
                continue
            from decision_lineup_proof import supporting_read
            read = supporting_read(frame, column, draft.names, draft.known)
            if read and read[0] not in tracker.locked_picks[side].values():
                self.final_pick_reads[tracker.match_id][side][read[0]][stamp] = read[1]

    def observe_gear(self, tracker, event):
        owner, soul = event.get("form"), event.get("four_piece_set")
        if (tracker.phase == "draft" and owner and soul and event.get("effect_ocr")
                and len(event.get("attributes") or {}) >= 2):
            self.draft_gear[tracker.match_id][owner][soul].add(event["time_s"])

    def known_souls(self, match_id, ally_names):
        out = {}
        for name, sets in self.draft_gear.get(match_id, {}).items():
            if name in ally_names and len(sets) == 1:
                (soul, times), = sets.items()
                if len(times) >= 2:
                    out[name] = {"set":soul, "reads_s":sorted(times)}
        return out

    def observe(self, tracker, stamp, frame, scene, ocr):
        if tracker.phase != "battle":
            return
        key = tracker.match_id
        if scene == "battle":
            return
        if scene != "other" or tracker.last_battle is None or not 0 < stamp-tracker.last_battle <= 15:
            return
        if self.reads[key] and self.reads[key][-1]["time_s"] == stamp:
            return
        rows, _ = ocr(frame)
        labels = {cjk(s): (box,float(score)) for box,s,score in (rows or []) if float(score)>=.9}
        words={"胜利":"win","战斗胜利":"win","胜利结算":"win","失败":"loss","战斗失败":"loss","败北":"loss"}
        controls = [word for word in labels if re.search(r"斗技积分|点击.*继续|战斗数据|智能战报|本场最佳|获得奖励|段位积分|战绩详情", word)]
        height, width = frame.shape[:2]
        # Exact words only open a native search. Confirmations must still pass the
        # native controls, relative score layout and repeated-source checks.
        if any(word in words or word in {"智能战报","战绩详情","战斗数据","点击屏幕继续","点击任意位置继续"} for word in labels):
            self.settlement_cues[key]=stamp
        h,s,v = cv.split(cv.cvtColor(frame, cv.COLOR_BGR2HSV))
        marks = (h>122)&(h<177)&(s>75)&(v>65)
        # Both rows of five portrait cards persist on the settlement page. The rows can be vertically staggered.
        row_proof = []
        for l, r in ((.045,.47),(.53,.955)):
            zone = marks[round(height*.50):round(height*.75), round(width*l):round(width*r)]
            line = int(zone.sum(axis=1).argmax())
            ink = (zone[max(0,line-2):line+3].mean(axis=0)>.12).astype("uint8").reshape(1,-1)
            # Join adjacent marks on one card without merging neighbouring cards.
            for fraction in (.0025,.006):
                kernel=np.ones((1,max(2,round(width*fraction))),np.uint8)
                joined=cv.morphologyEx(ink,cv.MORPH_CLOSE,kernel)
                groups=sorted(x+w/2 for x,y,w,ch in (cv.boundingRect(c) for c in
                    cv.findContours(joined,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]) if width*.033<w<width*.081)
                if len(groups)!=5:
                    continue
                gaps=np.diff(groups)
                if max(np.abs(gaps/np.median(gaps)-1))<.23:
                    row_proof.append({"centres":[round(x+width*l) for x in groups],"y":round(height*.50)+line})
                    break
        if len(row_proof)==2:
            # The combat title OCR uses a different detector configuration.
            # Small signed rank changes and native settlement type need a full-screen document pass.
            if self.settlement_ocr is None:
                from rapidocr_onnxruntime import RapidOCR
                self.settlement_ocr = RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
            extra,_=self.settlement_ocr(frame)
            rows=list(rows or ())+list(extra or ())
            for box,raw,score in extra or ():
                word=cjk(raw)
                if score>=.9 and word in words and (word not in labels or score>labels[word][1]):
                    labels[word]=(box,float(score))
        tokens=[word for word in words if word in labels]
        outcomes={words[token] for token in tokens}
        if len(row_proof)==2:
            if not tokens:
                header=frame[:round(height*.30),round(width*.24):round(width*.80)]
                more,_ = ocr(cv.resize(header,None,fx=2,fy=2,interpolation=cv.INTER_CUBIC))
                for box,raw,score in more or ():
                    word=cjk(raw)
                    if word in words and score>=.90:
                        labels[word]=([[x/2+round(width*.24),y/2] for x,y in box],score)
                        tokens.append(word)
                        outcomes.add(words[word])
            streak=next((raw for box,raw,score in rows or () if re.fullmatch(r"[2-9][0-9]*连胜",raw)
                         and score>=.96 and np.mean(box,axis=0)[1]<height*.40),None)
            # Only the signed change beside the left player's numeric rank is relevant.
            # Reward currency elsewhere on this page is also signed.
            raw_rows = [(raw.replace("−","-"),float(conf),np.asarray(box)) for box,raw,conf in rows or ()]
            if not outcomes:
                # Retain the sign beside the tiny rank changes on streamed video.
                # Restrict this second reading to the player's rank strip, then
                # apply the same score, alignment and proximity checks below.
                x0,x1=round(width*.10),round(width*.38)
                y0,y1=round(height*.69),round(height*.93)
                patch=cv.cvtColor(frame[y0:y1,x0:x1],cv.COLOR_BGR2GRAY)
                patch=cv.resize(patch,None,fx=3,fy=3,interpolation=cv.INTER_CUBIC)
                local,_=self.settlement_ocr(cv.cvtColor(patch,cv.COLOR_GRAY2BGR))
                for box,raw,conf in local or ():
                    word=raw.replace("−","-")
                    if re.fullmatch(r"-?[1-9]\d{0,4}",word):
                        raw_rows.append((word,float(conf),np.asarray(box)/3+[x0,y0]))
            scores = [(raw,conf,box) for raw,conf,box in raw_rows if re.fullmatch(r"[1-9]\d{2,4}",raw)
                      and conf>=.94 and width*.10<box[:,0].mean()<width*.36
                      and height*.68<box[:,1].mean()<height*.93]
            for score,base_conf,base_box in scores:
                line_height=max(1.,np.ptp(base_box[:,1]))
                for raw,conf,box in raw_rows:
                    gap=box[:,0].min()-base_box[:,0].max()
                    if (conf>=.68 and re.fullmatch(r"-[1-9]\d?",raw) and 0<=gap<line_height*2
                            and abs(box[:,1].mean()-base_box[:,1].mean())<line_height*.6):
                        outcomes.add("loss")
                        labels[raw]=(box,conf)
                        labels[score]=(base_box,base_conf)
                        tokens.extend(token for token in (raw,score) if token not in tokens)
            if streak and controls:
                outcomes.add("win")
                tokens.append(streak)
                labels[streak]=next((box,float(score)) for box,raw,score in rows if raw==streak)
        if len(outcomes)==1 and (controls or len(row_proof)==2):
            evidence=[{"text":token,"score":round(labels[token][1],3),
                       "quad":[[round(float(x),1),round(float(y),1)] for x,y in labels[token][0]]}
                      for token in [*tokens,*controls]]
            self.reads[key].append({"time_s":stamp,"result":outcomes.pop(),"controls":controls,"ocr":evidence,
                                    "settlement_card_rows":row_proof})

    def observe_native(self, tracker, stamp, scene, fps, frames, cue_horizon=.5):
        """Read briefly visible battlefield settlements between timeline samples."""
        if (tracker.phase != "battle" or scene != "other" or tracker.last_battle is None
                or not 0 < stamp - tracker.last_battle <= 15 or fps <= 0):
            return
        reads = self.reads[tracker.match_id]
        if self.outcomes(tracker.match_id)[0]:
            return
        seen_ids = {read["source_frame_index"] for read in reads if "source_frame_index" in read}
        seen_pixels = {read.get("source_pixels_sha256") for read in reads}
        min_gap = max(1, round(fps*.060))
        # A cache frame's OCR cue opens a source-frame search on both sides of
        # the nominal sample. It is not itself a second vote or an outcome.
        cue = self.settlement_cues.get(tracker.match_id)
        active_cue = cue is not None and abs(stamp-cue)<=max(cue_horizon,1/fps)+1e-6
        groups = [list(frames())] if active_cue else _dimmed_shots(frames())
        for group in groups:
            if len(group)<2:
                continue
            # The latest image usually contains the most legible UI. If it
            # qualifies, check separate native images from the same short shot.
            seeds = [len(group)-1,0,len(group)//2]
            if active_cue:
                seeds.extend([len(group)*3//4,len(group)//4])
            probe_order = list(dict.fromkeys([*seeds,*range(1,len(group)-1)]))
            found = False
            for attempt, position in enumerate(probe_order):
                if attempt>=len(seeds) and not found:
                    break
                source_index, image = group[position]
                if source_index/fps <= tracker.last_battle or any(abs(source_index-i)<min_gap for i in seen_ids):
                    continue
                pixels = hashlib.sha256(image).hexdigest()
                if pixels in seen_pixels:
                    continue
                if self.settlement_ocr is None:
                    from rapidocr_onnxruntime import RapidOCR
                    self.settlement_ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
                observation = _star_settlement(image, self.settlement_ocr)
                if observation is None and active_cue:
                    observation = _anchored_settlement(image,self.settlement_ocr)
                if observation is None:
                    continue
                observation.update(time_s=round(source_index/fps,6), source_frame_index=source_index,
                                   source_pixels_sha256=pixels)
                reads.append(observation)
                seen_ids.add(source_index)
                seen_pixels.add(pixels)
                found = True
                if self.outcomes(tracker.match_id)[0]:
                    return

    def save(self, tracker):
        if tracker.phase == "battle":
            snap = tracker.snapshot()
            snap["roster_evidence"] = {side: dict(confirmed) for side, confirmed in tracker.confirmed.items()}
            snap["draft_reads"] = {side: dict(counts) for side, counts in tracker.draft.items()}
            self.snapshots[tracker.match_id] = {k:snap[k] for k in (
                "match_id","locked_picks","roster_evidence","identity_conflicts","draft_reads")}

    def outcomes(self, match):
        reads = self.reads.get(match, [])
        values = {r["result"] for r in reads}
        classic = {r["time_s"] for r in reads if "native_settlement_proof" not in r}
        native = {r["source_frame_index"] for r in reads if "native_settlement_proof" in r}
        # A cache sample and its decoded original are not two source observations.
        repeated = len(classic)>=2 or len(native)>=2
        return (values.pop() if len(values)==1 and repeated else None), reads
