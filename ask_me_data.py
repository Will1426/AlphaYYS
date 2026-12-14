"""Review immutable replay questions and keep human annotations in a separate local ledger."""
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
import hashlib
import json
from math import ceil, isfinite
from pathlib import Path
import sqlite3
from threading import Lock
from types import SimpleNamespace

import cv2 as cv

from action_semantics import SCOPED, selects_self, self_targets
from battle_hud import REFEREE_NAME
from decision_catalog import summon_target_owners
from soul_review import ROOT, conflicts, match_skills, sources

DEFAULT_QUEUE = ROOT / "results/cast-review/ask-me-calibration.jsonl"
ASSET_KIND = {"御魂":"soul_icon","施法者":"portrait","目标":"portrait","抵抗":"status","状态":"status"}
SCOPES_ZH = {"field":"场地（无手选）","self":"自身","all_allies":"友方全体","all_enemies":"敌方全体","none":"无需选择单位"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
  qid TEXT PRIMARY KEY, video_sha TEXT NOT NULL, match_id TEXT, turn_id TEXT, field TEXT NOT NULL,
  usage TEXT NOT NULL, kind TEXT NOT NULL, value TEXT, top1 TEXT, confidence REAL, probe INTEGER NOT NULL,
  evidence TEXT NOT NULL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS answer_turn ON answers(video_sha,match_id,turn_id);
CREATE TABLE IF NOT EXISTS review_observations (
  qid TEXT PRIMARY KEY REFERENCES answers(qid), actor TEXT, skill TEXT,
  target_side TEXT CHECK(target_side IN ('ally','enemy')), reason TEXT NOT NULL,
  note TEXT NOT NULL, reference_frames TEXT NOT NULL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS review_classifications (
  qid TEXT PRIMARY KEY REFERENCES answers(qid),
  category TEXT NOT NULL CHECK(category IN ('技能','召唤物','尚未出招')),
  name TEXT, reason TEXT, countdown INTEGER, turn_side TEXT CHECK(turn_side IN ('ally','enemy')),
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
  CHECK(category!='技能' OR (name IS NOT NULL AND length(name)>0)));
CREATE TABLE IF NOT EXISTS ocr_votes (
  qid TEXT PRIMARY KEY REFERENCES answers(qid), video_sha TEXT NOT NULL, quality TEXT NOT NULL,
  raw TEXT NOT NULL, answer TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS vote_source ON ocr_votes(video_sha,quality,raw);
CREATE TABLE IF NOT EXISTS crops (
  qid TEXT PRIMARY KEY REFERENCES answers(qid), video_sha TEXT NOT NULL, frame INTEGER NOT NULL,
  bbox TEXT NOT NULL, kind TEXT NOT NULL, label TEXT NOT NULL, png BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS human_actions (
  video_sha TEXT NOT NULL, match_id TEXT NOT NULL, turn_id TEXT NOT NULL, tier TEXT NOT NULL,
  record TEXT NOT NULL, PRIMARY KEY(video_sha,match_id,turn_id));
"""


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",",":"))


def lines(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(s) for s in f if s.strip()]


def is_equipment_question(q):
    return q.get("field_type")=="御魂" and q.get("reason")=="rail_equipment_circle"


def fingerprint(q):
    # The review batch only adds transport metadata to each immutable source question.
    payload = {k:v for k,v in q.items() if k not in {"clip","video_sha256","allow_unknown"}}
    return hashlib.sha256(encode(payload).encode()).hexdigest()


def sha_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def rectangle(box, width, height):
    if not isinstance(box,(tuple,list)) or len(box)!=4 or any(type(v) is not int for v in box):
        raise ValueError("红框需要四个整数坐标")
    x,y,r,b=box
    if not (0<=x<r<=width and 0<=y<b<=height):
        raise ValueError("红框超出原帧")
    return x,y,r,b


class ReviewDesk:
    def __init__(self, queue=DEFAULT_QUEUE, *, video=None, ledger=None, root=ROOT, catalog=None):
        self.root=Path(root).resolve()
        self.queue=Path(queue).resolve()
        self.ledger=Path(ledger) if ledger is not None else self.root/"private/human_annotations.sqlite"
        new_runs=self.root/"results/cast-review"
        self.runs=new_runs if self.queue.is_relative_to(new_runs) else self.root/"results/scope-review"
        self.policy=sources(self.root/"data/review-sources.json")
        self.catalog=Path(catalog) if catalog else self.root/"data/onmyoji.sqlite"
        self.media={}
        self.viewports={}
        self.canonical={}
        self.reports={}
        self.events={}
        self.review_clocks={}
        self.skills_by_match={}
        self.lock=Lock()
        self.questions=[]
        self.by_id={}
        with closing(sqlite3.connect(self.catalog.resolve().as_uri()+"?mode=ro",uri=True)) as db:
            db.row_factory=sqlite3.Row
            units={r[0] for r in db.execute("SELECT name FROM decision_unit UNION SELECT name FROM shikigami")}
            self.summon_target_owners=summon_target_owners(db)
            self.by_owner=defaultdict(dict)
            for row in db.execute("SELECT * FROM decision_skill ORDER BY owner, slot IS NULL, slot, availability!='base', name"):
                self.by_owner[row["owner"]][row["name"]]=dict(row)
            if db.execute("SELECT 1 FROM sqlite_schema WHERE name='decision_effect_scope'").fetchone():
                for row in db.execute("SELECT * FROM decision_effect_scope"):
                    skill=self.by_owner[row["owner"]][row["name"]]
                    skill.update(dict(row),selection_scope=skill["scope"])
            skills={r[0] for r in db.execute("SELECT name FROM skill UNION SELECT name FROM decision_skill")}
            self.souls={r[0] for r in db.execute("SELECT name FROM soul")}
            states={b["name"] for r in db.execute("SELECT buffs_json FROM skill") for b in json.loads(r[0] or "[]") if b.get("name")}
        self.words={"御魂":sorted(self.souls),"技能":sorted(skills),"施法者":sorted(units),
                    "目标":sorted(units|set(SCOPES_ZH)|set(self.summon_target_owners)),
                    "抵抗":["抵抗","免疫","效果抵抗","效果免疫"],"状态":sorted(states)}
        self._load(Path(video).resolve() if video else None)
        self.instance=hashlib.sha256(encode([str(self.queue),str(self.ledger.resolve()),list(self.by_id)]).encode()).hexdigest()
        self.ledger.parent.mkdir(parents=True,exist_ok=True)
        with closing(self.connect()) as cx, cx:
            cx.executescript(SCHEMA)
            cx.execute("BEGIN IMMEDIATE")
            if "turn_side" not in {r["name"] for r in cx.execute("PRAGMA table_info(review_classifications)")}:
                cx.execute("ALTER TABLE review_classifications ADD COLUMN turn_side TEXT CHECK(turn_side IN ('ally','enemy'))")

    def connect(self):
        cx=sqlite3.connect(self.ledger, timeout=12)
        cx.row_factory=sqlite3.Row
        cx.execute("PRAGMA foreign_keys=ON")
        return cx

    def _load(self, override):
        rows=lines(self.queue)
        local=self.queue.parent/"decisions.json"
        hint=json.loads(local.read_bytes()) if local.is_file() else {}
        digest_hint=hint.get("sha256")
        supplied=sha_file(override) if override else None
        for raw in rows:
            digest=raw.get("video_sha256") or digest_hint or supplied
            if override and digest!=supplied:
                raise ValueError("--video 的 SHA-256 与题库不符")
            record=self.policy.get(digest,{})
            if digest not in self.media:
                path=override
                if path is None and record:
                    path=self.root/record["video"]
                if path is None and hint.get("video"):
                    candidate=local.parent/Path(hint["video"]).name
                    if candidate.is_file():
                        path=candidate
                if path is None or not path.is_file():
                    raise ValueError("找不到原片，请用 --video 指定这份题库对应的录像")
                actual=supplied if override else sha_file(path)
                if digest and digest!=actual:
                    raise ValueError("录像文件与题库摘要不符")
                digest=actual
                self.media[digest]=path
                self._read_source(digest)
            ident=fingerprint(raw)
            qid=hashlib.sha256((digest+ident).encode()).hexdigest()
            if qid in self.by_id:
                continue
            keyframes=raw.get("keyframes")
            if not keyframes:
                frames=raw.get("frame_numbers") or []
                if not frames:
                    raise ValueError("题目没有可定位的帧号")
                keyframes=dict(before=max(0,frames[0]-1),highlight=frames[0],settlement=frames[-1]+1)
            if any(type(keyframes.get(k)) is not int or keyframes[k]<0 for k in ("before","highlight","settlement")):
                raise ValueError("题目关键帧无效")
            trusted=(record.get("usage")=="development" and ident in self.canonical.get(digest,set()))
            q={**raw,"id":qid,"index":len(self.questions),"video_sha256":digest,"keyframes":keyframes,
               "clip":record.get("clip") or raw.get("clip") or self.media[digest].stem,
               "usage":"development" if trusted else "calibration_only"}
            if q["field_type"]=="御魂" and (is_equipment_question(q) or "popup_circle" in (q.get("reason") or "")) and q.get("bbox"):
                blocked=self._hud_crop_reason(digest,keyframes["highlight"],q["bbox"],rail=is_equipment_question(q))
                if blocked:q["withdrawn"]=blocked
            self.questions.append(q)
            self.by_id[qid]=q

    def _read_source(self,digest):
        rec=self.policy.get(digest,{})
        if not rec:
            return
        directory=self.runs/rec["clip"]
        if not (directory/"decisions.json").is_file():
            return
        report=json.loads((directory/"decisions.json").read_bytes())
        if report.get("sha256")!=digest:
            return
        quality="x".join(map(str,report.get("source_size") or []))
        if quality!=rec.get("quality"):
            return
        if report.get("viewport"):
            self.viewports[digest]=report["viewport"]
        # Geometry from predictions is also useful to a blind reviewer. Only the
        # developmental branch below may register questions for derived records.
        for event in report.get("events",()):
            clock=(event.get("attention_proof") or {}).get("clock") or {}
            a,b=clock.get("start_frame"),clock.get("end_frame")
            if clock.get("turn_id") and type(a) is int and type(b) is int and 0<=a<b:
                key=(digest,str(event["match"]["match_id"]),clock["turn_id"])
                release=clock.get("release_frame")
                witnessed=(clock.get("release_basis") in {"observed_panel","manual_panel_closed","countdown_and_panel_closed"} and clock.get("manual_panel_count")==1
                           and type(release) is int and a<=release<b)
                self.review_clocks[key]=(a,b,release if witnessed else None)
        if rec.get("usage")!="development" or not (directory/"ask-me.jsonl").is_file():
            return
        self.canonical[digest]={fingerprint(q) for q in lines(directory/"ask-me.jsonl")}
        self.reports[digest]=report
        catalog=SimpleNamespace(skills={k:list(v.values()) for k,v in self.by_owner.items()})
        self.skills_by_match[digest]=match_skills(report,catalog)
        for e in report.get("events",[]):
            clock=(e.get("attention_proof") or {}).get("clock") or {}
            if clock.get("turn_id"):
                self.events[digest,str(e["match"]["match_id"]),clock["turn_id"]]=e

    @lru_cache(maxsize=12)
    def media_info(self,digest):
        cap=cv.VideoCapture(str(self.media[digest]))
        try:
            fps=cap.get(cv.CAP_PROP_FPS)
            count=cap.get(cv.CAP_PROP_FRAME_COUNT)
            if not cap.isOpened() or not isfinite(fps) or fps<=0 or not isfinite(count) or count<1:
                raise ValueError("原录像缺少可定位的帧率或时长")
            return fps,int(count)
        finally:
            cap.release()

    def motion_window(self,q):
        digest=q["video_sha256"]
        fps,count=self.media_info(digest)
        mid=str(q.get("match_id"))
        interval=self.review_clocks.get((digest,mid,q.get("turn_id")))
        frames=q["keyframes"]
        last=count-1
        peak=min(frames["highlight"],last)
        next_match=min((a for (vid,other,_),(a,b,_) in self.review_clocks.items()
                        if vid==digest and other!=mid and a>peak),default=count)
        end=min(last,next_match-1)
        before=min(frames["before"],peak)
        if interval and interval[0]<=peak<interval[1]:
            before=max(before,interval[0])
            turn_end=min(interval[1],end+1)
        else:
            turn_end=None
        settled=min(end,max(peak,frames["settlement"]))
        release=interval[2] if turn_end is not None else None
        anchor=max(settled,release) if release is not None and q["field_type"]=="目标" else settled
        start=interval[0] if turn_end is not None else before
        prior_end=max((b for (vid,other,_),(a,b,_) in self.review_clocks.items()
                       if vid==digest and other!=mid and b<=start),default=0)
        scrub_first=max(prior_end,min(start,before)-ceil(2*fps))
        latest=min(end,max(anchor,turn_end-1 if turn_end is not None else anchor)+ceil(5*fps))
        return {"fps":fps,"first":before,"scrub_first":scrub_first,"turn_start":start,"highlight":peak,"settlement":settled,
                "release_frame":release if release is not None and before<=release<=latest else None,
                "turn_end_exclusive":turn_end,"last":latest}

    def review_frame(self,q,number):
        window=self.motion_window(q)
        if type(number) is not int or not window["scrub_first"]<=number<=window["last"]:
            raise ValueError("所选帧超出这道题的回看区间")
        return window

    @lru_cache(maxsize=16)
    def frame(self,digest,number):
        with self.lock:
            cap=cv.VideoCapture(str(self.media[digest]))
            try:
                cap.set(cv.CAP_PROP_POS_FRAMES,number)
                ok,frame=cap.read()
                if not ok:
                    raise ValueError("无法解码指定原帧")
                return frame
            finally:
                cap.release()

    def image(self,q,role):
        if role not in {"before","highlight","settlement","zoom","asset"}:
            raise ValueError("未知帧类型")
        asset=q.get("asset") or {}
        frame_number=asset.get("frame") if role=="asset" else q["keyframes"]["highlight" if role=="zoom" else role]
        if type(frame_number) is not int:
            raise ValueError("没有对应的图像证据")
        frame=self.frame(q["video_sha256"],frame_number)
        h,w=frame.shape[:2]
        box=asset.get("bbox") if role=="asset" else q.get("bbox")
        if role=="asset":
            x,y,r,b=rectangle(box,w,h)
            img=frame[y:b,x:r]
        elif role in {"zoom","highlight"} and box:
            x,y,r,b=rectangle(box,w,h)
            img=frame.copy()
            cv.rectangle(img,(x,y),(r-1,b-1),(0,0,255),max(2,round(w/380)))
            if role=="zoom":
                pad=max(5,round(max(r-x,b-y)*.18))
                img=img[max(0,y-pad):min(h,b+pad),max(0,x-pad):min(w,r+pad)]
        else:
            img=frame
        ok,data=cv.imencode(".png",img)
        if not ok:
            raise ValueError("帧编码失败")
        return data.tobytes()

    def progress(self):
        with closing(self.connect()) as cx:
            answered={r["qid"]:dict(r) for r in cx.execute("""SELECT a.qid,a.kind,a.value,
                      o.qid IS NOT NULL AS has_observation FROM answers a LEFT JOIN review_observations o USING(qid)""")
                      if r["qid"] in self.by_id}
        auto_skipped=sum(bool(q.get("withdrawn")) and q["id"] not in answered for q in self.questions)
        pending=[q["index"] for q in self.questions if not q.get("withdrawn") and (a:=answered.get(q["id"])) and a["has_observation"]
                 and a["kind"] in {"partial","skip"}]
        checked=[]
        for q in self.questions:
            answer=answered.get(q["id"])
            if q.get("withdrawn") or not answer or not q.get("calibration_probe") or not q.get("candidates"):
                continue
            # A summon or the referee can disprove a named unit prediction.
            named_actor=q["field_type"]=="施法者" and q["candidates"][0]["value"] in self.words["施法者"]
            if (answer["kind"] in {"value","false_positive","system_turn"}
                    or (answer["kind"]=="summon" and named_actor)):
                checked.append((q,answer))
        def calibration(items):
            n=len(items)
            right=sum(a["kind"] in {"value","system_turn"} and a["value"]==q["candidates"][0]["value"] for q,a in items)
            return {"probes":n,"correct":right,"confidence":sum(q["confidence"] for q,_ in items)/n if n else None,
                    "accuracy":right/n if n else None}
        split={u:calibration([(q,a) for q,a in checked if q["usage"]==u]) for u in ("development","calibration_only")}
        return {"total":len(self.questions),"answered":len(answered),"auto_skipped":auto_skipped,"skipped":sum(a["kind"]=="skip" for a in answered.values()),
                **calibration(checked),"calibration_by_usage":split,"pending_review":pending,
                "next":next((i for i,q in enumerate(self.questions) if q["id"] not in answered and not q.get("withdrawn")),None)}

    def item(self,index):
        if not 0<=index<len(self.questions):
            raise ValueError("题号超出范围")
        q=self.questions[index]
        with closing(self.connect()) as cx:
            answer=cx.execute("SELECT kind,value FROM answers WHERE qid=?",(q["id"],)).fetchone()
            observation=cx.execute("SELECT actor,skill,target_side,reason,note FROM review_observations WHERE qid=?",
                                   (q["id"],)).fetchone()
            classification=cx.execute("SELECT category,name,reason,countdown,turn_side FROM review_classifications WHERE qid=?",
                                      (q["id"],)).fetchone()
        details={k:v for k,v in dict(classification).items() if k=="name" or v is not None} if classification else None
        candidates=list(q.get("candidates",()))
        if q["field_type"]=="目标":
            # Older, frozen queues can lack a roster member's summon. Add a manual
            # option without changing the question ID, stored predictions or scores.
            listed={c["value"] for c in candidates}
            candidates.extend({"value":unit,"score":0.0} for unit,owner in self.summon_target_owners.items()
                              if owner in listed and unit not in listed)
        return {**q,"candidates":candidates,"allows_mixed_set":is_equipment_question(q),"saved":dict(answer) if answer else None,"observation":dict(observation) if observation else None,
                "system_actor":REFEREE_NAME if q["field_type"]=="施法者" else None,
                "classification":details,"motion":self.motion_window(q)}

    def _observation(self,q,body):
        if not isinstance(body,dict):
            raise ValueError("请填写可核对的观察")
        skill_evidence=q["field_type"]=="技能" and body.get("reason") in {"effect_evidence","unresolved_skill_reading"}
        if q["field_type"]!="目标" and not skill_evidence:
            raise ValueError("这项记录需要目标题或技能效果证据")
        actor,skill=body.get("actor") or None,body.get("skill") or None
        side=body.get("target_side") or None
        note=body.get("note","")
        if not isinstance(note,str) or len(note)>2000:
            raise ValueError("观察备注最多可写 2000 字")
        if actor is not None and actor not in self.words["施法者"]:
            raise ValueError("请选择目录中的施法者，或把原话写在备注里")
        if skill is not None and skill not in (self.by_owner.get(actor,{}) if actor else self.words["技能"]):
            raise ValueError("技能名称与目录或所选施法者不符，可先留空并保留原话")
        if side not in {None,"ally","enemy"}:
            raise ValueError("请选择我方、敌方或未知")
        reason=body.get("reason","needs_later_animation")
        if skill_evidence and (not note.strip() or (reason=="effect_evidence" and not skill)):
            raise ValueError("请写下可见效果或横幅读数；已确认的技能还需目录名")
        if skill_evidence and reason=="unresolved_skill_reading" and any((actor,skill,side)):
            raise ValueError("未核实的招式和来源请写在备注中，保留技能名称待核")
        if not skill_evidence and reason not in ("needs_later_animation","mechanism_unresolved","camera_motion","selection_context"):
            raise ValueError("请选择待复核的原因")
        return (q["id"],actor,skill,side,reason,note.strip(),encode(q["keyframes"]))

    def _classification(self,q,kind,record):
        if record is None and kind!="summon":
            return None
        if record is None:
            record={"category":"召唤物"}
        if not isinstance(record,dict):
            raise ValueError("实际所见的类别无效")
        category,name=record.get("category"),record.get("name")
        reason,countdown=record.get("reason"),record.get("countdown")
        turn_side=record.get("turn_side")
        if turn_side is not None and (turn_side not in ("ally","enemy") or category!="尚未出招" or reason=="before_first_turn"):
            raise ValueError("只有已进入回合的待出招画面可以标注我方或敌方")
        if category!="尚未出招" and (reason is not None or countdown is not None):
            raise ValueError("倒计时和镜头原因仅用于尚未出招的画面")
        if (q["field_type"],kind,category)==("御魂","false_positive","技能"):
            if not isinstance(name,str) or name not in self.words["技能"]:
                raise ValueError("请选择目录中的完整技能名")
        elif (q["field_type"],kind,category)==("施法者","summon","召唤物"):
            if name is not None:
                if not isinstance(name,str) or len(name)>64 or any(not c.isprintable() for c in name):
                    raise ValueError("召唤物名称可留空，或填写不超过 64 字的单行名称")
                name=name.strip() or None
        elif category=="尚未出招" and kind=="false_positive" and q["field_type"] in {"目标","技能","施法者"}:
            if name is not None or reason not in (None,"camera_transition","awaiting_input","before_first_turn"):
                raise ValueError("请选择这段画面尚未出招的原因")
            if countdown is not None and (type(countdown) is not int or not 0<=countdown<=2**31-1):
                raise ValueError("请填写画面上的非负整数倒计时，或留空")
        else:
            raise ValueError("实际所见的类别与本题或所选答案不符")
        return category,name,reason,countdown,turn_side

    def save(self,body):
        q=self.by_id.get(body.get("id"))
        if not q:
            raise ValueError("未知题目")
        if q.get("withdrawn"):
            raise ValueError("这道题已自动略过："+q["withdrawn"])
        kind=body.get("kind")
        value=body.get("value") if kind in {"value","system_turn"} else None
        if kind=="system_turn" or (kind=="value" and value==REFEREE_NAME):
            if q["field_type"]!="施法者" or value!=REFEREE_NAME:
                raise ValueError("仅施法者题可以记录裁决鬼王的系统回合")
            kind="system_turn"
        options={v["value"] for v in q.get("candidates",[]) if v.get("value")!="无法辨认"}
        if q.get("field_type")=="技能":options.update(q.get("other_skill_forms",()))
        if value=="散件":
            if not is_equipment_question(q):
                raise ValueError("散件仅适用于行动者佩装题")
            options.add(value)
        observation=None
        if kind=="partial" or (kind in {"value","skip"} and body.get("observation") is not None):
            observation=self._observation(q,body.get("observation"))
            if q["field_type"]=="技能":
                compatible=((kind=="value" and observation[4]=="effect_evidence" and observation[2]==value)
                            or (kind=="skip" and observation[4]=="unresolved_skill_reading"))
                if not compatible:
                    raise ValueError("已核技能与待复核读数应分别按确认或跳过保存")
            elif kind=="skip":
                raise ValueError("目标待复核请使用保存已知信息")
        preserve=bool(observation and body.get("keep_existing_answer") is True)
        classification=self._classification(q,kind,body.get("classification"))
        keep_skipped=bool(classification and body.get("keep_existing_answer") is True)
        if kind not in {"value","false_positive","skip","partial","summon","system_turn"} or (kind=="value" and
                (not isinstance(value,str) or value not in options and value not in self.words.get(q["field_type"],()))):
            raise ValueError("请选择候选或目录中的完整名称")
        digest=q["video_sha256"]
        development=q["usage"]=="development"
        requested=body.get("crop")
        if requested and (not development or kind!="value"):
            raise ValueError("此题仅可记录回答，不能归档裁片")
        summon_owner=self.summon_target_owners.get(value) if kind=="value" and q["field_type"]=="目标" else None
        implicit_portrait=summon_owner and isinstance(requested,dict) and not requested.get("label")
        archive=self._crop(q,value,requested) if requested and value!="散件" and not implicit_portrait else None
        evidence={k:q.get(k) for k in ("field_type","keyframes","bbox","ocr_raw","candidates","bbox_source","reason")}
        if kind=="system_turn":
            evidence["system_event"]={"action_class":"duel_referee","executor":REFEREE_NAME,"side":None}
        if summon_owner:
            selected={"mode":"select_unit","kind":"summon","unit":value,"owner":summon_owner}
            if observation and observation[3]:
                selected["side"]=observation[3]
            evidence["command_target"]=selected
        reviewed=body.get("reviewed_until_frame")
        if reviewed is not None:
            window=self.review_frame(q,reviewed)
            evidence["reviewed_until_frame"]=reviewed
            evidence["review_crosses_clock"]=(window["turn_end_exclusive"] is None or reviewed>=window["turn_end_exclusive"])
        earliest=body.get("reviewed_from_frame")
        if earliest is not None:
            first=self.review_frame(q,earliest)
            if earliest<first["turn_start"]:evidence["review_crosses_clock"]=True
        with closing(self.connect()) as cx, cx:
            cx.execute("BEGIN IMMEDIATE")
            if preserve and kind in {"value","skip"}:
                prior=cx.execute("SELECT kind,value FROM answers WHERE qid=?",(q["id"],)).fetchone()
                if prior and tuple(prior)!=(kind,value):
                    raise ValueError("已保存的答案有变化，请重新核对后添加备注")
            changed=cx.execute("""INSERT INTO answers(qid,video_sha,match_id,turn_id,field,usage,kind,value,top1,confidence,probe,evidence)
                          VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(qid) DO UPDATE SET
                          kind=excluded.kind,value=excluded.value,evidence=excluded.evidence,updated_at=CURRENT_TIMESTAMP
                          WHERE NOT (? OR (? AND answers.kind='skip'))""",
                       (q["id"],digest,str(q.get("match_id")),q.get("turn_id"),q["field_type"],q["usage"],kind,value,
                        (q.get("candidates") or [{}])[0].get("value"),q.get("confidence"),bool(q.get("calibration_probe")),encode(evidence),preserve,keep_skipped)).rowcount
            if observation:
                cx.execute("""INSERT INTO review_observations(qid,actor,skill,target_side,reason,note,reference_frames)
                              VALUES(?,?,?,?,?,?,?) ON CONFLICT(qid) DO UPDATE SET actor=excluded.actor,
                              skill=excluded.skill,target_side=excluded.target_side,note=excluded.note,
                              reason=excluded.reason,reference_frames=excluded.reference_frames,updated_at=CURRENT_TIMESTAMP""",observation)
            elif kind=="value" and q["field_type"]=="技能":
                cx.execute("""DELETE FROM review_observations WHERE qid=? AND
                           (reason='unresolved_skill_reading' OR (reason='effect_evidence' AND skill!=?))""",
                           (q["id"],value))
            if classification:
                # An old tab omits turn_side. Keep a reviewed camp unless the reviewer
                # explicitly clears it or changes to a classification without a turn.
                set_side=(classification[0]!="尚未出招" or classification[2]=="before_first_turn"
                          or "turn_side" in (body.get("classification") or {}))
                cx.execute("""INSERT INTO review_classifications(qid,category,name,reason,countdown,turn_side) VALUES(?,?,?,?,?,?)
                              ON CONFLICT(qid) DO UPDATE SET category=excluded.category,name=excluded.name,
                              reason=excluded.reason,countdown=excluded.countdown,
                              turn_side=CASE WHEN ? THEN excluded.turn_side ELSE review_classifications.turn_side END,
                              updated_at=CURRENT_TIMESTAMP""",(q["id"],*classification,set_side))
            elif kind in {"value","system_turn"}:
                cx.execute("DELETE FROM review_classifications WHERE qid=?",(q["id"],))
            elif kind=="false_positive" and q["field_type"]=="施法者":
                cx.execute("DELETE FROM review_classifications WHERE qid=? AND category='召唤物'",(q["id"],))
            if development and changed:
                for table in ("ocr_votes","crops"):
                    cx.execute(f"DELETE FROM {table} WHERE qid=?",(q["id"],))
                raw=q.get("ocr_raw")
                skills=self.skills_by_match[digest].get(q.get("match_id"),())
                if (q["field_type"]=="御魂" and isinstance(raw,str) and raw and raw not in self.souls
                        and not conflicts(raw,skills) and (kind=="false_positive" or kind=="value" and value in self.souls)):
                    # An identified skill explains this particular crop, not every occurrence of its short OCR text.
                    cx.execute("""INSERT INTO ocr_votes SELECT ?,?,?,?,? WHERE NOT EXISTS
                                  (SELECT 1 FROM review_classifications WHERE qid=? AND category='技能')""",
                               (q["id"],digest,self.policy[digest]["quality"],raw,value or "",q["id"]))
                if archive:
                    cx.execute("INSERT INTO crops VALUES(?,?,?,?,?,?,?)",(q["id"],digest,*archive))
                self._update_action(cx,q)
            elif development and (observation or classification):
                self._update_action(cx,q)
        return self.progress()

    def _hud_crop_reason(self,digest,number,box,*,rail=False,status_allowed=False):
        viewport=self.viewports.get(digest)
        if not viewport:return None
        from equipment_icons import hud_icon_obstruction
        from arena_seats import visible_bands
        from replay_viewport import normalized, rect_for, source_to_game_point
        frame=self.frame(digest,number)
        size=(frame.shape[1],frame.shape[0])
        rect=rect_for(viewport,round(2*number/self.media_info(digest)[0]))
        game_box=source_to_game_point(box[:2],rect,size)+source_to_game_point(box[2:],rect,size)
        image=normalized(frame,rect)
        return hud_icon_obstruction(image,[round(v) for v in game_box],visible_bands(image),
                                    rail=rail,status_allowed=status_allowed)

    def _crop(self,q,value,request):
        if value=="无法辨认" or not isinstance(request,dict):
            raise ValueError("裁片需要已确认的名称")
        default_kind=ASSET_KIND.get(q["field_type"])
        kind=request.get("kind") or default_kind
        label=request.get("label") or (value if kind==default_kind else None)
        allowed={"portrait":self.words["施法者"],"soul_icon":self.souls,
                 "status":set(self.words["状态"])|set(self.words["抵抗"])}
        if kind not in allowed or label not in allowed[kind]:
            raise ValueError("请为这张裁片选择对应类别的目录名称")
        if request.get("observed"):
            roi=q.get("asset") or {}
            if roi.get("kind")!=kind:
                raise ValueError("原检测框与裁片类别不符，请手动框选")
        else:
            roi={"kind":kind,"bbox":request.get("bbox"),"frame":q["keyframes"]["highlight"]}
        if not roi.get("bbox"):
            raise ValueError("没有已确认的对应裁片")
        frame=self.frame(q["video_sha256"],roi["frame"])
        x,y,r,b=rectangle(roi["bbox"],frame.shape[1],frame.shape[0])
        blocked=self._hud_crop_reason(q["video_sha256"],roi["frame"],[x,y,r,b],
                                      rail=is_equipment_question(q),status_allowed=kind=="status")
        if blocked:raise ValueError("裁片位于"+blocked+"，请重新框选或取消归档")
        ok,data=cv.imencode(".png",frame[y:b,x:r])
        if not ok:
            raise ValueError("无法归档原像素")
        return roi["frame"],encode([x,y,r,b]),roi["kind"],label,data.tobytes()

    @lru_cache(maxsize=4)
    def _historical_rows(self,digest):
        from decision_catalog import DecisionCatalog
        from replay_version import replay_database
        ver=self.reports[digest]["version"]
        # A record without a bound revision cannot use historical skill overrides.
        if not ver.get("visual_catalog_sha"):
            return {}
        with replay_database(self.media[digest],ver.get("recorded_at"),ver.get("pubdate"),source=self.catalog) as (path,binding):
            if binding.get("visual_catalog_sha")!=ver.get("visual_catalog_sha"):
                return {}
            return {(a,r["name"]):r for a,rows in DecisionCatalog(path).skills.items() for r in rows}

    def _rebind(self,q,e,actor,skill,target):
        from decision_tiers import confirmed_subjects, scoped_version
        report=self.reports[q["video_sha256"]]
        match=next((m for m in report["matches"] if m["match_id"]==q["match_id"]),{})
        picks=match.get("confirmed_picks") or {}
        masters=match.get("confirmed_masters") or {}
        subjects=confirmed_subjects(e["match"]) | {n for roster in picks.values() for n in roster}
        balance = e["version"].get("balance") or {}
        observed = balance.get("souls_observed")
        souls = (balance.get("subjects") or {}).get("souls") or (observed if isinstance(observed, list) else ())
        if observed and not souls:
            # A flag alone cannot identify which sets to check for balance changes.
            return {}
        return scoped_version(report["version"],subjects=subjects,masters=masters,actor=actor,skill=skill,
                              target=target,souls=souls,
                              scope="action",complete=len(picks)==len(masters)==2)

    def _update_action(self,cx,q):
        # Only manual actions with a witnessed pre-click state can be promoted.
        turn=q.get("turn_id")
        if not turn:
            return
        key=(q["video_sha256"],str(q.get("match_id")),turn)
        cx.execute("DELETE FROM human_actions WHERE video_sha=? AND match_id=? AND turn_id=?",key)
        e=self.events.get(key)
        if not e or e.get("input_origin")!="manual_panel" or e.get("acting_side")!="ally":
            return
        proof=e.get("attention_proof") or {}
        clock=proof.get("clock") or {}
        pre,release=clock.get("state_frame"),clock.get("release_frame")
        if (pre is None or release is None or clock.get("manual_panel_count")!=1 or
                clock.get("release_basis") not in {"observed_panel","manual_panel_closed","countdown_and_panel_closed"} or
                clock.get("action_class") in {"time_rift","summon","guardian","duel_referee"} or
                clock.get("control_mode","manual")!="manual" or not clock["start_frame"]<=pre<release<clock["end_frame"]):
            return
        state=(e.get("state") or {}).get("before") or {}
        if state.get("time_s") is None or round(state["time_s"]*clock["fps"])!=pre:
            return
        orb=(state.get("orbs") or {}).get("time_s")
        if orb is not None and not clock["start_frame"]<=round(orb*clock["fps"])<=pre:
            return
        if any(pre<b and a<=release for a,b in clock.get("unseen_intervals",())):
            return
        recoverable={"attention_actor_or_skill_uncorroborated","actor_or_exact_native_title_uncorroborated",
                     "selected_button_and_title_not_confirmed","scope_not_confirmed","target_name_or_click_uncorroborated",
                     "unconfirmed_same_turn_named_response","target_scope_unresolved_or_conflicting",
                     "single_native_title_without_selected_skill"}
        balance=(e.get("version") or {}).get("balance") or {}
        if not balance.get("eligible") or set(e.get("gate_reasons",()))-recoverable or proof.get("evidence_conflicts"):
            return
        d=e.get("decision_evidence") or {}
        ctrl=d.get("preclick_controls") or {}
        if ctrl.get("conflicting_actor_sources") or ctrl.get("conflicting_selection"):
            return
        answers=cx.execute("""SELECT a.qid,field,kind,value,evidence,o.qid IS NOT NULL AS has_observation,o.reason AS observation_reason,c.category,c.turn_side
                              FROM answers a LEFT JOIN review_observations o USING(qid)
                              LEFT JOIN review_classifications c USING(qid) WHERE video_sha=? AND match_id=? AND turn_id=?
                              AND usage='development' AND field IN ('施法者','技能','目标')""",key).fetchall()
        values=defaultdict(set)
        ids=[]
        for row in answers:
            if row["category"]=="尚未出招":
                # The reviewer saw no cast in the displayed frames. A later release in this turn is separate.
                frames=json.loads(row["evidence"])["keyframes"]
                if row["turn_side"]=="enemy" and clock["start_frame"]<=frames["highlight"]<clock["end_frame"]:
                    return
                if frames["before"]<=release<=frames["settlement"]:
                    return
                continue
            if row["kind"]=="false_positive" and row["observation_reason"]=="camera_motion":
                window=json.loads(row["evidence"])["keyframes"]
                if release>window["settlement"] or release<window["before"]:
                    continue
            if row["kind"] in {"false_positive","system_turn"} or row["category"]=="召唤物":
                return
            if row["kind"]=="value":
                evidence=json.loads(row["evidence"])
                if evidence.get("review_crosses_clock"):
                    return
                peak=evidence["keyframes"]["highlight"]
                if not clock["start_frame"]<=peak<clock["end_frame"]:
                    return
                ids.append(row["qid"])
                values[row["field"]].add(row["value"])
        if ("目标" not in values and any(r["field"]=="目标" and r["has_observation"] and
                                         r["kind"] in {"partial","skip"} for r in answers)):
            return
        if not ids or any(len(v)!=1 for v in values.values()):
            return
        manual={k:next(iter(v)) for k,v in values.items()}
        auto=e.get("training_action") or {}
        actor=manual.get("施法者") or auto.get("actor") or (proof.get("actor") if proof.get("actor_confirmed") else None)
        skill=manual.get("技能") or auto.get("skill") or (proof.get("skill") if proof.get("skill_confirmed") else None)
        if not actor or not skill or (ctrl.get("selected_skill") or {}).get("skill") not in {None,skill}:
            return
        same_cast=(actor,skill)==(e.get("actor"),e.get("skill"))
        if not auto and "技能" not in manual:
            marks=proof.get("skill_frames") or []
            border=marks==[release-2,release-1] and pre<=release-2 and clock.get("release_basis") in {"manual_panel_closed","countdown_and_panel_closed"}
            if not marks or not (border or all(release<=f<clock["end_frame"] for f in marks)):
                return
        version=e["version"]
        if same_cast:
            row=self.by_owner.get(actor,{}).get(skill,{})
        else:
            row=self._historical_rows(key[0]).get((actor,skill),{})
            version=self._rebind(q,e,actor,skill,None)
            if not version.get("balance",{}).get("eligible"):
                return
            if row.get("scope_evidence")=="sourced_patch" and not version.get("historical_scope_verified") and version.get("skill_data_provenance")!="dated_snapshot":
                return
        if not row or row.get("kind")=="被动" or row.get("availability") in {"passive","summon","granted"}:
            return
        rule=(version.get("manual_choice_sources") or {}).get(actor+"/"+skill,{}) or (d.get("manual_target_rule") if same_cast else {}) or {}
        if rule.get("same_title_can_trigger_automatically"):
            flare=ctrl.get("paired_selected_flares") or {}
            if not d.get("selected_slot") or flare.get("slot")!=d["selected_slot"] or flare.get("support_frames",0)<2:
                return
        scope=row.get("selection_scope") or (e.get("target_scope") if same_cast else None) or version.get("historical_scope_verified") or row.get("scope")
        chosen=manual.get("目标")
        if selects_self(row):
            if chosen and chosen not in {"self",actor}:return
            effect,command=self_targets(actor,"ally")
        elif scope in SCOPED:
            effective=rule.get("primary_effect_scope",scope)
            effect={"scope":effective,"unit":actor if effective=="self" else None}
            if chosen and chosen not in {effect["scope"],actor if scope=="self" else None}:
                return
            command={"mode":"no_unit_choice"}
        elif scope in {"ally","enemy"}:
            if chosen:
                seats=[s for s in e["match"].get("slots",()) if s.get("unit")==chosen and s.get("side")==scope
                       and s.get("slot_id") and s.get("name_source") and s.get("status") not in {"dead","absent"}]
                if len(seats)!=1 or any(s.get("slot_id")==seats[0]["slot_id"] for s in e["match"].get("identity_conflicts",())):
                    return
                effect={k:seats[0][k] for k in ("unit","side","slot_id")}
                if not same_cast or chosen!=(e.get("target") or {}).get("unit"):
                    version=self._rebind(q,e,actor,skill,chosen)
                    if not version.get("balance",{}).get("eligible"):
                        return
            else:
                if not same_cast:
                    return
                target=auto.get("target")
                if not target and proof.get("target_source") in {"confirmed_input_and_seat","seat_response"}:
                    marks=proof.get("response_frames") or ([release] if proof["target_source"]=="confirmed_input_and_seat" else [])
                    if marks and all(release<=f<clock["end_frame"] for f in marks):
                        target=proof.get("target")
                if not target or target.get("side")!=scope or not target.get("slot_id") or not target.get("unit"):
                    return
                effect={k:target[k] for k in ("unit","side","slot_id")}
            command={"mode":"select_unit",**effect}
        else:
            return
        label={"actor":actor,"actor_side":"ally","skill":skill,"target":effect,"command_target":command}
        area=row.get("effect_scope") or (e.get("effect_scope") if same_cast else None)
        if area:
            label["effect_scope"]=area
            label["effect_timing"]=(e.get("effect_timing") if same_cast else None) or row.get("effect_timing","on_cast")
            if area in SCOPED:label["effect_target"]={"scope":area,"timing":label["effect_timing"]}
        record={"tier":"A_human_verified","record_type":"action","video_sha256":key[0],"match_id":q.get("match_id"),
                "label":label,"turn_clock":clock,"state_before":state,"pre_turn_buttons":e.get("buttons",[]),
                "version":version,"annotation_ids":sorted(ids),"human_fields":sorted(manual)}
        cx.execute("INSERT INTO human_actions VALUES(?,?,?,?,?)",(*key,"A_human_verified",encode(record)))
