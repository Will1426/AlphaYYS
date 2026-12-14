"""Idempotent local match memory. Only confirmed observations are retained."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
from match_actions import bans_of, merge_actions, released_actions
from match_observations import equipment_fact, record_equipment, record_speed, replay_opening
from time import time

ROOT=Path(__file__).resolve().parent
MEMORY=ROOT/"private/match_memory.sqlite"
SIDES=("ally","enemy")
RESULTS={"win","loss","draw"}
BLOCKED={"calibration_only","holdout","held_out","compatibility_only","blind"}
SCHEMA="""
CREATE TABLE IF NOT EXISTS matches (
  source TEXT NOT NULL, game TEXT NOT NULL, played REAL NOT NULL, personal INTEGER NOT NULL,
  result TEXT CHECK(result IN ('win','loss','draw')), manual INTEGER NOT NULL DEFAULT 0,
  observation TEXT NOT NULL, PRIMARY KEY(source,game));
CREATE INDEX IF NOT EXISTS by_date ON matches(played DESC);
CREATE TABLE IF NOT EXISTS ingested_videos (
    sha256 TEXT PRIMARY KEY, file_name TEXT NOT NULL, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL,
    ingested_at REAL NOT NULL, matches_found INTEGER NOT NULL);
"""


def stamp(value):
    if value is None:return None
    if isinstance(value,(int,float)):return float(value)
    dt=datetime.fromisoformat(str(value).replace("Z","+00:00"))
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).timestamp()


def read_json(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def check_admission(digest, tags, annotations=None):
    if not digest or any(str(t).lower() in BLOCKED for t in tags):
        raise ValueError("独立校准、盲测与兼容素材不能导入经验库")
    root=Path(annotations).resolve().parent.parent if annotations else ROOT
    manifest=root/"data/review-sources.json"
    if manifest.is_file() and any(r.get("sha256")==digest and str(r.get("usage","")).lower() in BLOCKED for r in read_json(manifest)):
        raise ValueError("登记为独立校准的录像不能用于学习")
    for filename in ("creator-transfer-protocol.json","creator-transfer-v2-protocol.json"):
        file=root/"samples"/filename
        if file.is_file():
            info=read_json(file)
            protected={info.get("held_out",{}).get("clip_sha256"),*(v.get("media_sha256") for v in info.get("anonymous_inputs",{}).values())}
            if digest in protected:
                raise ValueError("独立盲测录像不能用于学习")
    if annotations and Path(annotations).is_file():
        with closing(sqlite3.connect(Path(annotations).resolve().as_uri()+"?mode=ro",uri=True)) as db:
            # Read split membership only. No answer, correctness label or image is selected.
            if db.execute("SELECT 1 FROM answers WHERE video_sha=? AND usage='calibration_only' LIMIT 1",(digest,)).fetchone():
                raise ValueError("已登记独立校准的录像不能用于学习")


def names(values):
    if isinstance(values,dict):
        return [values.get(str(i),values.get(i)) or None for i in range(1,6)]
    return (list(values or [])+[None]*5)[:5]


def speed_observation(lower,upper):
    pair=[float(x) if x is not None else None for x in (lower,upper)]
    if pair==[None,None] or any(x is not None and (not math.isfinite(x) or x<=0) for x in pair):
        return None
    if all(x is not None for x in pair) and pair[0]>pair[1]:return None
    return pair


def observations(row):
    picks={s:names(row.get("picks",{}).get(s)) for s in SIDES}
    if any(n is not None and (not isinstance(n,str) or not n.strip()) for sides in picks.values() for n in sides):
        raise ValueError("翻牌名单包含无效名字")
    seats={}
    for k,v in row.get("seats",{}).items():
        if str(k) not in {"1","2","3","4","5"} or not isinstance(v,dict):continue
        unit=picks["enemy"][int(k)-1]
        if not unit or unit!=v.get("name"):continue
        soul=v.get("soul") if v.get("soul_confirmed") else None
        bounds=speed_observation(*v["speed"]) if v.get("speed_measured") and v.get("speed") else None
        history=list(dict.fromkeys(n for n in v.get("soul_history",[]) if isinstance(n,str) and n))
        if soul or bounds or history:seats[str(k)]={"name":unit,"soul":soul,"speed":bounds,"soul_history":history}
    result=dict(picks=picks,masters={k:v for k,v in row.get("masters",{}).items() if k in SIDES and v},seats=seats,
                bans=bans_of(row.get("bans")), actions=merge_actions([],row.get("actions") or []))
    if row.get("decisions"):
        result["decisions"]=row["decisions"]
    if type(row.get("observed_releases")) is int:
        result["observed_releases"]=row["observed_releases"]
    return result


class MatchMemory:
    def __init__(self,path=MEMORY):
        self.path=Path(path)

    def _store(self,db,record):
        source=str(record["source"]);game=str(record["game"])
        check_admission(source.removeprefix("video:"),(record.get("usage"),))
        data=observations(record)
        result=record.get("result")
        if result is not None and result not in RESULTS:raise ValueError("胜负记录无效")
        played=stamp(record.get("played"))
        if not source or not game or played is None or not math.isfinite(played):
            raise ValueError("归档需稳定来源、局号与对局日期")
        old=db.execute("SELECT observation,result,manual,personal,played FROM matches WHERE source=? AND game=?",(source,game)).fetchone()
        manual=bool(record.get("manual"));personal=bool(record.get("personal"))
        if old:
            before=json.loads(old[0])
            data["actions"]=merge_actions(before.get("actions",[]),data["actions"])
            if "observed_releases" in before:
                data["observed_releases"]=max(before["observed_releases"],data.get("observed_releases",0))
            if before.get("decisions"):
                comparisons={d["turn"]:d for d in before["decisions"]}
                comparisons.update((d["turn"],d) for d in data.get("decisions",()))
                data["decisions"]=list(comparisons.values())
            prior_bans=bans_of(before.get("bans"))
            data["bans"]={s:data["bans"][s] or prior_bans[s] for s in SIDES}
            for side in SIDES:
                for i,n in enumerate(before["picks"][side]):
                    if data["picks"][side][i] is None:data["picks"][side][i]=n
            data["masters"]={**before["masters"],**data["masters"]}
            for k,v in before["seats"].items():
                if v["name"]!=data["picks"]["enemy"][int(k)-1]:continue
                current=data["seats"].get(k,{})
                merged={**v,**{f:val for f,val in current.items() if val is not None}}
                merged["soul_history"]=list(dict.fromkeys([*v.get("soul_history",()),*current.get("soul_history",())]))
                data["seats"][k]=merged
            if old[2] and not manual or result is None:result=old[1]
            elif old[1] and result!=old[1] and not manual:raise ValueError("两个自动结算结果冲突，请手动核定")
            manual=manual or bool(old[2]);personal=personal or bool(old[3]);played=old[4]
        db.execute("INSERT OR REPLACE INTO matches VALUES(?,?,?,?,?,?,?)",(source,game,played,int(personal),result,int(manual),json.dumps(data,ensure_ascii=False)))
        return old is None

    def connect(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        db=sqlite3.connect(self.path,timeout=15)
        db.executescript(SCHEMA)
        return db

    def store(self,record):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            return self._store(db,record)

    def processed(self,digest):
        with closing(self.connect()) as db:
            return db.execute("SELECT 1 FROM ingested_videos WHERE sha256=?",(digest,)).fetchone() is not None

    def store_video(self,digest,path,stat,records):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM ingested_videos WHERE sha256=?",(digest,)).fetchone():
                return False
            for record in records:
                if record["source"]!="video:"+digest:
                    raise ValueError("录像摘要与文件指纹不一致")
                self._store(db,record)
            db.execute("INSERT INTO ingested_videos VALUES(?,?,?,?,?,?)",
                       (digest,path.name,stat.st_size,stat.st_mtime_ns,time(),len(records)))
            return True

    def recent_review(self):
        """Look up the previous session only on demand, outside the capture loop."""
        if not self.path.is_file():
            return None
        with closing(sqlite3.connect(self.path.resolve().as_uri()+"?mode=ro",uri=True,timeout=1)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='matches'").fetchone():
                return None
            for game,result,raw in db.execute(
                    "SELECT game,result,observation FROM matches WHERE personal=1 "
                    "AND source LIKE 'live:%' ORDER BY played DESC"):
                data=json.loads(raw)
                if data.get("decisions"):
                    return dict(data,game=game,result=result,read_only=True)

    def rows(self):
        if not self.path.is_file():return []
        with closing(sqlite3.connect(self.path.resolve().as_uri()+"?mode=ro",uri=True,timeout=3)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type=\x27table\x27 AND name=\x27matches\x27").fetchone():return []
            values=db.execute("SELECT played,personal,result,observation FROM matches ORDER BY played DESC,source,game").fetchall()
        return [({"bans":bans_of(None),"actions":[]} | json.loads(obs) | dict(played=day,personal=bool(personal),result=result)) for day,personal,result,obs in values]


def matchup_name(foes,definitions):
    observed=Counter(n for n in foes if n)
    if not observed:return None
    scores=[(sum((observed & Counter(s["name"] for s in d["seats"])).values()),d["id"]) for d in definitions]
    if not scores:return None
    best=max(n for n,_ in scores)
    hits=[ident for n,ident in scores if n==best]
    return hits[0] if len(hits)==1 and best>=2 else None


def quantile(data,percent):
    ordered=sorted(data)
    point=(len(ordered)-1)*percent;i=int(point)
    return ordered[i]+(ordered[min(i+1,len(ordered)-1)]-ordered[i])*(point-i)


class Experience:
    def __init__(self,rows=(),now=None,half_life=90.):
        self.rows=tuple(rows)
        current=math.floor(time()/86400)*86400 if now is None else now
        self.now,self.half_life=current,half_life
        self.weights=[2**(-max(0,current-r['played'])/(86400*half_life)) for r in self.rows]

    def ban_counts(self,side="enemy"):
        if side not in SIDES:raise ValueError("未知禁选方")
        counts=Counter()
        for row,weight in zip(self.rows,self.weights):
            name=bans_of(row.get("bans"))[side]
            if name:counts[name]+=weight
        return counts

    def ban_cohort(self,bans=None):
        excluded=set(filter(None,bans or ()))
        rows=[r for r in self.rows if any(bans_of(r.get("bans")).values())]
        exact=[r for r in rows if excluded and excluded.intersection(bans_of(r.get("bans")).values())]
        return Experience(exact or rows,now=self.now,half_life=self.half_life)

    def profiles(self,definitions,catalog=None):
        from copy import deepcopy
        from shikigami_registry import registry
        from soul_inference import LINEUP_PAIR_BONUS, SCATTER
        defs=deepcopy(definitions)
        for row in self.rows:
            foes=row["picks"]["enemy"]
            if not all(foes) or matchup_name(foes,defs):continue
            canonical=sorted(foes)
            species_rows=[s for d in defs for s in d["seats"]]
            if any(n not in registry.names for n in foes):continue
            # Reuse modeled role constraints. With no source for a seat leave the lineup observational.
            seats=[]
            for n in canonical:
                spec=next((s for s in species_rows if s["name"]==n),None)
                if spec is None:break
                seats.append(deepcopy(spec))
            if len(seats)==5:
                commander=row["masters"].get("enemy")
                if commander not in ("晴明","神乐","源赖光"):continue
                ident="observed-"+sha256(json.dumps([canonical,commander],ensure_ascii=False).encode()).hexdigest()[:12]
                if not any(d["id"]==ident for d in defs):
                    defs.append(dict(id=ident,name="实录·"+"、".join(canonical),commander=commander,seats=seats,sources=[],notes=["实测阵容；缺测席位沿用已建模职能约束"]))
        samples=defaultdict(list);freq=Counter()
        cohorts=[matchup_name(row["picks"]["enemy"],defs) for row in self.rows]
        newest={}
        for ident,w in zip(cohorts,self.weights):
            if ident:newest[ident]=max(newest.get(ident,0.),w)
        for row,weight,ident in zip(self.rows,self.weights,cohorts):
            if not ident:continue
            freq[ident]+=weight
            for k,v in row["seats"].items():
                if row["picks"]["enemy"].count(v["name"])==1:samples[ident,v["name"]].append((v,round(weight/newest[ident],8)))
        for d in defs:
            d["memory_weight"]=1.+freq[d["id"]]
            for seat in d["seats"]:
                obs=samples[d["id"],seat["name"]]
                if not obs:continue
                votes=Counter({seat["soul"]:2.})
                intervals=[]
                for v,w in obs:
                    if v.get("soul") in {SCATTER,*LINEUP_PAIR_BONUS}:votes[v["soul"]]+=w
                    if v.get("speed"):intervals.append((v["speed"],w))
                if len(votes)>1:seat["observed_souls"]=dict(votes)
                if intervals and catalog and Path(catalog).is_file():
                    from soul_inference import MAIN, PUBLIC_ROLL, catalog_panel
                    base=catalog_panel(seat["name"],catalog).speed
                    min_speed=base+MAIN["speed"]*seat.get("mains",()).count("speed")
                    max_speed=min_speed+36*PUBLIC_ROLL["speed"][1]
                    legal=[]
                    for (lo,hi),w in intervals:
                        if (lo is None or lo<=max_speed) and (hi is None or hi>=min_speed):
                            legal.append(([max(min_speed,lo) if lo is not None else None,
                                           min(max_speed,hi) if hi is not None else None],w))
                    intervals=legal
                if intervals:
                    low,high=seat["speed"]
                    for side,prior in enumerate((low,high)):
                        evidence=[(bounds[side],w) for bounds,w in intervals if bounds[side] is not None]
                        if evidence:
                            n=sum(w for _,w in evidence)
                            ordered=sorted(evidence);cut=n*(.10 if side==0 else .90);running=0.
                            for val,w in ordered:
                                running+=w
                                if running>=cut:break
                            if side==0:low=(2*prior+n*val)/(2+n)
                            else:high=(2*prior+n*val)/(2+n)
                    if low<=high:seat["speed"]=[low,high]
        return defs

    def calibrated(self,simulation,ally,commander,opponent,definitions,strength=12.):
        if not opponent:return simulation
        key=sorted(ally)
        wins=n=0.
        for r,w in zip(self.rows,self.weights):
            if not r["personal"] or r["result"] not in RESULTS or sorted(x for x in r["picks"]["ally"] if x)!=key:continue
            if r["masters"].get("ally")!=commander or matchup_name(r["picks"]["enemy"],definitions)!=opponent:continue
            guide=next(d for d in definitions if d["id"]==opponent)
            overlaps=Counter(n for n in r["picks"]["enemy"] if n) & Counter(s["name"] for s in guide["seats"])
            if sum(overlaps.values())<3:continue
            wins+=w*int(r["result"]=="win");n+=w
        if not n:return simulation
        if not 0<=simulation<=1 or strength<=0:raise ValueError("模拟胜率或先验强度无效")
        alpha=min(strength*(1.-1e-8),max(strength*1e-8,simulation*strength))
        return (alpha+wins)/(strength+n)


def replay_records(path,*,personal=False,played=None,annotations=None,references=None):
    source=Path(path)
    folder=source if source.is_dir() else source.parent
    if source.is_dir() or source.name=="summary.json":
        file=next((folder/n for n in ("decisions.json","summary.json") if (folder/n).is_file()),folder/"decisions.json")
    else:file=source
    if file.is_dir() or not file.is_file():raise ValueError("请选择 run_replay 对局目录或 decisions.json")
    d=read_json(file)
    video=d.get("video") if isinstance(d.get("video"),dict) else {}
    digest=d.get("sha256") or video.get("sha256")
    version=d.get("version") or (d["video"].get("version",{}) if isinstance(d.get("video"),dict) else {})
    check_admission(digest,(d.get("usage"),version.get("dataset_scope"),d.get("split")),annotations)
    date=played or version.get("recorded_at") or version.get("pubdate") or version.get("effective_utc")
    if not date:raise ValueError("摘要无录像日期，可用 --played 指定")
    matches=d.get("matches")
    if not isinstance(matches, list):
        raise ValueError("摘要未包含可分局的翻牌信息，须用 run_replay --decisions 或 --learn")
    if not matches:
        return
    attention=read_json(folder/"attention.json") if (folder/"attention.json").is_file() else {}
    for m in matches:
        check_admission(digest,(m.get("usage"),m.get("split"),m.get("version",{}).get("dataset_scope")),annotations)
        picks=m.get("confirmed_picks") or (m.get("training_lineup") or {}).get("picks",{})
        if not any(filter(None,names(picks.get("enemy")))):continue
        seats={}
        def save(eq,name):
            foe=names(picks.get("enemy"))
            if not name or foe.count(name)!=1:return
            seat=seats.setdefault(str(foe.index(name)+1),dict(name=name))
            record_equipment(seat,equipment_fact(eq),eq.get("state_origin"))
        for t in attention.get("turns",[]):
            if str(t.get("turn_id","")).split("/")[0]!=str(m["match_id"]):continue
            eq=(t.get("proof") or {}).get("equipment") or {}
            if eq.get("side")=="enemy" and equipment_fact(eq):
                save(eq,eq.get("unit"))
            for eq in t.get("reads",[]):
                if eq.get("kind") in {"equipped_soul","rail_equipment"} and eq.get("status") in {"confirmed","high-confidence"} and eq.get("side",t.get("side"))=="enemy" and equipment_fact(eq):
                    save(eq,eq.get("unit") or t.get("actor"))
        for eq in attention.get("soul_state_changes",[]) + m.get("rail_equipment",[]):
            if str(eq.get("turn_id",m["match_id"])).split("/")[0]!=str(m["match_id"]) or eq.get("side")!="enemy":continue
            if eq.get("status") in {"confirmed","high-confidence"} and eq.get("set") and eq.get("set")!="无生效套装":
                save(eq,eq.get("unit"))
        for speed in [*m.get("measured_speeds",[]),*replay_opening(attention,m["match_id"],references)]:
            record_speed(seats,names(picks.get("enemy")),speed)
        yield dict(source="video:"+digest,game=m["match_id"],played=date,personal=personal,picks=picks,masters=m.get("confirmed_masters",{}),
                   result=m.get("confirmed_result"),seats=seats,
                   bans=bans_of(m.get("confirmed_bans") or m.get("bans") or (m.get("training_lineup") or {}).get("bans")),
                   actions=released_actions(d.get("events",[]),m["match_id"]))


def main(argv=None):
    parser=argparse.ArgumentParser(description="把正式服录像的已确认对局导入本机经验库")
    parser.add_argument("replay",type=Path);parser.add_argument("--db",type=Path,default=MEMORY)
    parser.add_argument("--personal",action="store_true",help="录像为本账号实战，可校准本账号交手胜率")
    parser.add_argument("--played",help="对局日期")
    parser.add_argument("--reference-speed",action="append",default=[],metavar="式神=速度",help="已证实的我方开场速度，用于同帧行动条实测")
    a=parser.parse_args(argv);memory=MatchMemory(a.db)
    anchors={n:float(v) for n,v in (x.rsplit("=",1) for x in a.reference_speed)}
    records=list(replay_records(a.replay,personal=a.personal,played=a.played,references=anchors,annotations=ROOT/"private/human_annotations.sqlite"))
    added=sum(memory.store(r) for r in records)
    print(f"识别 {len(records)} 局，新增 {added} 局，已有 {len(records)-added} 局。")

if __name__=="__main__":main()

