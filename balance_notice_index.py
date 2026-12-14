"""Index potentially relevant mentions in full national-server maintenance announcements.

Supply a directory of public notice transcriptions with URL on line 1, title on
line 2 and text underneath. Their SHA-256 values are recorded for repeat review.
This command only writes a review index, never marks a change as modelled.
"""
import argparse
from collections import defaultdict
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import sqlite3


# Ordinary patches often have sections for event rewards, appearance and live
# balance on the same day. Keep section ownership and clause-level exceptions.
HEADING = re.compile(r"^\s*(?:\d+[.、．]|[一二三四五六七八九十]+、)")
COSMETIC = re.compile(r"穿模|音效|配音|语音|文案|错别字|皮肤|立绘|建模|模型|头像|展示|外观|染色|特效|动作表现|表现异常|显示异常|视觉|图鉴|文字描述|技能描述|技能图标|施法动画|灵体表现")
PVE = re.compile(r"仅(?:在|对).{0,15}(?:首领|怪物|副本)|(?:首领战|[Pp][Vv][Ee]|御魂副本|秘闻副本|探索副本|活动副本|逢魔之时|狩猎战|地域鬼王|超鬼王|麒麟副本|道馆副本)")
MATERIAL = re.compile(r"伤害|鬼火|概率|回合|冷却|系数|数值|抵抗|行动条|驱散|免疫|控制|结算|触发|生效|施放|释放|攻击|护盾|生命|消耗|治疗|层数|状态|御魂效果|技能效果|机制|交互|目标")
CHANGE = re.compile(r"调整|提升|降低|增加|新增|减少|改为|变更|重做|修复|优化|异常|移除|不能|失效|无效|修正|修改|改动")
PRESENTATION_ONLY = re.compile(r"(?:显示|展示|音效|外观|文案|动画|图标|特效|穿模|文本)(?:异常|缺失|重叠|错误|问题)|仅(?:修改|优化|调整)(?:技能)?(?:描述|文案)")
MECHANICS_HEADING = re.compile(r"(?:技能|数值|战斗机制|御魂效果|战斗平衡).{0,4}(?:调整|修正|改动|重做)|(?:调整|优化).{0,4}(?:战斗机制|御魂效果)")
DIRECT = re.compile(r"(?:伤害|概率|系数|冷却|消耗|持续时间|目标|数值|鬼火|层数).{0,8}(?:提升|降低|增加|减少|调整为|改为|由.{1,6}至)|(?:由|从)\s*\d+.{0,10}(?:提升|下调|改|调整|降低|增加|减少)|(?:无法|未能|重复|错误)(?:触发|释放|施放|结算|扣除|消耗|获得|选取)|(?:技能效果|机制|数值|交互).{0,6}(?:异常|调整|重做)|与.{0,15}(?:效果|御魂).{0,6}交互")
LIVE = re.compile(r"斗技|所有玩法|全模式|全场景")


def combat_clause(line, heading=""):
    if (PVE.search(line) or PVE.search(heading)) and not LIVE.search(line+" "+heading):
        return False
    if PRESENTATION_ONLY.search(line) and not DIRECT.search(PRESENTATION_ONLY.sub("",line)):
        return False
    if DIRECT.search(line):
        return True
    if COSMETIC.search(line) and not re.search(r"实际效果(?:发生|同步|由|调整|改为)|与.*实际效果不符",line):
        return False
    if MECHANICS_HEADING.search(line):
        return True
    if MECHANICS_HEADING.search(heading):
        return True
    if CHANGE.search(line) and (MATERIAL.search(line) or "技能" in line):
        return True
    return bool(re.search(r"(?:修复|调整).{0,25}(?:战斗|技能|御魂).{0,15}(?:问题|异常)", heading+" "+line))


def index_mentions(database, notices):
    with sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True) as cx:
        units = {n for n, in cx.execute("SELECT name FROM decision_unit")}
        souls = {n for n, in cx.execute("SELECT DISTINCT name FROM soul_version") if n}
        skills = defaultdict(set)
        for n, owner in cx.execute("SELECT name, owner FROM decision_skill"):
            if n and len(n)>=2:
                skills[n.replace("・","·")].add(owner)
    patterns = [re.compile("|".join(map(re.escape,sorted(names,key=lambda n:(-len(n),n)))))
                for names in (units|souls, skills)]
    def entities(s):
        names=set(patterns[0].findall(s))
        found={("unit",n) for n in names & units}|{("soul",n) for n in names & souls}
        for token in patterns[1].findall(s):
            found.update(("unit",n) for n in skills[token])
        return found
    index={"unit":defaultdict(list),"soul":defaultdict(list)}
    for day,body in sorted(notices.items()):
        hit=set()
        head=""
        local_subjects=set()
        for line in body.replace("・","·").splitlines():
            if HEADING.match(line) or line in {"重要更新","体验优化","问题修正","问题修复"}:
                head=line
                local_subjects=set()
            elif entities(line) and len(line)<36 and not re.search(r"[。；;，,]",line) and not CHANGE.search(line):
                # Named subheadings in a balance section may precede the actual numbers.
                local_subjects=entities(line)
            for clause in re.split(r"[；;。]",line):
                if clause and combat_clause(clause,head):
                    hit.update(entities(clause)|entities(head)|local_subjects)
        for kind,name in sorted(hit):
            index[kind][name].append(day)
    return {k:dict(sorted(v.items())) for k,v in index.items()}


def normalized_body(lines):
    # Match the public article body independently of site navigation and lead-in.
    start = next((i for i,l in enumerate(lines) if l.strip() in {"※维护时间","亲爱的阴阳师大人：","※亲爱的阴阳师大人："}), None)
    if start is None:
        start = next((i for i,l in enumerate(lines) if re.search(r"20\d\d年\d+月\d+日.{0,10}\d+:\d+",l)), 0)
    return "\n".join(l.strip() for l in lines[start:] if l.strip())


def build(directory, database):
    notices, hashes = {}, {}
    for path in sorted(Path(directory).glob("*.txt")):
        lines = path.read_text("utf-8-sig").splitlines()
        if len(lines)<4:
            continue
        found = re.search(r"(\d{1,2})月(\d{1,2})日维护", lines[1])
        issued = next((l for l in lines[2:14] if re.fullmatch(r"20\d\d-\d\d-\d\d",l)), None)
        if not (found and issued):
            continue
        day = date(int(issued[:4]),int(found[1]),int(found[2])).isoformat()
        body = normalized_body(lines[2:])
        if day in notices and body!=notices[day]:
            raise ValueError(f"Different transcriptions for {day}; review before merging")
        notices[day] = body
        hashes[day] = {"day":day,"source":lines[0],"title":lines[1],"body_sha256":hashlib.sha256(body.encode()).hexdigest()}
    return {"notices":list(dict(sorted(hashes.items())).values()),"mentions":index_mentions(database,notices)}


def refresh_ledger(ledger,index):
    """Replace uncurated dates only for documents identical to the reviewed source."""
    corpus={n["day"]:n.get("body_sha256") for n in ledger["notices"]}
    verified={n["day"] for n in index["notices"] if corpus.get(n["day"])==n["body_sha256"]}
    if not verified:
        raise ValueError("No matching reviewed notice bodies")
    for kind, entries in ledger["unresolved_mentions"].items():
        curated=set(ledger["manual_subjects"][kind])
        for name in set(entries) | set(index["mentions"][kind]):
            if name in curated or name not in ledger["reviewed_subjects"][kind]:
                continue
            dates=(set(entries.get(name,()))-verified)|(set(index["mentions"][kind].get(name,())) & verified)
            if dates:
                entries[name]=sorted(dates)
            else:
                entries.pop(name,None)
    ledger["mention_filter"]="balance_notice_index.combat_clause; only verified source bodies; manually reviewed changes retained"
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcripts",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--db",type=Path,default=Path(__file__).with_name("data")/"onmyoji.sqlite")
    parser.add_argument("--ledger",type=Path,help="Write an updated copy of an existing subject balance ledger")
    args = parser.parse_args()
    output=build(args.transcripts,args.db)
    if args.ledger:
        output=refresh_ledger(json.loads(args.ledger.read_text("utf8")),output)
    from replay_analyze import atomic_text
    atomic_text(args.output,json.dumps(output,indent=2,ensure_ascii=False)+"\n")
