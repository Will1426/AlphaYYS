"""Tiny public catalogue for offline tests. An installed catalogue takes precedence.

The numeric panels, names and four-piece reference clauses used by the contract
tests come from the 2026-11-03 public Huiji snapshot (https://yys.huijiwiki.com/).
Wiki text is attributed under CC BY-NC-SA 3.0; game names belong to NetEase.
The fixture has no artwork or account records. Its abbreviated skill descriptions
exercise decision compilation; it is never used by the simulator or visual reader.
"""
import hashlib
import json
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from catalog import SCHEMA
from decision_catalog import DEFAULT_DB, DecisionCatalog, refresh


# Enough base panels to run the independent five-opponent inference oracle.
PANELS = {
    "阎魔": (11962,2466,454,127,.05),
    "镰鼬": (11620,2680,432,117,.05),
    "匣中少女": (13670,2439,392,119,.03),
    "白藏主": (14240,1822,472,111,.05),
    "妖刀姬": (10025,3270,397,111,.12),
}
SKILL_ROWS = [
    ("阎魔呱",1,"呱·鬼面",0,"enemy","攻击敌方目标，造成攻击100%伤害。"),
    ("阎魔呱",3,"呱·怨魂重压",3,"enemy","攻击敌方目标，造成攻击105%伤害。"),
    ("赤舌",1,"海扁",0,"enemy","攻击敌方目标，造成攻击100%伤害。"),
    ("三尾狐",3,"红颜怒发",3,"enemy","攻击敌方目标3次，每次造成攻击88%伤害。"),
    ("烟烟罗",3,"烟之鬼",3,"enemy","攻击敌方目标，随后攻击敌方全体。"),
    ("雪御前",2,"龙胆·绽",0,"none","召唤龙胆蓝璃。"),
    ("鬼王酒吞童子",3,"天火怒焱",3,"self","推迟敌方全体行动条。"),
    ("因幡辉夜姬",2,"愿满夜",2,"field","开启幻境。"),
    ("白藏主",3,"梦山狐影",3,"field","开启结界。"),
    ("大夜摩天阎魔",3,"安魂鬼域",3,"enemy","指定敌方目标。"),
    ("天剑韧心鬼切",3,"天剑·断恶斩",3,"enemy","攻击敌方目标。"),
    ("阎魔",3,"怨魂重压",3,"enemy","指定敌方目标。"),
    ("神无月",3,"美梦赐予",2,"ally","指定友方目标。"),
    ("绘世花鸟卷",3,"绘梦浮生",2,"enemy","指定敌方目标。"),
    ("帝释天",2,"无垢莲华",2,"enemy","指定敌方目标。"),
    ("荒",2,"星辰之境",2,"enemy","指定敌方目标。"),
    ("八岐大蛇",3,"神念之影",3,"all_enemies","攻击敌方全体。"),
    ("云间不见岳",2,"炎崖",3,"field","开启结界。"),
    ("云间不见岳",3,"归山之路",2,"all_allies","友方全体获得保护。"),
    ("初音未来",3,"音之舞曲·中幕",3,"all_allies","推进友方全体行动条。"),
    ("大岳丸",3,"无尽剑狱",3,"enemy","指定敌方目标。"),
    ("麓铭大岳丸",3,"断末无铭",3,"all_enemies","攻击敌方全体。"),
]
FOX_LEVELS = [
    "伤害增加至97%",
    "造成伤害时有100%基础概率附加1层5级「中毒」，再附加1层「狐袭印记」，每层造成攻击10%间接伤害；「中毒」和「狐袭印记」均持续2回合",
    "伤害增加至106%", "「狐袭印记」的间接伤害增至20%", "「中毒」和「狐袭印记」持续回合数增至3回合",
]

SOUL_NAMES = [
    (0, '雪幽魂', '防御加成30%', 4),
    (1, '地藏像', '生命加成15%', 4),
    (2, '蝠翼', '攻击加成15%', 4),
    (3, '涅槃之火', '生命加成15%', 4),
    (4, '三味', '暴击15%', 4),
    (5, '魍魉之匣', '效果抵抗15%', 4),
    (6, '被服', '生命加成15%', 4),
    (7, '招财猫', '防御加成30%', 4),
    (8, '反枕', '防御加成30%', 4),
    (9, '轮入道', '攻击加成15%', 4),
    (10, '日女巳时', '防御加成30%', 4),
    (11, '镜姬', '生命加成15%', 4),
    (12, '钟灵', '生命加成15%', 4),
    (13, '狰', '攻击加成15%', 4),
    (14, '火灵', '效果命中15%', 4),
    (15, '鸣屋', '攻击加成15%', 4),
    (16, '心眼', '攻击加成15%', 4),
    (17, '树妖', '生命加成15%', 4),
    (18, '网切', '暴击15%', 4),
    (19, '阴摩罗', '攻击加成15%', 4),
    (20, '伤魂鸟', '暴击15%', 4),
    (21, '破势', '暴击15%', 4),
    (22, '镇墓兽', '暴击15%', 4),
    (23, '珍珠', '防御加成30%', 4),
    (24, '骰子鬼', '效果抵抗15%', 4),
    (25, '蚌精', '效果命中15%', 4),
    (26, '魅妖', '防御加成30%', 4),
    (27, '针女', '暴击15%', 4),
    (28, '木魅', '防御加成30%', 4),
    (29, '薙魂', '生命加成15%', 4),
    (30, '返魂香', '效果抵抗15%', 4),
    (31, '狂骨', '攻击加成15%', 4),
    (32, '幽谷响', '效果抵抗15%', 4),
    (33, '土蜘蛛', '随机属性加成', 2),
    (34, '胧车', '随机属性加成', 2),
    (35, '荒骷髅', '随机属性加成', 2),
    (36, '地震鲶', '随机属性加成', 2),
    (37, '蜃气楼', '随机属性加成', 2),
    (38, '飞缘魔', '效果命中15%', 4),
    (39, '兵主部', '攻击加成15%', 4),
    (40, '青女房', '暴击15%', 4),
    (41, '涂佛', '生命加成15%', 4),
    (42, '鬼灵歌伎', '随机属性加成', 2),
    (43, '遗念火', '效果命中15%', 4),
    (44, '共潜', '效果抵抗15%', 4),
    (45, '恶楼', '生命加成15%', 4),
    (46, '贝吹坊', '攻击加成15%', 4),
    (47, '海月火玉', '暴击15%', 4),
    (48, '出世螺', '防御加成30%', 4),
    (49, '火之车', '防御加成30%', 4),
    (50, '隐念', '攻击加成15%', 4),
    (51, '叠叩', '生命加成15%', 4),
    (52, '应声虫', '暴击15%', 4),
    (53, '元兴寺', '效果命中15%', 4),
    (54, '钓瓶火', '效果抵抗15%', 4),
    (55, '夜荒魂', '唯一被动，携带者回合内对怪物造成控制效果或放逐时，每命中1个目标，使全体非召唤物友方提升15点速度（单次控制重复命中同目标时，仅生效1次），最多提升90点，维持1回合。', 2),
    (56, '无刀取', '暴击伤害20%', 4),
    (57, '奉海图', '防御加成30%', 4),
    (58, '八咫镜', '随机属性加成', 2),
    (59, '天羽羽斩', '随机属性加成', 2),
    (60, '预言星盘', '随机属性加成', 2),
    (61, '月之石', '随机属性加成', 2),
    (62, '纺缘锤', '随机属性加成', 2),
    (63, '稻荷穗箭', '随机属性加成', 2),
    (64, '片叶之苇', '暴击15%', 4),
    (65, '尘冢', '攻击加成15%', 4),
    (66, '油赤子', '效果命中15%', 4),
    (67, '夜啼石', '生命加成15%', 4),
    (68, '夜送犬', '效果抵抗15%', 4),
    (69, '雨降', '防御加成30%', 4),
]

SOUL_RULES = {
    '地藏像': '受到暴击时，自身100%、友方30%概率获得1回合护盾，能吸收10%生命上限的伤害；对被嘲讽目标降低60%触发概率。',
    '招财猫': '回合开始时，有50%的概率获得2点鬼火。',
    '轮入道': '回合结束时，有20%概率获得新的回合。',
    '日女巳时': '造成伤害时，有20%概率击退目标30%行动条，若其带有增益状态、印记，触发概率提升10%。',
    '钟灵': '造成伤害时，有10%基础概率使目标眩晕1回合。若敌方无人处于眩晕中，则基础概率改为20%。',
    '火灵': '战斗开始时，获得3点鬼火。',
    '伤魂鸟': '任一非怪物目标阵亡时，治疗生命上限20%的生命，并提升20%伤害（上限120%）直到战斗结束。',
    '破势': '造成伤害时，若目标生命比例高于70%，提升40%伤害。',
    '骰子鬼': '抵抗时，反击来源目标，该次反击提升50%伤害。未被控制时承受控制效果，增加25%行动条。',
    '蚌精': '战斗开始时，友方全体获得无法驱散的护盾1回合，能吸收等同生命上限10%的伤害。',
    '魅妖': '造成伤害时，有25%基础概率使目标混乱1回合。',
    '针女': '暴击时，有40%概率对目标造成其生命上限10%的无视防御伤害，最高不超过攻击120%。',
    '木魅': '任何友方受到伤害时，有25%概率削减伤害者1点鬼火，单次攻击内最多触发1次；对被嘲讽目标降低60%触发概率。',
    '薙魂': '唯一效果。友方被攻击时50%概率守护，使其中的单体伤害降低20%，再分担50%，直到攻击结束。每次攻击最多触发一次。',
    '返魂香': '受到伤害时，有25%基础概率使伤害者眩晕1回合；对被嘲讽目标降低60%触发概率。',
    '狂骨': '造成伤害时，每拥有1点鬼火，提升8%伤害。',
    '青女房': '首次受到致命伤害时，移除所有状态和印记，恢复100%生命并使自身冰封1回合，期间提升100%防御、免疫所有减益。若冰封结束时仍存活，则再次恢复100%生命。每回目仅触发一次。',
    '共潜': '回合结束时随机驱散己方1个负面状态，若回合中未造成伤害，则额外随机驱散己方2个负面状态。',
    '海月火玉': '鬼火、愿力或义火足够时，施放妖术额外消耗1点鬼火、愿力或义火并提升40%伤害。',
    '隐念': '造成的伤害提升20%，若对同一目标重复造成伤害，造成的伤害依次提升至40%、60%，之后从20%开始循环判定。',
    '应声虫': '携带者获得20%协战概率。',
    '油赤子': '唯一效果。战斗开始时获得2层灵元，灵元：每层提升友方全体8%的防御，友方施放妖术时若鬼火不足，可替代等量鬼火。',
}

# IDs in the decision table need only be unique, except where the parser
# contract explicitly binds its upstream source ID.
@lru_cache(maxsize=1)
def _temporary_workspace():
    return TemporaryDirectory(prefix="onmyoji-public-tests-")


@lru_cache(maxsize=1)
def catalog_path():
    if DEFAULT_DB.is_file():
        return DEFAULT_DB
    folder = Path(_temporary_workspace().name) / "data"
    folder.mkdir()
    path = folder / "onmyoji.sqlite"
    reviewed = []
    revision = "test-reference"
    patch = dict(units=[], skills=[], reviewed_scope=reviewed)
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(SCHEMA)
        db.execute("INSERT INTO active VALUES(1,?)", (revision,))
        names = sorted(set(PANELS) | {r[0] for r in SKILL_ROWS} | {"泷","平将门"})
        ids = {n:(202 if n == "三尾狐" else 1000+i) for i,n in enumerate(names)}
        for n in names:
            hp,attack,defense,speed,crit = PANELS.get(n,(11000,2600,410,115,.1))
            source = f"https://yys.huijiwiki.com/wiki/Data:Character/{ids[n]}.json" if n == "三尾狐" else "https://yys.huijiwiki.com/wiki/"+n
            db.execute("INSERT INTO character_version(rev,id,name,rarity,hp,atk,def,spd,cri,crid,efh,efr,wiki_data_url) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (revision,ids[n],n,"fixture",hp,attack,defense,speed,crit,1.5,0,0,source))
        patch["units"].append(dict(name="晴明",role="onmyoji",rarity="阴阳师",source="https://yys.huijiwiki.com/wiki/晴明",
                                   stats=dict(hp=27140,atk=6382,**{"def":1051},spd=128,cri=0,crid=1.5,efh=0,efr=0)))
        for owner,slot,name,cost,scope,description in SKILL_ROWS:
            levels = [dict(level=i,effect=t) for i,t in enumerate(FOX_LEVELS,2)] if name=="红颜怒发" else []
            db.execute("INSERT INTO skill_version(rev,character_id,ordinal,name,kind,orbs,effect,levels_json,buffs_json,terms_json) VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (revision,ids[owner],slot,name,"普攻" if slot==1 else "技能",cost,description,
                        json.dumps(levels,ensure_ascii=False),'[{"name":"中毒"}]' if owner=="三尾狐" else "[]","[]"))
            row=dict(owner=owner,name=name,scope=scope,source="https://yys.huijiwiki.com/wiki/"+owner,
                     rationale="公开目录的目标选择回归样例",effect_sha256=hashlib.sha256(description.encode()).hexdigest())
            if name=="天火怒焱":row.update(effect_scope="all_enemies",effect_timing="on_cast")
            reviewed.append(row)
        for item_id,name,suit,parts in SOUL_NAMES:
            db.execute("INSERT INTO soul_version VALUES(?,?,?,?,?,?,?)",
                       (revision,item_id,name,"御魂",suit,SOUL_RULES.get(name,""),parts))
        patch_path = folder / "decision-catalog-patch.json"
        patch_path.write_text(json.dumps(patch,ensure_ascii=False),encoding="utf8")
        refresh(db,patch_path)
    # A small review fixture keeps the archival date/key and action/roster split
    # explicit, so a missing source cannot silently turn an unresolved action green.
    notice = dict(kind="unit",subject="帝释天",day="2026-04-29",classification="需建模",
                  evidence=["测试用维护公告索引"],reviewed_scopes=["roster"])
    (folder/"balance-history.json").write_text(json.dumps({"unresolved_mentions":{"unit":{"帝释天":[notice["day"]]}}}),"utf8")
    (folder/"notice-reviews.json").write_text(json.dumps({"reviews":[notice]}),"utf8")
    return path


def decision_catalog():
    path = catalog_path()
    return DecisionCatalog(path,read_only=path!=DEFAULT_DB)
