"""Reviewed time-rift rules in the selected public catalog snapshot (SQLite JSON1)."""

# These are displayed forms and guardian response titles from the decision catalog.
GUARDIAN_TITLES={"雷帝召来":("晴明","神龙"),"天狐神火":("神乐","白藏主"),
                 "悲声哀嚎":("源博雅","黑豹"),"净化":("八百比丘尼","孔雀")}

def observed_identity(reads,catalog,participants):
    facts=set()
    for r in reads:
        if r.get("status")!="high-confidence":continue
        name=r["name"]
        if name=="时之隙" and r["kind"]=="system":
            facts.add(("time_rift",None))
        if r["kind"]!="skill":continue
        for entry in getattr(catalog,"summons",()):
            if name==entry["name"] and entry["owner"] in participants and entry.get("form"):
                facts.add(("summon",entry["form"]))
        if name in GUARDIAN_TITLES:
            owner,guardian=GUARDIAN_TITLES[name]
            if owner in participants:facts.add(("guardian",guardian))
    return next(iter(facts)) if len(facts)==1 else (None,None)

# Each revision is matched to its own exact level-up clause. An unfamiliar
# clause yields NULL, so a change in the upstream text cannot silently reuse a discount.
VIEWS = {
    "time_rift_action": """
SELECT '时之隙' AS name, 'out_of_turn' AS action_class, 0 AS counted_turns, 0 AS natural_orb_steps,
       'https://yys.huijiwiki.com/wiki/卑弥呼' AS source,
       'https://www.bilibili.com/video/BV1jZoNYZERQ/' AS orb_test_source""",
    "time_rift_skill_cost": """
WITH rules(owner,skill,level_skill,unlock_level,discount,clause) AS (VALUES
    ('荒骷髅','黄泉战旗','黄泉战旗',3,2,'在时之隙施放，鬼火消耗减少2点'),
    ('平将门','骄阳长明','时隙轮转',3,2,'时之隙中，『骄阳长明』鬼火消耗减少2点')
), kits AS (
    SELECT a.sha AS catalog_sha,r.*,s.orbs AS base_cost,u.wiki_data_url AS source,
           json_insert(COALESCE(g.levels_json,'[]'),'$[#]',json_object('level',1)) AS levels,
           EXISTS (SELECT 1 FROM json_each(g.levels_json) j
                   WHERE json_extract(j.value,'$.level')=r.unlock_level
                   AND json_extract(j.value,'$.effect')=r.clause) AS clause_verified
    FROM rules r JOIN shikigami u ON u.name=r.owner
    JOIN skill s ON s.character_id=u.id AND s.name=r.skill
    JOIN skill g ON g.character_id=u.id AND g.name=r.level_skill
    CROSS JOIN active a
)
SELECT catalog_sha,owner,skill,level_skill,json_extract(l.value,'$.level') AS skill_level,
       base_cost,CASE WHEN clause_verified AND base_cost IS NOT NULL THEN
           CASE WHEN json_extract(l.value,'$.level')>=unlock_level THEN MAX(0,base_cost-discount)
                ELSE base_cost END END AS rift_cost,
       clause_verified,source
FROM kits JOIN json_each(levels) l""",
    "time_rift_flower_entry": """
WITH ability AS (
    SELECT a.sha AS catalog_sha, u.name AS owner, u.wiki_data_url AS source,
           json_insert(COALESCE(s.levels_json,'[]'),'$[#]',json_object('level',1)) AS levels,
           EXISTS (SELECT 1 FROM json_each(s.levels_json) j WHERE json_extract(j.value,'$.level')=5
                   AND json_extract(j.value,'$.effect')=
                   '「血色之花」携带者回合结束时，荒骷髅立即进入时之隙（荒骷髅每个回合开始前至多触发1次）') AS clause_verified
    FROM shikigami u JOIN skill s ON s.character_id=u.id AND s.name='花吻烈魂'
    CROSS JOIN active a WHERE u.name='荒骷髅'
), truth(flag) AS (VALUES(0),(1),(NULL))
SELECT catalog_sha,owner,'花吻烈魂' AS skill,json_extract(l.value,'$.level') AS skill_level,
       holder.flag AS flower_holder_ended_turn,used.flag AS already_triggered_in_owner_window,
       CASE WHEN NOT clause_verified THEN NULL
            WHEN json_extract(l.value,'$.level')<5 OR holder.flag=0 OR used.flag=1 THEN 0
            WHEN holder.flag=1 AND used.flag=0 THEN 1 END AS enters_rift,source
FROM ability JOIN json_each(levels) l CROSS JOIN truth holder CROSS JOIN truth used""",
}


def install(connection):
    """Update only derived views in the caller's transaction."""
    for name, select in VIEWS.items():
        definition = f"CREATE VIEW {name} AS {select.strip()}"
        previous = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='view' AND name=?", (name,)
        ).fetchone()
        if previous and previous[0] == definition:
            continue
        if previous:
            connection.execute(f"DROP VIEW {name}")
        connection.execute(definition)


def cost_floors(connection):
    """An unknown cost also prevents inferring a basic attack from unchanged orbs."""
    if not connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='view' AND name='time_rift_skill_cost'"
    ).fetchone():
        return {}
    return {(owner, skill): cost for owner, skill, cost in connection.execute(
        """SELECT owner, skill, CASE WHEN MIN(clause_verified)=1 THEN MIN(rift_cost) END
           FROM time_rift_skill_cost GROUP BY owner, skill"""
    )}
