"""Queryable decision catalog. Rebuild from the active snapshot and sourced metadata."""

import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3

import catalog_time_rift

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "onmyoji.sqlite"
PATCH_PATH = ROOT / "data" / "decision-catalog-patch.json"
if not PATCH_PATH.is_file():
    PATCH_PATH = ROOT / "public-defaults.json"
STAT_KEYS = ("atk", "hp", "def", "spd", "cri", "crid", "efh", "efr")
SCOPES = {"enemy", "ally", "all_enemies", "all_allies", "self", "none", "field", "ally_multiple", "passive", "mixed", "unknown"}
SKILL_COLUMNS = ("owner", "name", "slot", "scope", "cost", "kind", "form", "source",
                 "scope_evidence", "availability", "resource", "resource_min", "base_name")

DDL = (
    """CREATE TABLE IF NOT EXISTS decision_effect_scope (
        owner TEXT NOT NULL, name TEXT NOT NULL, effect_scope TEXT NOT NULL, effect_timing TEXT NOT NULL,
        PRIMARY KEY(owner,name))""",
    """CREATE TABLE IF NOT EXISTS decision_unit_patch (
        name TEXT PRIMARY KEY, role TEXT NOT NULL, rarity TEXT, release_date TEXT, source TEXT NOT NULL,
        atk REAL,hp REAL,def REAL,spd REAL,cri REAL,crid REAL,efh REAL,efr REAL)""",
    """CREATE TABLE IF NOT EXISTS decision_skill_patch (
        owner TEXT NOT NULL, name TEXT NOT NULL, slot INTEGER, scope TEXT NOT NULL, cost INTEGER,
        kind TEXT NOT NULL, form TEXT, source TEXT NOT NULL, scope_evidence TEXT NOT NULL,
        availability TEXT NOT NULL, resource TEXT, resource_min INTEGER, base_name TEXT,
        PRIMARY KEY (owner,name))""",
    """CREATE TABLE IF NOT EXISTS decision_skill (
        owner TEXT NOT NULL, name TEXT NOT NULL, slot INTEGER, scope TEXT NOT NULL, cost INTEGER,
        kind TEXT NOT NULL, form TEXT, source TEXT NOT NULL, scope_evidence TEXT NOT NULL,
        availability TEXT NOT NULL, resource TEXT, resource_min INTEGER, base_name TEXT,
        PRIMARY KEY (owner,name))""",
    """CREATE VIEW IF NOT EXISTS decision_unit AS
        SELECT s.id,s.name,'shikigami' role,s.rarity,s.release_date,s.wiki_data_url source,
               s.atk,s.hp,s.def,s.spd,s.cri,s.crid,s.efh,s.efr FROM shikigami s
        UNION ALL SELECT NULL,p.* FROM decision_unit_patch p
        WHERE NOT EXISTS (SELECT 1 FROM shikigami s WHERE s.name=p.name)""",
    """CREATE TABLE IF NOT EXISTS decision_catalog_revision (
        singleton INTEGER PRIMARY KEY CHECK(singleton=1), revision TEXT NOT NULL,
        schema_id TEXT NOT NULL, patch_sha256 TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS decision_scope_patch (
        owner TEXT NOT NULL, name TEXT NOT NULL, scope TEXT NOT NULL, effect_sha256 TEXT NOT NULL,
        PRIMARY KEY (owner,name))""",
    """CREATE TABLE IF NOT EXISTS decision_stat_component (
        owner TEXT NOT NULL, stat TEXT NOT NULL, panel_base REAL NOT NULL,
        guardian_bonus REAL NOT NULL, source TEXT NOT NULL, PRIMARY KEY(owner,stat))""",
    """CREATE TABLE IF NOT EXISTS decision_grant_rule (
        owner TEXT NOT NULL, name TEXT NOT NULL, recipient TEXT NOT NULL,
        PRIMARY KEY(owner,name))""",
)

# These rules describe the clicked unit, not every unit affected by a cast.
# A single primary target can produce damage or buffs on the entire field.
GROUP_ENEMY = r"(?:敌方|敌人|敌军)(?:全体|全员|所有(?:单位|目标))|(?:全体|所有)(?:的)?(?:敌方|敌人|敌军)"
GROUP_ALLY = r"(?:友方|友军|队友)(?:全体|全员|所有(?:单位|目标))|(?:全体|所有)(?:的)?(?:友方|友军|队友)"
PARTY = r"(?:非召唤物的?|单个|一名|一个|单体|其他|指定|的){0,3}(?:式神|目标|单位)"
ENEMY = r"(?:敌方|敌军)" + PARTY
ALLY = r"(?:友方|友军)" + PARTY

def infer_scope(kind, slot, effect):
    if kind == "被动" and "【施放】" not in effect:
        return "passive", "snapshot_kind"
    active = effect.rsplit("【施放】", 1)[-1]
    before_replace = re.split(r"技能替换为|技能将替换为|技能更换为", active, maxsplit=1)[0]
    text = before_replace.strip()
    # A manually selectable single enemy and single ally in one description
    # is ambiguous unless an explicit primary target can be established.
    direct = [side for side, pattern in (("ally", r"(?:选择|指定)(?:一名|的|非召唤物)*友方"),
                                          ("enemy", r"(?:选择|指定)(?:一名|的|非召唤物)*敌方"))
              if re.search(pattern, text)]
    if direct:
        return (direct[0] if len(direct) == 1 else "mixed"), "explicit_target"
    clauses = re.split(r"[。；;\n]", text)
    for clause in clauses:
        if not clause or re.search(r"先机[：:]|战斗开始时|阵亡时|回合开始时", clause):
            continue
        found = [side for side, pattern in (("all_enemies", GROUP_ENEMY), ("all_allies", GROUP_ALLY),
                                             ("enemy", ENEMY), ("ally", ALLY))
                 if re.search(pattern, clause)]
        if len(found) == 1:
            return found[0], "effect_clause"
        if len(found) > 1:
            return "mixed", "multiple_effect_targets"
    if re.search(r"牺牲(?:自身)?|进入.{0,6}(状态|姿态)|切换.{0,6}(架势|姿态)|提升自身|获得.{0,9}护盾", text):
        return "self", "effect_clause"
    if slot == 1 and kind == "普攻" and ("伤害" in text or "攻击" in text):
        return "enemy", "basic_attack_inference"
    if re.search(r"攻击目标|对目标造成|攻击一名敌人", text):
        return "enemy", "effect_clause"
    return "unknown", "insufficient_text"


QUOTE = r"[『「“]([^『』「」“”\s，。]{1,22})[』」”]"
REPLACEMENT = r"(?:将)?(?:被)?(?:替换|更换|切换)(?:成|为)"

def variants(base_rows):
    by_slot = {r["ordinal"]: r["name"] for r in base_rows}
    by_name = {r["name"]: r for r in base_rows}
    results = {}
    for row in base_rows:
        buffs = json.loads(row["buffs_json"] or "[]")
        levels = json.loads(row["levels_json"] or "[]")
        pieces = [(row["effect"], None)] + [(b.get("buffDesc", ""), b.get("name")) for b in buffs]
        pieces += [(level.get("effect",""),None) for level in levels]
        for paragraph, state in pieces:
            for statement in re.split(r"[。；;\n]", paragraph):
                for m in re.finditer(QUOTE + REPLACEMENT + QUOTE, statement):
                    original, replacement = m.groups()
                    skill_id = re.fullmatch(r"\[skill_\d+_(\d+)\]", original)
                    if skill_id:
                        original = by_slot.get(int(skill_id[1]))
                    if original in by_name:
                        results[replacement] = (by_name[original], state)
                for m in re.finditer(r"(?:本技能|此技能|技能)" + REPLACEMENT + QUOTE, statement):
                    results.setdefault(m[1], (row, state))
                for m in re.finditer(REPLACEMENT + r"(?:技能)?" + QUOTE + r"，等级随" + QUOTE, statement):
                    new, original = m.groups()
                    skill_id = re.fullmatch(r"\[skill_\d+_(\d+)\]", original)
                    if skill_id:
                        original = by_slot.get(int(skill_id[1]))
                    if original in by_name:
                        results.setdefault(new, (by_name[original], state))
                for m in re.finditer(r"(?:替换|更换)(?:普攻|普通攻击)(?:成|为)" + QUOTE, statement):
                    if 1 in by_slot:
                        results.setdefault(m[1], (by_name[by_slot[1]], state))
    return {n: value for n, value in results.items() if n not in by_name and not n.startswith("[")}


def _write_skills(conn, table, rows):
    columns = ",".join(SKILL_COLUMNS)
    placeholders = ",".join("?" for _ in SKILL_COLUMNS)
    conn.executemany(f"INSERT OR REPLACE INTO {table} ({columns}) VALUES({placeholders})",
                     ([s.get(k) for k in SKILL_COLUMNS] for s in rows))


def revision_key(conn, raw_patch):
    snapshot = conn.execute("SELECT sha FROM active").fetchone()
    if not snapshot:
        raise ValueError("The local catalog has no active source snapshot")
    # Frozen modules have no source file on disk.
    import sys
    schema=hashlib.sha256(b"v0.1-alpha-1" if getattr(sys, "frozen", False) else Path(__file__).read_bytes())
    schema.update(json.dumps(catalog_time_rift.VIEWS,sort_keys=True).encode())
    return (snapshot[0], schema.hexdigest(),
            hashlib.sha256(raw_patch).hexdigest())


def refresh(conn, patch_path=PATCH_PATH):
    """Rebuild inside the caller's transaction using only local source data."""
    raw_patch = Path(patch_path).read_bytes()
    revision, build_id, sha = revision_key(conn, raw_patch)
    for statement in DDL:
        conn.execute(statement)
    catalog_time_rift.install(conn)
    current = conn.execute("SELECT revision,schema_id,patch_sha256 FROM decision_catalog_revision").fetchone()
    if current and tuple(current) == (revision, build_id, sha):
        return
    patch = json.loads(raw_patch)
    for table in ("decision_unit_patch","decision_skill_patch","decision_scope_patch","decision_effect_scope","decision_stat_component","decision_grant_rule","decision_skill"):
        conn.execute(f"DELETE FROM {table}")
    for unit in patch["units"]:
        stats = unit.get("stats", {})
        conn.execute("INSERT INTO decision_unit_patch VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (unit["name"], unit["role"], unit["rarity"], unit.get("release_date"), unit["source"],
                      *(stats.get(k) for k in STAT_KEYS)))
        for stat, pair in unit.get("level_and_guardian",{}).items():
            conn.execute("INSERT INTO decision_stat_component VALUES(?,?,?,?,?)",
                         (unit["name"],stat,*pair,unit["source"]))
    scope_names = set()
    output = []
    owners_in_revision = {row[0] for row in conn.execute("SELECT name FROM decision_unit")}
    for skill in patch["skills"]:
        if skill["owner"] not in owners_in_revision:
            continue
        scope_names.add(skill["scope"])
        output.append({"scope_evidence": "sourced_patch", "availability":"base", **skill})
        if "grant_recipient" in skill:
            if skill.get("availability") != "granted":
                raise ValueError(f"Grant rule on non-granted skill: {skill['name']}")
            conn.execute("INSERT INTO decision_grant_rule VALUES(?,?,?)",
                         (skill["owner"], skill["name"], skill["grant_recipient"]))
    if not scope_names <= SCOPES:
        raise ValueError(f"Unknown patched target scopes: {scope_names - SCOPES}")
    _write_skills(conn, "decision_skill_patch", output)
    reviewed = {(r["owner"],r["name"]):r for r in patch.get("reviewed_scope",[])}
    for item in reviewed.values():
        if item["scope"] not in SCOPES:
            raise ValueError(f"Unknown reviewed scope: {item['scope']}")
        conn.execute("INSERT INTO decision_scope_patch VALUES(?,?,?,?)",
                     (item["owner"],item["name"],item["scope"],item["effect_sha256"]))
    cursor = conn.execute("""SELECT c.name owner,c.wiki_data_url source,s.* FROM skill s
                             JOIN shikigami c ON c.id=s.character_id ORDER BY c.id,s.ordinal""")
    keys = [col[0] for col in cursor.description]
    units = defaultdict(list)
    for values in cursor:
        row = dict(zip(keys, values))
        units[row["owner"]].append(row)
    derived = []
    for owner, base_rows in units.items():
        for row in base_rows:
            slot = row["ordinal"]
            scope, evidence = infer_scope(row["kind"], slot, row["effect"])
            review = reviewed.get((owner,row["name"]))
            if review and review["effect_sha256"] == hashlib.sha256(row["effect"].encode()).hexdigest():
                scope,evidence = review["scope"],"reviewed_snapshot_effect"
                if "effect_scope" in review:
                    conn.execute("INSERT INTO decision_effect_scope VALUES (?,?,?,?)",
                                 (owner,row["name"],review["effect_scope"],review["effect_timing"]))
            cost = row["orbs"] if row["orbs"] is not None and row["orbs"] >= 0 else None
            kind = row["kind"]
            if kind == "普攻" and slot != 1:
                kind = "被动" if scope == "passive" else "技能"
            derived.append(dict(owner=owner,name=row["name"],slot=slot,scope=scope,cost=cost,
                                kind=kind,scope_evidence=evidence,source=row["source"],availability="base"))
        for name, (base, state) in variants(base_rows).items():
            derived.append(dict(owner=owner,name=name,slot=base["ordinal"],scope="unknown",kind="形态",
                                form=state or "替换形态",source=base["source"],scope_evidence="form_text",
                                availability="conditional",base_name=base["name"]))
    _write_skills(conn, "decision_skill", derived)
    conn.execute("INSERT OR REPLACE INTO decision_skill SELECT * FROM decision_skill_patch")
    missing = conn.execute("""SELECT s.owner FROM decision_skill s WHERE NOT EXISTS
                           (SELECT 1 FROM decision_unit u WHERE s.owner=u.name) LIMIT 1""").fetchone()
    if missing:
        raise ValueError(f"Skill without a registered owner: {missing[0]}")
    conn.execute("INSERT OR REPLACE INTO decision_catalog_revision VALUES (1,?,?,?)", (revision,build_id,sha))


def ensure_catalog(path):
    """Read current catalogs read-only; atomically migrate stale local snapshots once."""
    uri = Path(path).resolve().as_uri()
    with closing(sqlite3.connect(uri + "?mode=ro", uri=True)) as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='replay_projection' AND type='table'").fetchone():
            # The replay builder already materialized the dated patch and release filters in this private database.
            return
        has_version = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='decision_catalog_revision'"
        ).fetchone()
        if has_version:
            current = conn.execute(
                "SELECT revision,schema_id,patch_sha256 FROM decision_catalog_revision WHERE singleton=1"
            ).fetchone()
            if current == revision_key(conn, PATCH_PATH.read_bytes()):
                return
    with closing(sqlite3.connect(uri + "?mode=rw", uri=True, timeout=45)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        refresh(conn)


def summon_target_owners(conn):
    """Named, independently targetable summons in this catalog revision."""
    return dict(conn.execute("""
        SELECT form,owner FROM decision_skill WHERE availability='summon' AND form IS NOT NULL
        UNION
        SELECT '龙胆蓝璃',u.name FROM shikigami u JOIN skill s ON s.character_id=u.id
        WHERE u.name='雪御前' AND s.name='龙胆·绽' AND instr(s.effect,'召唤龙胆蓝璃')>0
        ORDER BY 1,2"""))


class DecisionCatalog:
    def __init__(self, path=DEFAULT_DB, *, read_only=False):
        if not read_only:
            ensure_catalog(path)
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            self.units = {r["name"]: dict(r) for r in conn.execute("SELECT * FROM decision_unit")}
            for row in conn.execute("SELECT * FROM decision_stat_component"):
                components = self.units[row["owner"]].setdefault("level_and_guardian", {})
                components[row["stat"]] = (row["panel_base"],row["guardian_bonus"])
            self.soul_names = {r[0] for r in conn.execute("SELECT name FROM soul")}
            self.skills = defaultdict(list)
            self.owners = defaultdict(set)
            self.grants = []
            self.summons = []
            self.summon_target_owners = summon_target_owners(conn)
            grant_rules = {(r["owner"], r["name"]): r["recipient"]
                           for r in conn.execute("SELECT * FROM decision_grant_rule")}
            effect_scopes={(r["owner"],r["name"]):dict(r) for r in conn.execute("SELECT * FROM decision_effect_scope")}
            rift_costs=catalog_time_rift.cost_floors(conn)
            for r in conn.execute("SELECT * FROM decision_skill ORDER BY owner,slot,name"):
                skill = dict(r)
                key=(skill["owner"],skill["name"])
                if key in effect_scopes:
                    skill.update(effect_scopes[key],selection_scope=skill["scope"])
                if key in rift_costs:
                    skill["time_rift_min_cost"]=rift_costs[key]
                if skill["availability"] == "summon":
                    self.summons.append(skill)
                    continue
                if skill["availability"] == "granted":
                    skill["grant_recipient"] = grant_rules.get((skill["owner"], skill["name"]))
                    self.grants.append(skill)
                    # A grant's source does not identify the person casting it.
                    continue
                self.skills[skill["owner"]].append(skill)
                self.owners[skill["name"]].add(skill["owner"])
            row = conn.execute("SELECT * FROM decision_catalog_revision").fetchone()
            self.revision = dict(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    opt = parser.parse_args()
    with closing(sqlite3.connect(opt.db)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        refresh(db)
    catalog = DecisionCatalog(opt.db)
    print(f"{len(catalog.units)} units, {sum(map(len, catalog.skills.values()))} owned skills, "
          f"{len(catalog.grants)} granted skills")
