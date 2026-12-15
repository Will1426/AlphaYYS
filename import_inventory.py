"""Import the gear and battle panels of local PingAnZhi MuMu and desktop exports."""
import argparse
from contextlib import closing
from datetime import datetime
from decimal import Decimal
import hashlib
import hmac
import json
import os
from pathlib import Path
import tempfile
import re
import secrets
import sqlite3


ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "private" / "inventory.sqlite"
PUBLIC_DB = ROOT / "data" / "onmyoji.sqlite"
# PingAnZhi's critical-damage panel stores the bonus above 100% (0.5 = 150%).
# A soul's crit_damage is an additive fraction; both are kept in the source unit.
PANEL = ("hp", "speed", "crit_damage_bonus", "crit_rate", "defense", "attack", "effect_hit", "effect_resist")
POINTS = {"hp", "hp_flat", "speed", "defense", "defense_flat", "attack", "attack_flat"}
FRACTIONS = {"hp_rate", "defense_rate", "attack_rate", "crit_rate", "crit_damage", "crit_damage_bonus",
             "effect_hit", "effect_resist"}
EQUIPPED = re.compile(r"已装备\s*·\s*(.+?)（实例\s*([^）]+)）")
DDL = """
CREATE TABLE IF NOT EXISTS inventory_secret (id INTEGER PRIMARY KEY CHECK(id=1), salt BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS inventory_snapshot (
    account_key TEXT PRIMARY KEY, captured_at TEXT NOT NULL, selected_data_sha256 TEXT NOT NULL,
    format TEXT NOT NULL, public_revision TEXT NOT NULL, completeness TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS hero_instance (
    account_key TEXT NOT NULL REFERENCES inventory_snapshot ON DELETE CASCADE, hero_key TEXT NOT NULL,
    species_code TEXT NOT NULL, catalog_name TEXT, level INTEGER NOT NULL, rarity_stars INTEGER NOT NULL,
    awakened INTEGER NOT NULL, locked INTEGER, PRIMARY KEY(account_key,hero_key));
CREATE TABLE IF NOT EXISTS hero_panel (
    account_key TEXT NOT NULL, hero_key TEXT NOT NULL, source_ordinal INTEGER NOT NULL, stat_type TEXT NOT NULL,
    unit TEXT NOT NULL, base_value TEXT, flat_add TEXT, rate_add_fraction TEXT, total_value TEXT NOT NULL,
    PRIMARY KEY(account_key,hero_key,source_ordinal),
    FOREIGN KEY(account_key,hero_key) REFERENCES hero_instance ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS hero_skill (
    account_key TEXT NOT NULL, hero_key TEXT NOT NULL, source_ordinal INTEGER NOT NULL, game_skill_code TEXT NOT NULL,
    skill_level INTEGER NOT NULL, PRIMARY KEY(account_key,hero_key,source_ordinal),
    FOREIGN KEY(account_key,hero_key) REFERENCES hero_instance ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS soul (
    account_key TEXT NOT NULL REFERENCES inventory_snapshot ON DELETE CASCADE, soul_key TEXT NOT NULL,
    set_code TEXT NOT NULL, catalog_set_id INTEGER, catalog_name TEXT, slot INTEGER NOT NULL CHECK(slot BETWEEN 1 AND 6),
    stars INTEGER NOT NULL, level INTEGER NOT NULL, garbage INTEGER, initial_substat_count INTEGER,
    source_state TEXT NOT NULL, PRIMARY KEY(account_key,soul_key), UNIQUE(account_key,soul_key,slot));
CREATE TABLE IF NOT EXISTS soul_stat (
    account_key TEXT NOT NULL, soul_key TEXT NOT NULL, source_ordinal INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('main','sub','fixed')), stat_type TEXT NOT NULL,
    unit TEXT NOT NULL, value TEXT NOT NULL, enhancement_count INTEGER,
    PRIMARY KEY(account_key,soul_key,source_ordinal),
    FOREIGN KEY(account_key,soul_key) REFERENCES soul ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS equipment (
    account_key TEXT NOT NULL, hero_key TEXT NOT NULL, soul_key TEXT NOT NULL, slot INTEGER NOT NULL,
    PRIMARY KEY(account_key,soul_key), UNIQUE(account_key,hero_key,slot),
    FOREIGN KEY(account_key,hero_key) REFERENCES hero_instance ON DELETE CASCADE,
    FOREIGN KEY(account_key,soul_key,slot) REFERENCES soul(account_key,soul_key,slot) ON DELETE CASCADE);
CREATE INDEX IF NOT EXISTS soul_lookup ON soul(account_key,set_code,slot);
CREATE INDEX IF NOT EXISTS hero_species_lookup ON hero_instance(account_key,species_code);
"""


def unit(stat):
    if stat in POINTS:
        return "points"
    return "fraction" if stat in FRACTIONS else "unknown"


def decimal_text(number):
    if isinstance(number, bool) or not isinstance(number, (int, Decimal)) or not Decimal(number).is_finite():
        raise ExportError("属性数据包含无效数值，请重新全量导出（I10）")
    return str(number)


def packed(value):
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"), sort_keys=True).encode()


def public_lookup(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as catalog:
        catalog.execute("BEGIN")
        sets = {name: ident for ident, name in catalog.execute("SELECT id,name FROM soul")}
        species = {str(ident): name for ident, name in catalog.execute("SELECT id,name FROM shikigami")}
        revision = catalog.execute("SELECT sha FROM active").fetchone()[0]
    from draft_species import PUBLIC_SPECIES
    for code, name in PUBLIC_SPECIES.items():
        species.setdefault(code, name)
    return revision, species, sets


# The support series only grants a bonus at six pieces. No fictional
# two-piece property or upstream numeric ID is assigned to these names.
SUPPORT_SETS = frozenset(("见切斩", "神足", "御神木", "罗刹", "村正", "要石", "见谛道", "空蝉"))
SOUL_LISTS = {"mumu-snapshot-v1": "hero_equips", "yys-desktop-cache-v1": "souls"}


class ExportError(ValueError):
    """User-facing diagnostics. Never include raw values, keys or file paths."""


def _check_format(raw):
    if not isinstance(raw, dict) or not isinstance(raw.get("format"), str) or raw["format"] not in SOUL_LISTS:
        raise ExportError("格式不支持。请选择平安志桌面版或 MuMu 版「全量导出」生成的单个角色 JSON（I11）")
    return SOUL_LISTS[raw["format"]]


def current_snapshot(raw, secret, species, sets):
    field = _check_format(raw)
    if raw.get("completeness") != "complete":
        raise ExportError("快照未标记为完整，请使用平安志「全量导出」（I12）")
    heroes, souls = raw.get("heroes"), raw.get(field)
    if not isinstance(heroes, dict):
        raise ExportError("式神清单 heroes 缺失或格式不对，请全量导出（I13）")
    if not isinstance(souls, list):
        raise ExportError(f"御魂清单 {field} 缺失或格式不对，请全量导出（I14）")
    if (raw.get("heroCount") != len(heroes) or raw.get("retainedCount") != len(souls)
            or raw.get("inventoryCount") != len(souls) or raw.get("excludedCount") or raw.get("excludedHeroCount")):
        raise ExportError("导出的式神或御魂数量对不上，或勾选了排除项。请取消筛选后全量导出（I15）")
    identity = raw.get("player")
    if not isinstance(identity, dict) or any(identity.get(k) in (None,"") for k in ("serverId","shortId")):
        raise ExportError("导出未包含完整的区服与角色标识，请在本机重新全量导出（I16）")
    def token(*parts):
        return hmac.new(secret, packed(parts), hashlib.sha256).hexdigest()
    account = token("account", str(identity["serverId"]), str(identity["shortId"]))
    hi, panels, skills, gear, attrs, equips = [], [], [], [], [], []
    worn = {}
    for source_key, hero in sorted(heroes.items()):
        hero_key = token(account, "hero", source_key)
        species_code = str(hero["heroId"])
        hi.append((account, hero_key, species_code, species.get(species_code), hero["level"], hero["star"],
                   hero["awake"], hero.get("lock")))
        if len(hero["attrs"]) != len(PANEL):
            raise ExportError("式神面板不完整，应有 8 项属性，请重新导出（I17）")
        for i, (typ, row) in enumerate(zip(PANEL, hero["attrs"])):
            if i < 6:
                if not isinstance(row, list) or len(row) != 4:
                    raise ExportError("式神面板缺少基础值、固定值、加成或合计，请重新导出（I18）")
                columns = tuple(decimal_text(v) for v in row)
            else:
                columns = (None, None, None, decimal_text(row))
            panels.append((account, hero_key, i, typ, unit(typ), *columns))
        for i, (skill_code, level) in enumerate(hero["skinfo"]):
            skills.append((account, hero_key, i, str(skill_code), level))
        for soul_id in hero["equips"]:
            if soul_id in worn:
                raise ExportError("同一件御魂被多名式神同时穿戴，请刷新库存并重新导出（I19）")
            worn[soul_id] = (source_key, hero_key, species.get(species_code))
    seen = set()
    for soul in sorted(souls, key=lambda row: row["id"]):
        source_key = soul["id"]
        if source_key in seen:
            raise ExportError("御魂清单含重复记录，请刷新库存并重新导出（I20）")
        seen.add(source_key)
        soul_key = token(account, "soul", source_key)
        name = str(soul["setId"])
        slot = soul["slot"]
        placement = worn.get(source_key)
        state = soul["equippedState"]
        if placement:
            match = EQUIPPED.fullmatch(state)
            if (not match or match[2] != placement[0]
                    or (placement[2] and match[1] != placement[2])):
                raise ExportError("御魂穿戴信息与式神记录不一致，请同步库存后重新全量导出（I21）")
            equips.append((account, placement[1], soul_key, slot))
        elif state != "bag":
            raise ExportError("已装备的御魂找不到对应式神，请同时全量导出式神和御魂（I22）")
        gear.append((account, soul_key, name, sets.get(name), name if name in sets or name in SUPPORT_SETS else None, slot,
                     soul["quality"], soul["level"], soul.get("garbage"), soul.get("initialSubstatCount"),
                     "equipped" if placement else "bag"))
        typ = soul["mainAttrType"]
        attrs.append((account,soul_key,0,"main",typ,unit(typ),decimal_text(soul["mainAttrValue"]),None))
        for i, attr in enumerate(soul["subAttributes"],1):
            typ = attr["type"]
            attrs.append((account,soul_key,i,"fixed" if attr.get("fixedAttribute") else "sub",
                          typ,unit(typ),decimal_text(attr["value"]),attr.get("enhancementCount")))
    if not set(worn) <= seen:
        raise ExportError("导出缺少已穿戴的御魂，请取消排除项后全量导出（I23）")
    return account, {"hero_instance":hi,"hero_panel":panels,"hero_skill":skills,
                     "soul":gear,"soul_stat":attrs,"equipment":equips}


def summary(conn, account):
    def query(sql):
        return conn.execute(sql,(account,)).fetchone()[0]
    report = {}
    for table in ("hero_instance","hero_panel","hero_skill","soul","soul_stat","equipment"):
        report[table] = query(f"SELECT count(*) FROM {table} WHERE account_key=?")
    report.update(
        species=query("SELECT count(DISTINCT species_code) FROM hero_instance WHERE account_key=?"),
        unknown_species=query("SELECT count(DISTINCT species_code) FROM hero_instance WHERE account_key=? AND catalog_name IS NULL"),
        unknown_instances=query("SELECT count(*) FROM hero_instance WHERE account_key=? AND catalog_name IS NULL"),
        sets=query("SELECT count(DISTINCT set_code) FROM soul WHERE account_key=?"),
        unknown_sets=query("SELECT count(DISTINCT set_code) FROM soul WHERE account_key=? AND catalog_name IS NULL"),
        unknown_set_pieces=query("SELECT count(*) FROM soul WHERE account_key=? AND catalog_name IS NULL"),
        equipped_heroes=query("SELECT count(DISTINCT hero_key) FROM equipment WHERE account_key=?"),
        six_slot_heroes=query("SELECT count(*) FROM (SELECT 1 FROM equipment WHERE account_key=? GROUP BY hero_key HAVING count(*)=6)"),
        fixed_stats=query("SELECT count(*) FROM soul_stat WHERE account_key=? AND kind='fixed'"),
        unknown_enhancements=query("SELECT count(*) FROM soul_stat WHERE account_key=? AND kind!='main' AND enhancement_count IS NULL"),
        unknown_initial_count=query("SELECT count(*) FROM soul WHERE account_key=? AND initial_substat_count IS NULL"),
        unknown_units=query("SELECT count(*) FROM soul_stat WHERE account_key=? AND unit='unknown'"))
    return report


def import_file(path, target=DEFAULT_DB, catalog=PUBLIC_DB, *, allow_unmapped=False, include_account=False):
    path, target, catalog = map(Path, (path, target, catalog))
    if target.resolve() in (path.resolve(), catalog.resolve()):
        raise ValueError("Private inventory destination must be separate from source files")
    raw = json.loads(path.read_text("utf-8-sig"), parse_float=Decimal)
    _check_format(raw)
    captured = raw.get("capturedAt")
    try:
        moment = datetime.fromisoformat(captured.replace("Z","+00:00"))
    except (ValueError, AttributeError, TypeError) as exc:
        raise ExportError("快照时间 capturedAt 缺失或无效，请重新导出（I24）") from exc
    if moment.tzinfo is None:
        raise ExportError("导出时间缺少时区，请更新平安志后重新导出（I25）")
    if allow_unmapped and not catalog.is_file():
        revision, species, sets = "catalog-unavailable", {}, {}
    else:
        revision, species, sets = public_lookup(catalog)
    args = (raw, captured, moment, revision, species, sets, include_account)
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
            candidate = Path(staging) / "validated.sqlite"
            result = _write_snapshot(candidate, *args)
            try:
                if os.name == "nt":
                    os.rename(candidate, target)
                else:
                    os.link(candidate, target)
                return result
            except FileExistsError:
                pass  # A concurrent import published first. Recheck its timestamp under lock.
    return _write_snapshot(target, *args)


def _write_snapshot(target, raw, captured, moment, revision, species, sets, include_account=False):
    with closing(sqlite3.connect(target, timeout=45)) as conn, conn:
        conn.execute("PRAGMA foreign_keys=ON")
        existing = {x[0] for x in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if existing and "inventory_secret" not in existing:
            raise ValueError("Destination is an unrelated SQLite database")
        conn.executescript(DDL)
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("INSERT OR IGNORE INTO inventory_secret VALUES (1,?)",(secrets.token_bytes(32),))
        secret = conn.execute("SELECT salt FROM inventory_secret WHERE id=1").fetchone()[0]
        account, tables = current_snapshot(raw, secret, species, sets)
        receipt = {"account_key": account} if include_account else {}
        signature = hashlib.sha256(packed(tables)).hexdigest()
        previous = conn.execute("SELECT captured_at, selected_data_sha256, public_revision FROM inventory_snapshot WHERE account_key=?",
                                (account,)).fetchone()
        if previous == (captured, signature, revision):
            return {"result":"unchanged",**receipt,**summary(conn, account)}
        if previous:
            old_time = datetime.fromisoformat(previous[0].replace("Z","+00:00"))
            conflict = moment == old_time and revision == previous[2] and signature != previous[1]
            if conflict:
                # Compare the same export with the old catalog labels. Only enrichment
                # of previously unknown species is allowed at the same timestamp.
                unmapped = {r[0] for r in conn.execute(
                    "SELECT DISTINCT species_code FROM hero_instance WHERE account_key=? AND catalog_name IS NULL", (account,))}
                legacy = dict(tables)
                legacy["hero_instance"] = [(*r[:3], None, *r[4:]) if r[2] in unmapped else r
                                           for r in tables["hero_instance"]]
                conflict = hashlib.sha256(packed(legacy)).hexdigest() != previous[1]
            if moment < old_time or conflict:
                raise ValueError("A newer or conflicting local snapshot already exists for this account")
            conn.execute("DELETE FROM inventory_snapshot WHERE account_key=?",(account,))
        conn.execute("INSERT INTO inventory_snapshot VALUES(?,?,?,?,?,?)",
                     (account,captured,signature,raw["format"],revision,raw["completeness"]))
        for table, rows in tables.items():
            if rows:
                placeholders = ",".join("?" for _ in rows[0])
                conn.executemany(f"INSERT INTO {table} VALUES({placeholders})",rows)
        if conn.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Inventory contains an invalid relationship")
        result = summary(conn, account)
        if any(result[table] != len(rows) for table, rows in tables.items()):
            raise ValueError("Imported counts disagree with the export")
        return {"result":"imported",**receipt,**result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--catalog", type=Path, default=PUBLIC_DB)
    args = parser.parse_args()
    print(json.dumps(import_file(args.export,args.db,args.catalog),ensure_ascii=False,indent=2))
