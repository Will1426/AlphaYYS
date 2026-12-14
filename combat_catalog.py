"""Read the direct-hit portion of a skill from the active, read-only catalog."""

from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
import re
import sqlite3

from combat_sim import MultiHit


DEFAULT_DB = Path(__file__).resolve().parent / "data" / "onmyoji.sqlite"
_NUMBER = r"[0-9]+(?:\.[0-9]+)?"
_MARK = r"「[^「」，。；\n]+」"
_REPEATED_HIT = re.compile(rf"攻击敌方目标(?P<count>[1-9][0-9]*)次，每次造成攻击(?P<pct>{_NUMBER})%伤害")
_NEW_RATIO = re.compile(rf"伤害增加至(?P<pct>{_NUMBER})%")

# Only whole upgrade clauses known to leave direct hits unchanged may be omitted.
_OMITTED_EFFECTS = (
    (re.compile(rf"造成伤害时有{_NUMBER}%基础概率附加[0-9]+层[0-9]+级{_MARK}，"
                rf"再附加[0-9]+层{_MARK}，每层造成攻击{_NUMBER}%间接伤害[；;]"
                rf"{_MARK}和{_MARK}均持续[0-9]+回合"), "附加状态、印记与间接伤害未建模"),
    (re.compile(rf"{_MARK}的间接伤害增至{_NUMBER}%"), "印记间接伤害倍率未建模"),
    (re.compile(rf"{_MARK}(?:和{_MARK})?持续回合数增至[0-9]+回合"), "状态持续时间未建模"),
)


@dataclass(frozen=True)
class LevelChange:
    level: int
    multiplier: float | None  # New direct ratio declared by this level only.
    omitted_reason: str | None = None


@dataclass(frozen=True)
class CatalogSkill:
    skill: MultiHit | None
    changes: tuple[LevelChange, ...] = ()
    reason: str | None = None  # A missing or ambiguous direct-damage definition.
    catalog_sha: str | None = None
    source: str | None = None


def _direct_ratio(match: re.Match) -> float:
    ratio = float(match["pct"]) / 100
    if not isfinite(ratio) or ratio <= 0:
        raise ValueError("目录中的直接伤害倍率应为正的有限数")
    return ratio


def _upgrades_through(levels_json: str, level: int) -> Iterator[tuple[int, str]]:
    if level == 1:
        return
    try:
        rows = json.loads(levels_json)
    except (TypeError, ValueError):
        raise ValueError("levels_json 缺失或无法解码") from None
    if not isinstance(rows, list):
        raise ValueError("levels_json 应为逐级记录列表")
    texts = {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get("level")) is not int or row["level"] < 2:
            raise ValueError("升级记录缺少有效等级")
        n = row["level"]
        if n > level:
            continue
        if n in texts or not isinstance(row.get("effect"), str) or not row["effect"].strip():
            raise ValueError(f"Lv.{n} 升级记录重复或缺少说明")
        texts[n] = row["effect"].strip().removesuffix("。")
    for n in range(2, level + 1):
        if n not in texts:
            raise ValueError(f"目录缺少 Lv.{n} 升级记录")
        yield n, texts[n]


def load_direct_skill(owner: str, name: str, level: int, *, db_path: Path = DEFAULT_DB) -> CatalogSkill:
    """Return confirmed same-target direct hits, per-level omissions and their source."""
    if type(level) is not int or level < 1:
        raise ValueError("Skill level must be a positive integer")
    sql = """
        SELECT d.cost, s.effect, s.levels_json, s.rev, d.source
        FROM decision_skill AS d
        JOIN decision_unit AS u ON u.name = d.owner
        JOIN skill AS s ON s.character_id = u.id AND s.name = d.name
        WHERE d.owner = ? AND d.name = ? AND d.scope = 'enemy'
          AND d.kind IN ('普攻','技能') AND d.availability = 'base' AND d.form IS NULL
          AND d.resource IS NULL AND d.resource_min IS NULL AND d.cost = s.orbs AND d.cost >= 0
        LIMIT 2
    """
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute(sql, (owner, name)).fetchall()
    if len(rows) != 1:
        return CatalogSkill(None, reason="缺少唯一的基础形态单体敌方技能记录，或普通火费未确认")
    cost, effect, levels_json, revision, source = rows[0]
    changes = []
    try:
        if not isinstance(effect, str):
            raise ValueError("基础技能文字缺失")
        base = _REPEATED_HIT.fullmatch(effect.strip().removesuffix("。"))
        if base is None:
            raise ValueError("基础正文无法唯一确定同一目标的直接段数和每段倍率")
        count = int(base["count"])
        ratio = _direct_ratio(base)
        changes.append(LevelChange(1, ratio))
        for n, text in _upgrades_through(levels_json, level):
            override = _NEW_RATIO.fullmatch(text)
            if override:
                ratio = _direct_ratio(override)
                changes.append(LevelChange(n, ratio))
                continue
            reason = next((note for pattern, note in _OMITTED_EFFECTS if pattern.fullmatch(text)), None)
            if reason is None:
                raise ValueError(f"Lv.{n} 升级说明无法确定直接段是否变化（{text}）")
            changes.append(LevelChange(n, None, reason))
        skill = MultiHit(name, (ratio,) * count, cost)
    except ValueError as exc:
        return CatalogSkill(None, tuple(changes), str(exc), revision, source)
    return CatalogSkill(skill, tuple(changes), catalog_sha=revision, source=source)
