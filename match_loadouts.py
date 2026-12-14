"""Read fixed friendly loadouts and generate opponent pieces conditioned on a public guide."""
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from math import ceil, floor
from pathlib import Path
import sqlite3

from combat_souls import SOUL_IDS
from duel_ranks import RANK_PROFILES
from ladder_profiles import PROFILES
from shikigami_registry import registry
from soul_inference import (Build, LINEUP_PAIR_BONUS, MAIN, PRIVATE_DB, PUBLIC_DB, PUBLIC_ROLL,
                            Panel, Piece, RollProfile, SCATTER, catalog_panel, equip, inventory_panel)

COMMAND_SKILLS = {"神乐": ("通灵·疾风", "通灵·冥蝶", "天狐神火"),
                  "晴明": ("言灵·星", "言灵·守", "雷帝召来"),
                  "源赖光": ("天下布武", "鬼神之策", "无畏")}
STAT_LABEL = {"speed":"速", "hp_rate":"生", "defense_rate":"防", "attack_rate":"攻",
              "effect_hit":"命", "effect_resist":"抵", "crit_rate":"暴击", "crit_damage":"爆伤"}


def combatant(species, panel, side, key, soul=None):
    unit = registry.build_unit(species, key=key, side=side, skill_level="max",
                               soul=soul if soul in SOUL_IDS else None, **asdict(panel))
    if species in COMMAND_SKILLS:
        return replace(unit, skills=tuple(s for s in unit.skills
                                          if s.kind=="basic" or s.name in COMMAND_SKILLS[species] or s.name=="鬼胄"))
    return unit


@dataclass(frozen=True)
class Worn:
    key: str
    species: str
    soul: str
    panel: Panel
    planned_seat: int | None = None

    @property
    def label(self):
        return f"{self.species}[{self.soul}{self.panel.speed:.1f}]"

    def unit(self, seat):
        return combatant(self.species, self.panel, "ally", f"A{seat}", self.soul)


def snapshot_account(db, account=None):
    table = "inventory_snapshot" if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='inventory_snapshot'").fetchone() else "hero_instance"
    accounts = {row[0] for row in db.execute(f"SELECT DISTINCT account_key FROM {table}")}
    if account is None and len(accounts) == 1:
        return accounts.pop()
    if account in accounts:
        return account
    raise ValueError("须明确选择一个库存账号")


def inventory_lineup_pool(path=PRIVATE_DB, *, account=None, physical=False, catalog=PUBLIC_DB, plan=None, registered_only=False,
                          on_invalid=None):
    """A verified plan for this snapshot takes precedence when constructing a coach roster."""
    if not Path(path).is_file():
        raise ValueError("未找到个人御魂库，请先导入自己的配装或用公开夹具测试。")
    with closing(sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro",uri=True)) as db:
        if account is None and not physical:
            import json
            from inventory_plans import PLAN_NAME
            saved_path=Path(plan) if plan is not None else Path(path).parent.parent/"results/soul-optimizer"/PLAN_NAME
            if saved_path.is_file():
                saved=json.loads(saved_path.read_text("utf-8-sig"))
                if db.execute("SELECT 1 FROM inventory_snapshot WHERE account_key=? AND selected_data_sha256=?",
                              (saved.get("account"),saved.get("snapshot"))).fetchone():
                    account=saved["account"]
        account = snapshot_account(db, account)
        columns = {r[1] for r in db.execute("PRAGMA table_info(hero_instance)")}
        naked = dict(db.execute("""SELECT hero_key,catalog_name FROM hero_instance
                                WHERE account_key=? AND rarity_stars=6 AND level=40 AND awakened=1""",
                                (account,))) if "rarity_stars" in columns else {}
        rows = db.execute("""SELECT h.hero_key,h.catalog_name,e.slot,s.catalog_name
                FROM hero_instance h JOIN equipment e USING(account_key,hero_key)
                JOIN soul s USING(account_key,soul_key)
                WHERE h.account_key=? ORDER BY h.hero_key,e.slot""", (account,))
        instances = {}
        for key, name, slot, soul in rows:
            instances.setdefault((key,name), []).append((slot,soul))
    if not physical:
        from inventory_plans import recommended_pool
        saved = recommended_pool(path, catalog, account, plan)
        if saved:
            return saved
    for key, name in naked.items():
        if name in registry.names:
            instances.setdefault((key, name), [])
    from import_inventory import SUPPORT_SETS
    pool = []
    for (key, name), equipped in instances.items():
        if registered_only and (name not in registry.names or key not in naked):
            continue
        if key not in naked and [s for s,_ in equipped] != [1,2,3,4,5,6]:
            continue
        if not name or any(not s for _,s in equipped):
            if on_invalid is None:
                raise ValueError("已穿戴实例含未映射的式神或御魂，请刷新目录")
            on_invalid(key, name, "已穿戴未适配的套装")
            continue
        try:
            panel = inventory_panel(key, path, account_key=account)
        except ValueError:
            if on_invalid is None:
                raise
            on_invalid(key, name, "导出面板缺项或属性值无效")
            continue
        group = Counter(s for _,s in equipped)
        soul = next((s for s,n in group.items() if n>=4 and s not in SUPPORT_SETS), SCATTER)
        pool.append(Worn(key,name,soul,panel))
    return tuple(sorted(pool,key=lambda h:(h.species,h.soul,-h.panel.speed,h.key)))


def _allocate(n, caps, rng):
    counts = [0]*len(caps)
    for _ in range(n):
        i = rng.choice([i for i,c in enumerate(caps) if counts[i]<c])
        counts[i] += 1
    return counts


def _roll_totals(counts, stat, total, rng):
    """Bound every hand, including the last one, while attaining the requested sum."""
    low, high = PUBLIC_ROLL[stat]
    slots = [i for i,n in enumerate(counts) for _ in range(n)]
    rng.shuffle(slots)
    result = [0.]*6
    for remaining,i in zip(range(len(slots)-1,-1,-1), slots):
        amount = rng.uniform(max(low,total-remaining*high),min(high,total-remaining*low))
        result[i] += amount
        total -= amount
    return result


def _ladder_lines(base, mains, sets, speed, crit, rng):
    """Spend a legal six-piece +15 budget on the build's speed, bulk and specialty."""
    bonuses = Counter()
    for name, count in Counter(sets).items():
        stat, value = LINEUP_PAIR_BONUS[name]
        bonuses[stat] += value * (int(count >= 2) + int(count == 6))
    for stat in mains:
        bonuses[stat] += MAIN[stat]
    hp_floor = 35000 / RANK_PROFILES["duel_celebrity"].max_hp
    hp_needed = (hp_floor - bonuses["hp_flat"]) / base.hp - 1 - bonuses["hp_rate"]
    targets = {"hp_rate": max(0, ceil(hp_needed / .0285))}
    if mains[3] in ("effect_hit", "effect_resist"):
        focus = mains[3]
        targets[focus] = max(0, ceil((1.45 - getattr(base, focus) - bonuses[focus]) / .038))
    elif mains[5] in ("crit_rate", "crit_damage"):
        focus = "crit_damage"
        targets[focus] = max(0, ceil((2.20 - base.crit_damage - bonuses[focus]) / .038))
    else:
        focus = "defense_rate" if mains.count("defense_rate") >= 2 else "hp_rate"
    priorities = [focus, "attack_rate" if focus == "crit_damage" else "hp_rate",
                  "effect_resist", "defense_rate", "hp_flat"]
    lines = []
    for s, c in zip(speed, crit):
        piece = {stat: count for stat, count in (("speed", s), ("crit_rate", c)) if count}
        for stat in (*[k for k, n in targets.items() if n], *priorities):
            if len(piece) == 4:
                break
            piece.setdefault(stat, 1)
        lines.append(piece)
    for stat, goal in targets.items():
        for _ in range(goal - sum(p.get(stat, 0) for p in lines)):
            eligible = [p for p in lines if stat in p and sum(p.values()) < 9]
            if not eligible:
                break
            rng.choice(eligible)[stat] += 1
    for piece in lines:
        spare = [s for s in priorities if s in piece]
        while sum(piece.values()) < 9:
            piece[rng.choice(spare)] += 1
    return lines


@dataclass(frozen=True)
class EnemySeat:
    name: str
    soul: str
    mains: tuple
    speed: tuple
    full_crit: bool = False
    pair: str | None = None
    uniform_speed: bool = False
    ladder: bool = False

    def __post_init__(self):
        Build(tuple(self.mains))
        if (len(self.speed)!=2 or not 0 < self.speed[0] <= self.speed[1] or
                self.soul not in {SCATTER,*LINEUP_PAIR_BONUS} or
                self.pair is not None and (self.pair not in LINEUP_PAIR_BONUS or self.pair==self.soul)):
            raise ValueError(f"无效约束 {self.name}")

    def sets(self,rng):
        names = list(LINEUP_PAIR_BONUS)
        if self.soul==SCATTER:
            result = rng.sample(names,6)
            if rng.random()<.5:
                result[-1] = result[0]
        else:
            favored = {'effect_hit': ('火灵','蚌精'), 'effect_resist': ('共潜','返魂香')}.get(self.mains[1], ())
            pair = self.pair or rng.choice([s for s in (favored or names) if s!=self.soul])
            result = [self.soul]*4+[pair]*2
        rng.shuffle(result)
        return result

    def draw(self, base, rng):
        sets = self.sets(rng)
        if self.full_crit and self.pair is None:
            # With an unspecified offset use a critical pair on a damage/healing build.
            if self.soul != SCATTER and LINEUP_PAIR_BONUS[self.soul][0]!="crit_rate":
                sets = [self.soul]*4+["三味"]*2
                rng.shuffle(sets)
        mains = ("attack_flat",self.mains[0],"defense_flat",self.mains[1],"hp_flat",self.mains[2])
        speed0 = base.speed + MAIN["speed"]*mains.count("speed")
        crit0 = base.crit + MAIN["crit_rate"]*mains.count("crit_rate")
        for soul,n in Counter(sets).items():
            stat,bonus = LINEUP_PAIR_BONUS[soul]
            if stat=="crit_rate":
                crit0 += bonus*(int(n>=2)+int(n==6))
        low,high = max(speed0,self.speed[0]), min(self.speed[1],speed0+36*PUBLIC_ROLL["speed"][1])
        if low>high:
            raise ValueError(f"{self.name} 的配速不可能由六件御魂实现")
        profile = RollProfile()
        specialist = self.mains[1] in ('effect_hit','effect_resist')
        ladder_profile = PROFILES.get(self.name) if self.ladder else None
        default_band = ladder_profile and tuple(self.speed)==ladder_profile.speed
        # Pressure tests sample the requested speed first. Redrawing it after rejecting
        # a roll budget would systematically censor the fastest opening opponents.
        requested = round(rng.uniform(low, high), 3) - speed0 if self.uniform_speed else None
        for _ in range(180):
            target = requested if requested is not None else round(rng.uniform(low,high),3) - speed0
            budget = [5 if specialist or self.ladder else rng.choice((4,5,5)) for _ in range(6)]  # upgrades after all four lines exist
            if requested is not None:
                for index in rng.sample(range(6), 6):
                    if sum(budget) + 6 >= ceil(target / 3 - 1e-8):
                        break
                    budget[index] = 5
            caps = [b+1 for b in budget]
            n0,n1 = ceil(target/3-1e-8), min(sum(caps),floor(target/2.4+1e-8))
            if n0>n1:
                continue
            rolls = rng.randint(n0,min(n1,n0+1)) if specialist or self.ladder else rng.randint(n0,n1)
            speed = _allocate(rolls,caps,rng)
            crit_caps = [b-max(0,s-1)+1 for b,s in zip(budget,speed)]
            crit = [0]*6
            if self.full_crit and crit0 < 1:
                need = 1-crit0
                c0 = ceil(need/.03-1e-8)
                c1 = min(sum(crit_caps),ceil(need/.024)+1)
                if c0>c1:
                    continue
                nc = rng.randint(c0,min(c0+1,c1) if self.ladder else c1)
                crit = _allocate(nc,crit_caps,rng)
                crit_total = rng.uniform(max(nc*.024,need+1e-12),nc*.030)
                crit_values = _roll_totals(crit,"crit_rate",crit_total,rng)
            else:
                crit_values = [0.]*6
            speed_values = _roll_totals(speed,"speed",target,rng)
            pieces = []
            if self.ladder:
                lines = _ladder_lines(base, mains, sets, speed, crit, rng)
                for i, (main, counts) in enumerate(zip(mains, lines)):
                    totals = {}
                    for stat, count in counts.items():
                        if stat == "speed":
                            totals[stat] = speed_values[i]
                        elif stat == "crit_rate":
                            totals[stat] = crit_values[i]
                        else:
                            roll_lo, roll_hi = PUBLIC_ROLL[stat]
                            totals[stat] = sum(rng.uniform(roll_lo + .75*(roll_hi-roll_lo), roll_hi) for _ in range(count))
                    upgrades = [k for k, n in counts.items() for _ in range(n-1)]
                    rng.shuffle(upgrades)
                    pieces.append(Piece(i+1, main, tuple(counts), tuple(upgrades), tuple(totals.items())))
                result = equip(base, pieces, sets)
                if result.panel.hp * RANK_PROFILES["duel_celebrity"].max_hp < 35000:
                    continue
                # Default bands admit complete builds. A directly measured off-meta
                # speed can legitimately consume upgrade rolls from the specialty.
                if default_band and ladder_profile.role=="damage" and self.full_crit and result.panel.crit_damage<2.20:
                    continue
                if default_band and ladder_profile.role=="control" and specialist and getattr(result.panel,self.mains[1])<1.20:
                    continue
                return result
            for i,(main,s,c,b) in enumerate(zip(mains,speed,crit,budget)):
                counted = {k:n for k,n in (("speed",s),("crit_rate",c)) if n}
                others = [k for k in PUBLIC_ROLL if k!="speed" and not(self.full_crit and k=="crit_rate")]
                primary = self.mains[1] if self.mains[1] in ('effect_hit','effect_resist') else None
                if primary:
                    counted[primary] = 1
                    focus = {primary: 90, 'hp_rate': 3, 'defense_rate': 2}
                elif self.full_crit or self.mains[-1] == 'crit_damage':
                    focus = {'crit_damage': 9, 'attack_rate': 7}
                else:
                    focus = {'hp_rate': 5, 'defense_rate': 4, 'effect_resist': 3}
                weights = {k:focus.get(k,1) for k in others}
                while len(counted)<4:
                    choices = [k for k in others if k not in counted]
                    k = rng.choices(choices,weights=[weights[k] for k in choices])[0]
                    counted[k] = 1
                spare = [k for k in counted if k in others]
                while sum(counted.values())<4+b:
                    k = rng.choices(spare,weights=[weights[k] for k in spare])[0]
                    counted[k] += 1
                lines = list(counted)
                rng.shuffle(lines)
                initial = tuple(lines if b==5 else lines[:3])
                upgrades = lines[len(initial):] + [k for k,n in counted.items() for _ in range(n-1)]
                totals = tuple((k, speed_values[i] if k=="speed" else crit_values[i] if c and k=="crit_rate"
                                else sum(profile.draw(k,i+1,rng) for _ in range(n))) for k,n in counted.items())
                pieces.append(Piece(i+1,main,initial,tuple(upgrades),totals))
            result = equip(base,pieces,sets)
            if self.full_crit and result.panel.crit < 1-1e-10:
                continue
            return result
        raise ValueError(f"{self.name} 无法满足配速/暴击与六件强化预算，请核对配置")


def duel_base(name, path):
    # New releases and newer balance revisions override the frozen catalogue.
    if name in ('笼梦祸津神','御怨般若') and name in registry.public_panels:
        return Panel(*registry.public_panels[name])
    return catalog_panel(name,path)


def fitted_enemy(name, base, rng, key):
    row = PROFILES[name].definition(name,rng)
    spec = EnemySeat(**row)
    return combatant(name,spec.draw(base,rng).panel,'enemy',key,spec.soul)


class GuideTeam:
    def __init__(self, definition, path=PUBLIC_DB):
        self.soul_options=tuple(r.get("observed_souls") for r in definition["seats"])
        self.specs = tuple(EnemySeat(r["name"],r["soul"],tuple(r["mains"]),tuple(r["speed"]),
                                     r.get("full_crit",False),r.get("pair"),r.get("uniform_speed",False),
                                     r.get("ladder",False)) for r in definition["seats"])
        if len(self.specs)!=5:
            raise ValueError("对手须有五个式神实例")
        self.bases = tuple(duel_base(r.name,path) for r in self.specs)
        self.templates = tuple(replace(combatant(r.name,b,"enemy",f"E{i}",r.soul),
                               guide_opener=tuple(d["opener"]) if d.get("opener") else None)
                               for i,(r,b,d) in enumerate(zip(self.specs,self.bases,definition["seats"])))
        name = definition["commander"]
        self.commander = combatant(name,catalog_panel(name,path),"enemy","EC")

    def sample(self,rng):
        units = []
        for i,(spec,base,unit) in enumerate(zip(self.specs,self.bases,self.templates)):
            votes = {s:w for s,w in (self.soul_options[i] or {}).items() if s in SOUL_IDS and w>0}
            if not votes and spec.soul not in SOUL_IDS:
                fitted = PROFILES[spec.name].sets
                votes = dict.fromkeys(fitted,1)
            if votes:
                soul=rng.choices(tuple(votes),weights=tuple(votes.values()))[0]
                spec=replace(spec,soul=soul,pair=spec.pair if spec.pair!=soul else None)
                unit=replace(unit,soul=soul if soul in SOUL_IDS else None)
            particle = spec.draw(base,rng)
            units.append(replace(unit,**asdict(particle.panel)))
        return (*units,self.commander)
