from decimal import Decimal
import hashlib
import hmac
import json
import re
PANEL = ("hp", "speed", "crit_damage_bonus", "crit_rate", "defense", "attack", "effect_hit", "effect_resist")
POINTS = {"hp", "hp_flat", "speed", "defense", "defense_flat", "attack", "attack_flat"}
FRACTIONS = {"hp_rate", "defense_rate", "attack_rate", "crit_rate", "crit_damage", "crit_damage_bonus",
             "effect_hit", "effect_resist"}
EQUIPPED = re.compile(r"已装备\s*·\s*(.+?)（实例\s*([^）]+)）")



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
