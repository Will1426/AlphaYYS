"""Max-level deltas live with each character. Unreviewed rows stay visibly provisional."""
from copy import deepcopy

FALLBACK = "满级倍率待补，暂用一级"


def leveled_rows(owner, rows, changes):
    result = deepcopy(rows)
    missing = changes.keys() - {row["name"] for row in result}
    if missing:
        raise ValueError(f"{owner}: unknown max-level skills {missing}")
    for row in result:
        row["max_level"] = True
        spec = changes.get(row["name"])
        if spec is None:
            reference = FALLBACK + "；" + row["source"]
            if row["effects"] or row["triggers"]:
                row["unmodeled_notes"] = "；".join(filter(None, [row.get("unmodeled_notes"), FALLBACK]))
        else:
            if not spec.get("ref") or spec.keys() - {"ref","source","effects","append","cost","triggers","note","cooldown"}:
                raise ValueError(f"{owner}/{row['name']}: invalid level declaration")
            reference = spec.get("source", row["source"]) + " " + spec["ref"]
            for index, edits in spec.get("effects", {}).items():
                row["effects"][index].update(deepcopy(edits))
            row["effects"].extend(deepcopy(spec.get("append", [])))
            for key in ("cost", "triggers", "cooldown"):
                if key in spec:
                    row[key] = deepcopy(spec[key])
            if "note" in spec:
                row["unmodeled_notes"] = spec["note"] if spec["note"].startswith("待核验:") else "待补: " + spec["note"]
        for effect in [*row["effects"], *(e for hook in row["triggers"] for e in hook["effects"])]:
            effect["level_source"] = reference
    return result
