"""Expand a readable declaration into the public SKILLS dictionary schema."""


def kit(source):
    def skill(name, slot, kind, scope, cost, effects=(), *, triggers=(), note="", source_url=None, **rules):
        row = dict(name=name, slot=slot, kind=kind, scope=scope, cost=cost,
                   effects=list(effects), triggers=list(triggers), source=source_url or source, **rules)
        if note:
            row["unmodeled_notes"] = note if note.startswith("待核验:") else "待补: " + note
        return row
    return skill

