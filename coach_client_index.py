"""Public name checks. Absent art never supplies an identity or cooldown."""
from collections import defaultdict
from functools import lru_cache


@lru_cache(maxsize=1)
def client_index():
    from vision_reference import bank
    data = bank()
    if not data:
        return {}, {}
    return dict.fromkeys(map(tuple, data["titles"].tolist())), dict(data["skins"].tolist())


def portrait_owner(face):
    """Only explicit, uniquely mapped skin keys, never an inference from the model name."""
    aliases = client_index()[1]
    possible = {aliases[k] for k in (face.get("skin"), face.get("portrait_key"), face.get("model_key"),
                                    face.get("unit")) if k in aliases}
    return next(iter(possible)) if len(possible)==1 else None


@lru_cache(maxsize=1)
def owners_by_title():
    from shikigami_registry import registry
    table = defaultdict(set)
    for name in registry.names:
        for skill in registry.skills_of(name):
            table[skill["name"]].add(name)
    for name, title, _, _ in client_index()[0]:
        table[title].add(name)
    return dict(table)


def compatible_title(owner, title, reported=None):
    if not owner:
        return True
    if reported and reported != owner:
        return False
    owners = owners_by_title().get(title)
    return not owners or owner in owners
