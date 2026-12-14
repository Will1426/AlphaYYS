"""Shared public game IDs and playable draft names, including releases after the catalog snapshot."""
# The Character data page and skill-art prefixes distinguish the two Magatsu releases.
# https://yys.huijiwiki.com/wiki/Data:Character/608.json
# https://yys.huijiwiki.com/wiki/笼梦祸津神 (Skill 612 4, 2026-11-11)
# https://guidemyoji.com/shikigami/ssr/fateshaper (#613, 2026-12-09)
PUBLIC_SPECIES = {"608": "石长姬", "612": "笼梦祸津神", "613": "刻世命"}


def draft_names(catalog_names=()):
    from shikigami_registry import registry
    return frozenset(catalog_names) | set(PUBLIC_SPECIES.values()) | {
        name for name in registry.names if registry.kind_of(name) == "shikigami"
    }
