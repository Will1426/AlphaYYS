PUBLIC_SPECIES = {"608": "石长姬", "612": "笼梦祸津神", "613": "刻世命"}



def draft_names(catalog_names=()):
    from duel_book import HEROES
    return frozenset(catalog_names) | set(PUBLIC_SPECIES.values()) | set(HEROES)
