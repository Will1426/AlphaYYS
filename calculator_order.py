"""Find a wear order in which the target is the unique top score before numeric limits."""
from calculator_prefix import MetricIndex, certify
from calculator_search import NAMES, display_panel, main_stat, target_sets


def runner_up(index, six, metric, four, pair):
    # Every different outfit omits at least one of these physical pieces.
    mains = tuple(main_stat(six[i]) for i in (1, 3, 5))
    keys = {g.key for g in six}
    second = None
    for i, gear in enumerate(index.items):
        if gear.key in keys:
            best = index.best(metric, mains, four, pair=pair, omit=i)
            if best is not None and (second is None or best[1] > second[1]):
                second = best
    if second is None:
        return None, set()
    return float(second[1]), {g.key for g in second[0] if g.key not in keys}


def ranked_cards(inv, kits, pool, comparison, held, starters=()):
    available = {g.key: g for g in inv.items
                 if g.stars == 6 and g.level == 15 and not g.garbage and g.key not in held}
    kept = {row["key"] for row in comparison if row["keep"]}
    remaining = [k for k in kits if k not in kept]
    # The opener's scarce speed pieces go first if they already win outright.
    # Stable order retains the allocator's precedence between copies of a species.
    remaining.sort(key=lambda k: pool[k].species != "阎魔")
    targets = {k: target_sets(kits[k][0], inv.bonuses) for k in remaining}
    opening = set(starters) | {k for k in remaining if pool[k].species == "阎魔"}
    blockers = {}
    display_ties = {}
    cards = []
    while remaining:
        indices = {}
        seen_species = set()
        heads = []
        for key in remaining:
            name = pool[key].species
            if name not in seen_species:
                heads.append(key)
                seen_species.add(name)
        # Prefer a ready opening card, then the simplest proven recipe in each group.
        # A rival still in the bag disproves the recipe until one of its pieces leaves.
        chosen = None
        fallback = None
        batches = ([key for key in heads if key in opening], [key for key in heads if key not in opening])
        attempts = [(group, need_pair) for group in batches if group for need_pair in (False, True)]
        for batch, with_pair in attempts:
            for key in batch:
                six, original_metric = kits[key]
                four, _, bucket = targets[key]
                if with_pair and not bucket:
                    continue
                pair = bucket if with_pair else None
                metrics = (original_metric,) if original_metric is not None else (3, 6, 0, 2, 5, 4, 1, 7)
                for metric in metrics:
                    condition = key, metric, pair
                    if condition in blockers and blockers[condition].issubset(available):
                        continue
                    if condition in display_ties:
                        rival, saved = display_ties[condition]
                        if rival.issubset(available):
                            fallback = fallback or (key, six, saved)
                            continue
                    if key not in indices:
                        if not all(g.key in available for g in six):
                            raise ValueError(f"{pool[key].species} 的目标御魂已被占用")
                        indices[key] = MetricIndex(inv.bases[key], available.values(), inv.bonuses)
                    result = certify(indices[key], six, metric, four, pair=pair, require_unique=True)
                    if result["verified"]:
                        second, rival = runner_up(indices[key], six, metric, four, pair)
                        result["runner_up"] = second
                        result["display_tie"] = second is not None and f"{second:.2f}" == f"{result['top']:.2f}"
                        if result["display_tie"]:
                            display_ties[condition] = rival, result
                            fallback = fallback or (key, six, result)
                            continue
                        chosen = key, six, result
                        break
                    if result.get("blocker"):
                        blockers[condition] = set(result["blocker"])
                if chosen:
                    break
            if chosen:
                break
        chosen = chosen or fallback
        if not chosen:
            names = "、".join(pool[k].species for k in heads)
            raise ValueError(f"当前未装备池找不到评分唯一第一的下一张卡（{names}），保留原报告")
        key, six, proof = chosen
        panel = display_panel(inv.bases[key], six, inv.bonuses).tolist()
        cards.append(dict(number=len(cards) + 1, hero=key, species=pool[key].species,
                          available=len(available), pieces=[g.key for g in six], panel=panel,
                          result_panel=dict(zip(NAMES, panel)), local_rank=1, **proof))
        for g in six:
            del available[g.key]
        remaining.remove(key)
    return cards
