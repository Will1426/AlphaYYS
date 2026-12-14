"""Local ordinary duel and master profiles. Do not apply to special PvP modes."""
from dataclasses import replace
from combat_effects import DuelModifiers

# 模拟预设。生命加成随段位递增，八段起封顶，裁判速度按段位递增。
_RANK_ROWS = tuple((name, round(1.07 + .05 * min(i, 7), 2), 60 + i*10)
                   for i, name in enumerate([n+"段" for n in "一二三四五六七八九"]+["名士"]))
RANK_PROFILES = {"fixture": DuelModifiers()}
RANK_NOTES = {"fixture": "中性测试档"}
for index, (name, rate, speed) in enumerate(_RANK_ROWS, 1):
    key = "duel_celebrity" if name == "名士" else f"duel_rank_{index}"
    RANK_PROFILES[key] = DuelModifiers(
        max_hp=round(1 + rate, 2), referee_speed=speed, damage_per_lap=.15,
        healing_per_lap=-.10, healing_lap_cap=8,
    )
    RANK_NOTES[key] = (f"{name}生命×{1+rate:.2f}，裁判速度{speed}。开场治疗正常，"
                       "裁判每轮减疗10%至八层，增伤15%。")
# Existing callers explicitly use this key for the eighth-rank preset.
RANK_PROFILES["duel_2400"] = RANK_PROFILES["duel_rank_8"]
RANK_NOTES["duel_2400"] = RANK_NOTES["duel_rank_8"]


def rank_profiles(rank, hp=None, heal=None, shield=None):
    changes = {k: v for k, v in (("max_hp", hp), ("healing", heal), ("shield", shield)) if v is not None}
    return {rank: replace(RANK_PROFILES[rank], **changes)}
