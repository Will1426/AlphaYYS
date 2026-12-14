"""Linear tactical policy. Only this finite vector can be changed by local training."""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from types import MappingProxyType

POLICY_FILE = Path(__file__).resolve().parent / "private" / "learned_policy.json"
_BASE = MappingProxyType({
    "damage_pressure": 1.65, "lethal_kill": 1.8, "splash_pressure": 1.65,
    "damage_share": .25, "heal_effective": 3., "shield_effective": 2.5,
    "hard_control_ev": 1., "soft_status_ev": .32, "repeat_status_ev": .04,
    "soul_seal_ev": .55, "gauge_push": 1., "gauge_pull": 1.,
    "turn_grant_or_swap": 2.1, "dispel_value": .35, "field_open": 1.35,
    "stance_change": .42, "reserve_gain": .30, "orb_gain": .30, "orb_cost": .035,
    "self_hp_cost": 1., "fox_fusion": 1., "fox_guard": .25, "armor_bond": .45,
    "sword_mark": .38, "existing_effect": 1., "transform": 1., "time_rift": 1., "shorten_debuff": .6,
})
FEATURES = tuple(_BASE)

@dataclass(frozen=True)
class PolicyWeights:
    values: tuple

    def __post_init__(self):
        if (not isinstance(self.values, tuple) or len(self.values) != len(FEATURES)
                or any(type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 20 for v in self.values)):
            raise ValueError("策略系数必须完整、有限，并在 0 到 20 之间")

    @classmethod
    def from_mapping(cls, entries):
        if not isinstance(entries, dict) or set(entries) != set(FEATURES):
            raise ValueError("策略特征与当前版本不匹配")
        return cls(tuple(entries[k] for k in FEATURES))

    def mapping(self):
        return dict(zip(FEATURES, self.values))

DEFAULT_WEIGHTS = PolicyWeights(tuple(_BASE.values()))

@lru_cache(maxsize=64)
def coefficients(weights):
    return MappingProxyType(weights.mapping())

def dot(features, weights=DEFAULT_WEIGHTS):
    w = coefficients(weights)
    return sum(value * w[name] for name, value in features.items())

def serialize(weights):
    return {"version": 1, "weights": weights.mapping()}

@lru_cache(maxsize=8)
def _read(path, signature):
    try:
        obj = json.loads(path.read_text("utf-8-sig"))
        if isinstance(obj, dict) and obj.get("version") == 1:
            return PolicyWeights.from_mapping(obj.get("weights"))
    except (OSError, UnicodeError, ValueError, TypeError):
        pass
    return DEFAULT_WEIGHTS

def load_weights(path=None):
    path = Path(path or POLICY_FILE)
    try:
        stat = path.stat()
    except OSError:
        return DEFAULT_WEIGHTS
    return _read(path, (stat.st_mtime_ns, stat.st_size, stat.st_ino))
