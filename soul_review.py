"""Local soul OCR ranking and per-recording correction permissions."""
from contextlib import closing
from functools import lru_cache
import json
from pathlib import Path
import re
import sqlite3

import numpy as np
from PIL import Image, ImageFont

ROOT = Path(__file__).resolve().parent
SOURCE_FILE = ROOT / "data/review-sources.json"
LEDGER = ROOT / "private/human_annotations.sqlite"
SYSTEM_WORDS = frozenset("反击 协战 抵抗 免疫 追击 暴击 效果抵抗 效果免疫 伤害吸收 吸收 驱散 行动结束 额外回合 伤害 免伤 反弹".split())


def sources(path=SOURCE_FILE):
    if not Path(path).is_file():
        return {}
    return {r["sha256"]: r for r in json.loads(Path(path).read_bytes())}


def literal(text):
    return "".join(re.findall(r"[\u3400-\u9fff?？□]", text or "")).replace("？", "?")


def skill_fragment(raw, skills):
    word = (raw or "").strip()
    return len(word) >= 2 and any(word in name for name in skills)


def conflicts(raw, skills):
    return literal(raw) in SYSTEM_WORDS or skill_fragment(raw, skills)


@lru_cache(maxsize=1)
def font():
    for path in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(path).is_file():
            return ImageFont.truetype(path, 40)
    return None


@lru_cache(maxsize=1024)
def glyph(char):
    face = font()
    if not face or char in "?□":
        return None
    mask = face.getmask(char, mode="L")
    image = Image.frombytes("L", mask.size, bytes(mask))
    bounds = image.getbbox()
    if bounds is None:
        return None
    vector = np.asarray(image.crop(bounds).resize((24, 24), Image.Resampling.BILINEAR), np.float32).ravel()
    return vector / max(1., np.linalg.norm(vector))


def rank_souls(raw, names, skills=(), icon_scores=None, correction=None):
    """Exact dictionary words take precedence over literal skill fragments. Scores rank review options only."""
    word = literal(raw)
    if word in SYSTEM_WORDS:
        return []
    if word in names:
        return [(word, 1.)]
    if conflicts(raw, skills) or correction == "" or not 2 <= len(word) <= 3:
        return []
    ranking = []
    for name in names:
        if len(name) != len(word):
            continue
        diff = [(a,b) for a,b in zip(word,name) if a != b]
        if len(diff) != 1:
            continue
        a,b = map(glyph,diff[0])
        shape = float(np.dot(a,b)) if a is not None and b is not None else 0.
        icon = max(0., min(1., (icon_scores or {}).get(name, 0.)))
        score = min(.84, .42 + .17*shape + .19*icon + .12*(correction == name))
        ranking.append((name, round(score, 4)))
    return sorted(ranking, key=lambda pair: (-pair[1], pair[0]))[:5]


def read_corrections(digest, quality, ledger=LEDGER, policies=None):
    record = (sources() if policies is None else policies).get(digest, {})
    if record.get("usage") != "development" or quality != record.get("quality") or not Path(ledger).is_file():
        return {}
    with closing(sqlite3.connect(Path(ledger).resolve().as_uri()+"?mode=ro", uri=True)) as cx:
        if not cx.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ocr_votes'").fetchone():
            return {}
        # Conflicting reviewers/observations leave the OCR proposal unchanged.
        return dict(cx.execute("""SELECT raw, MIN(answer) FROM ocr_votes WHERE video_sha=? AND quality=?
                                  GROUP BY raw HAVING COUNT(DISTINCT answer)=1""", (digest,quality)))


def match_skills(report, catalog):
    owners = {}
    for match in report.get("matches", []):
        roster = owners.setdefault(match["match_id"], set())
        for picks in (match.get("confirmed_picks") or {}).values():
            roster.update(picks)
        roster.update((match.get("confirmed_masters") or {}).values())
    for event in report.get("events", []):
        snap = event.get("match") or {}
        team = owners.setdefault(snap.get("match_id"), set())
        for seat in snap.get("slots", ()):
            if seat.get("unit") and seat.get("name_source"):
                team.add(seat["unit"])
    return {mid:{s["name"] for name in team for s in catalog.skills.get(name, ())} for mid,team in owners.items()}


def clean_read(read, souls, skills, corrections):
    if read["kind"] != "soul" or not read.get("raw"):
        return read
    raw = read["raw"]
    options = rank_souls(raw, souls, skills, read.get("left_icon_scores"), corrections.get(raw))
    if not options:
        return None
    if literal(raw) in souls:
        return read
    name, score = options[0]
    return {**read, "name":name, "score":score, "review_options":options}
