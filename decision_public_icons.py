"""Compare pre-click buttons to public skill illustrations; never learn from replay crops."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import cv2 as cv
import numpy as np


DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "public-skill-icons.json"
OFFICIAL_PATH = DEFAULT_PATH.with_name("official-skill-icons.json")
INDEX = "https://heian-tactics.vercel.app/shikigami/champions"


def icon_grid(raw):
    image = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_GRAYSCALE)
    if image is None or min(image.shape) < 32:
        raise ValueError("Public skill artwork could not be decoded")
    return cv.resize(image, (32, 32), interpolation=cv.INTER_AREA)


def parse_index(html):
    packets = re.findall(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', html)
    payload = "".join(json.loads(piece) for piece in packets)
    marker = '"onmyojiData":'
    if marker not in payload:
        raise ValueError("Public champion index layout has changed")
    units, _ = json.JSONDecoder().raw_decode(payload[payload.index(marker)+len(marker):])
    if not units:
        raise ValueError("Public champion index is empty")
    return units


def refresh(path):
    """Refresh canonical illustrations and keep reviewed bilingual names keyed by source IDs."""
    import requests
    from replay_analyze import atomic_text

    catalog = json.loads(path.read_text("utf8"))
    previous = {r["source_skill_id"]: r for r in catalog["skills"]}
    owners = {r["source_owner_id"]: r["owner"] for r in previous.values()}
    index = requests.get(INDEX, timeout=20)
    index.raise_for_status()
    rows = []
    for unit in parse_index(index.text):
        for skill in unit["skills"]:
            url = skill["icon"]
            parts = urlsplit(url)
            if (parts.scheme != "https" or parts.hostname != "vezsuiccksmhrukdqmvf.supabase.co"
                    or not parts.path.startswith("/storage/v1/object/public/images/images/")):
                raise ValueError("Artwork host/layout changed; previous local catalog preserved")
            response = requests.get(url, timeout=20, allow_redirects=False)
            response.raise_for_status()
            old = previous.get(skill["id"], {})
            # A changed identity needs a fresh bilingual review before the label can be used.
            retained = old.get("source_name") == skill["name"].strip() and old.get("source_owner_id") == unit["id"]
            data = response.content
            rows.append({"owner": owners.get(unit["id"], unit.get("kanji")),
                         "name": old.get("name") if retained else None,
                         "name_source": old.get("name_source") if retained else None,
                         "source_owner_id": unit["id"], "source_skill_id": skill["id"],
                         "source_name": skill["name"].strip(), "type": skill["type"],
                         "image_url": url, "sha256": hashlib.sha256(data).hexdigest(),
                         "luma_grid_b64": base64.b64encode(icon_grid(data)).decode("ascii")})
    if not rows or len({r["source_skill_id"] for r in rows}) != len(rows):
        raise ValueError("Public skill index is empty or contains duplicate IDs")
    catalog["skills"] = rows
    atomic_text(path, json.dumps(catalog, ensure_ascii=False, indent=2)+"\n")


def _vector(gray):
    cells = cv.resize(gray.astype(np.float32), (12, 12), interpolation=cv.INTER_AREA).ravel()
    cells -= cells.mean()
    return cells / max(np.linalg.norm(cells), 1e-6)


def _views(grid):
    variants = []
    for size in (44, 48, 52, 56, 60):
        sprite = cv.resize(grid, (size, size), interpolation=cv.INTER_LINEAR)
        center = size//2
        for dy in (-2, 0, 2):
            for dx in (-2, 0, 2):
                y, x = center+dy, center+dx
                variants.append(_vector(sprite[y-15:y+16, x-15:x+16]))
    return variants


class PublicSkillIcons:
    def __init__(self, catalog, path=DEFAULT_PATH):
        self.catalog = catalog
        path = Path(path)
        self.rows = json.loads(path.read_text("utf8"))["skills"]
        if path.resolve() == DEFAULT_PATH.resolve():
            official = json.loads(OFFICIAL_PATH.read_text("utf8"))
            if official.get("format") != "netease-encyclopedia-v1":
                raise ValueError("Unsupported NetEase skill illustration index")
            for row in official["skills"]:
                uid, sid, icon = row["source_owner_id"], row["official_skill_id"], row["source_image_id"]
                if (not row["owner"] or not row["name"] or row["name"] != row["source_name"]
                        or not isinstance(uid, int) or not isinstance(sid, int) or not icon.isdecimal()
                        or row["source_skill_id"] != f"netease/{uid}/{sid}"
                        or row["image_url"] != f"https://yys.res.netease.com/pc/zt/20161108171335/data/skill/{icon}.png?v11"
                        or urlsplit(row["name_source"]).hostname != "g37simulator.webapp.163.com"
                        or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
                        or not re.fullmatch(r"[0-9a-f]{64}", row["index_sha256"])):
                    raise ValueError("Missing identity or provenance for official skill illustration")
                self.rows.append(row)
        self.references = np.asarray([_views(np.frombuffer(base64.b64decode(r["luma_grid_b64"]), np.uint8)
                                             .reshape(32, 32)) for r in self.rows], dtype=np.float32)

    @classmethod
    def bundled(cls, catalog):
        from vision_reference import skill_data
        rows, refs = skill_data()
        if not rows:
            return None
        obj = cls.__new__(cls)
        obj.catalog, obj.rows, obj.references = catalog, rows, refs
        obj.verified_bank = True
        return obj

    def _match(self, frames, button):
        x = button["x"]
        vectors = []
        for frame in frames:
            patch = cv.cvtColor(frame[433:464, x-15:x+16], cv.COLOR_BGR2GRAY)
            if patch.std() >= 8:
                vectors.append(_vector(patch))
        if len(vectors) < 2:
            return None
        # Match each native frame, allowing only small UI scale and alignment changes.
        scores = (self.references @ np.transpose(vectors)).max(axis=1)
        median = np.median(scores, axis=1)
        first, second = np.argsort(median)[-2:][::-1]
        support = int(np.count_nonzero((scores.argmax(axis=0) == first) & (scores[first] >= .82)))
        if median[first] < .85 or median[first]-median[second] < .10 or support < 2:
            return None
        row = self.rows[first]
        # Untranslated legacy art still competes for the runner-up margin.
        if not row.get("name") or not row.get("owner") or not row.get("source_skill_id") or not (row.get("sha256") or getattr(self, "verified_bank", False)):
            return None
        return {"slot": button["slot"], "owner": row["owner"], "name": row["name"], "type": row["type"],
                "score": round(float(median[first]), 3), "runner_score": round(float(median[second]), 3),
                "support_frames": support, "source_skill_id": row["source_skill_id"]}

    def identify(self, frames, panel, candidates):
        frames = [f for f in frames if f is not None and f.shape[:2] == (480, 852)]
        hits = [hit for b in panel if b.get("slot") and (hit := self._match(frames, b))]
        basic = next((h for h in hits if h["slot"] == 1 and h["type"] == "Normal"), None)
        if not basic or not basic["owner"] or basic["owner"] not in candidates:
            return None
        owner = basic["owner"]
        skills = self.catalog.skills.get(owner, ())
        base = {s["name"] for s in skills if s["slot"] == 1 and s["availability"] == "base"}
        if basic["name"] not in base:
            return None
        active = {s["name"] for s in skills if s["scope"] != "passive" and s["kind"] not in {"被动", "passive"}}
        named = [h for h in hits if h["owner"] == owner and h["name"] in active and h["type"] != "Passive"]
        if len({h["name"] for h in named}) < 2:
            return None
        return {"unit": owner, "method": "public_skill_art_on_multiple_preclick_buttons", "skills": named}


def refine_layout(layout, actor, evidence):
    """A public label may narrow only SQLite-legal skills owned by the same actor."""
    if not evidence or actor != evidence["unit"]:
        return layout
    result = dict(layout)
    for hit in evidence["skills"]:
        slot = hit["slot"]
        matches = [s for s in layout.get(slot, ()) if s["owner"] == actor and s["name"] == hit["name"]]
        if len(matches) == 1:
            result[slot] = matches
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", required=True, action="store_true")
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    refresh(parser.parse_args().path)
