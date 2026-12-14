"""Update a local, versioned SQLite catalog from a pinned public wiki snapshot."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import gzip
import json
from pathlib import Path
import re
import sqlite3
from urllib.request import Request, urlopen
from urllib.parse import urlencode

from decision_catalog import refresh as refresh_decision_catalog
from replay_version import sync_patches


ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "onmyoji.sqlite"
REPO = "Free-swallow1/dsh-onmyoji-guide"
SOURCE = "https://github.com/" + REPO
FILES = ("characters", "souls", "image_index")
CHARS = ("atk", "hp", "def", "spd", "cri", "crid", "efh", "efr")
SCHEMA = """
CREATE TABLE IF NOT EXISTS revision(
    sha TEXT PRIMARY KEY, upstream_time TEXT NOT NULL, imported_utc TEXT NOT NULL, source_url TEXT NOT NULL,
    attribution TEXT NOT NULL, files_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS active(singleton INTEGER PRIMARY KEY CHECK(singleton=1), sha TEXT REFERENCES revision);
CREATE TABLE IF NOT EXISTS character_version(
    rev TEXT REFERENCES revision, id INTEGER, name TEXT NOT NULL, rarity TEXT NOT NULL, release_date TEXT,
    atk REAL, hp REAL, def REAL, spd REAL, cri REAL, crid REAL, efh REAL, efr REAL,
    aliases_json TEXT, wiki_data_url TEXT, PRIMARY KEY(rev,id), UNIQUE(rev,name));
CREATE TABLE IF NOT EXISTS skill_version(
    rev TEXT, character_id INTEGER, ordinal INTEGER, name TEXT NOT NULL, kind TEXT, orbs INTEGER, effect TEXT NOT NULL,
    before_awakening TEXT, levels_json TEXT, buffs_json TEXT, terms_json TEXT,
    PRIMARY KEY(rev,character_id,ordinal), FOREIGN KEY(rev,character_id) REFERENCES character_version);
CREATE TABLE IF NOT EXISTS soul_version(
    rev TEXT REFERENCES revision, id INTEGER, name TEXT, kind TEXT, suit_text TEXT, effect_text TEXT,
    effect_pieces INTEGER, PRIMARY KEY(rev,id), UNIQUE(rev,name));
CREATE TABLE IF NOT EXISTS icon_version(
    rev TEXT REFERENCES revision, filename TEXT, kind TEXT, owner TEXT, variant TEXT, rgb16 BLOB NOT NULL,
    PRIMARY KEY(rev,kind,filename));
CREATE VIEW IF NOT EXISTS shikigami AS SELECT c.* FROM character_version c JOIN active a ON a.sha=c.rev;
CREATE VIEW IF NOT EXISTS skill AS SELECT s.* FROM skill_version s JOIN active a ON a.sha=s.rev;
CREATE VIEW IF NOT EXISTS soul AS SELECT s.* FROM soul_version s JOIN active a ON a.sha=s.rev;
CREATE VIEW IF NOT EXISTS icon AS SELECT i.* FROM icon_version i JOIN active a ON a.sha=i.rev;
"""


def get(url):
    request = Request(url, headers={"User-Agent": "Onmyoji-local-replay-catalog/1.0"})
    with urlopen(request, timeout=40) as response:
        return response.read()


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def update(db=DEFAULT_DB, ref="main", *, activate=True):
    if not re.fullmatch(r"main|[0-9a-f]{40}", ref):
        raise ValueError("Use main or a full source commit SHA")
    api = "https://api.github.com/repos/" + REPO
    commit = json.loads(get(api + "/commits/" + ref))
    sha = commit["sha"]
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db, timeout=60)) as conn, conn:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(SCHEMA)
        sync_patches(conn)
        conn.commit()
        if conn.execute("SELECT 1 FROM revision WHERE sha=?", (sha,)).fetchone():
            conn.execute("BEGIN IMMEDIATE")
            if activate:
                current = conn.execute("""SELECT active.sha,upstream_time FROM active
                                          JOIN revision ON revision.sha=active.sha""").fetchone()
                if ref=="main" and current and current[1]>commit["commit"]["committer"]["date"]:
                    return current[0]
                conn.execute("INSERT OR REPLACE INTO active VALUES(1,?)", (sha,))
                refresh_decision_catalog(conn)
            return sha
        tree = json.loads(get(api + "/git/trees/" + sha + "?recursive=1"))
        blobs = {x["path"]: x["sha"] for x in tree["tree"]}

        def download(name):
            path = f"data/{name}.json"
            if name == "image_index" and path not in blobs:
                return []
            raw = get(f"https://raw.githubusercontent.com/{REPO}/{sha}/{path}")
            digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
            if digest != blobs[path]:
                raise ValueError(f"Snapshot integrity check failed for {path}")
            return json.loads(raw)

        with ThreadPoolExecutor(max_workers=3) as pool:
            characters, souls, icons = pool.map(download, FILES)
        if not all((characters, souls)):
            raise ValueError("Empty upstream table")
        conn.execute("BEGIN IMMEDIATE")
        if not conn.execute("SELECT 1 FROM revision WHERE sha=?", (sha,)).fetchone():
            conn.execute("INSERT INTO revision VALUES(?,?,?,?,?,?)", (
                sha, commit["commit"]["committer"]["date"], datetime.now(timezone.utc).isoformat(),
                f"{SOURCE}/tree/{sha}/data",
                "阴阳师灰机wiki贡献者，Free-swallow1/dsh-onmyoji-guide 整理。社区数据 CC BY-NC-SA 3.0；游戏素材及原文归网易。",
                packed({n: blobs.get("data/" + n + ".json") for n in FILES})))
            for c in characters:
                if not c["name"] or not c["skills"] or any(c["stats"].get(k) is None for k in CHARS):
                    raise ValueError(f"Incomplete character {c['id']}")
                date = c.get("date")
                if date:
                    date = datetime.strptime(date, "%Y-%m-%d").date().isoformat()
                conn.execute("INSERT INTO character_version VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    sha, c["id"], c["name"], c["rarity"], date or None, *(c["stats"][k] for k in CHARS),
                    packed(c["aliases"]), f"https://yys.huijiwiki.com/wiki/Data:Character/{c['id']}.json"))
                for n, s in enumerate(c["skills"], 1):
                    if not s["name"] or not s["desc"]:
                        raise ValueError(f"Missing skill data for {c['name']}")
                    conn.execute("INSERT INTO skill_version VALUES(?,?,?,?,?,?,?,?,?,?,?)", (
                        sha, c["id"], n, s["name"], s["type"], s["cost"], s["desc"], s["desc_before_awake"],
                        packed(s["upgrades"]), packed(s["buffs"]), packed(s["tips"])))
            for s in souls:
                if not s["desc"] or s["type"] not in ("御魂", "首领御魂"):
                    raise ValueError(f"Unknown or incomplete soul {s['name']}")
                conn.execute("INSERT INTO soul_version VALUES(?,?,?,?,?,?,?)", (
                    sha, s["id"], s["name"], s["type"], s["suit"], s["desc"], 2 if s["type"] == "首领御魂" else 4))
            owners = {"char": {c["name"] for c in characters}, "soul": {s["name"] for s in souls}}
            for i in icons:
                rgb = base64.b64decode(i["feat"], validate=True)
                if i["name"] not in owners[i["type"]] or len(rgb) != 16 * 16 * 3:
                    raise ValueError(f"Invalid icon {i['file']}")
                variant = re.fullmatch(r"S_\d+_(\d+)\.png", i["file"])
                conn.execute("INSERT INTO icon_version VALUES(?,?,?,?,?,?)", (
                    sha, i["file"], i["type"], i["name"], variant[1] if variant else None, rgb))
        if not activate:
            return sha
        active=conn.execute("SELECT rev.sha,rev.upstream_time FROM revision rev JOIN active a ON rev.sha=a.sha").fetchone()
        if ref=="main" and active and active[1]>commit["commit"]["committer"]["date"]:
            return active[0]
        conn.execute("INSERT INTO active VALUES(1,?) ON CONFLICT(singleton) DO UPDATE SET sha=excluded.sha", (sha,))
        refresh_decision_catalog(conn)
    return sha


def import_history(db=DEFAULT_DB, since=None, until=None):
    page = 1
    imported = []
    while True:
        query = {"path": "data", "per_page": 100, "page": page}
        query.update({k: v for k, v in (("since", since), ("until", until)) if v})
        commits = json.loads(get(f"https://api.github.com/repos/{REPO}/commits?" + urlencode(query)))
        for commit in commits:
            imported.append(update(db, commit["sha"], activate=False))
        if len(commits) < 100:
            break
        page += 1
    if imported:
        with closing(sqlite3.connect(db, timeout=60)) as cx, cx:
            cx.execute("BEGIN IMMEDIATE")
            if not cx.execute("SELECT 1 FROM active").fetchone():
                cx.execute("INSERT INTO active SELECT 1,sha FROM revision ORDER BY julianday(upstream_time) DESC,sha LIMIT 1")
                refresh_decision_catalog(cx)
    return imported


def import_client_log(db):
    """Index distributor build dates as a separate, coarse clue about the client UI."""
    url="https://m.3839.com/gamehistorylog/76473.htm"
    raw=get(url)
    if raw.startswith(b"\x1f\x8b"):
        raw=gzip.decompress(raw)
    entries=set(re.findall(r"<dt>\s*版本\s+([\d.]+)\s+(\d{4}-\d\d-\d\d)\s*</dt>",raw.decode("utf8")))
    if not entries:
        raise ValueError("Client version log format was not recognized")
    retrieved=datetime.now(timezone.utc).isoformat()
    db.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript(SCHEMA)
        sync_patches(conn)
        conn.executemany("INSERT OR REPLACE INTO client_build_history VALUES(?,?,?,?)",
                         ((date,build,url,retrieved) for build,date in entries))
    return len(entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--ref", default="main", help="main, or a full source commit to reproduce a run")
    parser.add_argument("--history", action="store_true", help="Import every dated data revision without changing the active catalog")
    parser.add_argument("--client-history", action="store_true", help="Refresh coarse CN client build dates from the public release log")
    parser.add_argument("--since")
    parser.add_argument("--until")
    args = parser.parse_args()
    if args.history or not args.client_history:
        print(import_history(args.db, args.since, args.until) if args.history else update(args.db, args.ref))
    if args.client_history:
        print(import_client_log(args.db), "client release entries")
    with sqlite3.connect(args.db) as cx:
        cx.executescript(SCHEMA)
        for name in ("shikigami", "skill", "soul", "icon"):
            print(name, cx.execute(f"SELECT count(*) FROM {name}").fetchone()[0])
