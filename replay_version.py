"""Resolve public source time, patch windows and an isolated date-filtered SQLite view."""
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

from decision_catalog import DEFAULT_DB, PATCH_PATH, refresh

CN = timezone(timedelta(hours=8))
PATCH_FILE = Path(__file__).with_name("data") / "version-patches.json"
HISTORICAL_NAMES = PATCH_FILE.with_name("historical-skill-names.json")


def as_time(value):
    if isinstance(value, (int, float)):
        if value <= 0:
            raise ValueError("Expected a positive UNIX timestamp")
        return datetime.fromtimestamp(value, timezone.utc)
    stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return (stamp if stamp.tzinfo else stamp.replace(tzinfo=CN)).astimezone(timezone.utc)


def sync_patches(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS client_build_history (
        published_day TEXT NOT NULL,build TEXT NOT NULL,source TEXT NOT NULL,retrieved_utc TEXT NOT NULL,
        PRIMARY KEY(published_day,build,source))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS version_patches (
        id TEXT PRIMARY KEY, server TEXT NOT NULL, announced TEXT, deployed TEXT NOT NULL,
        verified_until TEXT NOT NULL, transition_days INTEGER NOT NULL CHECK(transition_days>=0),
        change_summary TEXT NOT NULL, source TEXT NOT NULL)""")
    conn.execute("CREATE TABLE IF NOT EXISTS managed_patch_ids(id TEXT PRIMARY KEY)")
    if not PATCH_FILE.is_file():
        return
    rows=json.loads(PATCH_FILE.read_text("utf-8"))
    ids={r["id"] for r in rows}
    if len(ids)!=len(rows):
        raise ValueError("Duplicate version patch ID")
    for (previous,) in conn.execute("SELECT id FROM managed_patch_ids").fetchall():
        if previous not in ids:
            conn.execute("DELETE FROM version_patches WHERE id=?",(previous,))
            conn.execute("DELETE FROM managed_patch_ids WHERE id=?",(previous,))
    for row in rows:
        if as_time(row["verified_until"]) <= as_time(row["deployed"]):
            raise ValueError("Invalid patch interval: " + row["id"])
        conn.execute("""INSERT OR REPLACE INTO version_patches VALUES
            (:id,:server,:announced,:deployed,:verified_until,:transition_days,:change_summary,:source)""", row)
        conn.execute("INSERT OR IGNORE INTO managed_patch_ids VALUES(?)",(row["id"],))


def video_dates(video, recorded_at=None, pubdate=None, *, personal_mtime=False):
    sidecar = video.with_suffix(".json")
    data = json.loads(sidecar.read_text("utf-8")) if sidecar.is_file() else {}
    original = data.get("pubdate")
    if pubdate is not None and original is not None and as_time(pubdate) != as_time(original):
        raise ValueError("Explicit pubdate conflicts with original sidecar publication time")
    published = pubdate if pubdate is not None else original
    recorded = recorded_at or data.get("recorded_at")
    inferred = personal_mtime and not sidecar.is_file() and recorded is None and published is None and video.is_file() and video.suffix.lower()==".mp4"
    if inferred:
        recorded = datetime.fromtimestamp(video.stat().st_mtime,timezone.utc).isoformat()
    if recorded and published and as_time(recorded) > as_time(published):
        raise ValueError("Recording time follows publication time")
    effective = recorded or published
    return {"recorded_at": recorded, "pubdate": published, "source_bvid": data.get("bvid") or data.get("source_bvid"),
            "effective_utc": as_time(effective).isoformat() if effective else None,
            "date_basis": "file_mtime" if inferred else "recorded_at" if recorded else "publication_upper_bound" if published else "unknown"}


def bind(conn, dates):
    result = {**dates, "catalog_sha": None, "catalog_upstream_time": None, "version_interval": None,
              "client_build_reference":None,
              "patch_transition": None, "transition_patches": [], "catalog_status": "missing_video_date",
              "visual_review_only": True}
    from replay_balance import history
    try:
        ledger, ledger_digest = history()
    except FileNotFoundError:
        # A missing historical ledger cannot certify any video version.
        return result
    result.update(balance_reference_sha=ledger["reference_sha"], balance_reference_day=ledger["reference_day"],
                  balance_history_sha256=ledger_digest)
    if not dates["effective_utc"]:
        return result
    instant = as_time(dates["effective_utc"])
    day = instant.astimezone(CN).date()
    build_rows=conn.execute("""SELECT published_day,build,source,retrieved_utc FROM client_build_history
        WHERE published_day=(SELECT max(published_day) FROM client_build_history WHERE published_day<=?)""",
        (day.isoformat(),)).fetchall()
    if build_rows and len({r[1] for r in build_rows})==1:
        published,build,source,retrieved=build_rows[0]
        following=conn.execute("SELECT min(published_day) FROM client_build_history WHERE published_day>?",(published,)).fetchone()[0]
        if following or instant <= as_time(retrieved):
            result["client_build_reference"]={"build":build,"listed_from":published,"next_listing":following,"source":source}
    revision = conn.execute("""SELECT sha,upstream_time FROM revision WHERE julianday(upstream_time)<=julianday(?)
                               ORDER BY julianday(upstream_time) DESC, sha LIMIT 1""", (instant.isoformat(),)).fetchone()
    if revision:
        result.update(catalog_sha=revision[0], catalog_upstream_time=revision[1], catalog_status="bound")
    else:
        result["catalog_status"] = "no_snapshot_on_or_before_video"
    intervals=[]
    for patch in conn.execute("SELECT * FROM version_patches WHERE server='CN' ORDER BY deployed"):
        name, _, announcement, deployment, end, margin, _, _ = patch
        starts, ends = as_time(deployment), as_time(end)
        if starts <= instant < ends:
            intervals.append({"id": name, "from": deployment, "until_exclusive": end})
        lo = as_time(announcement or deployment).astimezone(CN).date() - timedelta(days=margin)
        hi = starts.astimezone(CN).date() + timedelta(days=margin)
        if lo <= day <= hi:
            result["transition_patches"].append(name)
    if len(intervals)==1:
        result["version_interval"]=intervals[0]
    if len(intervals)>1:
        result["conflicting_patch_intervals"]=intervals
    # Calendar notices alone have no match-level transition semantics. A known
    # participating unit or loadout is required before assigning true or false.
    result["transition_scope"] = "pending_match_subjects"
    # Dates bind numeric rules, not the right to read the visible HUD.
    # Keep the original unknown interval and balance review gates intact.
    result["visual_review_only"] = (not result["version_interval"] or day.isoformat()>ledger["review_through"])
    return result


@contextmanager
def replay_database(video, recorded_at=None, pubdate=None, source=DEFAULT_DB, *, personal_mtime=False):
    """Materialize read-isolated tables shared by draft, titles, actor, seat and action readers."""
    dates = video_dates(Path(video), recorded_at, pubdate, personal_mtime=personal_mtime)
    with tempfile.TemporaryDirectory(prefix="onmyoji-revision-") as directory:
        path = Path(directory) / "replay.sqlite"
        with closing(sqlite3.connect(Path(source).resolve().as_uri()+"?mode=ro", uri=True)) as origin, closing(sqlite3.connect(path)) as cx, cx:
            origin.backup(cx)
            sync_patches(cx)
            binding = bind(cx, dates)
            key = binding["catalog_sha"]
            if not key and cx.execute("SELECT 1 FROM revision WHERE sha=?", (binding["balance_reference_sha"],)).fetchone():
                key = binding["balance_reference_sha"]
            if not key:
                key = cx.execute("SELECT sha FROM active").fetchone()[0]
            binding["visual_catalog_sha"] = key
            binding["skill_data_provenance"] = "dated_snapshot" if binding["catalog_sha"] else "diagnostic_fallback"
            cx.execute("UPDATE active SET sha=? WHERE singleton=1", (key,))
            day = as_time(dates["effective_utc"]).astimezone(CN).date().isoformat() if dates["effective_utc"] else None
            patch_bytes = PATCH_PATH.read_bytes()
            patch = json.loads(patch_bytes)
            binding["decision_patch_as_of"] = patch["as_of"]
            binding["decision_patch_sha256"] = hashlib.sha256(patch_bytes).hexdigest()
            applied_path = PATCH_PATH
            if binding["catalog_sha"]:
                # Source citations alone do not prove that an undated override was true in an earlier version.
                # Reviewed scopes already include a digest of the exact upstream effect and can be applied safely.
                for field in ("units","skills"):
                    patch[field] = [row for row in patch[field] if row.get("effective_from",patch["as_of"])<=day
                                    and (not row.get("effective_until") or day<row["effective_until"])]
                name_source=HISTORICAL_NAMES.read_bytes()
                binding["historical_names_sha256"]=hashlib.sha256(name_source).hexdigest()
                units={row["name"] for row in patch["units"]}
                known={(row["owner"],row["name"]) for row in patch["skills"]}
                for archive in json.loads(name_source):
                    if archive["documented_on"]>day:
                        continue
                    for owner,names in archive["owners"].items():
                        if owner not in units:
                            patch["units"].append({"name":owner,"role":archive["role"],"rarity":None,"source":archive["source"]})
                            units.add(owner)
                        for name in names:
                            if (owner,name) not in known:
                                patch["skills"].append({"owner":owner,"name":name,"kind":"技能","scope":"unknown",
                                    "availability":"loadout","source":archive["source"],"scope_evidence":"historical_name_only"})
                                known.add((owner,name))
                if patch != json.loads(patch_bytes):
                    applied_path = path.with_suffix(".json")
                    applied_path.write_text(json.dumps(patch,ensure_ascii=False),encoding="utf-8")
            refresh(cx,applied_path)
            binding["applied_patch_sha256"] = hashlib.sha256(applied_path.read_bytes()).hexdigest()
            if day:
                excluded = {row[0] for row in cx.execute("SELECT name FROM decision_unit WHERE release_date>?", (day,))}
                for name in excluded:
                    cx.execute("DELETE FROM decision_skill WHERE owner=?", (name,))
                    cx.execute("DELETE FROM decision_stat_component WHERE owner=?", (name,))
                    cx.execute("DELETE FROM decision_unit_patch WHERE name=?", (name,))
                    cx.execute("DELETE FROM icon_version WHERE rev=? AND owner=? AND kind='char'", (key, name))
                cx.execute("""DELETE FROM skill_version WHERE rev=? AND character_id IN
                    (SELECT id FROM character_version WHERE rev=? AND release_date>?)""", (key,key,day))
                cx.execute("DELETE FROM character_version WHERE rev=? AND release_date>?", (key,day))
                binding["unreleased_units_excluded"] = len(excluded)
                binding["units_without_release_date"] = cx.execute(
                    "SELECT COUNT(*) FROM decision_unit WHERE release_date IS NULL").fetchone()[0]
            if day:
                from replay_balance import history
                choices = [row for row in history()[0].get("manual_choices",())
                           if row["from"]<=day<=row["until"]]
                for row in choices:
                    cx.execute("UPDATE decision_skill SET scope=?, scope_evidence=? WHERE owner=? AND name=?",
                               (row["scope"],"dated_manual_choice",row["actor"],row["skill"]))
                binding["manual_choice_sources"] = {row["actor"]+"/"+row["skill"]:row for row in choices}
            cx.execute("CREATE TABLE replay_projection(version_json TEXT NOT NULL)")
            cx.execute("INSERT INTO replay_projection VALUES(?)",(json.dumps(binding),))
        yield path, binding


def add_date_args(parser):
    parser.add_argument("--recorded-at", help="Verified local recording date or ISO timestamp (naive dates use China Standard Time)")
    parser.add_argument("--pubdate", type=int, help="Bilibili UNIX publication time, if the original sidecar is unavailable")

