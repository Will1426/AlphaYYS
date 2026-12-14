"""Local paths, process locks and read-only dashboard statistics for the desktop app."""
from contextlib import closing, contextmanager, nullcontext
from functools import lru_cache
from hashlib import file_digest
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parent
PLAN = "TEAM-LOADOUTS.json"
CARDS = "INGAME-CALCULATOR.md"
REPORT = "REPORT.md"


def document(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            json.dump(value, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def save_recordings(root, folder):
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise ValueError("录屏目录不存在")
    update_local_settings(root, recording_directory=str(folder))


def update_local_settings(root, **changes):
    file = Path(root)/"private/local_settings.json"
    with exclusive(file.with_suffix(".lock")) as owned:
        if not owned:
            raise ValueError("另一个窗口正在保存设置，请重试")
        settings = document(file)
        if not isinstance(settings, dict):
            raise ValueError("本地设置格式有误")
        settings.update(changes)
        save_json(file, settings)


@contextmanager
def exclusive(path):
    """Nonblocking OS-owned lock. Process exit releases it, including after cancellation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            take = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            take = lambda: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(stream, fcntl.LOCK_UN)
        try:
            take()
        except (BlockingIOError, PermissionError):
            yield False
            return
        try:
            yield True
        finally:
            release()


def readonly(path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True, timeout=2))


@contextmanager
def publication_view(root, timeout=30):
    path=Path(root)/"private/strategy-publication.lock"
    deadline=monotonic()+timeout
    while True:
        with exclusive(path) as owned:
            if owned:
                yield
                return
        if monotonic()>=deadline:
            raise TimeoutError("本地结果正在发布，请稍后刷新")
        sleep(.05)


@lru_cache(maxsize=4)
def legacy_flex(file, signature, main, snapshot):
    proof=document(file)
    if proof.get("snapshot")!=snapshot:
        return None
    best={}
    for row in proof.get("simulation",()):
        if row.get("policy")!=proof.get("selected_policy"):continue
        new=set(row["heroes"])-set(main)
        if len(new)!=1:continue
        for opp,stats in row["by_opponent"].items():
            if "expected_score" in stats:
                record=(stats["expected_score"],next(iter(new)))
                if opp not in best or record>best[opp]:best[opp]=record
    return len({hero for _,hero in best.values()})


def snapshot_rows(path):
    if not Path(path).is_file():
        return []
    with readonly(path) as db:
        return db.execute("SELECT account_key,selected_data_sha256,captured_at FROM inventory_snapshot "
                          "ORDER BY captured_at DESC,account_key").fetchall()


class RecordingCounts:
    """Hash content in the background. A rename or copy must not become a new video."""
    def __init__(self):
        self.digests = {}

    def count(self, folder, ingested):
        fresh = set()
        cache = {}
        if folder and Path(folder).is_dir():
            for p in Path(folder).rglob("*"):
                if p.suffix.lower() != ".mp4" or not p.is_file():
                    continue
                try:
                    stat = p.stat()
                    key = (str(p),stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
                    digest = self.digests.get(key)
                    if digest is None:
                        with p.open("rb") as src:
                            digest = file_digest(src,"sha256").hexdigest()
                    cache[key] = digest
                    if digest not in ingested:
                        fresh.add(digest)
                except (FileNotFoundError, PermissionError):
                    continue
        self.digests = cache
        return len(fresh)


def dashboard(root=ROOT, counter=None):
    root = Path(root)
    # Read this generation of the inventory, plan and advice together. Directory hashing
    # may be expensive and must never block activation of a newly trained policy.
    with publication_view(root) if (root/"private").is_dir() else nullcontext():
        data, known = _dashboard_stats(root)
    data["pending"] = (counter or RecordingCounts()).count(data["recordings"],known)
    data["ingested"] = len(known)
    return data


def _dashboard_stats(root):
    folder = document(root/"private/local_settings.json").get("recording_directory")
    memory = root/"private/match_memory.sqlite"
    inventory = root/"private/inventory.sqlite"
    plan = document(root/"results/soul-optimizer"/PLAN)
    strategy = document(root/"results/strategy-learning/LATEST.json")
    data = dict(recordings=folder, pending=0, ingested=0, games=0, personal=0, bans=0,
                actions=0, captured=None, usable=0, main=0, flex=None, kits=0, lineup=[],
                strategy=strategy, has_plan=False, commander=None, fastest=None, candidates=[])
    rows = snapshot_rows(inventory)
    if rows:
        account, stamp, data["captured"] = next((r for r in rows if r[:2]==(plan.get("account"),plan.get("snapshot"))),rows[0])
        with readonly(inventory) as db:
            has_flag = any(r[1]=="garbage" for r in db.execute("PRAGMA table_info(soul)"))
            query = "SELECT count(*) FROM soul WHERE account_key=? AND stars=6 AND level=15"
            data["usable"] = db.execute(query+(" AND coalesce(garbage,0)!=1" if has_flag else ""),(account,)).fetchone()[0]
            data["kits"]=db.execute("SELECT count(*) FROM (SELECT hero_key FROM equipment WHERE account_key=? "
                                    "GROUP BY hero_key HAVING count(DISTINCT slot)=6)",(account,)).fetchone()[0]
        if (account,stamp)==(plan.get("account"),plan.get("snapshot")):
            names = {r["hero"]:r["species"] for r in plan.get("outfits",())}
            data.update(main=len(plan["main"]),flex=len(plan["flex"]) if "flex" in plan else None,kits=len(names),
                        lineup=[names[k] for k in plan["main"]],commander=plan.get("commander"),has_plan=True)
            prepared=[(r.get("panel",{}).get("speed",0),r["species"]) for r in plan["outfits"] if isinstance(r.get("panel"),dict)]
            data["fastest"]=max(prepared,default=None)
            if "wear_numbers" in plan:
                data["wear_order"]=[(names[k],plan["wear_numbers"].get(k)) for k in plan["main"]]
            data["candidates"]=plan.get("candidate_species",sorted(set(names.values())))
            file=root/"results/soul-optimizer/INGAME-PROOFS.json"
            if data["flex"] is None and file.is_file():
                data["flex"]=legacy_flex(file,file.stat().st_mtime_ns,tuple(plan["main"]),stamp)
        if strategy.get("snapshot") and strategy["snapshot"]!=stamp:
            data["strategy"]={}
    known = set()
    if memory.is_file():
        with readonly(memory) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "ingested_videos" in tables:
                known = {r[0] for r in db.execute("SELECT sha256 FROM ingested_videos")}
            if "matches" in tables:
                data["games"],data["personal"],data["bans"],data["actions"]=db.execute("""
                    SELECT count(*),coalesce(sum(personal!=0),0),
                    coalesce(sum(coalesce(json_extract(observation,'$.bans.ally'),'')!='' OR
                                 coalesce(json_extract(observation,'$.bans.enemy'),'')!=''),0),
                    coalesce(sum(json_array_length(observation,'$.actions')),0) FROM matches""").fetchone()
    return data, known
