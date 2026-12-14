"""Run both desktop learning modes against the same private account and publish complete results."""
from contextlib import closing
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time

from strategy_local import CARDS, PLAN, REPORT, ROOT, document, exclusive, publication_view, readonly, save_json, snapshot_rows

GEAR_FOLDER = Path("results/soul-optimizer")
DRAFT_BOOK = Path("results/draft-advisor/benchmarks.json")
WEIGHTS = Path("private/learned_policy.json")
LAST = Path("results/strategy-learning/LATEST.json")
INVENTORY = Path("private/inventory.sqlite")
OUTPUTS = (DRAFT_BOOK, GEAR_FOLDER/CARDS, GEAR_FOLDER/REPORT, GEAR_FOLDER/"INGAME-PROOFS.json",
           GEAR_FOLDER/"DEEP-REPORT.md", GEAR_FOLDER/"DEEP-PROOFS.json", INVENTORY, GEAR_FOLDER/PLAN, WEIGHTS, LAST)
JOURNAL = Path("private/strategy-publication.json")


def job_folder(root):
    parent = Path(root)/"private/strategy-jobs"
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="task-", dir=parent))


def valid_job(root, job):
    job = Path(job).resolve()
    if job.parent != (Path(root)/"private/strategy-jobs").resolve() or not job.name.startswith("task-"):
        raise ValueError("无效的本地任务目录")
    return job


def clear_job(root, job):
    job = valid_job(root, job)
    if document(Path(root)/JOURNAL).get("job") != job.name and job.is_dir():
        shutil.rmtree(job)


def copy_database(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with readonly(source) as src, closing(sqlite3.connect(target, timeout=30)) as dst:
        src.backup(dst, pages=256, sleep=.05)


def replace_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
        path = Path(tmp.name)
        try:
            with source.open("rb") as src:
                shutil.copyfileobj(src,tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            path.unlink(missing_ok=True)
            raise
    try:
        for attempt in range(16):
            try:
                os.replace(path,target)
                return
            except PermissionError:
                if attempt == 15:
                    raise
                time.sleep(.05)
    finally:
        path.unlink(missing_ok=True)


def complete_publication(root):
    """Idempotent roll-forward after interruption. Only known relative destinations can be written."""
    record = document(root/JOURNAL)
    if not record:
        return
    work = valid_job(root, root/"private/strategy-jobs"/record["job"])
    outputs = tuple(Path(p) for p in record["outputs"])
    if (not outputs or len(set(outputs))!=len(outputs) or any(p not in OUTPUTS for p in outputs)
            or not all((work/p).is_file() for p in outputs)):
        raise ValueError("本地发布暂存不完整，请保留任务目录")
    with publication_view(root):
        for dest in outputs:
            if dest==INVENTORY:
                # The SQLite backup commits one snapshot. Existing readers keep consistent transactions.
                copy_database(work/dest, root/dest)
            else:
                replace_file(work/dest,root/dest)
        (root/JOURNAL).unlink()


def recover(root):
    root=Path(root)
    if not (root/JOURNAL).is_file():
        return
    with exclusive(root/"private/strategy-learning.lock") as owned:
        if owned and (root/JOURNAL).is_file():
            work=valid_job(root, root/"private/strategy-jobs"/document(root/JOURNAL)["job"])
            complete_publication(root)
            clear_job(root,work)


def run_workflow(mode, *, root=ROOT, snapshot=None, recordings=None, workers=4, work=None,
                 optimization=None, training=None, log=None):
    from functools import partial
    from fast_reallocate import refresh_gear
    from loadout_settings import validate, OVERRIDES
    from draft_core_cache import warm_core
    from draft_benchmarks import digest, engine_revision
    from policy_weights import load_weights
    from draft_advisor import Advisor
    from draft_policy_cache import warm_policy_cache
    from import_inventory import import_file
    from inventory_plans import recommended_pool
    from match_learner import MatchMemory
    from policy_learner import train_strategy
    from recording_ingest import scan_recordings, scanner_lock
    from stripped_optimizer import run as allocate_team
    started=time.perf_counter()
    root=Path(root).resolve()
    if mode not in ("fast","quick","full") or (snapshot and mode!="full") or workers<1:
        raise ValueError("任务参数无效")
    log=log or (lambda message: print(message,flush=True))
    work=valid_job(root,work) if work else job_folder(root)
    try:
        with exclusive(root/"private/strategy-learning.lock") as owned, scanner_lock(MatchMemory(root/WEIGHTS)) as policy_owned:
            if not owned or not policy_owned:
                raise RuntimeError("已有学习任务正在运行")
            complete_publication(root)
            inventory=root/INVENTORY
            catalog=root/"data/onmyoji.sqlite"
            opponents=root/"data/meta_opponents.json"
            memory=root/"private/match_memory.sqlite"
            if not (catalog.is_file() and opponents.is_file()):
                raise ValueError("本机缺少公开式神目录或教学对手配置，请先完成项目数据初始化")
            initial=snapshot_rows(inventory)
            imported=None
            if snapshot:
                log("校验导入的平安纸快照")
                staged=work/INVENTORY
                if inventory.is_file():
                    copy_database(inventory,staged)
                imported=import_file(snapshot,staged,catalog,include_account=True)
                inventory=staged
            rows=snapshot_rows(inventory)
            if not rows:
                raise ValueError("尚无库存，请在全量重配中选择御魂快照 JSON")
            prior=document(root/GEAR_FOLDER/PLAN)
            if imported is not None:
                account,stamp,_=next(r for r in rows if r[0]==imported["account_key"])
            else:
                account,stamp,_=next((r for r in rows if r[:2]==(prior.get("account"),prior.get("snapshot"))),rows[0])
            folder=recordings or document(root/"private/local_settings.json").get("recording_directory")
            ingestion=None
            if folder and mode!="fast":
                log("扫描录屏目录，逐份识别和归档新增视频")
                ingestion=scan_recordings(folder,memory=memory,annotations=root/"private/human_annotations.sqlite",progress=log)
                if ingestion["busy"]:
                    raise RuntimeError("录屏目录正在被另一个学习进程读取")
                log(f"新增录像 {ingestion['added_videos']} 份，新增 {ingestion['matches_found']} 局，待写完 {ingestion['pending']} 份")
                for error in ingestion["errors"]:
                    log(f"录像 {error['file']} 将在下次重试 · {error['error']}")
            elif mode=="quick":
                raise ValueError("请先选择录屏目录")
            settings=validate(document(root/OVERRIDES),catalog)
            checkpoint=root/"private/strategy-checkpoints"/digest([account,stamp,engine_revision(),settings])
            plan_path=root/GEAR_FOLDER/PLAN
            if mode=="fast":
                log("极速刷新 · 读取上轮入选名单和召回索引")
                refresh_gear(inventory,catalog,root/GEAR_FOLDER,work/GEAR_FOLDER,account=account,
                             stamp=stamp,settings=settings,log=log)
                plan_path=work/GEAR_FOLDER/PLAN
            elif mode=="full":
                log("按当前穿戴核对基线，融合实战对手并续算尚未完成的对位")
                allocate_team(inventory,catalog,opponents,work/GEAR_FOLDER,account=account,
                              memory=memory,workers=workers,baseline_folder=root/GEAR_FOLDER,
                              checkpoint=checkpoint,overrides=settings,**(optimization or {}))
                plan_path=work/GEAR_FOLDER/PLAN
            pool=recommended_pool(inventory,catalog,account,plan_path)
            if not pool:
                from match_loadouts import inventory_lineup_pool
                if mode in ("full","fast"):
                    raise ValueError("重配结果与当前库存不匹配")
                with readonly(inventory) as db:
                    dressed={r[0] for r in db.execute("SELECT hero_key FROM equipment WHERE account_key=? "
                               "GROUP BY hero_key HAVING count(DISTINCT slot)=6",(account,))}
                pool=tuple(h for h in inventory_lineup_pool(inventory,account=account,physical=True,catalog=catalog,
                                                            registered_only=True)
                           if h.key in dressed)
                if len(pool)<5:
                    raise ValueError("当前快照不足五套现装，请先执行全量重配")
            for dest in (DRAFT_BOOK,WEIGHTS):
                if (root/dest).is_file() and not (work/dest).is_file() and (dest!=WEIGHTS or mode!="fast"):
                    (work/dest).parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(root/dest,work/dest)
            book=checkpoint/"benchmarks.json" if mode=="full" else work/DRAFT_BOOK
            if mode=="full" and not book.is_file() and (work/DRAFT_BOOK).is_file():
                book.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(work/DRAFT_BOOK,book)
            advisor=Advisor(pool,private=inventory,catalog=catalog,opponents=opponents,memory=memory,table=book)
            plan=document(plan_path)
            if plan.get("recall",{}).get("loadouts")==digest(plan.get("outfits",[])):
                advisor.custom_pool=False
                advisor.recall_index=plan["recall"]
                advisor.recall_revision=digest(plan["recall"])
                advisor.plan_commander=plan.get("commander")
            history=document(root/LAST)
            if mode=="fast":
                log("按新面板轻量复测首发、常驻 Ban 和供火替补")
                summary=warm_core(advisor,load_weights(root/WEIGHTS),previous=history,progress=log)
                result={**{k:v for k,v in history.items() if k not in ("core_substitutions","ban_top3")},
                        **summary,"kits":len(pool)}
                report=work/GEAR_FOLDER/REPORT
                with report.open("a",encoding="utf8") as out:
                    print("\n## 本轮开局轻量复测\n",file=out)
                    print(f"常驻 Ban 候选 {len(summary['ban_candidates'])} 人，每个候选 {summary['samples']} 局，最多 80 手。",file=out)
                    for card in summary["ban_top3"]:
                        print(f"- Ban {card['species']} · {card['score']:.1%}",file=out)
                    for n,r in summary["core_substitutions"].items():
                        print(f"- {n} 被 Ban 时选 {r['replacement']}〔{r['soul']}〕 · {r['win_rate']:.1%}",file=out)
            else:
                log("开始固定配装的技能策略训练及翻牌复测")
                training_options=dict(training or {})
                default_cache=(partial(warm_policy_cache,progress=log) if mode=="full"
                               else partial(warm_core,previous=history,frequent=True,progress=log))
                training_options.setdefault("cache_refresh",default_cache)
                result=train_strategy(memory=memory,policy_path=work/WEIGHTS,advisor=advisor,workers=workers,
                                      progress=log,refresh_current=True,**training_options)
                if mode=="full" and book.is_file():
                    (work/DRAFT_BOOK).parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(book,work/DRAFT_BOOK)
            if ingestion is not None:
                ingestion=dict(ingestion)
                ingestion["error_count"]=len(ingestion.pop("errors"))
            if mode=="fast":
                result["fast_seconds_before_publish"]=time.perf_counter()-started
            else:
                result["ingestion"]=ingestion
            result.update(mode=mode,snapshot=stamp)
            save_json(work/LAST,result)
            outputs=[p for p in OUTPUTS if (work/p).is_file()]
            if imported is not None and imported["result"]=="unchanged":
                outputs.remove(INVENTORY)
            if snapshot_rows(root/INVENTORY)!=initial:
                raise RuntimeError("计算期间库存已更新，请基于最新快照重新计算")
            with exclusive(work/"publish.lock") as allowed:
                if not allowed or (work/"stop").exists():
                    raise InterruptedError("任务已停止")
                log("正在发布完整配装、翻牌缓存与生效策略")
                save_json(root/JOURNAL,dict(job=work.name,outputs=[p.as_posix() for p in outputs]))
                complete_publication(root)
            log("任务完成")
            return result
    finally:
        clear_job(root,work)


def full_optimize(**kwargs):
    """Optional import, full allocation, matchup evaluation, strategy training and Ban/Pick cache."""
    return run_workflow("full",**kwargs)
