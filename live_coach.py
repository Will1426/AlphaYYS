"""Independent read-only draft and battle coach for a MuMu window or a local recording."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from threading import Event, Lock, Thread
from time import monotonic

from coach_session import Session
from draft_advisor import Advisor, BASE, MODES
from live_capture import dpi_mode
from live_vision import stream
from match_actions import shown_command


def telemetry(view):
    result=view["result"]
    choice=next(iter(result.get("choices",())),{})
    return dict(scene=view["stage"],second=view["timestamp"],turn=view["turn"],side=view["side"],phase=view["phase"],
                actor=view["actor"],actor_slot=view["actor_slot"],draft=asdict(view["draft"]),
                suggestions=[(c["species"],round(c["score"],3) if c["score"] is not None else None) for c in view["cards"]],
                skill=choice.get("skill"),button=choice.get("path"),target=view["mark"].get("target"),
                name=view["mark"].get("name"),area=view["mark"].get("area"),warning=view["mark"].get("warning"),
                latency_ms=view["latency_ms"],requests=view["requests"],replies=view["replies"],
                error=view["error"],ocr_backend=view.get("ocr_backend"),status=view.get("status"),
                waiting_for=None if choice or view.get("calculating") else
                ("鬼火" if view.get("waiting_orbs") else view.get("input_hint")))


class CoachFeed:
    """Serialize a manual reset with delivery to both consumers, never with image processing."""
    def __init__(self, session, archive):
        self.session=session
        self.archive=archive
        self.lock=Lock()
        self.epoch=0

    def generation(self):
        with self.lock:
            return self.epoch

    def reset(self):
        with self.lock:
            self.epoch+=1
            self.session.clear_match()
            if self.archive is not None:
                self.archive.discard()

    def receive(self,row):
        with self.lock:
            if row.get("reset_generation",0)!=self.epoch:
                return
            self.session.ingest(row)
            if self.archive is not None:
                view=self.session.view()
                command=shown_command(view)
                self.archive.observe(dict(row, recommendation=command) if command else row,view["draft"])


def run(args):
    from strategy_local import ROOT, publication_view
    if (ROOT/"private").is_dir():
        with publication_view(ROOT):
            advisor=Advisor(base=args.base)
    else:
        advisor=Advisor(base=args.base)
    from draft_species import draft_names
    advisor.catalog_names=draft_names()
    if advisor.catalog.is_file():
        from contextlib import closing
        import sqlite3
        with closing(sqlite3.connect(advisor.catalog.resolve().as_uri()+"?mode=ro",uri=True)) as db:
            advisor.catalog_names=draft_names(v[0] for v in db.execute("SELECT name FROM decision_unit WHERE role='shikigami'"))
    layouts=json.loads(args.skill_layout.read_text("utf-8-sig")) if args.skill_layout else {}
    session=Session(advisor,mode=args.mode,layouts=layouts,fast=args.fast)
    archive=None
    if not args.simulate_video:
        from collections import Counter
        from live_match_memory import LiveMatchArchive
        counts=Counter(w.species for w in advisor.pool)
        references={} if advisor.fallback else {w.species:w.panel.speed for w in advisor.pool if counts[w.species]==1}
        archive=LiveMatchArchive(advisor.memory,name_of=advisor.name,references=references)
    args.coach_loadouts = {}
    for item in advisor.pool:
        if item.soul:
            args.coach_loadouts.setdefault(item.species,set()).add(item.soul)
    def corrections(mid):
        with session.condition:
            if not session.match or session.match[1]!=mid:
                return {}, None
            from match_tracker import PICK_SEAT
            picks = {i:value for (side,i),value in session.manual.items() if side=="ally" and i in PICK_SEAT}
            gear = {f"ally-{PICK_SEAT[i]}":{advisor.by_key[token].soul} for i,token in picks.items()
                    if token in advisor.by_key}
            return {i:advisor.name(token) if token else None for i,token in picks.items()}, session.manual.get(("ally",6)), gear
    args.coach_corrections = corrections
    feed=CoachFeed(session,archive)
    stop=Event()
    ended=Event()
    errors=[]
    def capture():
        try:
            stream(args,feed.receive,stop,reset_generation=feed.generation)
        except Exception as exc:
            errors.append(str(exc))
            if isinstance(exc, (ImportError, FileNotFoundError)):
                message="识屏组件缺失，请完整解压后再自检（C11）"
            elif isinstance(exc, PermissionError):
                message="识屏权限不足，请检查窗口和目录权限（C12）"
            elif isinstance(exc, OSError):
                message="系统采集组件异常，请还原游戏并重启参谋（C13）"
            else:
                message="识屏线程已停止，请关闭参谋后重新自检（C10）"
            session.ingest({"error":True,"status":message})
        finally:
            ended.set()
    worker=Thread(target=capture,name="coach-pixel-reader",daemon=True)
    last=None
    first_paint={}
    def publish(v):
        nonlocal last
        record=telemetry(v)
        if record["skill"] and v.get("observed_at"):
            identity=(v["match"],v["turn"],v["actor_slot"])
            if identity not in first_paint:
                now=monotonic()
                first_paint[identity]=(round((now-v["observed_at"])*1000),round((now-v["friendly_at"])*1000))
            record["first_display_ms"],record["from_friendly_ms"]=first_paint[identity]
        signature=tuple(str(record[k]) for k in record if k!="second")
        if signature!=last:
            print(json.dumps(record,ensure_ascii=False),flush=True)
            last=signature
    try:
        if args.headless:
            worker.start()
            while not ended.wait(.04):
                publish(session.view())
            publish(session.view())
        else:
            import tkinter as tk
            from coach_ui import Sidebar
            root=tk.Tk()
            root.withdraw()
            widget=Sidebar(root,session,args,archive=archive,reset_match=feed.reset)
            root.update_idletasks()
            # Position before the first map if a game window is already present.
            widget.dock()
            root.deiconify()
            def tick():
                v=session.view()
                widget.render(v)
                if args.trace:
                    root.update_idletasks()
                    publish(v)
                if ended.is_set() and (args.duration or args.simulate_video):
                    root.after(180,root.destroy)
                else:
                    root.after(40,tick)
            root.protocol("WM_DELETE_WINDOW",root.destroy)
            worker.start()
            tick()
            root.mainloop()
    finally:
        stop.set()
        session.close()
        worker.join(timeout=2.)
        if archive is not None:archive.close()
    return int(bool(errors))


def main(argv=None):
    parser=argparse.ArgumentParser(description="阴阳师翻牌与出手参谋")
    parser.add_argument("--simulate-video",type=Path,metavar="MP4")
    parser.add_argument("--start",type=float,default=0,help="录像起点秒数")
    parser.add_argument("--duration",type=float,help="测试或回放时长（秒）")
    parser.add_argument("--hz",type=int,choices=range(2,6),default=4)
    parser.add_argument("--title",help="MuMu 主窗口标题")
    parser.add_argument("--hwnd",type=lambda x:int(x,0))
    parser.add_argument("--mode",choices=MODES,default="auto")
    parser.add_argument("--base",nargs=3,default=BASE,metavar=("第一手","第二手","第三手"))
    parser.add_argument("--skill-layout",type=Path,help='本地已确认按键布局 JSON，例如 {"角色":{"技能名":"2-1"}}')
    parser.add_argument("--fast",action="store_true",help="快速翻牌，战斗使用低配预算（32局、8手）")
    parser.add_argument("--ocr-device",choices=("auto","cpu"),default="auto",help="文字识别设备，自动模式优先用已安装的 DirectML")
    parser.add_argument("--no-dock",action="store_true")
    parser.add_argument("--headless",action="store_true",help="以 JSON 行记录同一看板")
    parser.add_argument("--trace",action="store_true",help="在每次窗口刷新后记录状态变化")
    args=parser.parse_args(argv)
    args.coach=True
    args.viewport=None
    if args.start<0 or args.duration is not None and args.duration<=0:
        parser.error("起点须为非负数、时长须为正数")
    if sys.platform=="win32":
        dpi_mode()
    try:
        if not args.headless and not args.simulate_video:
            from strategy_local import ROOT, exclusive
            from strategy_tasks import focus_coach
            with exclusive(ROOT/"private/strategy-coach.lock") as owned:
                if not owned:
                    focus_coach()
                    return 0
                return run(args)
        return run(args)
    except (ValueError,OSError,ImportError) as exc:
        print("参谋启动失败："+str(exc),file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0


if __name__=="__main__":
    raise SystemExit(main())
