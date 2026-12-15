"""A passive MuMu window / real-time video dashboard. Run with --help for diagnostics."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from queue import Empty, Full, Queue
import sys
from threading import Event, Thread
import time

from live_capture import Desktop, FrameHealth, WindowSource, dpi_mode

PHASES={"pre_turn":"回合前","waiting":"等待出招","cast_animation":"出招与动画","post_turn":"回合后",
        "system":"系统回合","waiting_rail":"等待行动条","exit_dialog":"退出战斗"}
SIDES={"ally":"我方","enemy":"敌方"}
SCENES={"battle":"战斗","draft":"翻牌","other":"战斗外","gear":"御魂界面","detail":"详情"}


class Video:
    def __init__(self,path,start):
        import cv2 as cv
        self.cv=cv
        self.cap=cv.VideoCapture(str(path))
        self.fps=self.cap.get(cv.CAP_PROP_FPS)
        if not self.cap.isOpened() or self.fps<=0:
            self.cap.release()
            raise ValueError("录像无法解码，请检查 MP4 路径和编码")
        self.rail_reader=None
        self.index=round(start*self.fps)
        self.cap.set(cv.CAP_PROP_POS_FRAMES,self.index)

    def read(self,stamp):
        target=round(stamp*self.fps)
        if target-self.index>self.fps*2 or target<self.index:
            self.cap.set(self.cv.CAP_PROP_POS_FRAMES,target)
            self.index=target
        while self.index<target:
            if not self.cap.grab():
                return None
            if self.rail_reader and self.fps >= 12:
                from coach_blink import rail_crop
                reader, rect = self.rail_reader
                ok, inter = self.cap.retrieve()
                if ok:
                    x,y,w,h = rect
                    ih,iw = inter.shape[:2]
                    if abs(iw/ih-16/9)<.02:
                        crop = inter[round(y*ih/480):round((y+h)*ih/480),
                                     round(x*iw/852):round((x+w)*iw/852)]
                        reader.push_rail(rail_crop(crop),self.index/self.fps)
            self.index+=1
        ok,frame=self.cap.read()
        self.index+=1
        return frame if ok else None

    def close(self):
        self.cap.release()


def stream(args, publish, stop, *, reset_generation=None):
    ocr_device=getattr(args,"ocr_device","auto")
    if getattr(args,"coach",False) and ocr_device!="cpu":
        from coach_ocr import activate_directml
        activate_directml()
    from live_pipeline import Vision
    from replay_viewport import FULL
    import cv2 as cv
    cv.setNumThreads(1 if getattr(args,"coach",False) else 2)
    source=None
    try:
        digest=None
        if args.simulate_video:
            source=Video(args.simulate_video,args.start)
            if (Path(__file__).resolve().parent/"private/human_annotations.sqlite").is_file():
                with args.simulate_video.open("rb") as f:
                    digest=hashlib.file_digest(f,"sha256").hexdigest()
        else:
            source=WindowSource(args.title,args.hwnd,hz=args.hz)
            source.coach = getattr(args,'coach',False)
        def create_vision(reference=None):
            if getattr(args,'coach',False):
                from coach_vision import CoachReads
                return Vision(args.hz,args.viewport,reference,coach=CoachReads(getattr(args,"coach_loadouts",None),
                              getattr(args,"coach_corrections",None)),ocr_device=ocr_device)
            return Vision(args.hz,args.viewport,reference)
        vision=create_vision(digest)
        t0=time.monotonic()
        tick=0
        generation=None
        active_generation=None
        native_rect=None
        last_status=None
        applied_reset=0
        rail_active=False
        while not stop.is_set():
            target=t0+tick/args.hz
            stop.wait(max(0,target-time.monotonic()))
            if stop.is_set():
                break
            now=time.monotonic()
            # Replay the coach at its source sampling grid. A slow OCR frame must not
            # randomly remove the next draft confirmation or manual-input observation.
            if not (args.simulate_video and getattr(args,"coach",False)):
                tick=max(tick,int((now-t0)*args.hz))
            elapsed=tick/args.hz
            if args.duration is not None and elapsed>=args.duration:
                break
            stamp=elapsed+(args.start if args.simulate_video else 0)
            # Tag the frame before reading pixels: a UI reset may occur while
            # capture or recognition is in flight.
            epoch=reset_generation() if reset_generation else 0
            if applied_reset!=epoch:
                vision.reset_match(manual=True)
                applied_reset=epoch
                rail_active=False
                last_status=None
            if args.simulate_video:
                source.rail_reader=(vision.coach,vision.viewport.rect) if rail_active else None
                frame=source.read(stamp)
                if frame is None:
                    publish({"status":"录像结束","finished":True,"reset_generation":epoch})
                    break
                status="录像回放"
            else:
                frame,status=source.read(now)
                generation=source.generation
                if active_generation!=generation:
                    rail_active=False
                    # Losing a window must immediately cancel the old display.
                    # Build a new tracker only on the next usable source, once.
                    if frame is not None:
                        if active_generation is not None:
                            hold=vision.cleared_screen
                            vision=create_vision()
                            vision.cleared_screen=hold
                        active_generation=generation
                        native_rect=None
                desc=source.description
                # The emulator supplies physical render bounds independently of the game scene.
                rect=(FULL if desc.get("child_class","").lower() in ("nemuwin","therender") else None)
                if args.viewport is None and rect!=native_rect:
                    vision.viewport.manual=rect
                    vision.viewport.rect=rect or FULL
                    native_rect=rect
            if not args.simulate_video and getattr(args,'coach',False):
                source.feed_rail(vision.coach,stamp,rail_active and frame is not None and
                                 tuple(vision.viewport.rect)==FULL)
            if frame is None:
                rail_active=False
                gap=None
                if active_generation==generation and status.startswith(("渲染面全黑","画面静止或冻结")):
                    gap=vision.capture_gap(stamp,black=status.startswith("渲染面全黑"))
                if status!=last_status or gap and gap.get("match_reset"):
                    publish(dict(gap or {"paused":True,"notices":vision.notices},status=status,
                                 capture_generation=generation,reset_generation=epoch))
            else:
                result=vision.step(frame,stamp)
                if getattr(args,"coach",False):
                    rail_active=bool(result.get("panel_owner") and result.get("panel") and not result.get("auto"))
                    result["ocr_backend"]=vision.ocr.backend if vision.ocr else "未启用"
                publish(dict(result,status=status,source=dict(source.description) if not args.simulate_video else 'video',
                             capture_generation=generation, reset_generation=epoch, captured_at=now))
            last_status=status
            tick+=1
    finally:
        if source:
            source.close()


def percent(value):
    return "—" if value is None else f"{value:.0%}"


def dashboard(args):
    import tkinter as tk
    from tkinter import ttk
    root=tk.Tk()
    root.title("阴阳师 · 实时识屏")
    root.geometry("590x645")
    box=ttk.Frame(root,padding=12)
    box.pack(fill="both",expand=True)
    heading=tk.StringVar(value="正在启动识别器")
    detail=tk.StringVar(value="")
    lineup=tk.StringVar(value="")
    recent=tk.StringVar(value="")
    notices=tk.StringVar(value="")
    ttk.Label(box,textvariable=heading,font=("Microsoft YaHei UI",14,"bold")).pack(anchor="w")
    ttk.Label(box,textvariable=detail).pack(anchor="w",pady=(3,7))
    ttk.Label(box,textvariable=lineup,wraplength=555).pack(anchor="w")
    table=ttk.Treeview(box,columns=("slot","unit","hp","shield","set"),show="headings",height=12)
    for col,label,width in zip(table["columns"],("席位","角色","血量","白盾","已识别御魂"),(86,146,62,62,125)):
        table.heading(col,text=label)
        table.column(col,width=width,anchor="w")
    table.pack(fill="both",expand=True,pady=8)
    ttk.Label(box,text="最近出手").pack(anchor="w")
    ttk.Label(box,textvariable=recent,wraplength=550).pack(anchor="w")
    ttk.Label(box,textvariable=notices,wraplength=550).pack(anchor="w",pady=(8,0))
    stop=Event()
    updates=Queue(maxsize=1)
    def post(value):
        try:
            updates.put_nowait(value)
        except Full:
            try:
                updates.get_nowait()
            except Empty:
                pass
            updates.put_nowait(value)
    def work():
        try:
            stream(args,post,stop)
        except Exception as exc:
            post({"status":str(exc),"error":True})
    worker=Thread(target=work,daemon=True,name="passive-vision")
    worker.start()
    def redraw():
        try:
            row=updates.get_nowait()
        except Empty:
            row=None
        if row:
            heading.set(row["status"]+"   "+SCENES.get(row.get("scene"),""))
            if "phase" in row:
                who=row.get("actor") or ("头像 #"+str(row["track"]) if row.get("track") else "待识别")
                timer=str(row["countdown"])+" 秒" if row.get("countdown") else "—"
                detail.set(f"回合 {row['turn']}　{PHASES[row['phase']]}　{SIDES.get(row['side'],'')}{who}　读秒 {timer}　御魂 {row.get('equipment') or '—'}")
                lineup.set("\n".join(SIDES[s]+"翻牌　"+"、".join(row["roster"].get(s,[])) for s in SIDES))
                rows=row.get("slots",[])
                keys={s["slot"] for s in rows}
                for key in table.get_children():
                    if key not in keys:
                        table.delete(key)
                for s in rows:
                    key=s["slot"]
                    side,_,slot=key.partition("-")
                    values=(SIDES.get(side,side)+" "+slot,s["unit"] or "—",percent(s["hp"]),percent(s["shield"]),s["equipment"] or "—")
                    if table.exists(key):
                        table.item(key,values=values)
                    else:
                        table.insert("","end",iid=key,values=values)
                recent.set("\n".join(f"回合 {e['turn']}　{SIDES.get(e['side'],'')}{e['actor'] or '未具名'}　{e['skill'] or '已出手'}" for e in row["actions"][-4:]) or "尚无出手记录")
            elif row.get("paused"):
                detail.set("当前读数已暂停")
                lineup.set("")
                for key in table.get_children():
                    table.delete(key)
            notices.set("　".join(row.get("notices",[])))
        if not stop.is_set():
            root.after(100,redraw)
    def close():
        stop.set()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW",close)
    if args.duration is not None:
        def exit_after_run():
            if worker.is_alive():
                root.after(200,exit_after_run)
            else:
                root.after(180,close)
        root.after(200,exit_after_run)
    redraw()
    root.mainloop()


def diagnostics(args):
    desktop=Desktop()
    result=desktop.displays()
    source=WindowSource(args.title,args.hwnd,hz=args.hz)
    try:
        found=desktop.locate(args.title,args.hwnd)
        result["window"]=[vars(w) for w in found] if found else None
        if found and args.probe:
            import cv2 as cv
            distinct=set()
            states=Counter()
            brightness=[]
            for _ in range(args.probe):
                frame,status=source.read(time.monotonic())
                states[status]+=1
                if frame is not None:
                    tiny=cv.resize(frame,(80,45),interpolation=cv.INTER_AREA)
                    distinct.add(hashlib.sha256(tiny.tobytes()).digest())
                    brightness.append(round(float(tiny.mean()),2))
                time.sleep(1/args.hz)
            result.update(capture=source.description,status=dict(states),changing_frames=len(distinct),
                          brightness_range=[min(brightness),max(brightness)] if brightness else None)
    finally:
        source.close()
    print(json.dumps(result,ensure_ascii=False,indent=2))


def main(argv=None):
    parser=argparse.ArgumentParser(description="阴阳师被动识屏看板")
    parser.add_argument("--simulate-video",type=Path,metavar="MP4")
    parser.add_argument("--start",type=float,default=0,help="录像起点（秒）")
    parser.add_argument("--duration",type=float,help="采样时长（秒）")
    parser.add_argument("--hz",type=int,choices=range(2,6),default=4)
    parser.add_argument("--title",help="MuMu 主窗口标题子串")
    parser.add_argument("--hwnd",type=lambda x:int(x,0),help="MuMu 顶层或渲染子窗口句柄")
    parser.add_argument("--viewport",type=int,nargs=4,metavar=("X","Y","W","H"),help="852×480 工作画布内的游戏矩形")
    parser.add_argument("--self-check",action="store_true",help="实测参谋 WGC、光标和行动条窄条采样，默认 4 秒")
    parser.add_argument("--diagnose",action="store_true",help="显示 DPI、屏幕和 MuMu 窗口")
    parser.add_argument("--probe",type=int,default=0,help="诊断模式的内存采样帧数")
    parser.add_argument("--headless",action="store_true",help="以 JSON 行输出相同看板状态")
    args=parser.parse_args(argv)
    if args.start<0 or args.duration is not None and args.duration<=0 or args.probe<0:
        parser.error("时间和采样数超出范围")
    if args.viewport:
        x,y,w,h=args.viewport
        if min(x,y)<0 or min(w,h)<1 or x+w>852 or y+h>480:
            parser.error("视口须位于 852×480 工作画布内")
    if sys.platform=="win32":
        dpi_mode()
    try:
        if args.self_check:
            from capture_check import probe
            if args.simulate_video or args.duration is not None and not 1 <= args.duration <= 30:
                parser.error("--self-check 需要 MuMu 实窗，时长限 1 至 30 秒")
            result = probe(WindowSource(args.title,args.hwnd,hz=args.hz), args.duration or 4.)
            print(json.dumps(result,ensure_ascii=False,indent=2))
            return 0 if result["采集通过"] else 2
        if args.diagnose:
            diagnostics(args)
        elif args.headless:
            stream(args,lambda row:print(json.dumps(row,ensure_ascii=False),flush=True),Event())
        else:
            dashboard(args)
    except (OSError,ValueError,ImportError) as exc:
        print(f"识屏启动失败：{exc}",file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    return 0


if __name__=="__main__":
    raise SystemExit(main())
