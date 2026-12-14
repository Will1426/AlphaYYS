"""Local desktop control panel for battle coaching and fixed/full-loadout learning."""
import argparse
from datetime import datetime
import os
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Thread

from coach_dock import WindowFonts, resize_client
from coach_theme import BG, BLUE, DIM, GOLD, INK, PANEL, RED
from strategy_local import CARDS, REPORT, ROOT, RecordingCounts, dashboard, save_recordings
from strategy_tasks import TaskController

TITLE = "阴阳师 · 斗技总控"
EDGE = "#345155"
FONT = "Microsoft YaHei UI"


class StrategyApp:
    def __init__(self,window,root=ROOT,controller=None):
        import tkinter as tk
        from tkinter import ttk
        self.tk=tk
        self.window,self.root=window,Path(root)
        self.controller=controller or TaskController(root)
        self.counter=RecordingCounts()
        self.inbox=Queue()
        self.busy_read=self.read_again=self.closing=False
        self.snapshot=None
        self.state={}
        self.status=tk.StringVar(value="就绪")
        self.wrap=[]
        self.buttons={}
        self.vars={k:tk.StringVar(value="读取中…") for k in ("gear","gear_note","recordings","directory","memory","memory_note","advice","alternates","result")}
        self.snapshot_name=tk.StringVar(value="使用当前库存")
        window.title(TITLE)
        window.configure(bg=BG)
        self.fonts=WindowFonts(window,self.monitor_changed,system_fonts=("TkDefaultFont","TkTextFont","TkMenuFont"))
        scale=self.fonts.dpi/96
        w=min(round(920*scale),window.winfo_screenwidth()-30)
        h=min(round(730*scale),window.winfo_screenheight()-90)
        window.geometry(f"{w}x{h}")
        window.minsize(min(w,round(575*scale)),min(h,round(430*scale)))
        window.rowconfigure(1,weight=1)
        window.columnconfigure(0,weight=1)
        top=tk.Frame(window,bg=BG,padx=20,pady=10)
        top.grid(row=0,column=0,sticky="ew")
        top.columnconfigure(0,weight=1)
        self.label(top,"斗技总控",18,INK,True,bg=BG).grid(row=0,column=0,sticky="w")
        self.label(top,self.status,10,BLUE,bg=BG).grid(row=0,column=1,padx=12)
        self.button(top,"刷新",self.refresh).grid(row=0,column=2)
        outer=tk.Frame(window,bg=BG)
        outer.grid(row=1,column=0,sticky="nsew")
        outer.columnconfigure(0,weight=1)
        outer.rowconfigure(0,weight=1)
        self.canvas=tk.Canvas(outer,bg=BG,highlightthickness=0,takefocus=0)
        self.canvas.grid(row=0,column=0,sticky="nsew")
        scrollbar=ttk.Scrollbar(outer,orient="vertical",command=self.canvas.yview)
        scrollbar.grid(row=0,column=1,sticky="ns")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.body=tk.Frame(self.canvas,bg=BG,padx=18)
        pane=self.canvas.create_window(0,0,anchor="nw",window=self.body)
        self.canvas.bind("<Configure>",lambda e:self.canvas.itemconfigure(pane,width=e.width))
        self.body.bind("<Configure>",lambda _:self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.body.columnconfigure(0,weight=1)
        self.window.bind("<MouseWheel>",self.wheel,add="+")
        stats=tk.Frame(self.body,bg=BG)
        stats.grid(row=0,column=0,sticky="ew")
        self.stat_cards=[]
        for i,(title,k,note) in enumerate((("御魂库存","gear","gear_note"),("录屏学习","recordings","directory"),
                                            ("对局记忆","memory","memory_note"))):
            card=tk.Frame(stats,bg=PANEL,padx=12,pady=9,highlightthickness=1,highlightbackground=EDGE)
            self.stat_cards.append(card)
            card.columnconfigure(0,weight=1)
            self.label(card,title,10,DIM).grid(row=0,column=0,sticky="w")
            self.wrapped(card,self.vars[k],12,INK,True).grid(row=1,column=0,sticky="ew",pady=(3,2))
            self.wrapped(card,self.vars[note],9,DIM).grid(row=2,column=0,sticky="ew")
            if k=="recordings":
                self.button(card,"选择录屏目录",self.choose_folder,small=True).grid(row=3,column=0,sticky="w",pady=(4,0))
            stats.columnconfigure(i,weight=1,uniform="stat")
            card.grid(row=0,column=i,padx=(0,5),sticky="nsew")
        advice=tk.Frame(self.body,bg=BG,pady=7)
        advice.grid(row=1,column=0,sticky="ew")
        for key,color in (("advice",GOLD),("alternates",DIM)):
            self.wrapped(advice,self.vars[key],10,color,bg=BG).pack(fill="x",anchor="w")
        actions=tk.Frame(self.body,bg=PANEL,padx=12,pady=4,highlightthickness=1,highlightbackground=EDGE)
        actions.grid(row=2,column=0,sticky="ew")
        actions.columnconfigure(0,weight=1)
        def row(index,title,hint,key,button,callback,accent=None):
            box=tk.Frame(actions,bg=PANEL)
            box.grid(row=index,column=0,sticky="ew",pady=6)
            box.columnconfigure(0,weight=1)
            self.wrapped(box,title,12,INK,True).grid(row=0,column=0,sticky="ew")
            self.wrapped(box,hint,9,DIM).grid(row=1,column=0,sticky="ew")
            b=self.button(box,button,callback,accent)
            b.grid(row=0,column=1,rowspan=2,padx=(8,0),sticky="e")
            self.buttons[key]=b
        row(0,"斗技参谋","打开独立侧栏，自动跟随 MuMu 窗口。","coach","开始斗技",self.start_coach,GOLD)
        row(1,"极速刷新配装卡","沿用已筛阵容和召回关系，按当前微调重算每一张穿戴卡。","fast","极速刷新配装",lambda:self.start("fast"),GOLD)
        self.buttons["tune"]=self.button(actions,"式神配装微调…",self.tune,small=True)
        self.buttons["tune"].grid(row=2,column=0,sticky="w",pady=(0,4))
        row(3,"日常对抗学习","保留当前御魂，学习新录屏并更新高频翻牌与出手策略。","quick","日常学习",lambda:self.start("quick"),BLUE)
        row(4,"深度全量海选","可导入新库存。已完成的对位与翻牌复测可在停止后续算。","full","深度海选",lambda:self.start("full"),BLUE)
        files=tk.Frame(actions,bg=PANEL)
        files.grid(row=5,column=0,sticky="ew",pady=(0,6))
        files.columnconfigure(1,weight=1)
        self.buttons["import"]=self.button(files,"导入新御魂快照 JSON…",self.choose_snapshot,small=True)
        self.buttons["import"].grid(row=0,column=0,sticky="w")
        self.wrapped(files,self.snapshot_name,9,DIM).grid(row=0,column=1,padx=9,sticky="ew")
        self.buttons["clear"]=self.button(files,"取消选择",self.clear_snapshot,small=True)
        self.buttons["clear"].grid(row=0,column=2)
        self.buttons["clear"].grid_remove()
        results=tk.Frame(self.body,bg=BG,pady=7)
        results.grid(row=3,column=0,sticky="ew")
        self.wrapped(results,self.vars["result"],10,INK,bg=BG).pack(fill="x",anchor="w",pady=(0,4))
        links=tk.Frame(results,bg=BG)
        links.pack(fill="x")
        for title,file in (("打开游戏计算器顺序填空卡",CARDS),("打开完整配装与胜率报告",REPORT)):
            b=self.button(links,title,lambda f=file:self.open_report(f),small=True)
            b.configure(state="disabled")
            b.pack(side="left",padx=(0,6))
            self.buttons[file]=b
        logs=tk.Frame(self.body,bg=BG,pady=3)
        logs.grid(row=4,column=0,sticky="ew",pady=(0,5))
        logs.columnconfigure(0,weight=1)
        self.label(logs,"任务日志",11,INK,True,bg=BG).grid(row=0,column=0,sticky="w")
        self.buttons["stop"]=self.button(logs,"停止当前任务",self.stop,small=True)
        self.buttons["stop"].grid(row=0,column=1,sticky="e")
        self.logbox=tk.Text(logs,height=6,wrap="word",font=self.fonts.font(FONT,9),bg="#102125",fg=INK,
                            padx=8,pady=5,relief="flat",state="disabled",highlightthickness=0)
        self.logbox.grid(row=1,column=0,columnspan=2,sticky="ew",pady=(4,0))
        self.busy(False)
        window.protocol("WM_DELETE_WINDOW",self.close)
        self.refresh()
        self.poll_id=window.after(100,self.poll)
        self.timer_id=window.after(4500,self.auto_refresh)

    def monitor_changed(self,previous,dpi):
        window=self.window
        old_width,old_height=self.fonts.client_size or (window.winfo_width(),window.winfo_height())
        width=round(old_width*dpi/previous)
        height=round(old_height*dpi/previous)
        window.minsize(round(575*dpi/96),round(430*dpi/96))
        if window.state()=="normal":
            resize_client(window,width,height)

    def label(self,parent,value,size,color,bold=False,bg=PANEL):
        opt={"textvariable":value} if isinstance(value,self.tk.Variable) else {"text":value}
        return self.tk.Label(parent,bg=bg,fg=color,font=self.fonts.font(FONT,size,bold),
                             anchor="w",justify="left",bd=0,**opt)

    def wrapped(self,parent,value,size,color,bold=False,bg=PANEL):
        label=self.label(parent,value,size,color,bold,bg)
        label.configure(wraplength=210)
        label.bind("<Configure>",lambda e:label.configure(wraplength=max(20,e.width-3))
                   if e.width>10 and int(label.cget("wraplength"))!=e.width-3 else None)
        self.wrap.append(label)
        return label

    def button(self,parent,text,command,accent=None,small=False):
        return self.tk.Button(parent,text=text,command=command,relief="flat",bd=0,
                              bg=accent or EDGE,fg=BG if accent else INK,activebackground=accent or BLUE,
                              activeforeground=BG,disabledforeground="#8a9f9b",cursor="hand2",
                              padx=8 if small else 13,pady=3 if small else 6,font=self.fonts.font(FONT,9 if small else 10))

    def wheel(self,event):
        if event.widget is not self.logbox:
            self.canvas.yview_scroll(-int(event.delta/120),"units")

    def log(self,line):
        self.logbox.configure(state="normal")
        self.logbox.insert("end",line+"\n")
        if int(self.logbox.index("end-1c").split(".")[0])>320:self.logbox.delete("1.0","45.0")
        self.logbox.see("end")
        self.logbox.configure(state="disabled")

    def auto_refresh(self):
        self.refresh()
        self.timer_id=self.window.after(4500,self.auto_refresh)

    def refresh(self):
        if self.busy_read:
            self.read_again=True
            return
        self.busy_read=True
        def read():
            try:
                from strategy_workflow import recover
                recover(self.root)
                self.inbox.put(("state",dashboard(self.root,self.counter)))
            except Exception as exc:
                self.inbox.put(("error",str(exc)))
        Thread(target=read,name="strategy-status",daemon=True).start()

    def show(self,s):
        self.state=s
        update=lambda k,v:self.vars[k].set(v)
        update("gear",f"{s['usable']:,} 件可用六星满级")
        flex="待核对" if s["flex"] is None and s["has_plan"] else str(s["flex"] or 0)
        stamp=s["captured"] or "尚未导入快照"
        if s["captured"]:
            try:
                stamp=datetime.fromisoformat(stamp.replace("Z","+00:00")).astimezone().strftime("%Y-%m-%d %H:%M")
            except ValueError:
                pass
        fastest=s.get("fastest")
        speed=f"\n一速 {fastest[1]} {fastest[0]:.2f}" if fastest else ""
        update("gear_note",stamp+f"\n首发 {s['main']} · 摇摆 {flex} · 共 {s['kits']} 套"+speed)
        update("recordings",f"待学 {s['pending']} 份 · 已入库 {s['ingested']} 份")
        update("directory",s["recordings"] or "尚未选择目录")
        update("memory",f"{s['games']} 场对局 · {s['actions']} 手动作")
        update("memory_note",f"本号实战 {s['personal']} 场 · 有 Ban {s['bans']} 场")
        summary=s["strategy"]
        bans="　".join(x["species"] for x in summary.get("ban_top3",()))
        update("advice","常驻 Ban　"+(bans or "尚无已发布推荐"))
        subs=summary.get("core_substitutions",{})
        update("alternates","底盘被禁　"+("　·　".join(f"{k} → {v['replacement']}" for k,v in subs.items()) or "尚无替补记录"))
        lead=" + ".join(s["lineup"]+([s["commander"]] if s["commander"] else []))
        if s.get("wear_order"):
            lead="　".join((f"#{i:02d}" if i else "已穿")+" "+name for name,i in s["wear_order"])+ "　·　"+(s["commander"] or "")
        lines=["首发阵容与卡号　"+(lead or "尚无配装方案")]
        if summary.get("mode")=="fast" and "fast_seconds_before_publish" in summary:
            lines.append(f"最近配装　{summary['kits']} 套已验证 · 发布前用时 {summary['fast_seconds_before_publish']:.1f} 秒")
        if "validation_after" in summary:
            learned=(summary.get("ingestion") or {}).get("matches_found",0)
            lines.append(f"最近进化　新增 {learned} 局　配对胜率 {summary['validation_before']:.1%} → {summary['validation_after']:.1%}　"+
                         ("已发布新权重" if summary.get("published") else "沿用原权重"))
        update("result","\n".join(lines))
        for file in (CARDS,REPORT):
            valid=s["has_plan"] and (self.root/"results/soul-optimizer"/file).is_file()
            self.buttons[file].configure(state="normal" if valid else "disabled")

    def open_report(self,file):
        path=self.root/"results/soul-optimizer"/file
        try:
            os.startfile(str(path))
        except (OSError,AttributeError):
            import webbrowser
            if not webbrowser.open(path.resolve().as_uri()):
                self.log("无法打开文件 · "+str(path))

    def choose_folder(self):
        from tkinter import filedialog
        chosen=filedialog.askdirectory(parent=self.window,title="选择保存 MP4 的录屏目录",mustexist=True)
        if chosen:
            try:
                save_recordings(self.root,chosen)
            except (OSError,ValueError) as exc:
                self.log(str(exc))
                return False
            self.state["recordings"]=chosen
            self.refresh()
        return bool(chosen)

    def tune(self):
        from tkinter import ttk
        from loadout_settings import OVERRIDES, save_override, set_options
        from strategy_local import document
        choices=self.state.get("candidates",[])
        if not choices:
            self.log("请先生成当前快照的主力配装方案")
            return
        win=getattr(self,"tune_window",None)
        if win is not None and win.winfo_exists():
            win.lift()
            return
        tk=self.tk
        self.tune_window=win=tk.Toplevel(self.window)
        win.title("式神配装微调")
        win.transient(self.window)
        win.configure(bg=PANEL,padx=16,pady=12)
        win.columnconfigure(1,weight=1)
        name=tk.StringVar(win,value=choices[0])
        preferred=tk.StringVar(win)
        speed=tk.StringVar(win)
        enabled=tk.BooleanVar(win)
        message=tk.StringVar(win)
        def load(_=None):
            row=document(self.root/OVERRIDES).get(name.get(),{})
            preferred.set(row.get("set","按职责分配"))
            value=row.get("min_speed")
            speed.set(str(value) if value else "")
            enabled.set(row.get("enabled",True))
            message.set("")
        def save():
            if self.controller.process is not None:
                message.set("当前任务完成后可保存微调")
                return
            try:
                row=dict(enabled=enabled.get(),set=None if preferred.get()=="按职责分配" else preferred.get(),
                         min_speed=float(speed.get().strip() or "0"))
                save_override(self.root,name.get(),row)
            except (ValueError,OSError) as exc:
                message.set(str(exc))
            else:
                message.set("已保存，下次配装刷新时生效")
        for i,title in enumerate(("式神","参与配装","优先四件套","最低速度")):
            self.label(win,title,10,DIM).grid(row=i,column=0,sticky="w",padx=(0,12),pady=5)
        select=ttk.Combobox(win,textvariable=name,values=choices,state="readonly")
        select.grid(row=0,column=1,sticky="ew")
        select.bind("<<ComboboxSelected>>",load)
        ttk.Checkbutton(win,variable=enabled).grid(row=1,column=1,sticky="w")
        ttk.Combobox(win,textvariable=preferred,values=("按职责分配","散件",*set_options(self.root/"data/onmyoji.sqlite")),state="readonly").grid(row=2,column=1,sticky="ew")
        ttk.Entry(win,textvariable=speed).grid(row=3,column=1,sticky="ew")
        self.label(win,message,9,GOLD).grid(row=4,column=0,columnspan=2,sticky="w")
        self.button(win,"保存该式神设置",save,BLUE).grid(row=5,column=0,columnspan=2,sticky="e",pady=(8,0))
        load()
        return win

    def choose_snapshot(self):
        from tkinter import filedialog
        selected=filedialog.askopenfilename(parent=self.window,title="选择全量重配要导入的御魂快照",
                                            filetypes=[("平安纸快照","*.json")])
        if selected:
            self.snapshot=Path(selected)
            self.snapshot_name.set(self.snapshot.name)
            self.buttons["clear"].grid()

    def clear_snapshot(self):
        self.snapshot=None
        self.snapshot_name.set("使用当前库存")
        self.buttons["clear"].grid_remove()

    def start_coach(self):
        try:
            started=self.controller.start_coach()
            self.status.set("参谋已启动" if started else "参谋已在运行")
        except (OSError,ValueError) as exc:
            self.log(str(exc))

    def busy(self,running):
        for k in ("fast","quick","full","tune","import","clear"):
            self.buttons[k].configure(state="disabled" if running else "normal")
        self.buttons["stop"].configure(state="normal" if running else "disabled")

    def start(self,mode):
        if mode=="quick" and not self.state.get("recordings") and not self.choose_folder():
            return
        try:
            if not self.controller.start(mode,self.snapshot if mode=="full" else None):
                self.status.set("已有任务正在运行")
                return
        except (OSError,ValueError) as exc:
            self.log(str(exc))
            return
        self.active_mode=mode
        self.busy(True)
        self.status.set({"fast":"极速刷新配装中","quick":"日常学习中","full":"深度海选中"}[mode])
        self.log(self.status.get())

    def stop(self):
        if self.controller.stop():
            self.status.set("正在停止")
            self.buttons["stop"].configure(state="disabled")

    def poll(self):
        for q in (self.inbox,self.controller.events):
            for _ in range(160):
                try: kind,item=q.get_nowait()
                except Empty:break
                if kind in ("state","error"):
                    self.busy_read=False
                    if kind=="state":self.show(item)
                    else:self.vars["result"].set("读取本机状态时遇到问题 · "+item)
                    if self.read_again:
                        self.read_again=False
                        self.refresh()
                elif kind=="line":
                    self.log(item)
                elif kind=="done":
                    code,stopped=item
                    self.status.set("已停止" if stopped else "任务完成" if code==0 else "任务失败，请查看日志")
                    self.busy(False)
                    if code==0 and getattr(self,"active_mode",None)=="full":self.clear_snapshot()
                    self.refresh()
        if self.closing and self.controller.process is None:
            self.destroy()
        else:
            self.poll_id=self.window.after(100,self.poll)

    def destroy(self):
        self.window.after_cancel(self.timer_id)
        self.window.after_cancel(self.poll_id)
        self.window.destroy()

    def close(self):
        if self.controller.process is not None:
            self.closing=True
            self.stop()
        else:
            self.destroy()


def main(argv=None):
    args_in = sys.argv[1:] if argv is None else argv
    if "--worker" not in args_in:
        from alpha_desktop import main as launch
        return launch(args_in)
    p=argparse.ArgumentParser(description=TITLE)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--worker",choices=("fast","quick","full"))
    p.add_argument("--job",type=Path)
    p.add_argument("--snapshot",type=Path)
    args=p.parse_args(argv)
    if args.worker:
        if not args.job or sys.stdin.readline().strip()!="start":
            return 2
        from strategy_workflow import run_workflow
        try:
            run_workflow(args.worker,root=args.root,work=args.job,snapshot=args.snapshot,
                         workers=min(6,os.cpu_count() or 1))
        except (ValueError,RuntimeError,OSError,KeyError,ImportError) as exc:
            print("任务未完成 · "+str(exc),flush=True)
            return 1
        return 0
    return 2


if __name__=="__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
