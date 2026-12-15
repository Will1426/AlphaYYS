"""Small, offline Windows entry point shared by source and onedir builds."""
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import threading

from alpha_catalog import ROOT, ensure_offline
from alpha_loadouts import DEFAULT_COUNT, REPORT, prepare

TITLE = 'Alpha阴阳师  ·  Onmyoji Strategy  ·  阴阳师实时斗技计算器'
PAPER, INK, MUTED = '#f5f5ef', '#142f32', '#4a6263'
TEAL, LIGHT, GOLD = '#08675e', '#e8f3ed', '#f2cf86'
FONT = 'Microsoft YaHei UI'


def app_command(*args):
    command = [sys.executable]
    if not getattr(sys, 'frozen', False):
        command.append(str(ROOT/'strategy_app.py'))
    return [*command,*args]


def dispatch_coach(*, cpu=False):
    return subprocess.Popen(app_command('--coach','--ocr-device','cpu' if cpu else 'auto'), cwd=ROOT)


def check_recognition(cpu=False):
    """Run outside the UI process so a broken graphics driver cannot freeze the launcher."""
    try:
        cmd = app_command('--check-runtime', *(['--cpu'] if cpu else []))
        subprocess.run(cmd, cwd=ROOT, check=True, timeout=45,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        report=json.loads((ROOT/'results/runtime-check.json').read_text('utf-8'))
        if not report.get("references") or not all(report.get(k) for k in ("skills", "portraits", "soul_vectors", "anchors")):
            return "识别特征未加载。请完整解压，保留 _internal 文件夹（G03）"
        reason=report.get('fallback')
        label=report['selected']
        if reason:
            label += ' · 已回退（G04）'
        return (f"文字自检通过 · {label} · 数字 3/3 · {report['digits_ms']} ms\n"
                f"技能 {report['skills']} 条 · 角色 {report['portraits']} 条 · 未采集画面\n"
                f"{report.get('window_status', '未检查窗口，请打开参谋确认（C00）')}")
    except subprocess.TimeoutExpired:
        return '自检超时，请用兼容模式重试并检查显卡驱动（G01）'
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError):
        return '自检未通过，请完整解压到可写目录，用兼容模式重试（G02）'


def make_window():
    import tkinter as tk
    root = tk.Tk()
    root.withdraw()
    try:
        from tkinterdnd2 import TkinterDnD
        root.TkdndVersion = TkinterDnD._require(root)
    except (ImportError, OSError, RuntimeError, tk.TclError):
        root.TkdndVersion = None
    return root


class StartScreen:
    def __init__(self, root, home=ROOT):
        import tkinter as tk
        from tkinter import ttk
        self.root, self.home = root, Path(home)
        self.busy = False
        self.mail = Queue()
        self.recent = None
        self.child = None
        root.title(TITLE)
        root.configure(bg=PAPER)
        root.resizable(True,False)
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.amount = tk.StringVar(root, value=str(DEFAULT_COUNT))
        self.message = tk.StringVar(root, value='支持平安志桌面版和 MuMu 版的全量导出 JSON。')
        self.summary = tk.StringVar(root, value='等待导入')
        # Use Windows native font scaling with an upper bound on short screens.
        scale = max(.68, min(1.65, root.winfo_fpixels('1i')/96,
                             root.winfo_screenheight()/745, root.winfo_screenwidth()/860))
        def px(v):
            return max(1, round(v*scale))
        def font(size,weight='normal'):
            return FONT,-px(size),weight
        def label(frame, text='', size=15, fg=INK, bold=False, **kw):
            return tk.Label(frame, text=text, font=font(size,'bold' if bold else 'normal'),
                            fg=fg,bg=frame['bg'],anchor='w',justify='left',bd=0,**kw)
        def button(frame,text,fn,*,bg=TEAL,fg='white'):
            return tk.Button(frame,text=text,font=font(15,'bold'),bg=bg,fg=fg,bd=0,relief='flat',
                             activebackground='#315c59',activeforeground='white',cursor='hand2',
                             disabledforeground='#a2b4b1',padx=px(19),pady=px(9),command=fn)
        hero=tk.Frame(root,bg=INK,padx=px(32),pady=px(20))
        hero.pack(fill='x')
        label(hero,'ONMYOJI  STRATEGY     /     v0.1.4  ALPHA',12,GOLD,True).pack(anchor='w')
        label(hero,'Alpha阴阳师',31,'white',True).pack(anchor='w',pady=(px(4),0))
        label(hero,'阴阳师实时斗技计算器    ·    御魂规划与对局参考',15,'#d3e3df').pack(anchor='w')
        body=tk.Frame(root,bg=PAPER,padx=px(32),pady=px(17))
        body.pack(fill='both',expand=True)
        line=tk.Frame(body,bg=PAPER)
        line.pack(fill='x')
        label(line,'御魂配装',21,INK,True).pack(side='left')
        label(line,'套',15,MUTED).pack(side='right',padx=(px(6),0))
        self.spin=ttk.Spinbox(line, from_=1,to=88,width=5,justify='center',font=font(17,'bold'),
                              textvariable=self.amount)
        self.spin.pack(side='right')
        label(line,'计划生成',15,MUTED).pack(side='right',padx=px(6))
        zone=tk.Frame(body,bg=LIGHT,pady=px(17),highlightthickness=1,highlightbackground='#9ebeb2')
        zone.pack(fill='x',pady=(px(12),px(10)))
        title=label(zone,'把御魂 JSON 拖到这里' if root.TkdndVersion else '选择御魂 JSON 文件',21,TEAL,True)
        title.pack()
        desc=label(zone,'导入后自动计算，原文件保持不变。只保留最近一次成功的库存。',14,MUTED)
        desc.pack(pady=(px(4),px(11)))
        self.pick=button(zone,'选择 JSON 并计算',self.choose)
        self.pick.pack()
        if root.TkdndVersion:
            from tkinterdnd2 import DND_FILES
            for widget in (body,hero,zone,title,desc,self.pick):
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind('<<Drop>>',self.drop)
        label(body,'全部计算仅在本机离线完成，无统一阵容码，请按填空卡在游戏内置计算器筛出排第 1 的方案。',
              14,MUTED,wraplength=px(672)).pack(fill='x')
        out=tk.Frame(body,bg='white',padx=px(16),pady=px(13))
        out.pack(fill='x',pady=px(12))
        self.open_btn=button(out,'打开填空卡',self.open_report,bg=INK)
        self.open_btn.pack(side='right')
        label(out,size=17,bold=True,textvariable=self.summary).pack(anchor='w')
        label(out,size=14,fg=MUTED,textvariable=self.message,wraplength=px(465),height=3).pack(anchor='w',pady=(px(4),0))
        self.progress=ttk.Progressbar(body,mode='determinate',length=px(300))
        self.progress.pack(fill='x',pady=(0,px(16)))
        row=tk.Frame(body,bg=PAPER)
        row.pack(fill='x')
        self.coach=button(row,'打开实时参谋',self.start_coach,bg='#dce9e3',fg=TEAL)
        self.coach.pack(side='right')
        self.probe=button(row,'识屏自检',self.check_ocr,bg='#dce9e3',fg=TEAL)
        self.probe.pack(side='right',padx=px(8))
        label(row,'实时斗技参谋',18,INK,True).pack(anchor='w')
        label(row,'实验性功能（纯画面识别参考，零游戏操作）',14,MUTED).pack(anchor='w')
        self.cpu=tk.BooleanVar(root,value=False)
        self.compat=tk.Checkbutton(body,text='兼容模式（下次启动用 CPU 识别文字）',variable=self.cpu,
                                   font=font(13),fg=MUTED,bg=PAPER,activebackground=PAPER,bd=0)
        self.compat.pack(anchor='w',pady=(px(6),0))
        label(body,'请在翻牌前打开参谋，缺人时可手动补齐。认不准时建议会留空。',13,MUTED).pack(anchor='w')
        if (self.home/REPORT).is_file():
            self.summary.set('上次的顺序填空卡已保存在本机')
            self.message.set('库存有变化时，请重新导出后导入。')
        self.controls()
        root.update_idletasks()
        width=max(px(768),root.winfo_reqwidth()+px(8))
        height=root.winfo_reqheight()
        root.minsize(width,height)
        left=max(0,(root.winfo_screenwidth()-width)//2)
        top=max(0,(root.winfo_screenheight()-height)//2-20)
        root.geometry(f'{width}x{height}+{left}+{top}')
        root.deiconify()
        root.after(80,self.poll)

    def controls(self):
        for el in (self.spin,self.pick,self.coach,self.probe,self.compat):
            el.configure(state='disabled' if self.busy else 'normal')
        self.open_btn.configure(state='normal' if not self.busy and (self.home/REPORT).is_file() else 'disabled')

    def close(self):
        if self.busy:
            self.message.set('本地任务进行中，请稍后关闭（L03）')
        else:
            self.root.destroy()

    def choose(self):
        from tkinter.filedialog import askopenfilename
        result=askopenfilename(parent=self.root,title='选择平安志完整导出文件',filetypes=[('JSON 文件','*.json')])
        if result:
            self.start(result)

    def drop(self,event):
        names=self.root.tk.splitlist(event.data)
        if self.busy or len(names)!=1:
            self.message.set('请等当前任务结束，每次只拖入一个完整 JSON（I08）')
            return 'refuse_drop'
        self.start(names[0])
        return 'copy'

    def start(self,file):
        if self.busy:
            return
        try:
            n=int(self.amount.get())
            if not 1 <= n <= 88:
                raise ValueError
        except ValueError:
            self.message.set('请填写 1～88 的整数，再选择文件（I09）')
            return
        self.busy=True
        self.controls()
        self.summary.set('正在计算')
        self.message.set('正在读取 JSON')
        self.progress.configure(mode='indeterminate')
        self.progress.start(12)
        def task():
            try:
                notices=[]
                result=prepare(file,n,root=self.home,progress=lambda s:self.mail.put(('status',s)),notices=notices)
                self.mail.put(('ok',(len(result),notices)))
            except Exception as err:
                self.mail.put(('error',import_message(err)))
        threading.Thread(target=task,daemon=True).start()

    def poll(self):
        try:
            while True:
                mode,value=self.mail.get_nowait()
                if mode=='status':
                    self.message.set(value)
                    continue
                self.progress.stop()
                self.progress.configure(mode='determinate',value=0)
                self.busy=False
                self.controls()
                if mode=='ocr':
                    self.message.set(value)
                elif mode=='ok':
                    self.recent,notices=value
                    self.summary.set(f'已生成 {self.recent} 套  ·  {6*self.recent} 件御魂互不重复')
                    self.message.set(f'跳过 {len(notices)} 项，详见填空卡末尾。{notices[0]}' if notices else
                                     '请按顺序核对后穿戴。条件不足时只展示通过校验的方案。')
                else:
                    self.summary.set('本次未完成，已有方案保持不变')
                    self.message.set(value)
        except Empty:
            pass
        if self.child is not None and self.child.poll() is not None:
            if self.child.returncode:
                self.message.set('参谋未能启动，请完整解压并检查目录权限（G06）')
            self.child=None
        self.root.after(80,self.poll)

    def check_ocr(self):
        if self.busy:
            return
        cpu=self.cpu.get()
        self.busy=True
        self.controls()
        self.message.set('正在本机测试识别组件，使用合成数字，无需打开游戏。')
        def run():
            self.mail.put(('ocr',check_recognition(cpu)))
        threading.Thread(target=run,daemon=True).start()

    def start_coach(self):
        if self.child and self.child.poll() is None:
            self.message.set('参谋已运行。切换识别模式前，请先关闭原侧栏（G07）')
            return
        try:
            self.child=dispatch_coach(cpu=self.cpu.get())
            self.message.set('参谋独立运行。导入新库存前请先关闭参谋。')
        except OSError:
            self.message.set('启动失败，请完整解压所有文件（G08）')

    def open_report(self):
        try:
            os.startfile(str(self.home/REPORT))
        except (AttributeError,OSError):
            self.message.set('请在 results 目录用浏览器打开御魂顺序填空卡（L04）')


def import_message(err):
    import re
    if isinstance(err, ValueError):
        value = str(err)
        suffix = re.search(r"（[IL][0-9]{2}）$", value)
        if suffix:
            body = value[:suffix.start()]
            return (body[:77] + "…" if len(body)>77 else body) + suffix.group()
        return "配装参数未通过校验，请检查导出内容（L09）"
    if isinstance(err, PermissionError):
        return "没有读写权限，请解压到可写目录并关闭占用文件的程序（I91）"
    if isinstance(err, OSError):
        return "文件读写失败，请检查文件路径和剩余空间（I92）"
    return "生成配装时出现异常，请保留错误码反馈（L99）"


def runtime_check(*, cpu_only=False):
    """Offline health check. No screen capture and no inventory import."""
    import windows_capture
    import numpy as np
    from coach_ocr import activate_directml
    if not cpu_only:
        activate_directml()
    from coach_vision import CoachReads
    from live_pipeline import Vision
    from shikigami_registry import registry
    from strategy_local import save_json
    from coach_ocr import CoachOCR
    from onnxruntime import get_available_providers
    ensure_offline()
    window=make_window()
    try:
        vision=Vision(4,coach=CoachReads(),ocr_device='cpu' if cpu_only else 'auto')
        if vision.ocr is None:
            return 2
        blank=np.zeros((112,320,3),dtype=np.uint8)
        vision.ocr(blank)
        digits_ms=vision.ocr.verify_digits()
        cpu=CoachOCR('cpu')
        cpu(blank)
        from vision_reference import bank
        vision.coach.menu.prepare(vision.catalog)
        from live_capture import window_probe
        result=dict(window_status=window_probe(), references=bool(bank()), skills=len(vision.coach.menu.art.rows) if vision.coach.menu.art else 0,
                    portraits=len(vision.icons.vectors) if vision.icons else 0,
                    soul_vectors=len(vision.art.vectors), anchors=len(vision.templates),
                    kits=len(registry.names), tcl=window.tk.call('info','patchlevel'), drag=window.TkdndVersion,
                    capture=hasattr(windows_capture,'WindowsCapture'), selected=vision.ocr.backend, cpu=cpu.backend,
                    digits_ms=digits_ms, fallback=vision.ocr.fallback_reason,
                    providers=get_available_providers(), catalog=vision.tracker is not None and vision.draft is not None,
                    notices=vision.notices)
        save_json(ROOT/'results/runtime-check.json',result)
        return 0 if (result['drag'] and result['capture'] and result['catalog'] and result['kits'] and result['cpu']=='CPU') else 2
    finally:
        window.destroy()


def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args[:1]==['--coach']:
        ensure_offline()
        from live_coach import main as sidebar_main
        return sidebar_main(args[1:])
    if os.name=='nt':
        from live_capture import dpi_mode
        dpi_mode()
    if args in (['--check-runtime'],['--check-runtime','--cpu']):
        return runtime_check(cpu_only='--cpu' in args)
    root=make_window()
    app=StartScreen(root)
    if len(args)==1:
        root.after(120,lambda:app.start(args[0]))
    root.mainloop()
    return 0


if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())

