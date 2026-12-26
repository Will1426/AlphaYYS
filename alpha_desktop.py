"""Offline launcher. The same entry point serves the source and the windowed distribution."""
import json
import os
from pathlib import Path
import subprocess
import sys

from duel_bridge import APP as ROOT, WORKER, Brain, PolicyError, constrain, worker_main

if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    sys.dont_write_bytecode = True
    constrain()
    if sys.argv[1:] == [WORKER]:
        raise SystemExit(worker_main())

from collections import Counter
from queue import Empty, Queue
import threading
import time
import tkinter as tk
from duel_inventory import SESSION, SINGLE, STATS, prepare, calculate, recover, stat_text
from duel_ui import (Board, app_icon, scale_for, work_area, LATIN, PAPER, INK, MUTED,
                     JADE, MINT, RULE, GOLD, GOLD_INK, WHITE)

TITLE = 'AlphaYYS  ·  斗技助手  V0.2 试用版'


def app_command(*args):
    cmd = [sys.executable]
    if not getattr(sys, 'frozen', False):
        cmd += ['-B', '-X', 'utf8', str(ROOT/'alpha_desktop.py')]
    return [*cmd, *args]


def dispatch_coach(*, cpu=False):
    return subprocess.Popen(app_command('--coach', '--ocr-device', 'cpu' if cpu else 'auto'), cwd=ROOT,
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))


def check_recognition(cpu=False):
    """A faulty provider must not freeze the launcher. This test uses synthetic digits."""
    try:
        cmd = app_command('--check-runtime', *(['--cpu'] if cpu else []))
        subprocess.run(cmd, cwd=ROOT, check=True, timeout=78,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        report = json.loads((ROOT/'results/runtime-check.json').read_text('utf-8'))
        if not report.get("references") or not all(report.get(k) for k in ("skills", "portraits", "soul_vectors", "anchors")):
            return "识别特征未加载。请完整解压，保留 _internal 文件夹（G03）"
        label = report['selected']
        if report.get('fallback'):
            label += ' · 已回退（G04）'
        status = '状态特征可用' if report.get('state_icons') else '未载入状态特征，仍可使用'
        return (f"文字自检通过 · {label} · 数字 3/3 · {report['digits_ms']} ms\n"
                f"技能 {report['skills']} 条 · 角色 {report['portraits']} 条 · {status}\n"
                "已连接本地决策程序，未读取游戏画面。")
    except subprocess.TimeoutExpired:
        return '自检超时，请用兼容模式重试并检查驱动（G01）'
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError):
        return '自检未通过，请确认完整解压至可写目录，并检查「大脑」文件夹是否完整（G02）'


def make_window():
    root = tk.Tk()
    root.withdraw()
    try:
        from tkinterdnd2 import TkinterDnD
        root.TkdndVersion = TkinterDnD._require(root)
    except (ImportError, OSError, RuntimeError, tk.TclError):
        root.TkdndVersion = None
    return root


def import_message(err):
    import re
    if isinstance(err, PolicyError):
        return str(err)
    if isinstance(err, ValueError):
        value = str(err)
        suffix = re.search(r"（[IL][0-9]{2}）$", value)
        if suffix:
            body = value[:suffix.start()]
            return (body[:77] + "…" if len(body) > 77 else body) + suffix.group()
        return "配装参数未通过校验，请检查导出内容（L09）"
    if isinstance(err, PermissionError):
        return "没有读写权限，请解压到可写目录并关闭占用文件的程序（I91）"
    if isinstance(err, OSError):
        return "文件读写失败，请检查文件路径和剩余空间（I92）"
    return "生成配装时出现异常，请保留错误码反馈（L99）"


class StartScreen(Board):
    logical = (1040, 732)

    def __init__(self, root, home=ROOT, *, dpi=None, initial_path=None):
        self.home = Path(home)
        self.fixed = dpi
        self.scale = dpi or scale_for(root)
        self.busy = False
        self.mail = Queue()
        self.recent = 0
        self.child = None
        self.snapshot = None
        self.mode = 'auto'
        self.rank = 8
        self.cpu = False
        self.done = set()
        self.selected = 0
        self.first = 0
        self.page = self.previous = 'home'
        self.message = tk.StringVar(root)
        self.state = ''
        self.pending = self.poll_id = None
        root.title(TITLE)
        root.configure(bg=PAPER)
        app_icon(root)
        root.protocol('WM_DELETE_WINDOW', self.close)
        x, y, w, h = work_area(root)
        ww, hh = self.logical
        if not dpi:
            ww = min(ww, w/self.scale-30)
            hh = min(hh, h/self.scale-58)
        self.w, self.h = self.u(ww), self.u(hh)
        root.geometry(f'{self.w}x{self.h}{x+max(0,(w-self.w)//2):+d}{y+max(0,(h-self.h)//2-10):+d}')
        root.minsize(min(self.w, self.u(790)), min(self.h, self.u(498)))
        super().__init__(root, scale=self.scale)
        self.pick = self.cv
        self.dnd = False
        if getattr(root, 'TkdndVersion', None):
            try:
                from tkinterdnd2 import DND_FILES
                self.pick.drop_target_register(DND_FILES)
                self.pick.dnd_bind('<<Drop>>', self.drop)
                self.dnd = True
            except (ImportError, AttributeError, tk.TclError):
                pass
        self.cv.bind('<Configure>', self._resize)
        root.bind('<Escape>', self.back)
        root.bind('<Left>', lambda e: self.switch(-1))
        root.bind('<Right>', lambda e: self.switch(1))
        root.bind('<Control-o>', self.browse)
        root.bind('<Destroy>', self._cleanup, add=True)
        self.paint()
        root.deiconify()
        # An explicit file and the saved session must never compete for the first job.
        if initial_path is not None:
            self.start(initial_path)
        elif (self.home / SESSION).is_file():
            self.run('读取上次的配装', lambda: recover(self.home, current=False), 'restore')
        self.poll_id = root.after(60, self.poll)

    def _cleanup(self, event):
        if event.widget is self.root:
            for token in (self.pending, self.poll_id):
                if token:
                    self.root.after_cancel(token)

    def _resize(self, e):
        if e.width < 100 or e.height < 100:
            return
        self.w, self.h = e.width, e.height
        if self.pending:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after(38, self.redraw)

    def redraw(self):
        self.pending = None
        self.paint()

    def show(self, page):
        if not self.busy:
            self.page = page
            self.paint(reset=True)

    def back(self, e=None):
        if self.busy:
            return
        if self.page in ('notices', 'help', 'check', 'error'):
            self.show(self.previous)
        else:
            self.show('home')

    def inspect(self, page):
        self.previous = self.page
        self.show(page)

    def close(self):
        if self.busy:
            self.message.set('本次计算结束后再关闭，避免丢失结果。')
            self.paint()
            return
        self.root.destroy()

    def run(self, title, job, purpose):
        if self.busy:
            return
        self.previous = self.page
        self.busy = True
        self.page = 'busy'
        self.purpose = purpose
        self.message.set(title)
        self.started = time.monotonic()
        self.paint(reset=True)

        def thread():
            try:
                result = job()
                self.mail.put(('ok', result))
            except Exception as exc:
                self.mail.put(('error', import_message(exc)))
        threading.Thread(target=thread, name='local-task', daemon=True).start()

    def poll(self):
        try:
            while True:
                stage, value = self.mail.get_nowait()
                if stage == 'step':
                    self.message.set(value)
                    self.paint()
                    continue
                self.busy = False
                if stage == 'error':
                    self.fail(value)
                elif self.purpose == 'check':
                    self.message.set(value)
                    self.show('check')
                else:
                    self.adopt(value)
                    self.show('home' if self.purpose == 'restore' else 'results')
        except Empty:
            pass
        if self.busy:
            t = time.monotonic()-self.started
            self.cv.itemconfig('time', text=f'已用 {t:.1f} 秒')
            x = self.ox + 325 + abs(t*120 % 620 - 310)
            self.cv.coords('progress', *self.pos((x-3, 363-self.offset)))
        if self.child is not None and self.child.poll() is not None:
            code = self.child.returncode
            self.child = None
            if code and self.root.state() == 'iconic':
                self.root.deiconify()
            if not self.busy:
                if code == 31:
                    self.fail('贴边空间不足，请缩小游戏窗口，在一侧留出至少 276 像素的宽度（按系统缩放增加），再打开侧栏（W01）')
                elif code == 32:
                    self.fail('发现多个游戏窗口，请只保留一个再打开侧栏（C21）')
                elif code == 33:
                    self.fail('贴边失败，请检查游戏窗口位置后重新打开侧栏（W02）')
                elif code:
                    self.fail('侧栏启动失败。请检查完整目录，关闭其他侧栏后重试（C30）')
                else:
                    self.paint()
        self.poll_id = self.root.after(64 if self.busy else 180, self.poll)

    def fail(self, text):
        self.message.set(text)
        if self.page not in ('busy', 'error'):
            self.previous = self.page
        self.show('error')

    def adopt(self, snapshot):
        self.snapshot = snapshot
        self.rank = snapshot.get('rank', 8)
        self.recent = len(snapshot['ours'])
        self.items = {item['id']: item for item in snapshot['account']['items']}
        self.copies = Counter(u['name'] for u in snapshot['account']['units'])
        self.selected = self.first = 0
        self.done.clear()

    def browse(self, event=None):
        from tkinter.filedialog import askopenfilename
        if self.busy:
            return
        path = askopenfilename(parent=self.root, title='选择平安志全量存档',
                               filetypes=[('JSON 存档', '*.json')])
        if path:
            self.start(path)

    def drop(self, e):
        if self.busy:
            return 'refuse_drop'
        paths = self.root.tk.splitlist(e.data)
        if len(paths) != 1:
            self.fail('一次请只拖入一个全量存档（I01）')
            return 'refuse_drop'
        self.start(paths[0])
        return 'copy'

    def start(self, path):
        self.run('正在打开存档', lambda: prepare(path, self.home, mode=self.mode, rank=self.rank,
                 progress=lambda s: self.mail.put(('step', s))), 'compute')

    def again(self):
        self.run('准备重新计算', lambda: calculate(self.snapshot, self.home,
                 progress=lambda s: self.mail.put(('step', s))), 'compute')

    def check(self):
        self.run('正在检查识别与决策组件', lambda: check_recognition(self.cpu), 'check')

    def open_coach(self):
        from duel_bridge import revision
        if self.child is not None:
            return
        try:
            if self.snapshot['revision'] != revision():
                self.fail('决策程序已更新。请按当前存档重新计算配装，再打开侧栏（B05）')
                return
            self.child = dispatch_coach(cpu=self.cpu)
            self.paint()
            # Leave the battlefield clear. Only restore on a launch error.
            if self.root.state() == 'normal':
                self.root.iconify()
        except (ValueError, OSError, PolicyError) as exc:
            self.fail(import_message(exc))

    def set_mode(self, name):
        self.mode = name
        self.paint()

    def set_rank(self, change):
        self.rank = max(1, min(8, self.rank+change))
        self.paint()

    def switch(self, delta):
        if self.page == 'results':
            self.select((self.selected+delta) % self.recent)

    def select(self, no):
        self.selected = no
        self.first = no // 8 * 8
        self.paint()

    def toggle(self):
        if self.selected in self.done:
            self.done.remove(self.selected)
        else:
            self.done.add(self.selected)
        self.paint()

    def toggle_cpu(self):
        self.cpu = not self.cpu
        self.paint()

    def paint(self, reset=False):
        dpi = self.fixed or scale_for(self.root)
        self.scale = min(dpi, self.w/1040)
        self.ox = round((self.w/self.scale-1040)/2)
        self.begin(1040, self.h/self.scale, 732, reset=reset)
        self.header()
        if self.page == 'home':
            self.welcome()
        elif self.page == 'import':
            self.importer()
        elif self.page == 'results':
            self.results()
        else:
            self.dialog()
        if self.ox:
            self.cv.move('all', self.u(self.ox), 0)
            self.hot[:] = [(x+self.ox, *v) for x, *v in self.hot]
            self.width += 2*self.ox
        self.end()

    def header(self):
        self.icon(59, 43, 'brand', INK, 38)
        self.text(89, 41, 'AlphaYYS', 25, INK, True, family=LATIN)
        self.card(219, 31, 84, 24, '#e2e9e3', 6)
        self.text(261, 42, 'V0.2 试用版', 12, MUTED, True, anchor='center')
        if self.page == 'busy':
            return
        if self.page in ('home', 'import', 'results'):
            if self.page != 'home':
                self.button(642, 23, 100, 40, '首页', self.back, icon='back', style='light', size=14)
            self.button(750, 23, 121, 40, '使用帮助', lambda: self.inspect('help'),
                        icon='info', style='light', size=14)
            self.button(885, 23, 115, 40, '运行自检', self.check, icon='test', style='paper', size=14)
        else:
            self.button(888, 23, 112, 40, '返回', self.back, icon='back', style='paper', size=14)

    def welcome(self):
        self.picture(40, 86, 960, 314)
        self.line((85, 144, 113, 144), GOLD, 2)
        self.text(124, 143, '斗 技 助 手', 14, GOLD, True)
        if not self.snapshot:
            self.text(83, 202, '为你的式神搭配御魂', 37, '#fffdf5', True)
            self.text(85, 257, '导入一份平安志存档，查看配装和实战建议。', 16, '#d2e9df')
            self.button(85, 300, 189, 54, '导入存档', lambda: self.show('import'),
                        style='gold', icon='next', right=True, size=18, radius=12)
        else:
            self.text(83, 202, '继续备战', 39, WHITE, True)
            self.text(85, 257, f'上次已配好 {self.recent} 套御魂。换过装备后，请重新导入。', 16, '#d2e9df')
            self.button(85, 300, 180, 54, '查看配装', lambda: self.show('results'),
                        style='gold', icon='next', right=True, size=17, radius=12)
            self.button(284, 300, 148, 54, '重新导入', lambda: self.show('import'),
                        style='on_dark', icon='import', size=16)
        self.text(41, 450, '三步开始斗技', 21, INK, True)
        self.card(40, 488, 960, 151, WHITE, 17, RULE)
        for i, (icon, title, a, b) in enumerate((
            ('import', '导入存档', '选择平安志全量导出的', '单个角色 JSON 文件。'),
            ('kit', '按清单穿戴', '每件御魂只分配一次。', '在游戏内逐套穿好并核对。'),
            ('coach', '打开侧栏', '从禁选到出招查看建议，', '由你亲自操作。'))):
            x = 40+320*i
            if i:
                self.line((x, 516, x, 611))
            self.card(x+24, 516, 49, 49, MINT, 14)
            self.icon(x+48.5, 540.5, icon, JADE, 28)
            self.text(x+90, 529, title, 18, INK, True)
            self.text(x+90, 568, a, 14, MUTED)
            self.text(x+90, 592, b, 14, MUTED)
        self.icon(50, 684, 'lock', MUTED, 18)
        self.text(69, 684, '只在本机处理存档  ·  免费使用', 14, MUTED)
        self.text(997, 684, '只看画面，给出建议，操作由你完成', 14, MUTED, anchor='e')

    def importer(self):
        self.text(41, 125, '导入存档', 31, INK, True)
        self.text(42, 176, '先选斗技模式，再放入一份平安志全量导出的 JSON 文件。', 16, MUTED)
        self.text(665, 142, '当前段位', 16, INK, True)
        self.button(758, 121, 47, 42, '−', lambda: self.set_rank(-1), style='paper', size=19)
        self.text(877, 142, '八段及以上' if self.rank == 8 else str(self.rank)+' 段', 15, JADE, True, anchor='center')
        self.button(953, 121, 47, 42, '+', (lambda: self.set_rank(1)) if self.rank < 8 else None,
                    style='paper' if self.rank < 8 else 'quiet', size=19)
        self.card(40, 217, 577, 433, WHITE, 18, RULE)
        self.text(71, 264, '斗技模式', 16, INK, True)
        for j, (key, label) in enumerate((('auto', '自动'), ('ordinary', '无禁选'), ('ban', '有禁选'))):
            self.button(188+j*133, 243, 124, 43, label, lambda k=key: self.set_mode(k),
                        style='main' if self.mode == key else 'paper', size=15,
                        icon='check' if self.mode == key else None)
        advice = {'auto': '可配齐 7 种式神时用有禁选模式，否则用无禁选模式。',
                  'ordinary': '无禁选模式至少要配齐 5 种不同的式神。',
                  'ban': '有禁选模式至少要配齐 7 种不同的式神。'}
        self.text(71, 319, advice[self.mode], 14, MUTED, maxw=520)
        area = self.card(69, 354, 519, 265, '#f0f7f3', 15, '#8cbcad')
        self.link(69, 354, 519, 265, self.browse, hover=(area, '#f0f7f3', '#e4f3eb'), label='拖放区域')
        self.icon(329, 413, 'file', JADE, 42)
        self.text(329, 467, '将 JSON 文件拖到这里' if self.dnd else '选择平安志 JSON 文件',
                  21, INK, True, anchor='center')
        self.button(228, 507, 202, 53, '选择文件', self.browse, icon='folder', size=17)
        self.text(329, 586, '选择后自动计算配装', 14, MUTED, anchor='center')
        self.card(641, 217, 359, 433, '#e6eeea', 18)
        self.text(672, 265, '还没有存档？', 20, INK, True)
        for i, (title, a, b) in enumerate((
            ('在平安志中导出', '使用桌面版或 MuMu 版，', '选择单个角色的「全量导出」。'),
            ('准备好式神和御魂', '需要六星、40 级、已觉醒的式神', '和六星 +15 的非弃置御魂。'),
            ('保留游戏内的原配装', '先保存当前御魂方案，方便还原。', '本程序不会替你更换装备。'))):
            y = 325+i*108
            self.circle(684, y, 13, WHITE)
            self.text(684, y-.5, str(i+1), 14, JADE, True, anchor='center', family=LATIN)
            self.text(712, y, title, 16, INK, True)
            self.text(712, y+31, a, 14, MUTED, maxw=265)
            self.text(712, y+53, b, 14, MUTED, maxw=265)
        self.icon(50, 686, 'lock', MUTED, 18)
        self.text(69, 686, '导入成功后，本机只保留最近一份去除账号标识的配装数据。', 14, MUTED)
        if self.snapshot:
            self.button(824, 666, 176, 40, '查看上次配装', lambda: self.show('results'),
                        style='light', icon='next', right=True, size=14)

    def card_label(self, card):
        from duel_advisor import card_name
        return card_name(card, self.copies)

    def page_cards(self, d):
        page = self.first+d*8
        if 0 <= page < self.recent:
            self.select(page)

    def results(self):
        ss = self.snapshot
        mode = '有禁选' if ss['account']['mode'] == 'ban' else '无禁选'
        self.text(40, 120, '配装结果', 29, INK, True)
        self.card(183, 104, 75, 32, MINT, 8)
        self.text(220.5, 120, mode, 14, JADE, True, anchor='center')
        band = '八段及以上' if self.rank == 8 else f'{self.rank} 段'
        self.text(275, 121, f'{band}  ·  {self.recent} 套  ·  {6*self.recent} 件无重复', 15, MUTED, maxw=233)
        if ss['notices']:
            self.button(522, 102, 119, 39, f'{len(ss["notices"])} 条提醒', lambda: self.inspect('notices'),
                        style='danger', icon='alert', size=13)
        self.button(656, 99, 132, 45, '重新计算', self.again, style='paper', icon='reset', size=14)
        self.button(802, 98, 198, 47, '打开斗技侧栏' if not self.child else '侧栏运行中',
                    self.open_coach if not self.child else None, icon='coach', size=16,
                    style='main' if not self.child else 'mint')
        self.card(40, 171, 233, 490, WHITE, 15, RULE)
        if self.recent > 8:
            self.text(59, 199, f'已核对 {len(self.done)} / {self.recent}', 13, MUTED, maxw=96)
            for i, step in enumerate((-1, 1)):
                enabled = 0 <= self.first+step*8 < self.recent
                text = '上页' if i == 0 else '下页'
                if enabled:
                    self.button(160+49*i, 183, 45, 32, text, lambda d=step: self.page_cards(d),
                                size=12, style='mint')
                else:
                    self.text(182.5+49*i,199,text,12,'#889b98',anchor='center')
        else:
            self.text(61, 199, '式神', 15, MUTED, True)
            self.text(251, 199, f'已核对 {len(self.done)} / {self.recent}', 13, MUTED, anchor='e')
        for i in range(self.first, min(self.recent, self.first+8)):
            c = ss['ours'][i]
            y, active = 224+53*(i-self.first), i == self.selected
            color = JADE if active else WHITE
            bg = self.card(50, y, 213, 48, color, 9)
            self.link(50, y, 213, 48, lambda n=i: self.select(n), label=self.card_label(c),
                      hover=(bg, color, JADE if active else '#ebf4ed'))
            if i in self.done:
                self.icon(73, y+24, 'done', GOLD if active else JADE, 19)
            else:
                self.text(73, y+24, f'{i+1:02}', 14, '#cdf0df' if active else MUTED, True,
                          anchor='center', family=LATIN)
            self.text(98, y+24, self.card_label(c), 16, WHITE if active else INK,
                      active, maxw=152)
        c = ss['ours'][self.selected]
        self.card(291, 171, 709, 490, WHITE, 15, RULE)
        self.text(314, 205, self.card_label(c), 23, INK, True, maxw=243)
        self.text(570, 206, c['soul'] + ('  ·  四件套' if c['suits'] else ''), 14, JADE, True, maxw=240)
        marked = self.selected in self.done
        self.button(832, 187, 146, 37, '已核对' if marked else '标为已核对', self.toggle,
                    icon='done' if marked else 'check', style='mint' if marked else 'paper', size=14)
        self.card(312, 239, 667, 68, '#eef5f1', 9)
        values = c['panel']
        for i, (k, title) in enumerate((('speed', '速度'), ('attack', '攻击'), ('hp', '生命'), ('defense', '防御'),
                                         ('crit', '暴击'), ('crit_damage', '暴击伤害'),
                                         ('effect_hit', '效果命中'), ('effect_resist', '效果抵抗'))):
            x = 354 + i*83
            v = values[k]+int(k == 'crit_damage')
            shown = f'{v*100:.1f}%' if i >= 4 else f'{v:.2f}'
            self.text(x, 258, title, 12, MUTED, anchor='center')
            self.text(x, 284, shown, 15, INK, True, maxw=80, anchor='center', family=LATIN)
        for x, name in ((314, '位置'), (363, '御魂'), (454, '主属性'), (597, '副属性'), (868, '导出时穿戴')):
            self.text(x, 332, name, 13, MUTED, True)
        self.line((314, 349, 976, 349))
        for j, ident in enumerate(ss['plan'][self.selected]['items']):
            y = 374 + 50*j
            piece = self.items[ident]
            self.card(315, y-13, 26, 26, MINT, 7)
            self.text(328, y-.5, str(piece['slot']), 15, JADE, True, anchor='center', family=LATIN)
            self.text(363, y-10 if 'single_attr' in piece else y, piece['name'], 14, INK, True, maxw=85)
            if 'single_attr' in piece:
                key, value = SINGLE[piece['single_attr']]
                short = STATS[key].replace('加成', '').replace('效果', '')
                self.text(363, y+10, '固有 '+short+f' {value:.0%}', 12, GOLD_INK, maxw=86)
            self.text(454, y, stat_text(piece['lines'][0]), 14, INK, maxw=135)
            for n, stat in enumerate(piece['lines'][1:]):
                self.text(597+(n % 2)*132, y-10+20*(n//2), stat_text(stat), 13, MUTED, maxw=127)
            owner = ss['owners'].get(ident)
            self.text(868, y, self.card_label(dict(zip(('name', 'copy'), owner))) if owner else '库存',
                      13, MUTED, maxw=110)
            if j < 5:
                self.line((314, y+25, 976, y+25))
        self.icon(50, 696, 'info', MUTED, 18)
        tip = '按位置、词条和导出时的穿戴者查找御魂，在游戏内穿好并核对面板，再打开侧栏。'
        if ss.get('draft_total', 0) > ss.get('draft_limit', 0):
            tip = '请先在游戏中穿好并核对。现装较多，选人只在配装单里推荐。已翻出的其他式神照常计入。'
        self.text(69, 696, tip, 14, MUTED, maxw=758)
        self.button(846, 675, 154, 41, '下一套', lambda: self.switch(1), style='paper', icon='next', right=True)

    def dialog(self):
        if self.page == 'busy':
            self.card(153, 183, 734, 351, WHITE, 19, RULE)
            self.icon(520, 254, 'kit', JADE, 48)
            self.text(520, 317, self.message.get(), 23, INK, True, maxw=670, anchor='center')
            self.line((325, 366, 715, 366), MINT, 6)
            self.cv.addtag_withtag('progress', self.line((325, 366, 405, 366), JADE, 6))
            self.text(520, 413, '已用 0.0 秒', 15, MUTED, anchor='center', tag='time')
            self.text(520, 466, '任务在本机运行，结束后会自动显示结果。', 15, MUTED, anchor='center')
        elif self.page in ('check', 'error'):
            msg = self.message.get()
            ok = self.page == 'check' and '自检通过' in msg
            title = '自检通过' if ok else '请检查运行环境' if self.page == 'check' else '需要处理'
            self.card(153, 145, 734, 420, WHITE, 19, RULE)
            self.icon(520, 215, 'done' if ok else 'alert', JADE if ok else '#b45027', 49)
            self.text(520, 277, title, 26, INK, True, anchor='center')
            self.block(520, 339, msg, 16, MUTED, 624, 28, anchor='center')
            if 'B05' in msg and self.snapshot:
                self.button(425, 464, 190, 51, '重新计算', self.again, icon='reset')
            elif self.page == 'check' or self.previous == 'results':
                self.button(425, 464, 190, 51, '返回', self.back, icon='back')
            else:
                self.button(425, 464, 190, 51, '重新选择存档', lambda: self.show('import'), icon='folder')
        elif self.page == 'help':
            self.text(41, 122, '使用帮助', 29, INK, True)
            self.card(40, 167, 960, 452, WHITE, 16, RULE)
            for i, (a, b, c) in enumerate((
                ('准备存档', '先在游戏里保存一套原配装。用平安志导出单个角色的全量 JSON。',
                 '无禁选至少需要 5 种、有禁选至少 7 种六星满级觉醒式神，每种配六件六星 +15 御魂。'),
                ('手动穿戴', '选择左侧式神，按右侧位置和词条查找装备。左右方向键可以换套。',
                 '同名编号按导出顺序排列。面板存在舍入差异，数值对不上时请先核对再穿下一套。'),
                ('使用侧栏', '将游戏设为窗口模式，屏幕一侧留出空位。进入禁选前打开侧栏，保持画面清晰。',
                 '遇到误识别，点「校正」核对式神。新一局如果未自动切换，可点「重置」。'),
                ('本机数据', '配装清单保存在程序旁的 private 文件夹，不要把它或存档发给别人。',
                 '关闭程序后删除该文件夹即可清除。不会改动导出的原文件。'))):
                y = 197+i*112
                self.text(71, y+19, a, 19, INK, True)
                self.text(215, y+4, b, 16, INK, maxw=740)
                self.text(215, y+39, c, 15, MUTED, maxw=740)
                if i < 3:
                    self.line((71, y+77, 965, y+77))
            self.button(40, 651, 234, 48, '兼容模式  ·  '+('已开' if self.cpu else '已关'), self.toggle_cpu,
                        icon='check' if self.cpu else 'test', style='mint' if self.cpu else 'paper')
            self.text(296, 675, '仅使用 CPU 识别文字。下一次启动侧栏或自检时生效。', 15, MUTED)
        elif self.page == 'notices':
            lines = list(dict.fromkeys(self.snapshot['notices']))
            self.text(41, 122, '本次未参与计算的内容', 26, INK, True)
            y = 190
            for msg in lines:
                self.icon(58, y, 'alert', GOLD_INK, 21)
                y = self.block(83, y, msg, 16, INK, 886, 25)+20
            self.content = max(self.content, y+95)
            self.button(40, y, 195, 46, '返回配装结果', self.back, icon='back')


def runtime_check(*, cpu_only=False):
    """Exercise the actual OCR, feature bank, application UI, and policy without a game."""
    from types import SimpleNamespace
    import windows_capture
    import numpy as np
    from duel_book import HEROES
    from duel_vision import Reader
    from coach_icons_full import data as state_data
    from vision_reference import bank
    from onnxruntime import get_available_providers
    t = make_window()
    try:
        reader = Reader(SimpleNamespace(ours=[], corrections=lambda _: ({}, None)), ROOT,
                        device='cpu' if cpu_only else 'auto')
        vision = reader.vision
        vision.ocr(np.zeros((112, 320, 3), dtype=np.uint8))
        digits = vision.ocr.verify_digits()
        with Brain() as policy:
            policy.ask('start', dict(training=False, practice=False))
            policy.finish(0)
        result = dict(references=bool(bank()), state_icons=bool(state_data()), skills=len(reader.coach.menu.art.rows),
                      portraits=len(vision.icons.vectors) if vision.icons else 0,
                      soul_vectors=len(vision.art.vectors), anchors=len(vision.templates),
                      kits=len(HEROES), tcl=t.tk.call('info', 'patchlevel'), drag=t.TkdndVersion,
                      capture=hasattr(windows_capture, 'WindowsCapture'), selected=vision.ocr.backend,
                      digits_ms=digits, fallback=bool(vision.ocr.fallback_reason),
                      providers=get_available_providers(), brain=True,
                      catalog=vision.tracker is not None and vision.draft is not None)
        path = ROOT / 'results/runtime-check.json'
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
        return 0 if all(result[k] for k in ('capture', 'catalog', 'kits', 'brain', 'references')) else 2
    finally:
        t.destroy()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if os.name == 'nt':
        from live_capture import dpi_mode
        dpi_mode()
    if args[:1] == ['--coach']:
        from duel_sidebar import main as sidebar
        return sidebar(args[1:])
    if args in (['--check-runtime'], ['--check-runtime', '--cpu']):
        return runtime_check(cpu_only='--cpu' in args)
    root = make_window()
    app = StartScreen(root, initial_path=args[0] if len(args) == 1 else None)
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
