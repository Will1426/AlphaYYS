"""Read-only live window. Inference never runs on Tk's message loop."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import queue
import threading
import time
import tkinter as tk

from duel_advisor import Match, Hint, ORDER, PICK, card_name, error_hint
from duel_book import HEROES, LEADERS
from duel_bridge import APP, PolicyError
from duel_inventory import exclusive, recover, prepared
from duel_ui import (Board, app_icon, scale_for, work_area, LATIN, DARK, INK, JADE,
                     MINT, GOLD, WHITE, PAPER, MUTED, RULE)

READY = Hint('scanning', '正在准备侧栏', '正在加载本地模型和识别特征。', '启动中')
PAUSED = Hint('paused', '已暂停', '不再读取画面。点「继续」恢复识别。')
LOST = Hint('unclear', '画面未更新', '请还原游戏窗口并保持画面可见，已清除上一条建议。')
LEVELS = {
    'advice': ('现在这样做', GOLD, INK, '#174d47', 'aim'),
    'scanning': ('正在识别', '#b2f2da', INK, '#174d47', 'scan'),
    'unclear': ('没看清', '#ffcf87', '#472d0c', '#563f29', 'alert'),
    'empty': ('没有建议', '#d4e2f7', '#263956', '#2a4254', 'info'),
    'error': ('出错', '#ffb9ab', '#652814', '#64362f', 'alert'),
    'paused': ('已暂停', '#d7dddd', '#2a4044', '#33494d', 'pause')
}


def percentage(value):
    if 0 < value < .001:
        return '<0.1%'
    if .999 < value < 1:
        return '>99.9%'
    return f'{value:.1%}'.replace('.0%', '%')


class Sidebar(Board):
    """Only overlays this application's own canvas. A correction list never opens over the game."""
    def __init__(self, root, snapshot=None, send=None, *, dpi=None, height=704):
        self.fixed = dpi
        self.ss = snapshot
        self.send = send or (lambda *args: None)
        self.hint = READY
        self.ideal = dpi or scale_for(root)
        self.w = round(352*self.ideal)
        self.h = round(height*self.ideal)
        self.paused = False
        self.modal = None
        self.pending = None
        self.entry = None
        self.last_update = 0
        self.last_pulse = None
        self.state_icons = None
        self.history = {}
        root.title('AlphaYYS  ·  斗技侧栏  V0.2')
        root.configure(bg=DARK)
        app_icon(root)
        root.geometry(f'{self.w}x{self.h}')
        super().__init__(root, bg=DARK, scale=self.ideal)
        self.cv.bind('<Configure>', self.resize)
        root.bind('<Escape>', self.back)
        root.bind('<Destroy>', self.dispose, add=True)
        self.paint()

    def resize(self, event):
        if event.width < 120 or event.height < 110:
            return
        self.w, self.h = event.width, event.height
        if self.pending:
            self.root.after_cancel(self.pending)
        self.pending = self.root.after_idle(self.redraw)

    def dispose(self, event):
        if event.widget is self.root and self.pending:
            self.root.after_cancel(self.pending)
            self.pending = None

    def redraw(self):
        self.pending = None
        self.paint()

    def render(self, hint):
        if self.paused and hint.state != 'error':
            return
        old = self.hint
        self.hint = hint
        self.last_update = time.monotonic()
        if hint.state == 'error':
            self.paused = False
            if self.modal:
                self.back()
        if not self.modal:
            if old != hint:
                self.paint()
            elif old.timer != hint.timer:
                self._timer()

    def _timer(self):
        clock = self.hint.timer
        self.cv.itemconfig('timer', text=f'{clock} 秒' if clock is not None else '')

    def pulse(self, now):
        if self.paused or self.modal or self.hint.state == 'error':
            return
        if self.last_update and now-self.last_update > 1.55 and self.hint.state == 'advice':
            self.render(LOST)
        phase = int(now*2) % 3
        if phase != self.last_pulse:
            self.last_pulse = phase
            for j in range(3):
                self.colorize('pulse'+str(j), '#aee6ce' if phase == j else '#416661')

    def pause(self):
        self.paused = not self.paused
        self.hint = PAUSED if self.paused else Hint('scanning', '正在恢复识别', '请保持游戏窗口可见。')
        self.send('pause', self.paused)
        self.paint()

    def restart(self):
        self.paused = False
        self.hint = READY
        self.send('reset')
        self.back()

    def back(self, event=None):
        if self.entry:
            self.entry.destroy()
            self.entry = None
        self.modal = None
        self.offset = 0
        self.focus_index = -1
        self.paint()

    def paint(self):
        self.scale = self.w/352
        h = self.h/self.scale
        if self.modal:
            self.editing(h)
            return
        # The action and controls remain pinned, even on a short monitor.
        self.begin(352, h)
        item = self.hint
        if item.slots or item.action_id:
            from duel_battle_ui import paint
            paint(self,h,LEVELS)
            self.end()
            return
        label, accent, fg, bg, icon = LEVELS[item.state]
        tight = h < 440
        assist = bool(item.missing or item.switches)
        short = assist and h < 338
        self.icon(28, 26, 'brand', '#285253', 26)
        self.text(50, 25, 'AlphaYYS', 17, '#ecf6ed', True, family=LATIN)
        self.card(215, 12, 122, 27, bg, 14)
        self.icon(235, 25.5, icon, accent, 16)
        self.text(283, 25, label, 13, accent, True, anchor='center')
        active = item.state == 'advice'
        if active and item.advice:
            self.rated_draft(item,h)
            self.end()
            return
        y = 52
        bottom = 175 if short else 211 if tight else 263
        self.card(14, y, 324, bottom-y, accent if active else bg, 15)
        head = item.phase or label
        if item.actor:
            head += '  ·  ' + item.actor
        if active and short and item.warning:
            head = item.warning
        if not active and head == label:
            head = '斗技侧栏'
        self.text(33, y+24, head, 14, fg if active else accent, True, maxw=220)
        self.text(319, y+24, f'{item.timer} 秒' if item.timer is not None else ' ',
                  14, fg if active else accent, True, anchor='e', tag='timer')
        if active:
            self.text(32, y+(55 if tight else 71), item.title, 30 if tight else 36,
                      INK, True, maxw=286)
            if item.target:
                ty = y+(91 if tight else 125)
                self.icon(44, ty, 'aim' if item.actor else 'kit', INK, 22)
                self.text(65, ty-1, item.target, 22 if tight else 24, INK, True, maxw=253)
            if item.alternatives and not item.target:
                self.text(33, y+(93 if tight else 126), '备选  ' + '、'.join(item.alternatives),
                          15, fg, maxw=285)
            if not short:
                self.line((33, bottom-44, 317, bottom-44), '#d5ae5e')
                if item.warning:
                    self.text(33, bottom-33, item.note, 13, '#4e4930', maxw=282)
                    self.text(33, bottom-13, item.warning, 14, '#843416', True, maxw=282)
                else:
                    self.text(33, bottom-22, item.note, 14, '#4e4930', maxw=282)
        else:
            self.text(32, y+(56 if tight else 69), item.title, 26 if tight else 28,
                      '#fffaf0', True, maxw=286)
            lines = self.wrap(item.note, 14, 284)
            gap = min(23, (bottom-y-(80 if tight else 100))/max(1, len(lines)))
            for j, line in enumerate(lines):
                self.text(33, y+(90 if tight else 112)+j*gap, line, min(14, gap*.78), '#eff7ef', maxw=283)
        top = bottom+12
        foot = h-66
        if assist:
            top = self.quick_actions(item, bottom+6, foot)
        if h >= 381:
            self.line((18, foot, 334, foot), '#305255')
        if foot-top > 93:
            self.table(top, foot-7)
        elif foot-top > 27:
            self.text(20, (top+foot)/2, balance(item) if item.fire is not None else '仅提供建议',
                      14, '#c9ded8')
            self.signal(foot-17)
        self.controls(h)
        self.end()

    def rated_draft(self, item, h):
        """Show only rates in the current policy response. Pin the first choice above all alternatives."""
        advice = item.advice
        compact = h < 510
        small = h < 395
        narrow = h < 345
        controls = bool(item.missing or item.switches)
        brief = narrow and controls
        foot = h-62
        self.text(177,26, f'{item.timer} 秒' if item.timer is not None else ' ',
                  13, '#c6dfd5', True, anchor='center', tag='timer')
        top = 52
        header = 70 if brief else 91 if small else 100 if compact else 128
        if item.warning and not narrow:
            header += 17 if small else 14
        self.card(14,top,324,header,GOLD,15)
        self.text(31,top+18,item.phase,14,INK,True)
        self.text(321,top+18,'推荐率',14,INK,True,anchor='e')
        row = top+(44 if small else 48 if compact else 59)
        self.text(29,row,item.title,24 if compact else 30,INK,True,maxw=202)
        self.text(322,row,percentage(advice.choices[0][1]),25 if compact else 29,
                  INK,True,anchor='e',family=LATIN,maxw=87)
        base = top+header
        if not compact:
            self.line((31,row+27,321,row+27),'#d5ae5e')
        if not brief:
            self.text(31,base-(32 if item.warning and not narrow else 17),item.note,
                      11 if small else 12 if compact else 13,'#504623',maxw=291)
        if item.warning:
            if narrow:
                self.text(178,top+18,item.warning,11,'#843416',True,anchor='center',maxw=133)
            else:
                self.text(31,base-12,item.warning,12,'#843416',True,maxw=291)
        top = base+(7 if compact else 10)
        step = 28 if compact else 34
        room = foot-top-(step+6 if controls else 0)
        others = advice.choices[1:3]
        pitch = min(31 if compact else 42, (room-6)/len(others))
        self.card(14,top,324,len(others)*pitch+6,'#193f43',12)
        for i,(name,rate) in enumerate(others):
            y = top+3+pitch*(i+.5)
            if i:
                self.line((30,y-pitch/2,322,y-pitch/2),'#315558')
            self.text(30,y,('第二推荐','第三推荐')[i],12 if compact else 13,'#99d5c9')
            self.text(94,y,name,15 if compact else 17,'#f2faf2',True,maxw=148)
            self.text(321,y,percentage(rate),16 if compact else 19,'#ffda86',True,
                      anchor='e',family=LATIN,maxw=74)
        top += len(others)*pitch+6
        if controls:
            top = self.quick_actions(item,top+5,foot,step=step)
        if foot-top >= 200:
            self.table(top+7,foot-5)
        elif foot-top >= 44:
            names = [s for s in item.picks[1] if s] if item.picks else []
            if names:
                parts = self.wrap('、'.join(names),13,234)
                y = top+(13 if len(parts)>1 and foot-top<56 else 22)
                self.text(22,y,'对方已选',13,'#ffb99f',True)
                for j,part in enumerate(parts):
                    self.text(91,y+19*j,part,13,'#d8e8e6',maxw=242)
        self.controls(h)

    def quick_actions(self, item, top, foot, step=36):
        actions = []
        if item.missing:
            key = item.missing[0]
            label = (f'{len(item.missing)} 位缺配装 · 仅据画面' if item.slots
                     else f'{len(item.missing)} 位未匹配 · 仅供参考')
            if not item.switches:
                label += '  ›  点此校正'
            actions.append((label, lambda key=key: self.choose(key), 'dark' if item.slots else 'gold'))
        for key, name, number, other, token in item.switches:
            label = f'{name} {number}→{other}号'
            if len(item.switches) == 1 and not item.missing:
                label = f'按{name} {number} 号计算  ·  切到 {other} 号'
            actions.append((label, lambda k=key,v=token: self.swap(k,v), 'dark'))
        compact = len(actions) > 1
        rows = min((len(actions)+1)//2, max(1, int((foot-top)/step)))
        for j, (label, fn, style) in enumerate(actions[:2*rows]):
            x = 14+(166*(j%2) if compact else 0)
            w = 158 if compact else 324
            self.button(x, top+step*(j//2), w, step-4, label, fn, style=style,
                        size=12 if step<36 else 13 if compact else 14, radius=8)
        return top+rows*step

    def swap(self, key, value):
        self.send('correct', key, value)
        self.hint = Hint('scanning', '正在重新核对', '已切换这只式神的配装。')
        self.paint()

    def controls(self, h):
        y = h-52
        for i, (text, fn, symbol) in enumerate((
                ('校正', self.correct, 'edit'), ('重置', self.restart, 'reset'),
                ('重试', self.restart, 'reset') if self.hint.state == 'error' else
                ('继续', self.pause, 'play') if self.paused else ('暂停', self.pause, 'pause'))):
            self.button(14+i*111, y, 102, 39, text, fn, icon=symbol, size=14,
                        style='mint' if i == 2 and (self.paused or self.hint.state == 'error') else 'dark')

    def signal(self, y):
        if self.hint.state in ('paused', 'error'):
            return
        for j in range(3):
            k = self.circle(302+12*j, y, 2.9, '#aee6ce' if j == 0 else '#416661')
            self.cv.addtag_withtag('pulse'+str(j), k)

    def table(self, top, bottom):
        item = self.hint
        battle = bool(item.slots)
        n = 6
        height = bottom-top
        if height < 185 or not (item.picks or battle):
            self.text(22, top+24, balance(item) if item.fire is not None else '本地识别',
                      15, '#ddede7', True)
            self.signal(top+24)
            if height >= 85:
                self.text(22, top+61, '只看画面，操作由你完成。', 14, '#aec9c6')
            if height >= 152:
                self.line((22, top+92, 330, top+92), '#305255')
                self.text(22, top+121, '状态特征  ·  '+self.feature_label(), 14, '#b8ceca')
            if height >= 212:
                self.block(22, top+164, '将游戏设为窗口模式，在屏幕一侧留出空位。识别有误时点下方「校正」。',
                           14, '#b8ceca', 300, 23)
            return
        extended = height >= 275
        gap = min(53, (height-(81 if extended else 32))/n)
        positions = {k: (name, alive, hp) for k, name, alive, hp in item.slots}
        self.text(23, top+16, '我方', 14, '#95e5c5', True)
        self.text(329, top+16, '对方', 14, '#ffb99f', True, anchor='e')
        if item.fire is not None:
            self.text(176, top+16, balance(item), 14, '#b8d5d1', True, anchor='center')
        else:
            self.text(176, top+16, '翻牌顺序', 13, '#adc4c3', anchor='center')
        for j in range(n):
            y = top+35+(j+.5)*gap
            number = '师' if j == 5 and battle else '禁' if j == 5 else str(j+1)
            self.text(176, y-.5, number, 13, '#a5bfbb', True, anchor='center')
            for side in (0, 1):
                x = 15+179*side
                slot = ORDER[side*6+j]
                if battle:
                    name, alive, health = positions.get(slot, (None, True, None))
                else:
                    team = item.picks[side]
                    name = (item.bans[side] if len(item.bans) > side else None) if j == 5 else team[j]
                    alive, health = True, None
                label = name or '—'
                target = item.seat == slot
                condition = dict(item.conditions).get(slot)
                if condition:
                    label = condition + (' · ' + name if name and len(name)+len(condition) <= 6 else '')
                elif not alive:
                    label = label+'  ·  倒下'
                color = '#e3f2ed' if alive else '#97acae'
                if target:
                    self.card(x, y-gap*.44, 143, gap*.88, '#42554a', 7, '#bca666')
                    color = GOLD
                    self.icon(x+14, y, 'aim', GOLD, 15)
                tx = x+25 if target else x+6
                pct = min(max(0., health), 1.) if health is not None and alive else None
                bar = pct is not None and gap >= 33
                self.text(tx, y-4 if bar else y, label, 14 if gap < 35 else 15, color,
                          target or (name == item.actor and not side), maxw=x+139-tx)
                if bar:
                    self.card(tx, y+9, x+134-tx, 3, '#355358', 1.5)
                    if pct:
                        self.card(tx, y+9, (x+134-tx)*pct, 3, '#6ddbb1' if not side else '#ed9b80', 1.5)
        if extended:
            self.signal(bottom-17)
            text = f'第 {item.turn} 回合' if item.turn else '按翻牌顺序排列'
            self.text(21, bottom-17, text, 13, '#b2cfca', maxw=114)
            if self.state_icons is not None:
                self.text(148, bottom-17, '状态识别  ·  '+self.feature_label(), 12, '#a6c7c0', maxw=146)

    def feature_label(self):
        return '加载中' if self.state_icons is None else '完整特征' if self.state_icons else '基础特征'


    def correct(self):
        self.modal = 'seats'
        self.offset = self.page = 0
        self.focus_index = -1
        self.paint()

    def choose(self, key):
        from tkinter import StringVar
        self.modal = 'choices'
        self.offset = self.page = 0
        self.focus_index = -1
        self.key = key
        if key.endswith('-4'):
            self.options = [(n, n) for n in LEADERS]
        else:
            self.options = []
            if self.ss and key.startswith('ally-') and key != 'ally-ban':
                copies = Counter(u['name'] for u in self.ss['account']['units'])
                planned = {u['id'] for u in self.ss['ours']}
                for u in prepared(self.ss):
                    prefix = '' if u['id'] in planned else '现装 · '
                    self.options.append((prefix+card_name(u, copies)+'  ·  '+u['soul'], u['id']))
            self.options.extend((n, n) for n in sorted(HEROES))
        self.query = StringVar(self.root)
        self.entry = tk.Entry(self.cv, bd=0, bg=WHITE, fg=INK, font=self.face(16),
                              textvariable=self.query, insertbackground=JADE)
        self.query.trace_add('write', self.search)
        self.entry.bind('<Return>', self.confirm)
        self.entry.bind('<Escape>', self.exit_search)
        self.paint()
        self.entry.focus_set()

    def search(self, *args):
        self.page = 0
        self.offset = 0
        self.paint()

    def exit_search(self, e=None):
        if self.entry:
            self.entry.destroy()
            self.entry = None
        self.correct()
        return 'break'

    def confirm(self, e):
        if len(self.filtered) == 1:
            self.apply(self.filtered[0][1])
        return 'break'

    def page_by(self, step):
        self.page += step
        self.paint()

    def apply(self, value):
        self.send('correct', self.key, value)
        self.hint = PAUSED if self.paused else Hint('scanning', '正在重新核对', '已更新本局校正。')
        self.back()

    def editing(self, height):
        self.begin(352, height, 573 if self.modal == 'seats' else 603)
        self.text(18, 29, '校正本局', 20, WHITE, True)
        self.button(252, 12, 84, 36, '返回', self.exit_search if self.entry else self.back,
                    style='dark', size=14, icon='back')
        if self.modal == 'seats':
            self.text(19, 75, '按翻牌顺序选择要修改的位置。', 14, '#c3dad3')
            slots = {k: n for k, n, *_ in self.hint.slots}
            for i, camp in enumerate(('ally', 'enemy')):
                x = 15+i*181
                self.text(x+70, 117, ('我方', '对方')[i], 15, ('#95e5c5', '#ffc3aa')[i], True, anchor='center')
                for j, n in enumerate((*PICK, 4, 'ban')):
                    key = f'{camp}-{n}'
                    name = slots.get(key)
                    if not name and j < 5 and self.hint.picks:
                        name = self.hint.picks[i][j]
                    if j == 6 and self.hint.bans:
                        name = self.hint.bans[i]
                    tag = ('师' if j == 5 else '禁' if j == 6 else str(j+1))
                    self.button(x, 140+53*j, 141, 44, tag+'  '+(name or '待确认'), lambda k=key: self.choose(k),
                                style='dark', size=14)
            self.text(176, 540, '重置或进入下一局时清除校正。', 13, '#adc9c4', anchor='center')
        else:
            camp, k = self.key.split('-')
            side = '我方' if camp == 'ally' else '对方'
            which = '禁用' if k == 'ban' else '阴阳师' if k == '4' else f'第 {PICK.index(int(k))+1} 手'
            self.text(19, 75, side+'  ·  '+which+'  ·  搜索名字', 14, '#c3dad3')
            self.card(15, 98, 322, 43, WHITE, 9)
            self.entry.configure(font=self.face(16))
            self.cv.create_window(*self.pos((28, 119)), width=self.u(290), height=self.u(30),
                                  window=self.entry, anchor='w')
            self.button(15, 155, 322, 40, '取消此处校正，恢复自动识别', lambda: self.apply(None), style='mint', size=14)
            text = self.query.get().strip()
            self.filtered = [option for option in self.options if text in option[0]]
            pages = max(1, (len(self.filtered)+6)//7)
            self.page = min(pages-1, max(0, self.page))
            if not self.filtered:
                self.text(176, 264, '没有匹配的名字，请换一个字。', 14, WHITE, anchor='center')
            for j, (label, uid) in enumerate(self.filtered[7*self.page:7*self.page+7]):
                self.button(15, 209+j*45, 322, 39, label, lambda k=uid: self.apply(k), size=14, style='dark')
            self.text(176, 555, f'{self.page+1} / {pages}', 14, WHITE, anchor='center')
            if self.page:
                self.button(15, 535, 98, 41, '上一页', lambda: self.page_by(-1), size=14, style='dark')
            if self.page+1 < pages:
                self.button(239, 535, 98, 41, '下一页', lambda: self.page_by(1), size=14, style='dark')
        self.end()


def balance(item):
    if item.burnt:
        return f'金火 {item.fire}  ·  义火 {item.burnt}'
    return f'鬼火  {item.fire}'


def area_for(game, monitors):
    """All four sides of the whole framed window must be clear, including on mixed DPI."""
    from coach_dock import dock_rect, overlap
    for width in (370, 346, 322, 300, 276):
        box = dock_rect(game, monitors, width=width, min_height=360)
        if box and not overlap(box, game) and box[3]-box[1] >= 1.28*(box[2]-box[0]):
            return box
    # A full-width window close to the taskbar can still leave space above it.
    for width in (370, 346, 322, 300, 276):
        for monitor in monitors:
            left, top, right, bottom = monitor.get('work', monitor['rect'])
            scale = monitor.get('scale') or 1.
            w, low = round(width*scale), round(360*scale)
            if right-left < w or not top + low <= game[1] <= bottom:
                continue
            h = min(max(low, game[3]-game[1]), game[1]-top)
            if h>=1.28*w:
                x = max(left, min(game[0], right-w))
                return (x, game[1]-h, x+w, game[1])
    return None


CLOSED = Hint('scanning', '正在重新查找', '游戏窗口已关闭或隐藏（C14）')
NO_POSITION = Hint('unclear', '正在重试贴边', '获取窗口位置失败，正在重试（W02）')


def received_hint(hint, description):
    """Only a fresh, decoded frame can confirm the capture method."""
    if hint.state != 'scanning' or hint.title != '等待斗技画面':
        return hint
    lines = ['正在等翻牌或战斗（C08）']
    if description.get('method', '').startswith('PrintWindow'):
        lines.append('正在使用兼容采集（C09）')
    elif description.get('system_defaults'):
        lines.append('使用系统默认采集设置（C16）')
    return replace(hint, title='已连上游戏', phase='已收到画面', note='\n'.join(lines))


def recognition_hint(hint, label):
    """Show the effective provider only while waiting. Preserve actionable warnings."""
    if not label or hint.state not in ('scanning', 'unclear') or hint.action_id:
        return hint
    if hint.slots:
        if 'G04' in label and not (hint.warning or hint.buttons):
            return replace(hint, warning=label)
        return hint
    return replace(hint, note=(hint.note + '\n' if hint.note else '') + '文字识别  ·  ' + label)


def capture_hint(status):
    if 'C01' in status or 'C20' in status:
        return Hint('scanning', '等待游戏窗口', status)
    if 'C02' in status or 'C04' in status or 'C15' in status or 'C22' in status:
        return Hint('unclear', '等待清晰画面', status)
    if 'C21' in status:
        return Hint('error', '发现多个游戏窗口', '请只保留一个游戏窗口，然后点「重试」。')
    return Hint('error', '画面读取失败', status)


class Live:
    """Single latest frame, timestamped before recognition. No capture or user data on disk."""
    def __init__(self, device, home=APP, source_factory=None):
        self.device, self.home = device, Path(home)
        self.factory = source_factory
        self.snapshot = None
        self.inbox = queue.Queue()
        self.stopped = threading.Event()
        self.latest = None
        self.target = None
        self.source = None
        self.epoch = 0
        self.generation = 0
        self.icons = None
        self.recognition = ''
        self.worker = threading.Thread(target=self.loop, name='vision', daemon=True)

    def send(self, *args):
        self.epoch += 1
        self.inbox.put((self.epoch, *args))

    def output(self, hint, when=None):
        hint = recognition_hint(hint, self.recognition)
        self.latest = (self.generation, hint, time.monotonic() if when is None else when)

    def close(self):
        self.stopped.set()
        self.inbox.put((0, 'stop'))
        self.worker.join(timeout=2.5)

    def loop(self):
        while not self.stopped.is_set():
            try:
                with exclusive(self.home):
                    self.run()
            except Exception as exc:
                from duel_inventory import ExportError
                if isinstance(exc, (ExportError, PolicyError)):
                    h = Hint('error', '请检查配装', str(exc))
                else:
                    h = error_hint(exc)
                self.output(h)
                while not self.stopped.is_set():
                    self.generation, cmd, *_ = self.inbox.get()
                    if cmd == 'reset':
                        self.output(READY)
                        break
                    self.output(h)

    def run(self):
        from live_capture import WindowSource
        from duel_vision import Reader, HZ
        from coach_icons_full import data
        self.snapshot = recover(self.home)
        if not self.snapshot:
            raise PolicyError('请从首页导入平安志全量存档，生成配装后再打开侧栏（I01）')
        source = self.source = (self.factory or WindowSource)(hz=HZ)
        source.coach = True
        match = Match(self.snapshot)
        paused = False
        try:
            self.recognition = ''
            self.output(READY)
            reader = Reader(match, self.home, device=self.device)
            self.recognition = reader.vision.ocr.label
            self.output(READY)
            self.icons = bool(data())
            match.start()
            origin = time.monotonic()
            next_at = origin
            generation = None
            previous = None
            while not self.stopped.is_set():
                try:
                    delay = max(0., next_at-time.monotonic())
                    self.generation, action, *args = self.inbox.get(timeout=.3 if paused else delay)
                except queue.Empty:
                    action = None
                if self.stopped.is_set():
                    break
                if action == 'pause':
                    paused = args[0]
                    if paused:
                        source.close()
                        self.output(PAUSED)
                    else:
                        self.output(Hint('scanning', '正在恢复识别'))
                if action == 'reset':
                    return
                if action == 'correct':
                    match.correct(*args)
                if paused or not self.inbox.empty():
                    continue
                now = time.monotonic()
                next_at = now + 1/HZ
                image, status = source.read(now)
                if source.identity:
                    self.target = source.description.get('root_hwnd')
                if image is None:
                    self.output(capture_hint(status))
                    reader.vision.capture_gap(now-origin, black='C03' in status)
                    next_at = max(next_at, now+.42)
                    continue
                if generation is not None and generation != source.generation:
                    match.close()
                    match = Match(self.snapshot)
                    self.recognition = ''
                    self.output(READY)
                    reader = Reader(match, self.home, device=self.device)
                    self.recognition = reader.vision.ocr.label
                    match.start()
                generation = source.generation
                stamp = source.image_stamp if source.image_stamp is not None else now
                if previous is not None and stamp <= previous:
                    if now-previous > .9:
                        self.output(LOST)
                    continue
                previous = stamp
                if stamp < now-1.25:
                    self.output(LOST)
                    continue
                if hasattr(reader.coach, 'push_rail'):
                    source.feed_rail(reader.coach, stamp-origin, True)
                _, hint = reader.step(image, max(0, stamp-origin))
                self.recognition = reader.vision.ocr.label
                if time.monotonic()-stamp > 1.85 and hint.state == 'advice':
                    hint = LOST
                self.output(received_hint(hint, source.description), stamp)
        finally:
            source.close()
            match.close()


class Host:
    """Never resize, reposition or activate the source window."""
    def __init__(self, root, live, desktop):
        self.root, self.live, self.desktop = root, live, desktop
        self.ui = Sidebar(root, send=live.send)
        self.box = self.last = self.game = None
        self.notice = None
        self.rc = 0
        self.tick_id = None
        self.next_place = self.refresh = 0.
        self.displays = []
        self.target = None
        root.protocol('WM_DELETE_WINDOW', self.close)
        # Setting resizable(False, False) on Win32 pins the outer window to
        # its old DPI size even when SetWindowPos supplies a safe new rectangle.
        root.resizable(True, True)
        root.minsize(160, 190)

    def position(self, now):
        from coach_dock import place_native
        if now >= self.refresh:
            self.displays = self.desktop.displays()['monitors']
            self.refresh = now+3.
            self.game = None
        hwnd = self.live.target or self.target
        minimized = hwnd and self.desktop.u.IsIconic(hwnd)
        rect = self.desktop.outer(hwnd) if hwnd and not minimized else None
        if rect and (rect[0] >= rect[2] or rect[1] >= rect[3]):
            rect = None
        self.notice = None
        if hwnd and not self.desktop.u.IsWindowVisible(hwnd):
            self.notice = CLOSED
        elif hwnd and not minimized and not rect:
            self.notice = NO_POSITION
        if not rect:
            if not self.box:
                left, top, width, height = work_area(self.root)
                k = self.ui.ideal
                w, h = round(370*k), min(height, round(738*k))
                x, y = left+width-w, top+(height-h)//2
                self.box = (x, y, x+w, y+h)
                place_native(self.desktop, self.root, self.box)
            return True
        if self.game == rect and self.box:
            own = self.desktop.outer(self.desktop.u.GetAncestor(self.root.winfo_id(), 2))
            if own == self.box:
                return True
        self.game = rect
        self.box = area_for(rect, self.displays)
        if not self.box:
            return False
        place_native(self.desktop, self.root, self.box)
        return True

    def run(self):
        try:
            pair = self.desktop.locate()
            self.target = pair[0].hwnd if pair else None
        except ValueError:
            return 32
        except OSError:
            return 33
        self.root.update_idletasks()
        try:
            if not self.position(time.monotonic()):
                return 31
        except OSError:
            return 33
        self.root.deiconify()
        self.root.attributes('-topmost', True)
        self.live.worker.start()
        self.tick()
        try:
            self.root.mainloop()
        finally:
            self.live.close()
        return self.rc

    def tick(self):
        now = time.monotonic()
        if now >= self.next_place and self.root.state() != 'iconic':
            try:
                if not self.position(now):
                    self.rc = 31
                    self.close()
                    return
            except OSError:
                self.rc = 33
                self.close()
                return
            self.next_place = now+.12
        latest = self.live.latest
        if self.notice and (latest is None or latest[1].state not in ('error', 'paused')):
            # Invalidate the old suggestion even if the last frame is still in the queue.
            self.last = latest
            notice = recognition_hint(self.notice, getattr(self.live, 'recognition', ''))
            if self.ui.hint != notice:
                self.ui.render(notice)
        elif latest is not None and self.last is not latest:
            self.last = latest
            version, hint, stamp = latest
            self.ui.ss = self.live.snapshot
            self.ui.state_icons = self.live.icons
            if version == self.live.epoch:
                self.ui.render(LOST if hint.state == 'advice' and now-stamp > 1.9 else hint)
        self.ui.pulse(now)
        self.tick_id = self.root.after(24, self.tick)

    def close(self):
        self.live.stopped.set()
        if self.tick_id:
            self.root.after_cancel(self.tick_id)
        self.root.destroy()


def main(args):
    from live_capture import Desktop
    device = 'cpu' if 'cpu' in args else 'auto'
    root = tk.Tk()
    root.withdraw()
    host = Host(root, Live(device), Desktop())
    try:
        return host.run()
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass

