"""Opaque, focus-independent draft and battle boards for the coach's own desktop window."""
import os
from pathlib import Path
from time import monotonic

from arena_seats import FLOOR
from coach_dock import WindowFonts, dock_rect, pixel_size, place_native
from coach_state import display_percent, target_label, vital, ordered_cards
from coach_commanders import PRESETS
from draft_advisor import MODES
from live_capture import Desktop
from match_tracker import FLOOR_PICK
from shikigami_registry import registry
from strategy_local import ROOT, document, update_local_settings

from coach_theme import BG, PANEL, INK, DIM, GOLD, BLUE, RED
MODE_LABEL={"auto":"自动","ban":"名士有 Ban","ordinary":"普通无 Ban"}
FONT_PERCENTS=(75,100,125,150,175,200)
SPECIAL_INITIALS = {"阎":"y","禅":"c","骷":"k","髅":"l","珏":"j","麓":"l","泷":"l","珑":"l",
                    "纺":"f","胧":"l","缚":"f","卑":"b","幡":"f","祢":"n","祸":"h","霄":"x",
                    "烬":"j","箓":"l","绮":"q","霁":"j","镰":"l","鼬":"y","鸩":"z","曦":"x","餮":"t"}
PINYIN_BOUNDS=(1601,1637,1833,2078,2274,2302,2433,2594,2787,3106,3212,3472,3635,3722,3730,3858,4027,4086,4390,4558,4684,4925,5249)


def review_skills(item):
    """A correction can contradict the live button detector, including in old archives."""
    actor=item["actor"]
    rec=item["recommended"]
    known=list(PRESETS.get(actor,()))
    if actor in registry.names:
        known.extend(s["name"] for s in sorted(registry.skills_of(actor),key=lambda s:s["slot"])
                     if s["kind"] in ("basic","active"))
    known.extend((*rec.get("skills",()),rec.get("skill"),item.get("actual",{}).get("skill")))
    return tuple(dict.fromkeys(s for s in known if s))


def review_no_target(actor,name):
    if actor not in registry.names:
        return False
    return any(s["name"]==name and (s.get("selection_scope") or s["scope"]) in
               ("field","self","all_allies","all_enemies") for s in registry.skills_of(actor))


def review_context(item):
    details=item["recommended"].get("diagnostics") or {}
    lines=[]
    gust=details.get("gust")
    if gust:
        lines.append(("敌方" if gust["side"]=="enemy" else "我方")+"神乐可能疾风 → "+gust["unit"])
    shields=[s for k,s in details.get("shields",{}).items() if k.startswith("enemy-") and s["ratio"]>0]
    if shields:
        measured=sum(s["source"]=="当前读条" for s in shields)
        lines.append(f"敌方有盾 {len(shields)} 人，读到 {measured} 人，估算 {len(shields)-measured} 人")
    if "seal_ready" in details:
        lines.append("积重难返"+("已锁" if 2 in details.get("disabled",()) else
                     "已亮起" if details["seal_ready"] else "未确认亮起"))
    for proxy in details.get("models",{}).values():
        lines.append(f"{proxy['seen']} 按 {proxy['model']} 近似推演")
    scores=[f"{c['unit']} {c['value']:.1%}" for c in details.get("candidates",()) if c.get("unit")]
    if len(scores)>1:
        lines.append("同技能模拟估值　"+" · ".join(scores))
    return "\n".join(lines)


def initials(text):
    letters="abcdefghjklmnopqrstwxyz"
    parts=[]
    for ch in text.lower():
        if ch in SPECIAL_INITIALS:
            parts.append(SPECIAL_INITIALS[ch])
        elif ch.isascii():
            parts.append(ch)
        else:
            try:
                code=ch.encode("gb2312")
                pos=(code[0]-160)*100+code[1]-160
            except (UnicodeEncodeError,IndexError):
                continue
            parts.append(next((v for i,v in reversed(list(zip(PINYIN_BOUNDS,letters))) if i<=pos),""))
    return "".join(parts)


def search(labels,query):
    q=query.strip().lower()
    def rank(label):
        if q in label.lower() or q in initials(label):
            return 0
        it=iter(label.lower())
        return 1 if all(c in it for c in q) else 2
    return [n for n in sorted(labels,key=rank) if rank(n)<2]


def picker(root, title, entries, select):
    import tkinter as tk
    from tkinter import ttk
    # An in-window editor stays inside the sidebar even on a packed desktop.
    frame=ttk.Frame(root,padding=12,relief="solid",borderwidth=1)
    frame.place(relx=.04,rely=.09,relwidth=.92,relheight=.78)
    ttk.Label(frame,text=title).pack(anchor="w")
    query=tk.StringVar(frame)
    entry=ttk.Entry(frame,textvariable=query)
    entry.pack(fill="x",pady=6)
    box=tk.Listbox(frame,exportselection=False,activestyle="dotbox")
    def refresh(*_):
        box.delete(0,"end")
        for label in search(entries,query.get()):
            box.insert("end",label)
        if box.size():
            box.selection_set(0)
    def commit(*_):
        if box.curselection():
            label=box.get(box.curselection()[0])
            select(entries[label])
            frame.destroy()
    query.trace_add("write",refresh)
    entry.bind("<Return>",commit)
    box.bind("<Return>",commit)
    box.bind("<Double-Button-1>",commit)
    actions=ttk.Frame(frame)
    actions.pack(side="bottom",fill="x")
    box.pack(fill="both",expand=True)
    for col,(label,command) in enumerate((("确认",commit),("清空",lambda:(select(""),frame.destroy())),
                                          ("自动",lambda:(select(None),frame.destroy())),("关闭",frame.destroy))):
        actions.columnconfigure(col,weight=1,uniform="actions")
        ttk.Button(actions,text=label,width=1,command=command).grid(row=0,column=col,sticky="ew")
    refresh()
    entry.focus_set()
    return frame


def estimate_percent(choice, uncertain=False):
    score = choice.get("score")
    count = choice.get("samples", 0)
    if score is None or not count:
        return None
    return display_percent(score, count)


def draft_prefix(cards,index):
    card=cards[index]
    if estimate_percent(card) is None:
        return "待评估"
    if card.get("tag","").startswith("固定底盘"):
        return "固定首发"
    planned=any(c.get("tag","").startswith("策略优先·") for c in cards)
    if card.get("tag","").startswith("策略优先·"):
        return "翻牌建议"
    high=max(c["score"] for c in cards if estimate_percent(c) is not None)
    if card["score"]!=high:
        return "备选"
    leaders=[n for n,c in enumerate(cards) if estimate_percent(c) is not None and c["score"]==high]
    if index!=leaders[0]:
        return "并列最高"
    if planned:
        return "估值最高"
    if index:
        return "模拟最高"
    return "同分首选" if len(leaders)>1 else "首选"


def card_name(card):
    return card.get("species") or card["label"].split("[",1)[0].split("［",1)[0].strip()


def estimate_text(choice, *, pending=False, uncertain=False):
    if pending:
        return "计算中"
    percent = estimate_percent(choice, uncertain)
    if percent is None:
        return "暂无估值"
    count = choice.get("samples", 0)
    low = count < 64 or uncertain
    value = f"约{percent}%"
    return value + (f"（{count}局·低置信）" if low else f"（{count}局）")


def battle_estimate(choice, result):
    return estimate_text(choice, uncertain=result.get("missing_enemies") or result.get("rollouts",0)<64)


def arena_positions(w,h,camera):
    points={}
    near="enemy" if camera=="enemy_near" else "ally"
    for side in ("enemy","ally"):
        direction=1 if side==near else -1
        for i,(x,y) in enumerate(FLOOR,1):
            points[f"{side}-{i}"]=(w*(.5+direction*.198*x),h*((.69 if side==near else .25)+direction*.25*y))
    return points


def board(canvas, view, font_percent=100, dpi=96):
    canvas.delete("all")
    w,h=max(220,canvas.winfo_width()),max(230,canvas.winfo_height())
    head=h*.66
    slots,mark,result=view["slots"],view["mark"],view["result"]
    pos=arena_positions(w,head,view.get("camera"))
    scale=font_percent/100
    size=min(w*.078,head*.10,w*.045*scale,head*.065*scale)
    def text(x,y,value,color=INK,font=9,**opts):
        return canvas.create_text(x,y,text=value,fill=color,font=("Microsoft YaHei UI",pixel_size(font,dpi,font_percent)),**opts)
    def keep_inside(item):
        bounds=canvas.bbox(item)
        if isinstance(bounds,tuple):
            left,_,right,_=bounds
            canvas.move(item,max(0,6-left)+min(0,w-6-right),0)
    for side,color in (("enemy",RED),("ally",BLUE)):
        group=[(k,v) for k,v in pos.items() if k.startswith(side+"-")]
        ys=[p[1] for _,p in group]
        if mark.get("area")==side:
            canvas.create_rectangle(3,min(ys)-size-6,w-3,max(ys)+size+8,outline=GOLD,width=3)
        text(5,min(ys)-size+2,"我方" if side=="ally" else "敌方",color,8,anchor="nw")
        for k,(x,y) in group:
            s=slots.get(k,{})
            picked=mark.get("target")==k
            if s.get("life")=="dead":
                canvas.create_oval(x-size,y-size,x+size,y+size,fill="#302f35",outline=GOLD if picked else "#bcc0c5",
                                   dash=() if picked else (3,2),width=4 if picked else 2)
                n=int(k.split("-")[1])
                number="师" if n==4 else str(FLOOR_PICK[n])
                tint=GOLD if picked else "#ffffff"
                text(x-size*.36,y,"复" if picked else "✕",tint,9)
                text(x+size*.38,y,number,tint,9)
                continue
            fill=PANEL
            canvas.create_oval(x-size,y-size,x+size,y+size,fill=fill,outline=GOLD if picked else color,width=4 if picked else 1)
            if view.get("actor_slot")==k and view.get("side")=="ally":
                text(x,y-size-1,"▼",BLUE,8,anchor="s")
            for field,rad,tint in (("hp",size-2,"#87cb96"),("shield",size+3,"#ffffff")):
                val,source=vital(s,field)
                if val is not None and val>0:
                    canvas.create_arc(x-rad,y-rad,x+rad,y+rad,start=90,extent=-min(.999,val)*360,style="arc",outline=tint,width=2,
                                      dash=(2,3) if source=="估算" else ())
            n=int(k.split("-")[1])
            text(x,y,"师" if n==4 else str(FLOOR_PICK[n]),GOLD if picked else INK,10)
            if s.get("equipment"):
                keep_inside(text(x+size,y-size,s["equipment"][:2],DIM,7))
        if mark.get("target") and mark["target"].startswith(side+"-"):
            x,y=pos[mark["target"]]
            # Pin the whole label inside narrow sidebars, including extreme floor seats.
            item=text(x,y+size+2,mark["name"],GOLD,10,anchor="n",width=w-12)
            keep_inside(item)
    if mark.get("area")=="field":
        text(w*.5,head*.48,"◇ 场地 ◇",GOLD,13)
    canvas.create_line(10,head,w-10,head,fill="#466568")
    choices=result.get("choices",[])
    caption=None
    if choices:
        first=choices[0]
        caption=f"{first['skill']} → {target_label(first,slots)}　{battle_estimate(first,result)}"
    if mark.get("warning"):
        caption=(caption+"\n" if caption else "")+mark["warning"]
    if not caption and view.get("calculating"):
        caption="计算中"
    if not caption and view.get("waiting_orbs"):
        caption="正在确认鬼火"
    skills_top=head
    if caption:
        item=text(w/2,head+3,caption,DIM if not choices and not mark.get("warning") else GOLD,
                  10,width=w-12,justify="center",anchor="n")
        bounds=canvas.bbox(item)
        if isinstance(bounds,tuple):
            skills_top=bounds[3]
    path=choices[0].get("path") if choices else None
    count=result.get("count") or view.get("command_count") or 3
    y=(skills_top+h)/2
    rad=min(27*scale*dpi/96,max(2,(h-skills_top)*.25),w/(count*3))
    for i in range(1,count+1):
        x=w*(i-.5)/count
        locked=i in result.get("locked",[])
        active=bool(path and path.split("-")[0]==str(i))
        tint=GOLD if active else "#53605f" if locked else DIM
        canvas.create_oval(x-rad,y-rad,x+rad,y+rad,fill=PANEL if not locked else "#343b3c",outline=tint,width=4 if active else 1)
        text(x,y,str(i),tint,16)
        if locked: text(x,y+rad+1,"锁",DIM,8,anchor="n")
        if active and "-" in path:
            text(x,y-rad-1,path,GOLD,13,anchor="s")
    return pos


class Sidebar:
    font_percent=100
    dpi=96

    def __init__(self,root,session,args,*,reset_match,archive=None,settings_root=ROOT):
        import tkinter as tk
        from tkinter import ttk
        self.root,self.session,self.args=root,session,args
        self.settings_root=Path(settings_root)
        try:
            percent=document(self.settings_root/"private/local_settings.json").get("sidebar_font_percent")
        except (OSError,ValueError,AttributeError):
            percent=None
        self.font_percent=percent if type(percent) is int and percent in FONT_PERCENTS else 100
        self.font_choice=tk.IntVar(root,value=self.font_percent)
        self.fonts=WindowFonts(root,self.monitor_changed,percent=self.font_percent,
                               system_fonts=("TkDefaultFont","TkTextFont","TkMenuFont"))
        self.dpi=self.fonts.dpi
        self.heading_font=self.fonts.font("Microsoft YaHei UI",11,True)
        root.option_add("*TCombobox*Listbox.font","TkTextFont")
        self.free=tk.BooleanVar(root,value=not args.no_dock and not args.simulate_video)
        self.desktop=Desktop() if os.name=="nt" and not args.simulate_video else None
        self.dock_warning=""
        self.last_probe=0
        self.view={}
        self.editor=None
        self.key=None
        self.hwnd_rect=None
        root.title("阴阳师 · 翻牌与出手参谋")
        root.geometry("352x605")
        root.minsize(245,240)
        root.columnconfigure(0,weight=1)
        root.rowconfigure(0,weight=1)
        self.viewport=tk.Canvas(root,highlightthickness=0,borderwidth=0,
                                background=ttk.Style(root).lookup("TFrame","background") or root.cget("bg"))
        self.viewport.grid(row=0,column=0,sticky="nsew")
        self.scroll=ttk.Scrollbar(root,command=self.viewport.yview)
        self.scroll.grid(row=0,column=1,sticky="ns")
        self.scroll.grid_remove()
        self.viewport.configure(yscrollcommand=self.scroll.set)
        self.page=ttk.Frame(self.viewport)
        self.page.columnconfigure(0,weight=1)
        self.body_window=self.viewport.create_window(0,0,anchor="nw",window=self.page)
        header=ttk.Frame(self.page,padding=(8,7))
        header.grid(row=0,column=0,sticky="ew")
        self.title=ttk.Label(header,text="等待识屏",font=self.heading_font,width=1,justify="left")
        self.title.pack(side="top",fill="x",anchor="w")
        self.title.bind("<Configure>",lambda e:self.wrap_to_width(e,3))
        self.toolbar=ttk.Frame(header)
        self.toolbar.pack(fill="x")
        self.font_button=ttk.Menubutton(self.toolbar,text="字号")
        self.font_menu=tk.Menu(self.font_button,tearoff=False,font="TkMenuFont")
        self.font_button.configure(menu=self.font_menu)
        for value in FONT_PERCENTS:
            self.font_menu.add_radiobutton(label=f"{value}%",variable=self.font_choice,value=value,
                                           command=lambda v=value:self.set_font_percent(v))
        def clear():
            reset_match()
            self.render(session.view())
        self.reset_button=ttk.Button(self.toolbar,text="重置",width=0,command=clear)
        self.mode=ttk.Combobox(self.toolbar,width=9,state="readonly",values=tuple(MODE_LABEL[v] for v in MODES))
        self.mode.set(MODE_LABEL[args.mode])
        self.mode.bind("<<ComboboxSelected>>",lambda _:session.set_mode(MODES[self.mode.current()]))
        self.controls=[self.font_button,self.mode]
        if self.desktop:
            self.controls.append(ttk.Checkbutton(self.toolbar,text="贴边",variable=self.free))
        self.controls.append(self.reset_button)
        self.toolbar.bind("<Configure>",self.layout_controls)
        self.dock_info=ttk.Label(header,wraplength=245,foreground="#884618")
        self.dock_info.bind("<Configure>",lambda e:self.wrap_to_width(e,3))
        self.archive=archive
        if archive is not None:
            footer=ttk.Frame(self.page,padding=(7,3))
            footer.grid(row=2,column=0,sticky="ew")
            footer.columnconfigure(0,weight=1)
            self.verdict_row=ttk.Frame(footer)
            self.verdicts=[ttk.Button(self.verdict_row,text=label,width=0,command=lambda r=r:archive.manual_result(r))
                           for label,r in (("负","loss"),("胜","win"))]
            if hasattr(archive,"review"):
                self.review_button=ttk.Button(self.verdict_row,text="复盘",width=0,command=self.review_match)
                self.verdicts.append(self.review_button)
            for button in self.verdicts:button.pack(side="right",padx=1)
            self.archive_label=ttk.Label(footer,text="",width=1,justify="left")
            self.archive_label.grid(row=0,column=0,sticky="ew")
            self.verdict_row.grid(row=0,column=1,sticky="e")
            self.archive_label.bind("<Configure>",lambda e:self.wrap_to_width(e,3))
            footer.bind("<Configure>",self.layout_verdicts)
        self.content=ttk.Frame(self.page)
        self.content.grid(row=1,column=0,sticky="nsew")
        self.viewport.bind("<Configure>",self.layout_body)
        self.page.bind("<Configure>",self.layout_body)
        # Shrinking a page while scrolled to its foot can put the entire Tk
        # window outside the old scroll region before its final Configure.
        self.page.bind("<Unmap>",lambda _:root.after_idle(self.layout_body) if self.viewport.winfo_ismapped() else None)
        root.bind("<MouseWheel>",self.scroll_body,add="+")
        self.stage=None
        self.last_revision=-1
        self.rebuild("waiting")

    def review_match(self):
        import tkinter as tk
        from tkinter import ttk
        from match_tracker import PICK_SEAT
        match=self.archive.review()
        decisions=(match or {}).get("decisions",())
        win=tk.Toplevel(self.root)
        win.title("最近归档 · 出手复盘")
        win.transient(self.root)
        panel=ttk.Frame(win,padding=12)
        panel.pack(fill="both",expand=True)
        if (match or {}).get("observed_releases"):
            summary=f"检测到 {match['observed_releases']} 次出手，确认角色和技能 {len(match['actions'])} 次"
            ttk.Label(panel,text=summary).pack(anchor="w")
        if not decisions:
            ttk.Label(panel,text="最近归档没有可核对的推荐。请在对局归档后查看。").pack()
            return
        result={"win":"胜","loss":"负","draw":"平"}.get(match["result"],"待补胜负")
        mode="历史记录 · 只读" if match.get("read_only") else "选择要核对的出手"
        ttk.Label(panel,text=f"第 {match['game']} 局 · {result}　{mode}").pack(anchor="w")
        entries=[f"{i}. {d['actor']}　建议 {d['recommended']['skill']} → "
                 f"{d['recommended'].get('unit') or d['recommended'].get('slot_id') or '无需单选'}"
                 for i,d in enumerate(decisions,1)]
        command=ttk.Combobox(panel,values=entries,width=39,state="readonly")
        command.pack(fill="x",pady=5)
        context=ttk.Label(panel,wraplength=520,justify="left")
        context.pack(anchor="w")
        ttk.Label(panel,text="实际技能（可输入）").pack(anchor="w")
        skill=ttk.Combobox(panel)
        skill.pack(fill="x",pady=4)
        ttk.Label(panel,text="实际点选的目标").pack(anchor="w")
        targets={"目标未知":None,"无需单选":{"mode":"no_unit_choice"}}
        for side,label in (("ally","我方"),("enemy","敌方")):
            for i,name in enumerate(match["picks"][side],1):
                targets[f"{label}{i}号位　{name or ''}"]=dict(side=side,slot_id=f"{side}-{PICK_SEAT[i]}",unit=name)
            targets[label+"阴阳师"]=dict(side=side,slot_id=side+"-4",unit=match["masters"].get(side))
        target=ttk.Combobox(panel,values=list(targets),state="readonly")
        target.pack(fill="x",pady=4)
        info=ttk.Label(panel,text="")
        info.pack(anchor="w",pady=4)
        def update_target(event=None):
            if match.get("read_only"):
                return
            manual=review_no_target(decisions[command.current()]["actor"],skill.get().strip())
            if manual:
                target.set("无需单选")
            elif str(target.cget("state"))=="disabled":
                target.set("目标未知")
            target.configure(state="disabled" if manual else "readonly")
        def show(event=None):
            item=decisions[command.current()]
            context.configure(text=review_context(item))
            actual=item["actual"]
            skill.configure(values=review_skills(item))
            skill.set(actual.get("skill") or "")
            clicked=actual.get("command_target") or {}
            choice=next((tag for tag,obj in targets.items() if obj and
                         (obj==clicked or clicked.get("slot_id") and clicked["slot_id"]==obj.get("slot_id"))),None)
            if not match.get("read_only"):
                target.configure(state="readonly")
            target.set(choice or "目标未知")
            update_target()
            info.configure(text={"changed_skill":"换了技能","changed_target":"换了目标",
                                 "changed_both":"换了技能和目标","same":"与首选一致"}.get(
                                     item["comparison"],"操作未完全识别" if match.get("read_only") else "操作未完全识别，可手动补记"))
        def save():
            if not skill.get().strip():
                info.configure(text="请先填写实际使用的技能")
                return
            turn=decisions[command.current()]["turn"]
            update_target()
            if self.archive.correct_command(match["game"],turn,skill.get(),targets[target.get()]):
                win.destroy()
            else:
                info.configure(text="归档已变化，请重新打开复盘")
        command.bind("<<ComboboxSelected>>",show)
        skill.bind("<<ComboboxSelected>>",update_target)
        skill.bind("<KeyRelease>",update_target)
        command.current(len(entries)-1)
        show()
        if match.get("read_only"):
            skill.configure(state="disabled")
            target.configure(state="disabled")
        else:
            ttk.Button(panel,text="保存这次出手",command=save).pack(anchor="e")

    def monitor_changed(self,previous,dpi):
        self.dpi=dpi
        self.layout_fonts()

    def layout_fonts(self):
        self.root.after_idle(self.layout_controls)
        self.root.after_idle(self.layout_body)
        if self.archive is not None:
            self.root.after_idle(self.layout_verdicts)
        if self.stage=="battle" and self.view.get("stage")=="battle":
            board(self.arena,self.view,self.font_percent,self.dpi)

    def set_font_percent(self,value):
        if value not in FONT_PERCENTS:
            return
        self.font_percent=value
        self.font_choice.set(value)
        self.fonts.resize(value)
        self.layout_fonts()
        try:
            update_local_settings(self.settings_root,sidebar_font_percent=value)
        except (OSError,ValueError):
            self.font_button.configure(text="字号·未保存")
        else:
            self.font_button.configure(text="字号")

    def layout_controls(self,event=None):
        width=self.toolbar.winfo_width()
        x=y=row_height=0
        for control in self.controls:
            w=min(width,control.winfo_reqwidth())
            h=control.winfo_reqheight()
            if x and x+w>width:
                y+=row_height+2
                x=row_height=0
            control.place(x=x,y=y,width=w,height=h)
            x+=w+4
            row_height=max(row_height,h)
        height=y+row_height
        if self.toolbar.winfo_reqheight()!=height:
            self.toolbar.configure(height=height)

    def layout_verdicts(self,event=None):
        space=self.verdict_row.master.winfo_width()-14-self.verdict_row.winfo_reqwidth()
        if space<self.heading_font.measure("记录胜负"):
            self.verdict_row.grid(row=1,column=0,sticky="e")
        else:
            self.verdict_row.grid(row=0,column=1,sticky="e")

    def layout_body(self,event=None):
        width,height=self.viewport.winfo_width(),self.viewport.winfo_height()
        if width<=1 or height<=1:
            return
        if self.page.winfo_width()!=width:
            self.viewport.itemconfigure(self.body_window,width=width)
        available=height-self.toolbar.master.winfo_reqheight()
        if self.archive is not None:
            available-=self.verdict_row.master.winfo_reqheight()
        # At large sizes the controls and the content can scroll as one page.
        # On a tall monitor the result controls stay at the foot of the window.
        available=max(0,available)
        if self.page.rowconfigure(1,"minsize")!=available:
            self.page.rowconfigure(1,minsize=available)
        if self.stage=="battle":
            # Keep the formation readable even when large detail text needs scrolling.
            minimum=round(self.heading_font.metrics("linespace")*16)
            # Keep the buttons in place as pending, ranked and forecast text wrap.
            desired=max(minimum,round(available*.68))
            if self.arena.winfo_reqheight()!=desired:
                self.arena.configure(height=desired)
        wanted=self.page.winfo_reqheight()
        self.viewport.configure(scrollregion=(0,0,width,max(height,wanted)))
        if wanted>height:
            self.scroll.grid()
        else:
            self.scroll.grid_remove()

    def scroll_body(self,event):
        if self.scroll.winfo_ismapped() and str(event.widget).startswith(str(self.viewport)):
            self.viewport.yview_scroll(-1 if event.delta>0 else 1,"units")
            return "break"

    def rebuild(self,stage):
        import tkinter as tk
        from tkinter import ttk
        self.stage=stage
        self.viewport.yview_moveto(0)
        for obj in self.content.winfo_children():
            obj.destroy()
        self.root.after_idle(self.layout_body)
        if stage=="battle":
            self.arena=tk.Canvas(self.content,bg=BG,highlightthickness=0)
            self.arena.pack(fill="x")
            self.arena.bind("<Configure>",lambda _:board(self.arena,self.view,self.font_percent,self.dpi) if self.view.get("stage")=="battle" else None)
            self.choices=ttk.Label(self.content,padding=(8,4),justify="left",wraplength=320)
            self.choices.bind("<Configure>",lambda event:self.wrap_to_width(event,18))
            self.choices.pack(fill="x")
            return
        if stage=="waiting":
            self.info=ttk.Label(self.content,text="等待 MuMu 游戏画面",padding=12,wraplength=290)
            self.info.pack(fill="x")
            self.info.bind("<Configure>",lambda e:self.wrap_to_width(e,26))
            return
        panel=ttk.Frame(self.content,padding=(10,4))
        panel.pack(fill="both",expand=True)
        self.buttons={}
        for col,(side,label) in enumerate((("ally","我方"),("enemy","敌方")),1):
            panel.columnconfigure(col,weight=1,uniform="sides")
            ttk.Label(panel,text=label).grid(row=0,column=col)
            for i in range(6):
                if col==1:
                    ttk.Label(panel,text="Ban" if i==0 else str(i)).grid(row=i+1,column=0,padx=(0,5))
                b=tk.Button(panel,text="—",width=1,font="TkDefaultFont",wraplength=120,
                            command=lambda s=side,k=i:self.edit(s,k))
                b.grid(row=i+1,column=col,sticky="ew",padx=2,pady=2)
                b.bind("<Configure>",lambda event:self.wrap_to_width(event,12))
                self.buttons[side,i]=b
        self.master=ttk.Button(panel,text="阴阳师",command=lambda:self.edit("ally",6))
        self.master.grid(row=7,column=1,columnspan=2,sticky="ew",pady=3)
        self.next=ttk.Label(panel,font=self.heading_font,width=1,wraplength=300,justify="left")
        self.next.grid(row=8,column=0,columnspan=3,sticky="ew",pady=(9,3))
        self.next.bind("<Configure>",self.wrap_to_width)
        self.suggestions=[]
        for j,c in enumerate(("#d9eadf","#e6e9da","#e9e5d9")):
            lab=tk.Label(panel,bg=c,fg="#153836",anchor="w",justify="left",width=1,
                         wraplength=300,borderwidth=0,highlightthickness=0,padx=7,pady=3)
            lab.grid(row=9+j,column=0,columnspan=3,sticky="ew",pady=2)
            lab.bind("<Configure>",lambda event:self.wrap_to_width(event,14))
            self.suggestions.append(lab)

    @staticmethod
    def wrap_to_width(event, padding=0):
        label=event.widget
        width=max(1,event.width-padding)
        if label.winfo_pixels(label.cget("wraplength") or 0)!=width:
            label.configure(wraplength=width)

    def edit(self,side,i):
        advisor=self.session.advisor
        if i==6:
            opts={n:n for n in PRESETS}
        else:
            names=set(registry.names)|set(getattr(advisor,"catalog_names",()))|set(self.view["draft"].enemy)
            opts={n:n for n in sorted(n for n in names if n and n not in PRESETS)}
            if side=="ally" and i>0:
                for w in advisor.pool:
                    label=w.label
                    while label in opts:
                        label+="·"
                    opts[label]=w.key
        match=self.view.get("match")
        def select(value):
            current=self.session.view()
            if current["stage"]=="draft" and current["match"]==match:
                self.session.edit(side,i,value)
        if self.editor is not None and self.editor.winfo_exists():
            self.editor.destroy()
        self.editor=picker(self.root,"禁选角色" if i==0 else "选择角色或配装实例",opts,select)

    def dock(self,source=None):
        hwnd=source.get("root_hwnd") if isinstance(source,dict) else None
        if not self.desktop or monotonic()-self.last_probe<(.22 if hwnd else 1.):
            return
        self.last_probe=monotonic()
        try:
            warning=self._place(hwnd) if self.free.get() else ""
        except OSError:
            warning="贴边失败，请手动移动参谋（W02）"
        if warning!=self.dock_warning:
            self.dock_warning=warning
            self.dock_info.configure(text=warning)
            if warning:
                self.dock_info.pack(fill="x")
            else:
                self.dock_info.pack_forget()

    def _place(self,hwnd):
        if not hwnd:
            try:
                pair=self.desktop.locate(self.args.title,self.args.hwnd)
            except ValueError:
                return ""
            hwnd=pair[0].hwnd if pair else None
        if not hwnd or self.desktop.u.IsIconic(hwnd):
            return ""
        game=self.desktop.outer(hwnd)
        if not game:
            if not self.desktop.u.IsWindowVisible(hwnd):
                return ""
            return "获取窗口位置失败，正在重试（W02）"
        own=self.desktop.outer(self.desktop.u.GetAncestor(self.root.winfo_id(),2))
        destination=dock_rect(game,self.desktop.displays()["monitors"])
        if not destination:
            return "贴边空间不足，请缩小游戏窗口（W01）"
        if tuple(own or ())!=destination:
            place_native(self.desktop,self.root,destination)
        return ""

    def render(self,v):
        # The game can disappear while a capture backend is returning its last frame.
        # Invalidate that frame immediately, even if there is no new OCR revision yet.
        source=v.get("source")
        hwnd=source.get("root_hwnd") if isinstance(source,dict) else None
        if hwnd and self.desktop:
            lost=None
            if not self.desktop.u.IsWindowVisible(hwnd):
                lost="游戏窗口已关闭或隐藏，正在重新查找（C14）"
            elif self.desktop.u.IsIconic(hwnd):
                lost="MuMu 已最小化，请还原游戏窗口（C02）"
            if lost:
                v=dict(v,stage="waiting",status=lost,error=None,source=None,
                       revision=(v["revision"],lost))
        if (self.editor is not None and self.editor.winfo_exists() and
                (v["stage"]!="draft" or v["match"]!=self.view.get("match"))):
            self.editor.destroy()
        self.view=v
        if self.archive is not None:
            message,enabled=self.archive.status()
            if (message,enabled)!=getattr(self,"archive_state",None):
                self.archive_label.configure(text=message or "记录胜负")
                for button in self.verdicts:
                    if button is not getattr(self,"review_button",None):
                        button.configure(state="normal" if enabled else "disabled")
                self.archive_state=message,enabled
        self.dock(v.get("source"))
        if self.last_revision==v["revision"]:
            return
        self.last_revision=v["revision"]
        if self.stage!=v["stage"]:
            self.rebuild(v["stage"])
        if self.stage=="waiting":
            status=v.get("error") or v.get("status") or "正在初始化识屏并查找游戏窗口（C00）"
            connected=status=="采集中" and isinstance(v.get("source"),dict)
            self.title.configure(text="已连上游戏 · "+v["source"].get("kind","MuMu") if connected else "等待识屏")
            if connected:
                status="正在等翻牌或战斗（C08）"
                pixels=v["source"].get("pixels")
                if pixels:
                    status+=f"\n已收到画面 {pixels[0]} × {pixels[1]}"
                if v["source"].get("method","").startswith("PrintWindow"):
                    status+="\n兼容采集（C09）"
            if v.get("ocr_backend"):
                status+=f"\n战斗文字识别　{v['ocr_backend']}"
            self.info.configure(text=status+"\nv0.1.4")
        elif self.stage=="draft":
            d=v["draft"]
            self.title.configure(text="翻牌参谋")
            for (side,i),b in self.buttons.items():
                n=d.bans[0 if side=="ally" else 1] if not i else getattr(d,side)[i-1]
                b.configure(text=self.session.advisor.name(n) or ("无 Ban" if i==0 and not d.has_ban else "—"),
                            state="disabled" if i==0 and d.mode=="ordinary" else "normal")
            self.master.configure(text="阴阳师　"+(d.commander or "待选"))
            index=v.get("next_pick") or next((i for i,n in enumerate(d.ally,1) if not n),6)
            cards=ordered_cards(v["cards"])
            pending=v.get("refining",False)
            percents=[estimate_percent(card) for card in cards]
            fixed=bool(cards and cards[0].get("tag","").startswith("固定底盘"))
            strategy=next((c for c in cards if c.get("tag","").startswith("策略优先·")),None)
            higher=None
            if fixed and not pending and percents[0] is not None:
                highest=max((i for i,p in enumerate(percents) if p is not None),key=lambda i:cards[i]["score"])
                if cards[highest]["score"]>cards[0]["score"]:
                    higher=highest
            best="计算中" if pending else ""
            if cards and not pending:
                best=(draft_prefix(cards,0)+" " if percents[0] is not None else "候选 ")+card_name(cards[0])
                if strategy:
                    best="翻牌建议 "+card_name(strategy)+" · 全局截断\n估值最高 "+card_name(cards[0])+" "+estimate_text(cards[0])
                elif percents[0] is not None:
                    best+="\n阵容估值 "+estimate_text(cards[0])
                else:
                    best+=" · "+cards[0].get("tag","未完成配对")
            if higher is not None:
                pick=cards[higher]
                best+="\n模拟最高 "+card_name(pick)+" "+estimate_text(pick)
            if cards and not pending and v.get("latency_ms") is not None:
                best+=f" · {v['latency_ms']/1000:.2f} 秒"
            stage="我方禁选" if v.get("ban_advice") else f"第 {index} 手" if index<6 else "阴阳师"
            mode="有 Ban" if d.has_ban else "无 Ban"
            if d.has_ban and not all(d.bans) and v.get("revealed_rounds"):
                mode+=" · 请点空白禁选位补录（D02）"
            self.next.configure(text=f"{stage} · {mode}"+(" · 公开示例" if v["public"] else "")+("\n"+best if best else ""))
            for j,label in enumerate(self.suggestions):
                if pending:
                    hint="正在比较阴阳师和英杰" if index==6 else "正在比较候选阵容"
                    if v.get("ban_advice"):
                        hint="正在比较禁选后的起手"
                    label.configure(text=hint if j==0 else "")
                    continue
                if j<len(cards):
                    s=cards[j]
                    estimate="　"+estimate_text(s)
                    prefix=draft_prefix(cards,j)
                    if percents[j] is None:
                        estimate=""
                    label.configure(text=f"{prefix} {s.get('label') or card_name(s)}{estimate}\n{s['tag']}".strip())
                else:
                    label.configure(text=v.get("error") if j==0 and v.get("error") else "—")
        else:
            title="战斗中"
            if v.get("actor") and v.get("side"):
                title=("我方" if v["side"]=="ally" else "敌方")+"·"+v["actor"]
            elif v.get("waiting_orbs") or v.get("calculating"):
                title="我方·确认出手"
            for summon in v.get("summons",()):
                title+=" · 敌召唤 "+summon["name"]
            self.title.configure(text=title)
            board(self.arena,v,self.font_percent,self.dpi)
            result=v["result"]
            items=result.get("choices",())
            rows=[]
            if items:
                skill=items[0]
                button=f"{skill['path']}号键 " if skill.get("path") else ""
                rows.append(f"首选技能　{button}{skill['skill']}")
                if result.get("command_note"):
                    rows.append(result["command_note"])
                if skill.get("tie_reason"):
                    rows.append("同分首选依据　"+skill["tie_reason"])
            for i,s in enumerate(items):
                name=target_label(s,v["slots"])
                estimate=battle_estimate(s,result)
                prefix="首选 " if i==0 and len(items)>1 else f"并列第{s['rank']} " if s.get("tied") else ""
                rows.append(f"{prefix}{name}　{estimate}")
            if result:
                if not items:
                    rows.append("低置信 · 时限内未覆盖全部可选出招（P04）")
                rows.append(f"共{result.get('rollouts',0)}局 · 最深{result.get('depth',0)}手 · 局势估值")
                if v.get("latency_ms") is not None:
                    rows.append(f"采集到出结果 {v['latency_ms']/1000:.2f} 秒")
                if result.get("forecast_confirmed"):
                    rows.append("预判已通过本回合推演核对")
                if result.get("approximate"):
                    rows.append("含估算配装或未确认席位")
            preview=v.get("forecast")
            if preview and not items:
                rows.append(f"预判下一手可能是{preview['name']}，等技能栏亮起再操作")
                for branch in preview["branches"]:
                    reply=branch["reply"]
                    hint="重新判断行动顺序"
                    if reply:
                        spell,key=reply
                        hint=spell+(" → "+target_label(dict(target_key=key),v["slots"]) if key else "")
                    rows.append(f"若{branch['enemy']}用{branch['skill']}，{hint}")
            if not rows:
                rows.append(v.get("error") or ("正在确认鬼火，请保持底部数字可见（B06）" if v.get("waiting_orbs") else "正在确认血条和状态（B07）" if v.get("settling")
                                               else "计算中" if v.get("calculating") else v.get("input_hint") or "等待我方手动技能栏展开（B01）"))
            protected=[s["unit"] for s in v["slots"].values() if s.get("serpent_source") and s.get("unit")]
            if protected:
                rows.append("不洁之力免伤　"+"、".join(protected))
            rows.append("行动条只示先后 · 虚线血条为估算")
            if v.get("ocr_backend"):
                rows.append(f"战斗文字识别　{v['ocr_backend']}　对战推演　CPU")
            if result.get("enemy_hp"):
                hp=result["enemy_hp"]
                rows.append(f"推演时敌方血量　读到{hp.get('当前读条',0)} / 估算{hp.get('估算',0)} / 未知{hp.get('未知',0)}")
            for seat in v["slots"].values():
                if seat.get("speed_bounds"):
                    lo,hi=seat["speed_bounds"]
                    value=f"{lo:g}（精确）" if seat["speed_exact"] else f"{lo or '…'}～{hi or '…'}（估算）"
                    conflict=" · 配装未能复现" if seat["slot"] in result.get("speed_conflicts",()) else ""
                    rows.append(f"{seat['unit']}速度 {value}{conflict}")
            details="\n".join(rows)
            if getattr(self,"choice_widget",None) is not self.choices or getattr(self,"last_details",None)!=details:
                self.choices.configure(text=details)
                self.choice_widget,self.last_details=self.choices,details

