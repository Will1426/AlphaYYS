"""The battlefield is a schematic of the client's six lanes, never a screenshot."""
from functools import lru_cache
from PIL import Image, ImageDraw, ImageTk

from duel_advisor import ORDER
from duel_ui import LATIN, DARK, INK, GOLD, WHITE

SEA = '#163a40'
JADE = '#77e5c1'
ICE = '#76ccff'
RED = '#ffab94'
LIGHT = '#e3f3ef'
DIM = '#afcac9'
SUN = GOLD
# Composite one translucent gold layer over the flat field before drawing the gauges.
AREA_WASH = '#' + ''.join(f'{round(int(DARK[i:i+2],16)*.88+int(SUN[i:i+2],16)*.12):02x}'
                          for i in (1,3,5))
SPECIAL = {'雷冢':'雷冢', '暂时离场':'幻化', '待确认':'待定'}
FIRE = '#ffb784'


def _render(root, px, hp, shield, hp_solid, shield_solid, mode, chosen, acting, foe):
    """Supersampled concentric gauges. The skin and selection never stand for a reading."""
    side = px*5
    image = Image.new('RGBA',(side,side))
    pen = ImageDraw.Draw(image)
    u = lambda n: round(n*side/60)
    def rect(radius):
        m = u(30-radius)
        return m,m,side-1-m,side-1-m
    def poly(points, color):
        pen.polygon([(u(x),u(y)) for x,y in points],color)
    def line(points, color, w):
        pen.line([(u(x),u(y)) for x,y in points],color,u(w),joint='curve')
    def meter(r,w,amount,col,solid):
        if not amount:
            return
        stop = -90+amount*3.6
        pen.arc(rect(r),-90,stop,fill=col,width=u(w))
    dead = mode == '倒下'
    tint = {'雷冢':'#bdacff','幻化':'#ff9190'}.get(mode)
    if chosen:
        pen.ellipse(rect(29.4),fill='#584e31',outline=SUN,width=u(1.7))
    if acting and not chosen:
        pen.ellipse(rect(28.5),fill='#17585a',outline='#4fbaa0',width=u(1.25))
    base = '#223e43' if dead else '#203c44' if foe else '#19464a'
    if tint:
        base = {'雷冢':'#403e60','幻化':'#5d3541'}.get(mode,base)
    pen.ellipse(rect(21.5),fill=base,outline='#426167',width=u(1.3))
    if not dead and mode not in ('雷冢','幻化'):
        hp_tint = ('#ff977a' if hp_solid else '#efac91') if foe else ('#62eeb3' if hp_solid else '#7edbb8')
        meter(21.5,3.2,hp,hp_tint,hp_solid)
        meter(26,3.2,shield,'#74ddff' if shield_solid else ICE,shield_solid)
    center = SUN if chosen else JADE if acting else base
    pen.ellipse(rect(16.7 if chosen else 17.8),fill=center,outline=SUN if chosen else tint,width=u(1.1))
    accent = INK if chosen or acting else tint
    if dead:
        for x,y in ((24,36),(36,24)):
            line([(x,24),(y,36)],'#92a7a8',2.5)
    elif mode=='雷冢':
        poly([(33,19),(22,32),(29,32),(26,41),(38,27),(31,27)],accent)
    elif mode=='幻化':
        for x in (25,35):
            pen.ellipse((u(x-7),u(23),u(x+7),u(37)),outline=accent,width=u(2.4))
    return ImageTk.PhotoImage(image.resize((px,px),Image.Resampling.LANCZOS),master=root)


def pct(a):
    return min(100,max(1,round(a*100))) if isinstance(a,(int,float)) and a>0 else 0


def _occupied(rect,blocks):
    x,y,a,z = rect
    return any(min(a,r)>max(x,l) and min(z,b)>max(y,t) for l,t,r,b in blocks)


def _place(x,y,r,w,h,blocks,top,base):
    """Try the nearest free space on each shoulder, always inside the team frame."""
    preferred = -1 if x > 282 else 1
    for dx,dy in ((r+2,0),(r+2,-9),(r+2,8),(r+1,-17),(r+1,-25),(r+1,-35),
                  (r+2,4),(r+2,-4),(r+1,0),(r+1,-12),(r+1,12),(r+7,0),(r+8,-9),
                  (r+4,-r-10),(r+3,-r-28),(max(15,r*.8),-r-11),(0,-r-25)):
        for side in (preferred,-preferred):
            l = x+dx if side>0 else x-dx-w
            t = y+dy-h/2
            rect = l-1,t-1,l+w+1,t+h+1
            if (l >= 8 and l+w <= 344 and t >= top+2 and t+h <= base-2
                    and not _occupied(rect,blocks)):
                blocks.append(rect)
                return l,t
    return None


def _full_shields(b,entries,blocks,top,base):
    """A full gauge gives a lower bound, never an exact number of shields."""
    for x,y,r in entries:
        for w,h in ((19,15),(16,13),(15,13)):
            if place := _place(x,y,r,w,h,blocks,top,base):
                l,t = place
                b.card(l,t,w,h,ICE,4)
                b.text(l+w/2,t+h/2,'1+',11,'#082e49',True,anchor='center',family=LATIN)
                break


def _team(b,top,base,foe):
    a = b.hint
    height = base-top
    full = height>=149
    units = {k:(n,alive,hp) for k,n,alive,hp in a.slots}
    side = '对方' if foe else '我方'
    area = a.state=='advice' and a.scope==('all_enemies' if foe else 'all_allies')
    tint = RED if foe else JADE
    if area:
        b.card(6,top,340,height,AREA_WASH,12,SUN,1.4)
    label = side+('全体' if area else '')
    label_y = top+14
    label_x = 84 if foe and (height<193 or a.seat==ORDER[10] and height<225) else 17
    label_w = 62 if area else 38
    b.text(label_x,label_y,label,13,SUN if area else tint,True)
    blocks = [(label_x-2,label_y-10,label_w+label_x,label_y+10)]
    entries = []
    gear = dict(a.gear)
    conditions = dict(a.conditions)
    shields = dict(a.shields)
    d = min(44,max(15,(height-55)*.409))
    edge = d*.46+20
    span = max(1,height-edge*2)
    if not hasattr(b,'_gauge'):
        b._gauge = lru_cache(maxsize=264)(lambda *args:_render(b.root,*args))
    for j,key in enumerate(ORDER[6:] if foe else ORDER[:6]):
        name,alive,hp = units.get(key,(None,True,None))
        mode = SPECIAL.get(conditions.get(key)) or ('倒下' if not alive else '')
        chosen = a.state=='advice' and key==a.seat and not area
        acting = key==a.holder and alive
        x = (108,176,244,41,311,176)[j] if height<121 else (108,176,244,44,308,176)[j]
        x = 352-x if foe else x
        distance = (.61,1,.61,.225,.225,0)[j]
        y = top+edge+span*(distance if foe else 1-distance)
        size = max(d,51) if full and (acting or mode=='雷冢') else d
        if acting:
            size = min(55,d*1.25)
        if chosen:
            size = 57 if height>=175 else min(d*1.15,53)
        shield = shields.get(key) if alive and mode not in ('雷冢','幻化') else None
        radius = size*(.49 if chosen else .477 if acting else .435 if shield else .36)
        if j==5 and foe:
            y = max(top+radius+4, y-12)
        else:
            y = min(base-radius-19,max(top+radius+18.5,y))
        visual = b._gauge(max(12,b.u(size)),pct(hp),pct(shield),key in a.exact_hp,
                          key in a.exact_shields,mode,chosen,acting,foe)
        b.images.append(visual)
        b.cv.create_image(*b.pos((x,y)),image=visual)
        blocks.append((x-radius,y-radius,x+radius,y+radius))
        if mode in ('','待定'):
            index = '师' if j==5 else str(j+1)
            ink = INK if acting or chosen else '#f1f7f2' if name else '#98afae'
            b.text(x,y-.5,index,max(11,size*(.30 if j==5 else .35)),ink,True,
                   anchor='center',family='Microsoft YaHei UI' if j==5 else LATIN)
        if j != 5 and gear.get(key) and (alive or not foe):
            gy = y-radius-9
            text = gear[key]
            w = min(56,b.measure(text,11)+4)
            b.text(x,gy,text,11,'#c1d3d8',anchor='center',maxw=56)
            blocks.append((x-w/2,gy-8,x+w/2,gy+8))
        if shield and shield>=.995:
            entries.append((x,y,radius))
        label = (mode if mode!='幻化' else '') or name or '待确认'
        fs = 13 if full else 12
        ny = y+radius+10
        maxw = 71 if j in (3,4) else 82
        if height<176:
            maxw = min(maxw,67.5)
        elif j in (0,2) and a.seat==ORDER[(6 if foe else 0)+(3 if j==0 else 4)]:
            maxw = min(maxw,67)
        # In the narrowest dock reserve eight physical pixels per glyph for six-character names.
        maxw = max(maxw, 49/b.scale)
        bold = chosen or acting or bool(mode and alive)
        w = min(maxw,b.measure(label,fs,bold)+2)
        if height<128 and j==5 and foe:
            x += radius+w/2+5
            ny = y
        ink = (JADE if acting else LIGHT if alive and name else '#90a9ab')
        if mode:
            ink = {'雷冢':'#d4baff','幻化':'#ff9190'}.get(mode,'#9fbabb')
        if chosen:
            if mode=='雷冢':
                ink = INK
                b.card(x-w/2-4,ny-9.5,w+8,19,SUN,6)
            else:
                ink = SUN
        b.text(x,ny,label,fs,ink,bold,anchor='center',maxw=maxw)
        pad = 5 if chosen and mode=='雷冢' else 1
        blocks.append((x-w/2-pad,ny-9,x+w/2+pad,ny+9))
    _full_shields(b,entries,blocks,top,base)


def _line(b,y,h):
    """The action number and its destination share one line and one highlight hue."""
    a = b.hint
    large = h>=30
    if a.state!='advice':
        b.text(176,y,a.title,17 if large else 14,LIGHT,True,anchor='center',maxw=316)
        return
    color = SUN
    if a.route:
        first,second = a.route
        left = ('先点 '+a.path.split('-')[0]+' 号' if a.path else '先选 '+first)
        right = '再选 '+str(second or '确认选项')
        if a.seat and a.path:
            right += '  ·  '+a.target.split('  ')[-1]
    else:
        left = '点 '+a.path.split('-')[0]+' 号' if a.path else a.title
        right = {'all_enemies':'对方全体','all_allies':'我方全体',
                 'self':'无需选目标','field':'无需选目标'}.get(a.scope,a.target)
        if a.title=='诳默':
            right = '会变成诳默'
    fs = 17 if large else 14
    w1 = min(138,b.measure(left,fs,True))
    w2 = min(293-w1,b.measure(right,fs,True))
    center = 176+(w1-w2)/2
    b.text(center-19,y,left,fs,color,True,anchor='e',maxw=w1+2)
    b.icon(center,y+.3,'next',color,19)
    b.text(center+19,y,right,fs,color,True,maxw=w2+2)


def _commands(b,top,base):
    a = b.hint
    span = base-top
    header = min(36,max(20,span*.235))
    _line(b,top+header/2,header)
    chosen = a.path.split('-')[0] if a.state=='advice' else ''
    if not a.buttons:
        if a.state=='advice' and a.route:
            for j,(legend,title) in enumerate(zip(('先选','再选'),a.route)):
                x = 13+180*j
                b.card(x,top+header+4,146,span-header-10,'#3b4c42',12,SUN)
                b.text(x+73,top+header+(span-header)*.28,legend,12,DIM,True,anchor='center')
                b.text(x+73,top+header+(span-header)*.65,title,17,SUN,True,anchor='center',maxw=136)
            b.icon(176,(top+header+base)/2,'next',SUN,22)
        else:
            b.text(176,(top+header+base)/2,a.note,14,DIM,anchor='center',maxw=320)
        return
    n = len(a.buttons)
    pitch = 330/n
    font = 13 if span>=125 else 11
    label = 40 if span>=125 else 36
    size = min(80,pitch*.85,span-header-label-2)
    y = top+header+(span-header-label)/2
    for i,button in enumerate(a.buttons):
        x = 11+pitch*(i+.5)
        on = str(button.index)==chosen
        muted = button.state!='ready'
        tint,stroke,ink = ('#254d51','#578080','#def2ea')
        if muted:
            tint,stroke,ink = ('#203f45','#416268','#9db5b6')
        radius = size*.326
        if on:
            radius = size*.5
            b.circle(x,y,radius,'#4f5036',SUN,1.3)
            b.circle(x,y,radius-3.8,SUN)
            ink = INK
        else:
            if button.state=='sealed':
                tint,stroke,ink = '#54393a','#bb6c66','#ffb3a6'
            elif button.state=='cooldown':
                tint,stroke,ink = '#213e57','#688db7','#add5fb'
            elif button.state=='short':
                tint,stroke,ink = '#463e35','#b98660','#f8be87'
            b.circle(x,y,radius,tint,stroke,1.6)
        b.text(x,y-.8,button.index,max(12,radius*(1.04 if on else .95)),ink,True,
               anchor='center',family=LATIN)
        detail = {'passive':'被动','disabled':'未亮起','unknown':'未确认','checking':'核对费用','sealed':'被封',
                  'short':'火不足','cooldown':f'冷却 {button.cooldown} 回合'}.get(button.state)
        if button.state=='unknown' and button.title=='待确认':
            detail = None
        if button.state=='sealed' and size>48:
            b.circle(x+radius*.8,y-radius*.68,9,'#874742')
            b.icon(x+radius*.8,y-radius*.68,'lock','#ffcdbe',14)
        cost = (('约 ' if button.estimated else '')+str(button.price)+' 火'
                if button.price is not None else '')
        if detail and detail!='被动' and cost:
            cost = cost+' · '+detail
        elif detail:
            cost = detail
        b.text(x,base-label*.72,button.title,font,SUN if on else LIGHT if not muted else DIM,
               on,anchor='center',maxw=pitch-5)
        b.text(x,base-label*.26,cost,12 if label==40 else 11,SUN if on else ink if muted else DIM,
               False,anchor='center',maxw=pitch-4)


def paint(b,h,levels):
    item = b.hint
    small = h<525
    head = 26 if small else 36
    foot = 38 if small else 48
    note = item.warning or ''
    if not note and item.title=='诳默':
        note = '只烧义火，原招不生效'
    elif not note and (item.action_id in (5976,3894) or item.state!='advice' and item.buttons):
        note = item.note
    elif not note and '按位置认定' in item.note:
        note = '技能按位置认定'
    if '沿用已见位置' in item.note:
        note = (note+'  ·  ' if note else '')+'沿用已见位置'
    if '另有按钮未核实' in item.note:
        note = (note+'  ·  ' if note else '')+'另有按钮未核实'
    msg = (19 if small else 24) if note else 4 if small else 8
    count = int(bool(item.missing))+len(item.switches)
    rows = min((count+1)//2,1 if small else 2 if h<680 else 3)
    line = 24 if small else 32
    assist = line*rows
    height = max(89,min(157,h*.237))
    y = head/2
    label,accent,*_ = levels[item.state]
    if item.state=='advice':
        label = '我方行动'
        accent = JADE
    b.icon(21,y,'brand','#225553',18 if small else 22)
    b.text(38,y,label,13,accent,True)
    b.text(108,y,f'第 {item.turn} 回合' if item.turn else '',12,DIM,maxw=74)
    if item.fire is not None:
        fire = (f'金火 {item.fire} · 义火 {item.burnt}' if item.burnt else f'鬼火  {item.fire}')
        b.text(277,y,fire,13,FIRE if item.burnt else LIGHT,True,anchor='e',maxw=95)
    b.text(334,y,f'{item.timer} 秒' if item.timer is not None else ' ',14,LIGHT,True,anchor='e',tag='timer')
    quick = h-foot-assist
    end = quick-msg
    start = end-height
    base = start-4
    mid = (head+base)/2
    _team(b,head,mid-2,True)
    _team(b,mid+2,base,False)
    if item.scope not in ('all_allies','all_enemies'):
        b.line((16,mid,336,mid),'#305255')
    b.line((16,base+2,336,base+2),'#305255')
    _commands(b,start,end)
    b.text(176,end+msg/2,note,12 if small else 13,
           FIRE if item.warning or item.title=='诳默' else DIM,anchor='center',maxw=316)
    if rows:
        b.quick_actions(item,quick,h-foot,step=line)
    for j,(word,fn,icon) in enumerate((('校正',b.correct,'edit'),('重置',b.restart,'reset'),
                                       ('暂停',b.pause,'pause'))):
        b.button(13+j*111,h-foot+4,103,foot-12,word,fn,style='dark',size=13,icon=icon,radius=8)

