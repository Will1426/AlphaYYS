"""Make a timed subtitle track from the machine-readable observations."""
from collections import Counter, defaultdict
import json

from replay_analyze import atomic_text
from replay_viewport import rect_for, FULL


def timestamp(ms):
    sec,ms=divmod(ms,1000)
    minute,sec=divmod(sec,60)
    hour,minute=divmod(minute,60)
    return f"{hour:02}:{minute:02}:{sec:02},{ms:03}"


def caption(e):
    kind=e["type"]
    if kind=="draft_name":
        return f"翻牌{'左' if e['side']=='left' else '右'}侧名牌　{e['name']}"
    if kind=="costume":
        side={"cut_in":"回合立绘","left":"翻牌左侧","right":"翻牌右侧"}[e["side"]]
        return f"{side}外观　{e['name']} · {e['skin']}"
    if kind=="skill":
        title=e.get("name") or " / ".join(e.get("possible_skill_names",[]))
        actor=e.get("actor") or {}
        if actor.get("method")=="unique_skill_owner":
            line=title+"　技能归属 "+actor["name"]
        else:
            line=actor["name"]+" · "+title if actor.get("name") else "技能标题　"+title
        target=e.get("selected_target")
        if target:
            side={"ally":"友方","enemy":"敌方"}[target["side"]]
            x,y=target["xy"]
            line+=" → "+side+" "+(target.get("target_name") or f"({x}, {y})")
        return line
    if kind=="gear":
        fragments=["御魂面板",e.get("form") or ""]
        if e["four_piece_set"]:fragments.append(e["four_piece_set"]+"四件套")
        speed=e["attributes"].get("speed")
        if isinstance(speed,dict):fragments.append(f"速度 {speed['base']} + {speed['bonus']}")
        elif speed is not None and e["panel"]=="total":fragments.append(f"总速度 {speed:g}")
        elif speed is not None:fragments.append(f"速度加成 +{speed:g}")
        return "　".join(x for x in fragments if x)
    raise ValueError(kind)


def export(out):
    meta=json.loads((out/"summary.json").read_text("utf-8"))["video"]
    labels=[json.loads(s) for s in (out/"labels.jsonl").read_text("utf-8").splitlines()]
    action_overlay(out,labels,meta)
    bounds=defaultdict(Counter)
    for e in labels:
        start=e.get("time_s",e.get("start_s"))
        end=e.get("end_s",start)+(1 if e["type"] in ("draft_name","gear") else 1/meta["sample_hz"])
        a=round(start*1000);b=round(min(end,meta["duration_s"])*1000)
        if b<=a:continue
        line=caption(e)
        bounds[a][line]+=1;bounds[b][line]-=1
    active=Counter();cuts=[];previous=0
    for at,diff in sorted(bounds.items()):
        text="\n".join(sorted(k for k,v in active.items() if v>0))
        if text and previous<at:
            if cuts and cuts[-1][2]==text and cuts[-1][1]==previous:cuts[-1][1]=at
            else:cuts.append([previous,at,text])
        active.update(diff)
        active=+active
        previous=at
    body="\n\n".join(f"{i}\n{timestamp(a)} --> {timestamp(b)}\n{text}" for i,(a,b,text) in enumerate(cuts,1))
    atomic_text(out/"annotations.srt",body+"\n" if body else "")
    return len(cuts)


def ass_time(seconds):
    minutes,centis=divmod(max(0,round(seconds*100)),6000)
    h,m=divmod(minutes,60);s,f=divmod(centis,100)
    return f"{h}:{m:02d}:{s:02d}.{f:02d}"


def action_overlay(out,labels,meta):
    header="""[Script Info]
ScriptType: v4.00+
PlayResX: 852
PlayResY: 480
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Action,Microsoft YaHei,19,&H00FFFFFF,&H000000FF,&H00151313,&HA0000000,0,0,0,0,100,100,0,0,1,2,0,8,10,10,32,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"""
    lines=[header]
    for e in labels:
        if e["type"]!="skill":continue
        start=e["start_s"];end=min(meta["duration_s"],e["end_s"]+1/meta["sample_hz"])
        lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Action,,0,0,0,,{caption(e)}")
        p=e.get("selected_target")
        if not p:continue
        a,b,w,h=rect_for(meta.get("viewport",FULL),round(p["time_s"]*meta["sample_hz"]))
        x=round(a+w*p["xy"][0]/852);y=round(b+h*p["xy"][1]/480)
        # Draw only while this location is still visible around the selection.
        start=max(p["ring_start_s"],p["time_s"]-.45);end=min(meta["duration_s"],p["time_s"]+.10)
        colour="FBE856" if p["side"]=="ally" else "5AA0FF"
        marker=rf"{{\an5\pos({x},{y})\fs38\bord1\c&H{colour}&}}◎"
        lines.append(f"Dialogue: 1,{ass_time(start)},{ass_time(end)},Action,,0,0,0,,{marker}")
    atomic_text(out/"actions.ass","\n".join(lines)+"\n")
