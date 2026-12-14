"""Render an offline review of four labelled decisions and an independent recording."""
import argparse
from html import escape
import json
import os
from pathlib import Path

import cv2 as cv
from PIL import Image, ImageDraw, ImageFont

from catalog import ROOT
from replay_analyze import atomic_text
from replay_export import ass_time


def read(path):
    return json.loads(path.read_text("utf-8"))


def clock(t):
    seconds,frac=divmod(round(t*100),100)
    hours,rest=divmod(seconds,3600)
    mins,secs=divmod(rest,60)
    return (f"{hours}:" if hours else "")+f"{mins:02d}:{secs:02d}.{frac:02d}"


def side_name(side):
    return {"ally":"友方","enemy":"敌方"}.get(side,"")


def frame_at(video,t):
    video.set(cv.CAP_PROP_POS_FRAMES,round(t*video.get(cv.CAP_PROP_FPS)))
    ok,frame=video.read()
    if not ok:
        raise OSError(f"Missing video frame at {t}s")
    return Image.fromarray(cv.cvtColor(cv.resize(frame,(852,480)),cv.COLOR_BGR2RGB))


def board(video,turn,path):
    frame=frame_at(video,turn["pre_s"])
    draw=ImageDraw.Draw(frame)
    font=ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc",13)
    for unit in turn["units"]:
        x,y=unit["xy"]
        actual=unit["id"]==turn["choice_id"]
        colour="#ffe142" if actual else "#40e9e7" if unit["side"]=="ally" else "#ff9279"
        draw.ellipse((x-12,y-12,x+12,y+12),outline="#1d1924",width=4)
        draw.ellipse((x-12,y-12,x+12,y+12),outline=colour,width=2)
        # The numbered chip is outside the original target circle.
        label=unit["id"]
        lx=x+12
        ly=y+3 if unit["side"]=="ally" or int(label[1:])%2 else y-24
        draw.rounded_rectangle((lx,ly,lx+29,ly+19),3,fill="#292531",outline=colour)
        draw.text((lx+2,ly-1),label,font=font,fill=colour)
    frame.save(path,quality=95)


ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 852
PlayResY: 480
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Info,Microsoft YaHei,19,&H00FFFFFF,&H00FFFFFF,&H00231B1B,&H80302020,0,0,0,0,100,100,0,0,1,2,0,8,12,12,26,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def subtitle(path,rows,manual=False):
    lines=[ASS_HEADER.rstrip()]
    for row in rows:
        t=row["time_s"]
        target=row.get("target") or {}
        side=side_name(row.get("side") if manual else target.get("side"))
        unit=row.get("target_name") if manual else target.get("unit")
        xy=row.get("xy") if manual else target.get("xy_852x480_video")
        text=("人工复核" if manual else "自动")+"　"+(row.get("actor") or "角色未识别")+" · "+(row.get("skill") or "技能未识别")
        if xy:
            text+=f" → {side}"+(unit or f"位置 ({xy[0]}, {xy[1]})")
            mark=r"{\an5\pos("+f"{xy[0]},{xy[1]}"+r")\fs39\bord1\c&H54E9FF&}◎"
            lines.append(f"Dialogue: 1,{ass_time(max(0,t-.28))},{ass_time(t+.22)},Info,,0,0,0,,{mark}")
        lines.append(f"Dialogue: 0,{ass_time(max(0,t-.15))},{ass_time(t+1.4)},Info,,0,0,0,,{text}")
    atomic_text(path,"\n".join(lines)+"\n")


def link(from_dir,to,label):
    return f'<a href="{escape(Path(os.path.relpath(to,from_dir)).as_posix(),quote=True)}">{escape(label)}</a>'


def turn_card(turn,video,out,assets,counts):
    n=turn["id"]
    field=assets/f"turn-{n}-board.jpg"
    draft=assets/f"turn-{n}-draft.jpg"
    board(video,turn,field)
    frame_at(video,turn["draft_s"]).save(draft,quality=95)
    names={u["id"]:u["id"]+(f' {u["name"]}' if u["name"] else "") for u in turn["units"]}
    rows=[]
    for b in turn["buttons"]:
        targets="、".join(names.get(s,s) for s in b["targets"]) or "—"
        rows.append(f'<tr><th>{escape(b["name"])}</th><td>{escape(b["status"])}</td><td>{escape(targets)}</td><td>{escape(b["note"])}</td></tr>')
    title=f'{clock(turn["time_s"])}　{turn["actor"]} · {turn["skill"]} → {side_name(turn["side"])}{turn["target_name"]}'
    rings=counts["selected_skill_rings"]
    basic=counts["basic_candidates"]
    return f'''<article><h3>{escape(title)}</h3><figure><a href="assets/{field.name}"><img src="assets/{field.name}" width="852" height="480" alt="出手前的敌我单位标号，黄色为实际点选"></a>
<figcaption>黄色圈是实际点选的{turn["choice_id"]}。编号对应下表，本帧内敌我分别编号。</figcaption></figure>
<p>{escape(turn["identification"])} {link(out,draft,"查看对应翻牌帧")}</p>
<p>自动程序找到了本次技能的 {rings["correct"]}/{rings["reference"]} 个可见选取圈，额外报出 {rings["extra"]} 个。普攻候选位置检出 {basic["correct"]}/{basic["reference"]} 个，额外报出 {basic["extra"]} 个。下表列出人工逐项核对的目标。</p>
<table><thead><tr><th>技能</th><th>按钮</th><th>目标</th><th>依据</th></tr></thead><tbody>{"".join(rows)}</tbody></table></article>'''


def render(dev,held,reference):
    out=dev
    assets=out/"assets"
    assets.mkdir(exist_ok=True)
    manual=read(reference)
    dev_auto=read(dev/"decisions.json")
    dev_counts={r["reference"]["id"]:r["target_lists"] for r in read(dev/"decision-audit.json")["rows"]}
    test=read(held/"decision-audit.json")
    test_auto=read(held/"decisions.json")
    if dev_auto["sha256"]!=manual["video_sha256"] or test_auto["sha256"]!=test["video_sha256"]:
        raise ValueError("Mismatched recording")
    video=cv.VideoCapture(str(ROOT/".cache"/"media"/dev_auto["video"]))
    try:
        cards="".join(turn_card(turn,video,out,assets,dev_counts[turn["id"]]) for turn in manual["actions"])
    finally:
        video.release()
    subtitle(dev/"decisions.ass",dev_auto["events"])
    subtitle(dev/"manual-decisions.ass",manual["actions"],True)
    subtitle(held/"decisions.ass",test_auto["events"])
    subtitle(held/"manual-decisions.ass",[r["reference"] for r in test["rows"]],True)
    rows=[]
    for r in test["rows"]:
        g,e=r["reference"],r["prediction"] or {}
        p=e.get("target") or {}
        truth=(g["skill"] or "完整技能名待核")+" → "+(side_name(g["side"])+(g["target_name"] or str(g["xy"])) if g["xy"] else "未见单体点选")
        observed=(e.get("actor") or "—")+" · "+(e.get("skill") or "—")+" → "+(side_name(p.get("side"))+
                 (p.get("unit") or str(p["xy_852x480_video"])) if p else "—")
        rows.append(f'<tr><td>{clock(g["time_s"])}</td><td>{escape(g["actor"]+" · "+truth)}</td>'
                    f'<td>{escape(observed) if e else "未检出"}</td><td>{escape(g["note"])}</td></tr>')
    metrics="".join(f'<tr><th>{label}</th><td>{test["metrics"][k]["correct"]} / {test["metrics"][k]["reference"]}</td></tr>'
                    for k,label in [("time","出手时刻"),("actor","施法者"),("skill","实际技能"),("side","点选阵营"),("position","点选位置"),
                                    ("named_target","目标角色名与位置"),("complete","完整的施法者、技能、目标角色")])
    test_links=" · ".join([link(out,held/"decisions.ass","自动字幕"),link(out,held/"manual-decisions.ass","人工对照字幕"),
                           link(out,held/"decision-audit.json","逐项计分"),link(out,held/"decisions.json","自动原始结果")])
    buttons=test["checked_fuji_buttons"]
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>斗技出手与点选复核</title><style>
*{{box-sizing:border-box}}body{{max-width:1040px;margin:30px auto;padding:0 22px 48px;color:#202731;background:#fcfbf9;font:16px/1.65 "Microsoft YaHei",sans-serif}}h1,h2,h3{{line-height:1.4}}h2{{margin:2em 0 .6em}}h3{{margin:0 0 .7em}}a{{color:#175b80}}article{{padding:1.4em 0;border-top:1px solid #babebc}}figure{{margin:0}}figure img{{height:auto;max-width:100%;display:block}}figcaption{{font-size:.9em;color:#50606a}}table{{width:100%;border-collapse:collapse;background:white}}th,td{{padding:.45em .6em;text-align:left;border:1px solid #dadeda;vertical-align:top}}th{{background:#f0f3f2}}.metric{{max-width:540px}}nav a{{margin-right:1em}}@media(max-width:650px){{body{{padding:0 10px}}td,th{{font-size:14px;padding:.3em}}}}</style>
<h1>斗技出手与点选复核</h1><nav><a href="#cases">四个开发片段</a><a href="#test">独立测试</a><a href="#cases-test">新录像逐回合</a></nav>
<h2 id="cases">四次出手</h2><p>同一录像中的翻牌名牌、上阵卡、技能按钮、选取圈与模型用来整理这四例。表中“亮”仅表示画面中的按钮状态，战斗没有实际演示过的组合标为候选。坐标和图上编号均对应原录像。</p>
<p>{link(out,dev/"decisions.ass","自动字幕")} · {link(out,dev/"manual-decisions.ass","人工对照字幕")} · {link(out,dev/"decisions.json","自动原始结果")} · {link(out,reference,"手工目标编号和坐标")}</p>
{cards}<p>技能图标与作用对象参考 <a href="https://m.ali213.net/news/gl2602/1744133.html">葛叶技能介绍</a> 和 <a href="https://m.ali213.net/news/gl2601/1737233.html">藤原道长技能介绍</a>。</p>
<h2 id="test">独立测试　藤原技能讲解加斗技高星实战！</h2><p>整场处理，人工按每秒两帧查找玩家技能面板收起，再用原始帧复查点击和标题。时间容差 0.65 秒，点位要求同阵营且相距不超过 32 像素。人工未能辨清的字段不进入该项分母。</p>
<table class="metric"><thead><tr><th>字段</th><th>正确 / 可核对</th></tr></thead><tbody>{metrics}</tbody></table>
<p>程序报出 {test["events_emitted"]} 次，额外报出 {len(test["unmatched_predictions"])} 次。单独复核藤原道长 {buttons["turns"]} 回合的按钮，普攻 {buttons["correct_basic"]}/{buttons["turns"]}，名称与亮灰状态同时正确 {buttons["correct_buttons_with_state"]}/{buttons["reference_buttons"]}。其余角色的全部备选动作尚未建立独立参考。</p>
<p>{test_links} · <a href="https://www.bilibili.com/video/BV19w6eBnEMx/">原录像</a></p>
<h2 id="cases-test">新录像逐回合</h2><table><thead><tr><th>时间</th><th>人工复核</th><th>自动输出</th><th>人工依据</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
</html>'''
    atomic_text(out/"review.html",page)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development_run",type=Path)
    parser.add_argument("heldout_run",type=Path)
    parser.add_argument("development_reference",type=Path)
    args=parser.parse_args()
    render(args.development_run,args.heldout_run,args.development_reference)
