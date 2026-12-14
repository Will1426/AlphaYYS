"""Compare independently dated CN skill descriptions with the pinned local catalog."""
import hashlib, html, json, re, sqlite3, sys, unicodedata
from pathlib import Path
import requests

SOURCE_REPO='xxm111288/Skill-of-betting-prediction-of-Onmyoji'
COMMIT='a324efcc821f8c70849a63b6f44c77156d7a0098'
FILE='yys-duel-betting-predict/kb/data/shishen.json'
ROOT=Path.cwd()
def norm(value):
    # Ignore typography. Preserve every digit and every Chinese content character.
    return ''.join(c for c in unicodedata.normalize('NFKC',html.unescape(value)) if not c.isspace() and c not in "「」『』“”")
def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def explicit_single_scope(description):
    # Only the opening active instruction is admissible. A later damage,
    # follow-up, passive trigger or mass effect does not prove a UI selection.
    text=norm(description)
    direct=text.split("【施放】",1)[-1].split("。",1)[0]
    if any(term in direct for term in ("随机","自动","全体","所有","开场","战斗开始","生命最低","生命最高")):
        return None
    enemy=re.search(r"^(?:对(?:指定|1名|一名)?敌方目标|攻击(?:指定|1名|一名)?敌方目标|为(?:指定|1名|一名)?敌方目标)",direct)
    ally=re.search(r"^(?:对|为|治疗)(?:指定|1名|一名)?友方目标",direct)
    return "enemy" if enemy else "ally" if ally else None


def main():
    url=f'https://raw.githubusercontent.com/{SOURCE_REPO}/{COMMIT}/{FILE}'
    response=requests.get(url,timeout=30);response.raise_for_status()
    doc=response.json();assert doc['fetched']=='2026-09-24' and len(doc['units'])==doc['count']
    cx=sqlite3.connect('file:data/onmyoji.sqlite?mode=ro',uri=True);cx.row_factory=sqlite3.Row
    anchor=cx.execute('select sha from active').fetchone()[0];validated={}
    for unit in doc['units']:
        row=cx.execute('select name from character_version where rev=? and id=?',(anchor,unit['id'])).fetchone()
        if not row or row[0]!=unit['name']:continue
        theirs=[(s['slot'],s['name'],s['cost'],norm(s['desc']),[norm(t) for t in s['upgrades']]) for s in unit['skills']]
        ours=[(s['ordinal'],s['name'],s['orbs'],norm(s['effect']),[norm(f"Lv.{a['level']}"+a['effect']) for a in json.loads(s['levels_json'])]) for s in
              cx.execute('select * from skill_version where rev=? and character_id=? order by ordinal',(anchor,unit['id']))]
        if not theirs or len(theirs)!=len(ours) or theirs!=ours:continue
        validated[unit['name']]={'id':unit['id'],'skills':[s[1] for s in theirs], 'kit_sha256':digest(ours),'explicit_click_scopes':{s['name']:scope for s in unit['skills'] if (scope:=explicit_single_scope(s['desc']))}}
    result={'capture_day_cn':'2026-09-24','committed_utc':'2026-09-24T13:39:24Z','source':url,'upstream_commit':COMMIT,
            'source_sha256':hashlib.sha256(response.content).hexdigest(),'reference_sha':anchor,'verified_fields':['complete_active_skill_list','order','names','cost','description','all_level_upgrades'],
            'scope':'exact_observed_training_fields_only','units':validated}
    out=ROOT/'data'/'dated-skill-kits.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=1)+'\n','utf8')
    print(len(validated),'complete exact kits from',doc['count'])
if __name__=='__main__':main()
