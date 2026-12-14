"""Build a candidate from the public CN encyclopedia's exact owner, skill and image IDs."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit
import threading
from urllib.parse import urlencode
import requests
import sys

HOST = "https://g37simulator.webapp.163.com"
CDN = "https://yys.res.netease.com/pc/zt/20161108171335"
TITLE = re.compile(r"<title>《阴阳师》手游式神录_式神(.*?)_")
local = threading.local()


def fetch(url, cache):
    # Reuse accepted public responses only when explicitly resuming a dated build.
    key = hashlib.sha256(url.encode()).hexdigest()
    dest = cache/key
    if dest.exists():
        return dest.read_bytes()
    if not hasattr(local, "session"):
        local.session = requests.Session()
        local.session.headers.update({"User-Agent":"onmyoji-public-encyclopedia-index/1.0"})
    if urlsplit(url).hostname not in {"yys.163.com", "yys.res.netease.com", "g37simulator.webapp.163.com"}:
        raise ValueError("Unrecognized official host")
    response = local.session.get(url, timeout=(5,15),allow_redirects=False)
    if response.status_code!=200:
        raise ValueError("HTTP "+str(response.status_code))
    data = response.content
    if not data or len(data)>2_000_000:
        raise ValueError("Missing or oversized public resource")
    temp = dest.with_suffix("."+str(threading.get_ident())+".tmp")
    temp.write_bytes(data)
    os.replace(temp, dest)
    return data


def get_unit(item, cache, index_names):
    uid, owner, skills = item
    reason = Counter()
    detail = f"https://yys.163.com/shishen/{uid}.html"
    if uid is None:
        ids = [key for key,(public_name,_) in index_names.items() if public_name==owner]
        if len(ids)!=1:
            return [],{"missing_unambiguous_official_owner_id":1}
        uid=ids[0]
        detail=f"https://yys.163.com/shishen/{uid}.html"
    listed = index_names.get(uid)
    sources = listed[1] if listed and listed[0]==owner else None
    if not sources:
        try:
            html = fetch(detail, cache)
            title = TITLE.search(html.decode("utf8"))
            if not title or title[1]!=owner:
                return [],{"official_owner_title_not_verified":1}
            sources = detail
        except Exception as ex:
            return [],{"official_owner_not_available":1}
    rows = {}
    for awake in (0,1):
        url = HOST+"/get_hero_skill?"+urlencode({"heroid":uid,"awake":awake,"level":0,"star":2})
        try:
            raw = fetch(url,cache)
            payload = json.loads(raw)
            records = payload.get("data")
            if not isinstance(records,dict):
                reason["unavailable_awake_"+str(awake)] += 1
                continue
        except (ValueError,requests.RequestException):
            reason["unavailable_awake_"+str(awake)] += 1
            continue
        for skill_id, skill in records.items():
            if not skill_id.isdigit() or not isinstance(skill,dict):
                continue
            name = skill.get("name"); icon = str(skill.get("icon",""))
            if not name or name not in skills or not re.fullmatch(r"\d{1,10}",icon):
                reason["missing_exact_sqlite_skill_or_resource_id"]+=1
                continue
            image_url = f"{CDN}/data/skill/{icon}.png?v11"
            try:
                data = fetch(image_url,cache)
                if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("Public artwork is not PNG")
                grid = icon_grid(data)
            except (ValueError,requests.RequestException):
                reason["missing_valid_public_png"] += 1
                continue
            identity = (name,icon,skill_id)
            if identity in rows: continue
            kind = skills[name]
            rows[identity] = {"owner":owner,"name":name,"source_owner_id":uid,
                "source_skill_id":f"netease/{uid}/{skill_id}","official_skill_id":int(skill_id),
                "source_image_id":icon,"source_name":name,"name_source":url,"owner_source":sources,
                "index_sha256":hashlib.sha256(raw).hexdigest(),
                "type":"Normal" if kind=="普攻" else ("Passive" if kind=="被动" else "Active"),
                "image_url":image_url,"sha256":hashlib.sha256(data).hexdigest(),
                "luma_grid_b64":base64.b64encode(grid).decode("ascii")}
    return list(rows.values()),reason


def main():
    global icon_grid
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--cache",type=Path,required=True,help="empty directory for a new retrieval, or same directory to resume an interrupted build")
    p.add_argument("--output",type=Path,help="defaults to data/official-skill-icons.json under --project")
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    a.output = a.output or a.project/"data"/"official-skill-icons.json"
    sys.path.insert(0,str(a.project.resolve()))
    from decision_public_icons import icon_grid
    db=sqlite3.connect((a.project.resolve()/"data/onmyoji.sqlite").as_uri()+"?mode=ro",uri=True)
    units=[]
    for uid,owner in db.execute("select id,name from decision_unit where role='shikigami' order by id"):
        skills=dict(db.execute("select name,kind from decision_skill where owner=?",(owner,)))
        units.append((uid,owner,skills))
    db.close()
    a.cache.mkdir(parents=True,exist_ok=True)
    names={}
    for rarity in range(1,7):
        u=HOST+f"/get_heroid_list?rarity={rarity}&page=1&per_page=300"
        try:
            groups=json.loads(fetch(u,a.cache))
            for uid,val in (groups.get("data") or {}).items():
                if uid.isdigit() and val.get("name"):names[int(uid)]=(val["name"],u)
        except (ValueError,requests.RequestException):
            continue
    rows=[];reasons=Counter()
    with ThreadPoolExecutor(max_workers=min(8,a.workers)) as threads:
        for result,why in threads.map(lambda v:get_unit(v,a.cache,names),units):
            rows.extend(result);reasons.update(why)
    if not rows:
        raise ValueError("No verified images; kept previous build")
    if a.output.exists():
        old = json.loads(a.output.read_bytes())
        old_keys = {(r["owner"],r["source_skill_id"]) for r in old["skills"]}
        present = {(r["owner"],r["source_skill_id"]) for r in rows}
        if old_keys-present:
            raise ValueError("Previous identities absent in retrieval; write a new dated candidate before replacing")
    out={"format":"netease-encyclopedia-v1","source_index":"https://yys.163.com/shishen/",
         "retrieved_utc":datetime.now(timezone.utc).isoformat(),"coverage":{"database_owners":len(units),
         "accepted_owners":len({r["owner"] for r in rows}),"accepted_skills":len(rows),"excluded_occurrences":dict(reasons)},"skills":rows}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    temp=a.output.with_suffix(".tmp");temp.write_text(json.dumps(out,ensure_ascii=False,indent=2),"utf8");os.replace(temp,a.output)
    print(json.dumps(out["coverage"],ensure_ascii=False))

if __name__=="__main__":main()

