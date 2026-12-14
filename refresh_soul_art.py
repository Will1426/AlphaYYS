"""Build an inner-circle feature index from the public GuideMyoji soul gallery."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from urllib.request import Request,urlopen
import cv2 as cv
import numpy as np
from equipment_icons import inner_vector, ROOT

GALLERY="https://guidemyoji.com/souls/"
def fetch(url):
    with urlopen(Request(url,headers={"User-Agent":"OnmyojiStrategy/1.0 (public art references)"}),timeout=25) as resp:
        return resp.read()

def main(db,out):
    html=fetch(GALLERY).decode("utf8")
    items=re.findall(r'<button\b[^>]*>(?:(?!</button>).)*?<img src="(https://img.guidemyoji.com/souls/profile/\d+)"[^>]*>.*?<p class="type-tag[^"]*"[^>]*>([^<]+)</p>.*?</button>',html,re.S)
    with sqlite3.connect(Path(db).resolve().as_uri()+"?mode=ro",uri=True) as cx:
        known={r[0] for r in cx.execute("select name from soul")}
    rows=[(url,name) for url,name in items if name in known]
    if not rows:raise ValueError("No catalog names matched the public gallery")
    def read(item):
        url,name=item
        raw=fetch(url)
        im=cv.imdecode(np.frombuffer(raw,'uint8'),cv.IMREAD_UNCHANGED)
        if im is None or im.ndim!=3:raise ValueError(url)
        if im.shape[2]==4:
            x,y,w,h=cv.boundingRect(np.uint8(im[:,:,3]>110));im=im[y:y+h,x:x+w,:3]
        h,w=im.shape[:2];vec=[]
        # Include the public gallery's centred circle and upper-body/head crops.
        for fx,fy,size in ((.5,.5,.98),(.5,.34,.64),(.36,.30,.46),(.50,.27,.45),(.65,.32,.47)):
            radius=int(min(w,h)*size/2);x,y=int(w*fx),int(h*fy)
            v=inner_vector(im[max(0,y-radius):min(h,y+radius),max(0,x-radius):min(w,x+radius)])
            if v is not None:vec.append(v)
        return {"name":name,"url":url,"sha256":hashlib.sha256(raw).hexdigest()},vec
    with ThreadPoolExecutor(5) as pool:data=list(pool.map(read,rows))
    names=[m["name"] for m,vs in data for v in vs]
    np.savez_compressed(out,names=np.asarray(names),vectors=np.stack([v for _,vs in data for v in vs]))
    Path(out).with_suffix(".json").write_text(json.dumps({"gallery":GALLERY,"assets":[m for m,_ in data],
        "unmatched_catalog_names":sorted(known-set(names))},ensure_ascii=False,indent=2),encoding="utf8")
    print(len(set(names)),"sets;",len(names),"inner-circle descriptors")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--db",type=Path,default=ROOT/"data/onmyoji.sqlite")
    ap.add_argument("--out",type=Path,default=ROOT/"data/soul-inner-art.npz")
    args=ap.parse_args();main(args.db,args.out)
