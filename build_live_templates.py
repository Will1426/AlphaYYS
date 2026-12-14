"""Build optional local HUD anchors from four scenes of a recording you control."""
import argparse
import os
from pathlib import Path
import tempfile

import cv2 as cv
import numpy as np

from replay_viewport import FULL, normalized

REGIONS={"draft":[("draft",402,14,48,51,False)],
         "detail":[("detail",502,69,40,134,False)],
         "gear":[("gear",3,2,135,31,False)],
         "battle":[("battle_chat",114,13,13,13,True),("battle_orbs",378,460,12,16,True)]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    for name in REGIONS:
        parser.add_argument("--"+name,type=float,required=True,metavar="SECONDS")
    parser.add_argument("--viewport",nargs=4,type=int,default=FULL)
    args=parser.parse_args()
    cap=cv.VideoCapture(str(args.video))
    refs={}
    try:
        if not cap.isOpened():
            parser.error("录像无法打开")
        x,y,w,h=args.viewport
        if min(x,y)<0 or min(w,h)<1 or x+w>852 or y+h>480:
            parser.error("视口越界")
        for scene,regions in REGIONS.items():
            stamp=getattr(args,scene)
            if stamp<0:
                parser.error("场景时间须为非负数")
            cap.set(cv.CAP_PROP_POS_MSEC,1000*stamp)
            ok,raw=cap.read()
            if not ok:
                parser.error(scene+" 缺少可解码画面")
            image=normalized(raw,args.viewport)
            for key,x,y,w,h,gray in regions:
                ref=image[y:y+h,x:x+w]
                if gray:
                    ref=cv.cvtColor(ref,cv.COLOR_BGR2GRAY)
                if ref.std()<3:
                    parser.error(key+" 区域过于平坦，请核对时间和视口")
                refs[key]=ref
    finally:
        cap.release()
    target=Path(__file__).resolve().parent/"data/live-ui.npz"
    target.parent.mkdir(exist_ok=True)
    temp=None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:
            temp=Path(f.name)
            np.savez_compressed(f,**refs)
        os.replace(temp,target)
    finally:
        if temp:
            temp.unlink(missing_ok=True)
    print(target)


if __name__=="__main__":
    main()

