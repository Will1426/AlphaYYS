"""Spatially distributed arena movement on registered game frames; no pointer required."""
import cv2 as cv
import numpy as np


def thumbnail(bgr):
    return cv.pyrDown(cv.cvtColor(bgr,cv.COLOR_BGR2GRAY))


def measure(first, last):
    """Distinguish scene-wide motion from characters/effects moving against static scenery."""
    if first.shape!=last.shape:
        return {"kind":"unresolved"}
    h,w=first.shape
    points=[]
    # Divide feature selection evenly: many corners on one animated model cannot outvote the field.
    for y in range(3):
        for x in range(4):
            x1,x2=round(w*(x+.25)/4),round(w*(x+.75)/4)
            y1,y2=round(h*(y+.2)/3),round(h*(y+.8)/3)
            part=first[y1:y2,x1:x2]
            if min(part.shape)<4:continue
            found=cv.goodFeaturesToTrack(part,8,.015,max(2,min(part.shape)//9))
            if found is not None:
                points.extend(found[:,0]+np.float32([x1,y1]))
    if len(points)<12:return {"kind":"unresolved"}
    src=np.float32(points).reshape(-1,1,2)
    dst,ok,_=cv.calcOpticalFlowPyrLK(first,last,src,None)
    if dst is None:return {"kind":"unresolved"}
    back,rev,_=cv.calcOpticalFlowPyrLK(last,first,dst,None)
    if back is None:return {"kind":"unresolved"}
    error=np.linalg.norm(src[:,0]-back[:,0],axis=1)
    good=ok.ravel().astype(bool)&rev.ravel().astype(bool)&(error<=1.5)
    if good.sum()<12:return {"kind":"unresolved"}
    src,dst=src[good,0],dst[good,0]
    fit,inliers=cv.estimateAffinePartial2D(src,dst,method=cv.RANSAC,ransacReprojThreshold=1.5)
    if fit is None or inliers is None:return {"kind":"unresolved"}
    inside=inliers.ravel().astype(bool)
    cells=(src[:,0]*4/w).astype(int)+4*(src[:,1]*3/h).astype(int)
    # Every spatial cell gets one vote. Require support on both sides and at different heights.
    field=[i for i in np.unique(cells) if inside[cells==i].mean()>.5]
    if (len(field)<6 or len({i//4 for i in field})<2 or len({i%4 for i in field})<3):
        return {"kind":"unresolved","support_cells":len(field)}
    predicted=src@fit[:,:2].T+fit[:,2]
    scatter=float(np.median(np.linalg.norm(dst[inside]-predicted[inside],axis=1)))
    shifts=np.linalg.norm(predicted-src,axis=1)
    magnitude=float(np.median([np.median(shifts[cells==i]) for i in field]))
    bound=max(1.,3*scatter,3*float(np.median(error[good])))
    local=bool(np.any(np.linalg.norm(dst-src,axis=1)>2*bound))
    kind="field_motion" if magnitude>bound else "local_motion" if local else "stable"
    return {"kind":kind,"support_cells":len(field),"shift_fraction":round(magnitude/float(np.hypot(w,h)),5)}


def target_evidence(hits, moving):
    if not moving:
        return hits
    # Camera motion can change raw lengths, tile counts and screen positions.
    # Two stable ratio readings or localized text may still establish a real impact.
    kept=[]
    for hit in hits:
        signals=[s for s in hit["signals"] if s["registered"] and
                 (s.get("normalized_bar") or s["type"] in {"number","resist"})]
        if signals and hit.get("bound") and hit.get("unit"):
            kept.append({**hit,"signals":signals})
    return kept
