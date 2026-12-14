"""Recognize the local Kagura portrait missed by the shikigami-only catalog."""
import base64
import numpy as np

from attention_clock import rim_side, rim_consensus
from match_tracker import patch, signature

# Normalized, zero-mean descriptor from the user's labelled manual turn.
_FACE=np.frombuffer(base64.b64decode("4d7c7+/m4uPe7/H+4dne5N7r9fXz7/DuDhMRBwkO6eHo8Ozx183T4dvb5OX06+jwCA8WGSAc+PT85tns7eTyAAIF0cbI5N7dDxEO49ni5uDp4tvnBAYE+/kB6N3t9/T7DhMR5Nzh7Ofl2dHS7+zu2s3a8Of1/OwLHyUmIiwuDQ8X7+zt7+7z3NPbMDkyISgh5eDc0sfL08bO6eDsJS8uKjY0JjIzGx4pAPcN5dzi1cjU6eXlIikeKC8oEhcW7Ong0snH4dvfJzEvKjQyKzY0KDIxBwYJ1cnQ3NHWCQsGAQH/AgMA6uXm7ezk6OPj1MnPGyEgKjQyKDIxJzEv9fT47OboEBMJICce3tbX5+Pe9vTwCQwE+fn01M3R5eLpGyMkHSMeCw8I6+bm6uTkGh4UIykhCQwBBwn//f/17e7o3Nnp2s/c+Pr7Gh8XFxwTAQH86eHmHyQe/P7x9/js9vbs7/Hw8PL2597nEhQRJSwmLTUuKjEq/vr9EBMOCAsDAAL3+PnvDREJAwACCggLLTYvMTozMDkyIich9/jsAAL2Gh8WGh0ZDQ4SIywpLzgxLzcvIyohIykkGBwaLTYv"),np.int8).astype(np.float32)
_FACE/=np.linalg.norm(_FACE)


def kagura_face(frame,point):
    if point.get("action_class") or not {"x","y","radius"}<=point.keys():
        return False
    x,y=point["x"],point["y"]
    big=point["radius"]>=18
    if not (0<x<frame.shape[1] and 0<y<frame.shape[0]):
        return False
    # Reject unrelated portraits before the more expensive alignment search.
    centre=signature(patch(frame,(x,y),17 if big else 10))
    if centre is None or float(centre@_FACE)<.32:
        return False
    step=2 if big else 1
    for radius in ((17,16,19) if big else (10,9,11)):
        for dx in (0,step,-step,2*step,-2*step):
            for dy in (0,-step,step):
                v=signature(patch(frame,(x+dx,y+dy),radius))
                if v is not None and float(v@_FACE)>=.79:
                    return True
    return False


def read_queue(frame,points,face,seats):
    """Use the actual next visible disk. A gap never promotes a distant caster."""
    masters={s["slot"][:-2]:s for s in seats if s["slot"].endswith("-4")}
    rail=[]
    upcoming=[]
    for p in points:
        if p.get("action_class") or "y_norm" not in p:
            continue
        side=rim_side(p.get("colour"))
        name=p.get("unit")
        if not name and kagura_face(frame,p):
            side=side or rim_side(rim_consensus(frame,p["x"],p["y"],p["radius"]))
            if side:
                name="神乐"
        if name=="神乐" and side in masters:
            seat=masters[side]
            if seat.get("unit") in (None,name) and not seat.get("conflict"):
                seat.update(unit=name,identity=True)
            else:
                name=None
        if side and name:
            rail.append(dict(unit=name,side=side,y=p["y_norm"]))
        if p is not face and p.get("radius",14)<18 and (not face or p["y_norm"]<face.get("y_norm",1)):
            upcoming.append((p["y_norm"],side,name))
    if upcoming:
        _,side,name=max(upcoming,key=lambda i:i[0])
        return rail,(side,name)
    return rail,None
