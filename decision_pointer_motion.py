from math import dist
import cv2 as cv
import numpy as np



def _camera_motion(first, second):
    """Estimate camera motion from arena scenery; UI/mouse movement is an outlier."""
    if first is second:
        return np.eye(2,3,dtype=float)
    a,b=[cv.cvtColor(im[55:410,90:736],cv.COLOR_BGR2GRAY) for im in (first,second)]
    corners=cv.goodFeaturesToTrack(a,95,.025,12)
    if corners is None or len(corners)<12:return None
    points,valid,_=cv.calcOpticalFlowPyrLK(a,b,corners,None,winSize=(19,19),maxLevel=2)
    if points is None:return None
    good=valid.ravel().astype(bool)
    if good.sum()<10:return None
    offset=np.array([90,55],np.float32)
    fit,inliers=cv.estimateAffinePartial2D(corners[good,0]+offset,points[good,0]+offset,method=cv.RANSAC,
                                           ransacReprojThreshold=2.6,maxIters=400)
    return fit if fit is not None and inliers.sum()>=max(9,.5*good.sum()) else None
_POLAR_R=np.arange(3,17,dtype='float32')[:,None]
_POLAR_ANGLE=np.linspace(0.,2*np.pi,32,endpoint=False)
_PX=(_POLAR_R*np.cos(_POLAR_ANGLE)).astype('float32')
_PY=(_POLAR_R*np.sin(_POLAR_ANGLE)).astype('float32')



def _annulus_geometry(frame,xy):
    x,y=xy
    img=frame[y-22:y+23,x-22:x+23]
    if img.shape[:2]!=(45,45):return 0
    g=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    rays=cv.remap(g,22+_PX,22+_PY,cv.INTER_LINEAR).astype('float32')
    edge=rays[2:-2]-.5*(rays[:-4]+rays[4:])
    # Arc support is measured around a whole circle, including the upper hemisphere.
    return float((edge[2:]>9).mean(axis=1).max())



def _ring_signal(frame,xy,side):
    x,y=xy
    img=frame[y-17:y+18,x-17:x+18]
    if img.shape[:2]!=(35,35):return None
    rays=cv.remap(img,17+_PX[:8],17+_PY[:8],cv.INTER_LINEAR).astype('float32')
    b,g,r=cv.split(rays)
    tint=np.minimum(r-b,(r+g)*.5-b) if side=="enemy" else np.minimum(b-r,g-.89*r)
    return np.mean(np.clip(tint,-25,95),axis=0).reshape(8,4).mean(axis=1)



def _native_rings(frames,changed_rings):
    early=[im for t,im in frames.items() if -.38<=t<=-.16]
    later=[im for t,im in frames.items() if .035<=t<=.16]
    if len(early)<2 or len(later)<2:return [],None
    before=np.median(early[::max(1,len(early)//4)],axis=0).astype('uint8')
    after=np.median(later[::max(1,len(later)//3)],axis=0).astype('uint8')
    camera=_camera_motion(before,after)
    if camera is None:return [],None
    transformed=np.linalg.norm(camera[:,:2]-np.eye(2))>0.014 or np.linalg.norm(camera[:,2])>3
    aligned=cv.warpAffine(after,camera,(852,480),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP) if transformed else after
    changes=changed_rings(before,aligned)
    notes=[]
    for change in changes:
        if change['colour_change']<16:continue
        x,y=change['xy'];side=change['side']
        options=[(_annulus_geometry(before,(x+dx,y+dy)),abs(dx)+abs(dy),x+dx,y+dy)
                 for dx in range(-3,4) for dy in range(-3,4)]
        arc,_,x,y=max(options,key=lambda z:(z[0],-z[1]))
        if arc<.57:continue
        old=_ring_signal(before,(x,y),side);new=_ring_signal(aligned,(x,y),side)
        if old is None or new is None:continue
        dropped=old-new
        if np.median(dropped)<10 or (dropped>7).sum()<5:continue
        camera_shift=float(np.linalg.norm(camera@np.array([x,y,1.])-np.array([x,y])))
        if camera_shift>11:continue
        # Verify on native frames that the colour loss persisted after closure.
        # All centres share the same camera check; fast unregistered pans are rejected.
        contrast=float(np.median(dropped));clock=[]
        for t,im in frames.items():
            if not -.16<=t<=.16:continue
            sig=_ring_signal(im,(x,y),side)
            frac=float(np.median((sig-new)[dropped>7]))/contrast
            clock.append((t,frac))
        disappear=next((t for i,(t,v) in enumerate(clock[:-1]) if v<.44 and clock[i+1][1]<.51
                        and any(w>.65 for _,w in clock[:i])),None)
        if disappear is None or not -.12<=disappear<=.12:continue
        notes.append({'xy':[x,y],'side':side,'arc_fraction':round(arc,3),'colour_drop':round(contrast,2),
                      'vanished_s':round(disappear,4),'camera_shift_px':round(camera_shift,2)})
    return notes,camera



def _cursor_change(old,new,xy):
    x,y=xy
    a=old[y:y+18,x:x+12];b=new[y:y+18,x:x+12]
    if a.shape[:2]!=(18,12):return 0.
    return float(np.mean(cv.absdiff(a,b).max(axis=2)>38))



def _arrow_ink(image, point):
    """Local appearance of one opaque, connected arrow and its dark outline."""
    x,y=point
    if x<3 or y<3 or y+36>image.shape[0] or x+30>image.shape[1]:
        return None
    tile=image[y-3:y+36,x-3:x+30]
    gray=cv.cvtColor(tile,cv.COLOR_BGR2GRAY)
    yy,xx=np.indices(gray.shape)
    roi=(yy>=3)&(xx>=2)&(xx<=yy+5)&(yy<34)
    white=(roi&(gray>173)&(tile.max(axis=2).astype(int)-tile.min(axis=2)<80)).astype('uint8')
    _,labels,stats,_=cv.connectedComponentsWithStats(white)
    seeds=labels[5:11,3:8];counts=np.bincount(seeds.ravel())
    if len(counts)<2:return None
    group=int(np.argmax(counts[1:])+1)
    if counts[group]<4:return None
    left,top,width,height,area=stats[group]
    if not (4<=width<=24 and 6<=height<=30 and left<=6 and top<=8 and area>=19):return None
    body=(labels==group).astype('uint8')
    border=(cv.dilate(body,np.ones((3,3),np.uint8))>0)&(body==0)&(gray<116)
    inside=(body>0)&(gray>185)
    if border.sum()<10 or inside.sum()<12:return None
    return tile,inside,border



def _sprite_agreement(template,image,point):
    """Opaque fill and rim must move together; allow anti-aliasing and one-pixel jitter."""
    if template is None:return 0.
    x,y=point
    if x<4 or y<4 or y+37>image.shape[0] or x+31>image.shape[1]:
        return 0.
    tile,inside,border=template
    best=0.
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            other=image[y+dy-3:y+dy+36,x+dx-3:x+dx+30]
            difference=cv.absdiff(tile,other).max(axis=2)
            grade=min(np.mean(difference[inside]<59),np.mean(difference[border]<65))
            best=max(best,float(grade))
    return best



def _native_gesture(observed,frames,ring,style,camera_cache):
    xy=ring['xy'];vanished=ring['vanished_s']; times=sorted(observed)
    near=[]
    for t in times:
        if not vanished-.54<=t<=vanished+.035:continue
        picks=[p for p in observed[t] if p[0]>=.73 and dist(p[1],xy)<=28]
        if picks:near.append((t,max(picks,key=lambda p:p[0]-.004*dist(p[1],xy))))
    if len(near)<2:return None
    hypotheses=[]
    for t,p in near:
        dwell=[(u,q) for u,q in near if abs(t-u)<=.22 and dist(q[1],p[1])<=8]
        if len(dwell)<2 or dwell[-1][0]-dwell[0][0]<.031:continue
        if vanished-dwell[-1][0]>.38:continue
        tip=np.rint(np.median([q[1] for _,q in dwell],axis=0)).astype(int).tolist()
        quality=float(np.median([q[0] for _,q in dwell]))
        if quality<.765:continue
        for direction,anchor in [('departure',dwell[-1]),('arrival',dwell[0])]:
            at,seed=anchor
            # Multiple native samples of the same icon after it leaves (or before
            # it reaches) the target distinguish a cursor from a static white glyph.
            previous=[]
            cache=camera_cache.setdefault("sprites",{})
            def resemblance(u,choice):
                if style=="glove":
                    return 1.
                key=(at,seed[1],u,choice[1])
                if key not in cache:
                    anchor=(at,seed[1])
                    if anchor not in cache:
                        cache[anchor]=_arrow_ink(frames[at],seed[1])
                    cache[key]=_sprite_agreement(cache[anchor],frames[u],choice[1])
                return cache[key]
            for u in (times if direction=='departure' else reversed(times)):
                dt=abs(u-at)
                if not ((u-at)*(1 if direction=='departure' else -1)>0 and dt<=.32):
                    continue
                if any(dist(tip,item[1])<=7 and item[0]>=quality-.065 for item in observed[u]):
                    continue
                if _cursor_change(frames[at],frames[u],tip)<.25:
                    continue
                current=[]
                for choice in observed[u]:
                    score,point,size=choice
                    travel=dist(tip,point)
                    if score<max(.74,quality-.14) or not 12<=travel<=min(660,44+4700*dt):
                        continue
                    if max(seed[2],size)/max(1,min(seed[2],size))>1.9:
                        continue
                    if any(dist(point,item[1])<8 and item[0]>=score-.08 for item in observed[at]):
                        continue
                    agreement=resemblance(u,choice)
                    if agreement<.54:
                        continue
                    current.append((u,choice,agreement))
                    for v,q,prior_agreement in previous:
                        if abs(u-v)>.09 or travel<23 or dist(point,q[1])<5:
                            continue
                        if agreement+prior_agreement<1.20:
                            continue
                        pa=np.array(q[1])-tip
                        pb=np.array(point)-tip
                        if np.dot(pa,pb)<.78*np.linalg.norm(pa)*travel or travel+10<np.linalg.norm(pa):
                            continue
                        if dist(point,q[1])>20+4400*abs(u-v):
                            continue
                        pair=(at,u)
                        if pair not in camera_cache:
                            camera_cache[pair]=_camera_motion(frames[at],frames[u])
                        camera=camera_cache[pair]
                        if camera is None:
                            continue
                        projected=camera@np.array([*tip,1.])
                        independent=float(np.linalg.norm(projected-point))
                        if independent<20 or independent<.62*travel:
                            continue
                        path=[(at,seed),(v,q),(u,choice)]
                        motion_agreement=min(agreement,prior_agreement)
                        rank=(quality+.13*min(1,len(dwell)/4)+.08*min(1,travel/70)
                              -.006*dist(tip,xy)+.18*motion_agreement)
                        hypotheses.append((rank,{'style':style,'xy':tip,'shape_score':round(quality,3),
                            'dwell_start':dwell[0][0],'dwell_end':dwell[-1][0],'movement':direction,
                            'sprite_agreement':round(motion_agreement,3),
                            'approach_px':round(travel,1),'camera_relative_travel_px':round(independent,1),
                            'path':[{'offset_s':tt,'xy':list(qq[1]),'shape_score':round(float(qq[0]),3)} for tt,qq in sorted(path)]}))
                previous=[row for row in previous if abs(u-row[0])<=.09]+current
    return max(hypotheses,key=lambda x:x[0]) if hypotheses else None



def native_selection(frames, selection_reader, changed_rings):
    """Associate a moving cursor with the group of rings that vanish at selection."""
    from decision_pointer import outline_candidates
    rings,_=_native_rings(frames,changed_rings)
    result={'rings':rings,'style':None,'tracks':[],'reason':None}
    candidates=[r for r in rings if any(
        p is not r and p['side']==r['side'] and abs(p['vanished_s']-r['vanished_s'])<=.085
        and dist(r['xy'],p['xy'])>=30 for p in rings)]
    if not candidates:
        result['reason']='no_synchronous_group_of_selectable_rings'
        return None,result
    samples={t:im for t,im in frames.items() if -.6<=t<=.16}
    camera_cache={}
    for style in ('outlined_arrow','glove'):
        if style=='outlined_arrow':
            seen={t:outline_candidates(im) for t,im in samples.items()}
        else:
            seen={}
            for t,im in samples.items():
                hit=selection_reader.cursor_at(im)
                seen[t]=[(hit[1],hit[0],selection_reader.hand.shape[0])] if hit and hit[1]>=.68 else []
        outcomes=[]
        for ring in candidates:
            motion=_native_gesture(seen,samples,ring,style,camera_cache)
            if motion is None:continue
            rank,track=motion
            outcomes.append((rank+.42*ring['arc_fraction'],ring,track))
        if not outcomes:continue
        outcomes.sort(reverse=True,key=lambda o:o[0])
        result['tracks']=[dict(track,ring_xy=ring['xy'],rank=round(rank,3)) for rank,ring,track in outcomes]
        rank,ring,track=outcomes[0]
        result['style']=style
        if len(outcomes)>1 and rank-outcomes[1][0]<.11:
            result['reason']='multiple_native_destinations'
            return None,result
        result['accepted']={'ring':ring,'track':track}
        return {'xy':ring['xy'],'side':ring['side'],'pointer_xy':track['xy'],'method':'moving_pointer_and_target',
                'input_style':style,'input_support':'native_cursor_and_vanishing_ring'},result
    result['reason']='no_camera_independent_cursor_motion_at_ring'
    return None,result
