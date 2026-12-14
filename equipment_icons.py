"""Visual four-piece evidence in a registered rail or popup. All coordinates are game pixels."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3
import cv2 as cv
import numpy as np
from soul_review import ROOT, LEDGER, sources
from arena_seats import enemy_avatar_boxes, in_player_avatar

INDEX=ROOT/"data/soul-inner-art.npz"

def development_crops(kind,exclude_video,ledger=LEDGER,policies=None):
    allowed=[digest for digest,row in (sources() if policies is None else policies).items()
             if row["usage"]=="development" and digest!=exclude_video]
    if not allowed or not Path(ledger).is_file():return []
    marks=",".join("?" for _ in allowed)
    sql=f"""SELECT c.label,c.png FROM crops c JOIN answers a ON a.qid=c.qid AND c.video_sha=a.video_sha
            WHERE a.usage='development' AND a.kind='value' AND c.video_sha IN ({marks})
            AND c.kind=? AND c.label IS NOT NULL"""
    with closing(sqlite3.connect(Path(ledger).resolve().as_uri()+"?mode=ro",uri=True)) as cx:
        return [(label,img) for label,png in cx.execute(sql,[*allowed,kind])
                if (img:=cv.imdecode(np.frombuffer(png,np.uint8),cv.IMREAD_COLOR)) is not None]


def inner_vector(image):
    if image is None or min(image.shape[:2])<6:return None
    small=cv.resize(image,(16,16),interpolation=cv.INTER_AREA)
    y,x=np.ogrid[-7.5:8,-7.5:8]
    pixels=small[(x*x+y*y)<=5.9**2].astype(np.float32)
    if pixels.std(axis=0).max()<9:return None
    pixels-=pixels.mean(axis=0)
    v=pixels.ravel()
    return v/max(np.linalg.norm(v),1.)


def native_inner_views(image):
    """Account for the user's box including part of the rim or missing one side of the disc."""
    height, width = image.shape[:2]
    if min(height, width) < 6:
        return []
    vectors = []
    for scale in (.62, .75, .85, 1., 1.16):
        size = max(6, round(min(width, height) * scale))
        for dx in (-.1875, -.125, -.0625, 0., .0625, .125, .1875):
            for dy in (-.1875, -.125, -.0625, 0., .0625, .125, .1875):
                center = ((width-1) * (.5+dx), (height-1) * (.5+dy))
                crop = cv.getRectSubPix(image, (size,size), center)
                vector = inner_vector(crop)
                if vector is not None:
                    vectors.append(vector)
    return vectors


class EquipmentArt:
    def __init__(self,exclude_video=None,index=INDEX):
        self.names=[];vectors=[]
        if Path(index).is_file():
            with np.load(index,allow_pickle=False) as packed:
                self.names=list(packed["names"])
                vectors=list(packed["vectors"])
        # Standalone/live callers can omit a digest. Offline evaluation must
        # pass the source digest to exclude that recording's own annotations.
        if exclude_video or (exclude_video is None and Path(index)==INDEX and Path(LEDGER).is_file() and (ROOT/"data/review-sources.json").is_file()):
            for name,image in development_crops("soul_icon",exclude_video or "live"):
                views = native_inner_views(image)
                self.names.extend([name] * len(views))
                vectors.extend(views)
        if not vectors and not exclude_video and Path(index) == INDEX:
            from vision_reference import bank, vectors as signatures
            if bank():
                self.names = bank()["sets"]
                vectors = signatures("soul")
        self.vectors=np.asarray(vectors,dtype=np.float32)
        self.names=np.asarray(self.names)
        self.classes=set(self.names)

    def nearest(self,img):
        v=inner_vector(img)
        if v is None or len(self.classes)<2:return []
        scores=np.einsum("ij,j->i",self.vectors,v)
        candidates=sorted(((str(k),float(scores[self.names==k].max())) for k in self.classes),key=lambda pair:-pair[1])
        return [(name,round(score,4)) for name,score in candidates[:3] if score>=.38]

    def read(self,img):
        v=inner_vector(img)
        if v is None or len(self.classes)<2:return None
        scores=np.einsum("ij,j->i",self.vectors,v)
        i=int(scores.argmax());score=float(scores[i]);label=str(self.names[i])
        margin=score-float(scores[self.names!=label].max())
        return (label,score) if score>=.78 and margin>=.095 else None


def status_tile_at(image,box,bars=(),*,rail=False):
    """Recognize a square HUD tile by its dark frame and a second, aligned tile of the same size."""
    x,y,r,b=map(int,box)
    width,height=r-x,b-y
    if min(width,height)<6 or max(width,height)>62 or max(width,height)>1.7*min(width,height):
        return False
    pad=min(54,2*max(width,height))
    left,top=max(0,x-pad),max(0,y-pad)
    patch=image[top:min(image.shape[0],b+pad),left:min(image.shape[1],r+pad)]
    if min(patch.shape[:2],default=0)<9:return False
    gray=cv.cvtColor(patch,cv.COLOR_BGR2GRAY)
    cx,cy=(x+r)/2,(y+b)/2
    anchors=[(u,v) for u,v,*_ in bars if -7<=cx-u<=80 and 5<=v-cy<=48]
    # On the rail a complete visible rim can overlap edge clutter from the battlefield.
    use_edges=bool(anchors) and not (rail and width==height and popup_rim(image,(x,y,r,b)))
    if use_edges:
        # Washed-out streams can preserve tile edges while lifting their black levels.
        gx=np.abs(cv.Sobel(gray,cv.CV_32F,1,0));gy=np.abs(cv.Sobel(gray,cv.CV_32F,0,1))
        vert=cv.dilate(((gx>58)&(gx>1.5*gy)).astype(np.uint8),np.ones((1,3),np.uint8))
        horiz=cv.dilate(((gy>58)&(gy>1.5*gx)).astype(np.uint8),np.ones((3,1),np.uint8))
        vertical,horizontal=cv.integral(vert),cv.integral(horiz)
    else:
        vertical=horizontal=cv.integral((gray<66).astype(np.uint8))
    light=cv.integral((gray>106).astype(np.uint8))

    for size in range(max(8,round(.53*min(width,height))),min(29,round(1.45*max(width,height)),*gray.shape)+1):
        rows=gray.shape[0]-size+1
        cols=gray.shape[1]-size+1
        def fraction(table,x0,y0,x1,y1):
            a=table[y1:y1+rows,x1:x1+cols]-table[y0:y0+rows,x1:x1+cols]
            a-=table[y1:y1+rows,x0:x0+cols]-table[y0:y0+rows,x0:x0+cols]
            return a/((x1-x0)*(y1-y0))
        edge=max(1,round(.09*size))
        trim=max(2,round(.15*size))
        top_edge=fraction(horizontal,trim,0,size-trim,edge)
        lower_edge=fraction(horizontal,trim,size-edge,size-trim,size)
        left_edge=fraction(vertical,0,trim,edge,size-trim)
        right_edge=fraction(vertical,size-edge,trim,size,size-trim)
        squares=(np.minimum.reduce([top_edge,lower_edge,left_edge,right_edge])>=.52)
        squares&=(top_edge+lower_edge+left_edge+right_edge>=2.94)
        squares&=fraction(light,trim,trim,size-trim,size-trim)>=.16
        if not np.any(squares):continue
        # Horizontal and vertically stacked rows share edges or a narrow gap.
        tolerance=max(2,round(.13*size))
        neighbours=cv.dilate(squares.astype(np.uint8),np.ones((2*tolerance+1,2*tolerance+1),np.uint8))
        step=size+1
        grid=np.zeros_like(squares)
        if cols>step:
            grid[:,step:]|=neighbours[:,:-step]!=0
            grid[:,:-step]|=neighbours[:,step:]!=0
        if rows>step:
            grid[step:,:]|=neighbours[:-step,:]!=0
            grid[:-step,:]|=neighbours[step:,:]!=0
        yy,xx=np.nonzero(squares & grid)
        xx+=left;yy+=top
        overlap=np.maximum(0,np.minimum(xx+size,r)-np.maximum(xx,x))*np.maximum(0,np.minimum(yy+size,b)-np.maximum(yy,y))
        covered=(overlap>=.63*size*size)&(overlap>=.25*width*height)
        if not np.any(covered):continue
        if not use_edges:return True
        # The square's bottom and left edges align to this HP track's status grid.
        for u,v in anchors:
            col=(xx-u)/step
            row=(v-yy-size-2)/step
            aligned=(col>=-.3)&(col<4.3)&(row>=-.3)&(row<2.3)
            aligned&=(abs(col-np.rint(col))<=.28)&(abs(row-np.rint(row))<=.28)
            if np.any(covered & aligned):return True
    return False


def intersects(a,b):
    return a[0]<b[2] and b[0]<a[2] and a[1]<b[3] and b[1]<a[3]


def soul_exclusion(box,bands):
    # Account controls remain fixed in the normalized viewport. HP/status anchors follow the camera.
    if any(intersects(box,zone) for zone in ((0,0,184,62),(0,62,107,271))):
        return "玩家账号头像区"
    if any(intersects(box,b) for b in enemy_avatar_boxes(bands.get("enemy",()))):
        return "敌方血条左侧的玩家头像"
    for group in bands.values():
        for x,y,*_ in group:
            if intersects(box,(x-3,y-54,x+90,y+7)):return "角色头顶状态图标"
    return None


def hud_icon_obstruction(image,box,bands,*,rail=False,status_allowed=False):
    if rail:
        reason=soul_exclusion(box,bands)
        if reason:return reason
    if in_player_avatar(box,enemy_avatar_boxes(bands.get("enemy",()))):
        return "敌方血条左侧的玩家头像"
    if not status_allowed:
        bars=[bar for rows in bands.values() for bar in rows]
        if status_tile_at(image,box,bars,rail=rail):return "角色头顶状态图标"
    return None


def equipment_bands(image):
    from arena_seats import track_bands
    # Registration deliberately crops the arena edges. Here an edge bar must veto the rail ROI too.
    return track_bands(image,include_edges=True)


def circular_badge(image,face,bands=None):
    """Look for the independent smaller ring immediately to the left of the enlarged holder."""
    bands=bands or {}
    x,y,r=face["x"],face["y"],face["radius"]
    l,t,bx,by=x-round(2.90*r),y-round(.89*r),x-round(.98*r),y+round(.89*r)+1
    if min(l,t)<0 or bx>image.shape[1] or by>image.shape[0]:return {"status":"obscured"}
    region=(l,t,bx,by)
    if reason:=soul_exclusion(region,bands):return {"status":"obscured","reason":reason}
    roi=image[t:by,l:bx]
    gray=cv.cvtColor(roi,cv.COLOR_BGR2GRAY)
    hsv=cv.cvtColor(roi,cv.COLOR_BGR2HSV)
    if (np.mean(gray>241)>.70 or np.mean(gray<12)>.76 ):
        return {"status":"obscured"}
    circles=cv.HoughCircles(gray,cv.HOUGH_GRADIENT,1,8,param1=72,param2=12,
                            minRadius=max(5,round(.31*r)),maxRadius=round(.76*r))
    partial=False
    if circles is not None:
        expected = x-2.05*r
        def distance_to_slot(circle):
            cx, cy, radius = circle
            return (abs(cx+l-expected)+abs(cy+t-y)+.6*abs(radius-.60*r))
        for cx,cy,rr in sorted(np.rint(circles[0]).astype(int), key=distance_to_slot):
            cy,cx,rr=int(cy),int(cx),int(rr)
            if abs(cy+t-y)>.28*r or abs(cx+l-expected)>.36*r or rr<.42*r:continue
            if min(cy,cx)<rr-2 or cx+rr>gray.shape[1]+1 or cy+rr>gray.shape[0]+1:continue
            zz,xx=np.indices(gray.shape)
            ring=np.abs(np.hypot(xx-cx,zz-cy)-rr)<2.4
            h,s,v=cv.split(hsv)
            coloured=ring & (s>64)&(v>95)&((h<13)|(h>163)|((h>84)&(h<127)))
            angle=np.arctan2(zz[ coloured]-cy,xx[coloured]-cx)
            sectors=len(set(np.floor((angle+np.pi)*8/(2*np.pi)).astype(int)%8))
            # A red wing of the large holder can cover several adjacent hue sectors.
            # An actual disc has a circular intensity edge all the way around its own centre.
            theta = np.arange(20) * (2*np.pi/20)
            ux, uy = np.cos(theta), np.sin(theta)
            gx = cv.Sobel(gray,cv.CV_32F,1,0)
            gy = cv.Sobel(gray,cv.CV_32F,0,1)
            supported = np.zeros(20,dtype=bool)
            for delta in (-1.,0.,1.):
                xx_idx = np.clip(np.rint(cx+(rr+delta)*ux).astype(int),0,gray.shape[1]-1)
                yy_idx = np.clip(np.rint(cy+(rr+delta)*uy).astype(int),0,gray.shape[0]-1)
                dx,dy = gx[yy_idx,xx_idx], gy[yy_idx,xx_idx]
                strength = np.hypot(dx,dy)
                supported |= (strength>65)&(np.abs(dx*ux+dy*uy)>.77*strength)
            radial = int(supported.sum())
            if sectors>=3 and radial>=10:partial=True
            if sectors<5 or radial<14 or min(q.sum() for q in np.array_split(supported,4))<2:continue
            box=[l+cx-rr,t+cy-rr,l+cx+rr+1,t+cy+rr+1]
            if hud_icon_obstruction(image,box,bands,rail=True):continue
            return {"status":"circle","box":box}
    if partial:return {"status":"ambiguous"}
    # Hough also proposes arena floor decoration. Only a plausible incomplete ring
    # at the actual badge centre can veto an otherwise clean empty slot.
    h,s,v=cv.split(hsv)
    vivid=(s>75)&(v>100)&((h<12)|(h>165)|((h>86)&(h<128)))
    yy,xx=np.indices(gray.shape);cc=x-2.01*r-l;cy=y-t
    radial=np.hypot(xx-cc,yy-cy)
    ring=vivid&(radial>=.32*r)&(radial<=.74*r)
    theta=np.floor((np.arctan2(yy-cy,xx-cc)+np.pi)*8/(2*np.pi)).astype(int)%8
    sector_counts=np.bincount(theta[ring],minlength=8)
    if sum(sector_counts>=max(3,r//3))>=5:return {"status":"ambiguous"}
    region=(l,t,bx,by)
    if hud_icon_obstruction(image,region,bands,rail=True):
        return {"status":"obscured"}
    return {"status":"background","region":[l,t,bx,by],
            "texture":cv.resize(gray,(12,12),interpolation=cv.INTER_AREA)}


def popup_rim(image,box):
    """Confirm an independent round outline. A circular motif inside a square status tile is common."""
    x,y,right,bottom=box
    radius=(right-x-1)/2
    pad=max(5,round(.55*radius))
    if radius<5 or min(x,y)<pad or right+pad>image.shape[1] or bottom+pad>image.shape[0]:return False
    crop=image[y-pad:bottom+pad,x-pad:right+pad]
    gray=cv.cvtColor(crop,cv.COLOR_BGR2GRAY)
    center=np.array([(right-x-1)/2+pad,(bottom-y-1)/2+pad])
    edges=cv.Canny(gray,45,110)
    for contour in cv.findContours(edges,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
        l,t,w,h=cv.boundingRect(contour)
        if not (1.35*radius<w<2.9*radius and 1.35*radius<h<2.9*radius and .76<w/h<1.32):continue
        if np.linalg.norm(center-[l+(w-1)/2,t+(h-1)/2])>.55*radius:continue
        approx=cv.approxPolyDP(contour,.042*cv.arcLength(contour,True),True)
        if len(approx)==4 and cv.contourArea(approx)>.72*(w-1)*(h-1):
            return False
    # Check for long, axis-aligned sides as well. Touching tiles often share a contour.
    sx=cv.Sobel(gray,cv.CV_32F,1,0)
    sy=cv.Sobel(gray,cv.CV_32F,0,1)
    cx,cy=np.rint(center).astype(int)
    offsets=range(round(.66*radius),round(1.39*radius)+1)
    span=round(.92*radius)
    vertical=(abs(sx)>70)&(abs(sx)>2.8*abs(sy))
    horizontal=(abs(sy)>70)&(abs(sy)>2.8*abs(sx))
    long_sides=0
    for sign in (-1,1):
        long_sides+=max(float(vertical[cy-span:cy+span+1,cx+sign*i].mean()) for i in offsets)>=.75
        long_sides+=max(float(horizontal[cy+sign*i,cx-span:cx+span+1].mean()) for i in offsets)>=.75
    if long_sides>=3:return False
    # Require radial gradients around one common radius, including all four quadrants.
    theta=2*np.pi*np.arange(24)/24
    vx,vy=np.cos(theta),np.sin(theta)
    for rad in (radius-1,radius,radius+1):
        supported=np.zeros(24,dtype=bool)
        for delta in (-1.,0.,1.):
            xx=np.rint(cx+(rad+delta)*vx).astype(int)
            yy=np.rint(cy+(rad+delta)*vy).astype(int)
            gx,gy=sx[yy,xx],sy[yy,xx]
            magnitude=np.hypot(gx,gy)
            supported|=(magnitude>85)&(abs(gx*vx+gy*vy)>.85*magnitude)
        if supported.sum()>=18 and all(q.sum()>=3 for q in np.array_split(supported,4)):return True
    return False


def clear_background(old,new,region,delta):
    if old is None or delta is None or np.linalg.norm(delta)<2:return False
    l,t,r,b=region
    x,y=map(round,delta)
    if l-x<0 or t-y<0 or r-x>old.shape[1] or b-y>old.shape[0]:return False
    a=new[t:b,l:r].astype(float)
    aligned=old[t-y:b-y,l-x:r-x].astype(float)
    stationary=old[t:b,l:r].astype(float)
    # Independent texture in each quadrant must follow the field instead of a fixed overlay.
    for aa,bb,cc in zip(np.array_split(a,2),np.array_split(aligned,2),np.array_split(stationary,2)):
        for pa,pb,pc in zip(np.array_split(aa,2,axis=1),np.array_split(bb,2,axis=1),np.array_split(cc,2,axis=1)):
            if pa.std()<9 or np.mean(abs(pa-pb))>min(18,.78*np.mean(abs(pa-pc))):return False
    return True


def beam_seat(previous,image,seats):
    if previous is None or previous.shape!=image.shape:return None
    hsv=cv.cvtColor(image,cv.COLOR_BGR2HSV)
    h,s,v=cv.split(hsv)
    changed=cv.cvtColor(cv.absdiff(previous,image),cv.COLOR_BGR2GRAY)>34
    region=(((h>=82)&(h<=119)&(s>38))|((s<58)&(v>240))) & (v>181) & changed
    tall=cv.morphologyEx(region.astype(np.uint8),cv.MORPH_OPEN,np.ones((24,2),np.uint8))
    found={}
    for x,y,w,height,area in cv.connectedComponentsWithStats(tall)[2][1:]:
        if not (3<=w<=44 and height>=2.7*w and y>20 and x+w<790 and y+height<440):continue
        near=[s for s in seats if s.get("slot_id") and s.get("unit") and
              abs(s["xy"][0]-x-w/2)<22 and -22<y+height-s["xy"][1]<93]
        if len(near)==1:
            seat=near[0];found[seat["slot_id"]]={"side":seat["side"],"slot_id":seat["slot_id"],
                    "unit":seat["unit"],"registered":bool(seat.get("registered")),"xy":seat["xy"],
                    "box":list(map(int,(x,y,x+w,y+height)))}
    return next(iter(found.values())) if len(found)==1 else None


def equipment_result(rows,actor,role,layout_seen,step):
    if not actor or role!="shikigami":return None
    rows=sorted({r["frame"]:r for r in rows}.values(),key=lambda r:r["frame"])
    named=Counter(r["name"] for r in rows if r.get("name"))
    if named:
        name,count=named.most_common(1)[0]
        return {"set":name,"status":"high-confidence" if count>=2 and len(named)==1 else "uncertainty",
                "frames":[r["frame"] for r in rows if r.get("name")==name],"basis":"inner_circle_art"}
    if any(r["status"]=="circle" for r in rows):return {"set":None,"status":"uncertainty",
        "basis":"unidentified_circle","frames":[r["frame"] for r in rows if r["status"]=="circle"]}
    if not layout_seen:return None
    clear=[]
    for r in rows:
        if r["status"]!="background" or not r.get("background_visible"):
            clear=[];continue
        if clear and r["frame"]-clear[-1]>step*1.6:clear=[]
        clear.append(r["frame"])
        if len(clear)>=4:
            return {"set":"散件","status":"confirmed","basis":"clear_registered_empty_rail_region","frames":clear}
    return None
