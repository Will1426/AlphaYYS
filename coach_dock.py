import ctypes as ct
from live_capture import BOOL, HANDLE, INT, UINT, Desktop, bind



def overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))



def dock_rect(game, monitors, width=352, min_height=310):
    gx,gy,gr,gb=game
    choices=[]
    for m in monitors:
        l,t,r,b=m.get("work",m["rect"])
        scale=m.get("scale") or 1.
        w=round(width*scale)
        minimum=round(min_height*scale)
        if r-l<w or b-t<minimum:
            continue
        height=min(max(gb-gy,minimum),b-t)
        y=max(t,min(gy,b-height))
        x=max(l,min(gx,r-w))
        for edge,pos in enumerate((max(gr,l), min(gx,r)-w)):
            box=(pos,y,pos+w,y+height)
            if l<=pos and box[2]<=r and max(t,gy)<min(b,gb) and not overlap(game,box):
                gap=abs(pos-gr) if edge==0 else abs(box[2]-gx)
                choices.append(((edge,gap,abs(gy-y)),box))
        if gb>=t and b-gb>=minimum:
            box=(x,gb,x+w,gb+min(height,b-gb))
            choices.append(((2,0,abs(x-gx)),box))
        # A monitor above/below can still offer a completely unobscured outer window.
        if not overlap(m["rect"],game):
            box=(x,y,x+w,y+height)
            choices.append(((3,abs(gy-y),abs(gx-x)),box))
    return min(choices)[1] if choices else None



def place_native(desktop, widget, rect):
    hwnd=desktop.u.GetAncestor(widget.winfo_id(),2)
    x,y,r,b=rect
    fn=bind(desktop.u,"SetWindowPos",BOOL,HANDLE,HANDLE,INT,INT,INT,INT,UINT)
    # SWP_NOACTIVATE | SWP_NOZORDER. No calls are issued on the capture target.
    if not fn(hwnd,None,x,y,r-x,b-y,0x14):
        raise ct.WinError(ct.get_last_error())
