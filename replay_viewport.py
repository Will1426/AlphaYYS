"""Locate the game viewport, including layout changes within a recording."""
import json
from pathlib import Path

import cv2 as cv
import numpy as np


SIZE = (852, 480)
FULL = (0, 0, *SIZE)


def legacy_aspect(source_size):
    width, height = source_size
    if width <= 0 or height <= 0:
        raise ValueError("Source dimensions must be positive")
    return abs(width/height - 16/9) <= .02


def source_canvas_rect(source_size):
    """Recorded image bounds in the 852x480 working canvas, before game calibration."""
    if legacy_aspect(source_size):
        return FULL
    width, height = source_size
    ratio = min(SIZE[0]/width, SIZE[1]/height)
    w, h = (max(1, round(value*ratio)) for value in (width,height))
    return ((SIZE[0]-w)//2, (SIZE[1]-h)//2, w, h)


def source_canvas(frame):
    """Apply the same transform to sampled and native decoded source pixels."""
    source_size = frame.shape[1::-1]
    if tuple(source_size) == SIZE:
        return frame
    x, y, w, h = source_canvas_rect(source_size)
    image = cv.resize(frame, (w,h), interpolation=cv.INTER_AREA)
    if (x,y,w,h) == FULL:
        return image
    canvas = np.zeros((SIZE[1], SIZE[0], *frame.shape[2:]), dtype=frame.dtype)
    canvas[y:y+h,x:x+w] = image
    return canvas


def normalized(frame, rect=FULL):
    frame = source_canvas(frame)
    if tuple(rect) == FULL:
        return frame
    x, y, w, h = rect
    return cv.resize(frame[y:y+h, x:x+w], SIZE, interpolation=cv.INTER_LINEAR)


def map_game_point(xy, rect, source_size):
    """Map continuous game UI coordinates to source pixels and the legacy video annotation plane."""
    vx, vy, vw, vh = rect
    left, top, cw, ch = source_canvas_rect(source_size)
    cx, cy = vx + xy[0]*vw/SIZE[0], vy + xy[1]*vh/SIZE[1]
    fx, fy = (cx-left)/cw, (cy-top)/ch
    legacy_xy = [cx,cy] if (left,top,cw,ch) == FULL else [fx*SIZE[0],fy*SIZE[1]]
    return {"xy_source_px": [float(fx*source_size[0]), float(fy*source_size[1])],
            "xy_852x480_video": list(map(float,legacy_xy))}


def source_to_game_point(xy, rect, source_size):
    """Inverse mapping from source pixels into the registered game coordinate system."""
    vx, vy, vw, vh = rect
    left, top, cw, ch = source_canvas_rect(source_size)
    return [float((left+xy[0]*cw/source_size[0]-vx)*SIZE[0]/vw),
            float((top+xy[1]*ch/source_size[1]-vy)*SIZE[1]/vh)]


def viewport_status(viewport, source_size, manual=False):
    """Nonstandard canvases require a supported game rectangle before emitting decisions."""
    left, top, cw, ch = source_canvas_rect(source_size)
    status = {"source_size": list(map(int,source_size)), "canvas_size": list(SIZE),
              "source_xywh_in_canvas": [left, top, cw, ch]}
    if legacy_aspect(source_size):
        return {**status, "usable": True, "reason": "legacy_16_9"}
    support = viewport.get("support",0) if isinstance(viewport,dict) else 0
    if not manual and support < 3:
        return {**status, "usable": False, "reason": "insufficient_independent_game_anchors"}
    rects = ([viewport.get("xywh",FULL)] + [s["xywh"] for s in viewport.get("segments",())]
             if isinstance(viewport,dict) else [viewport])
    for x, y, w, h in rects:
        if (w < 1 or h < 1 or abs(w-h*SIZE[0]/SIZE[1]) > 4 or x < left-3 or y < top-3
                or x+w > left+cw+3 or y+h > top+ch+3):
            return {**status, "usable": False, "reason": "game_rect_outside_source_or_incompatible_shape"}
    return {**status, "usable": True, "reason": "manual_game_rect" if manual else "registered_game_rect"}


def read_frame(frames, index, rect=FULL):
    path = frames / f"{index:06d}.jpg"
    image = cv.imread(str(path))
    if image is None:
        raise OSError(f"Missing video frame {path}")
    return normalized(image, rect_for(rect, index))


def rect_for(viewport, index):
    if not isinstance(viewport, dict):
        return viewport
    for segment in reversed(viewport.get("segments", [])):
        if index >= segment["start_frame"]:
            return segment["xywh"]
    return viewport.get("xywh", FULL)


def _match(image, patch, bounds):
    x, y, right, bottom = bounds
    left, top = max(0, int(x)), max(0, int(y))
    region = image[top:min(SIZE[1], int(bottom)), left:min(SIZE[0], int(right))]
    h, w = patch.shape
    if region.shape[0] < h or region.shape[1] < w:
        return -1.0, np.zeros(2)
    _, score, _, (dx, dy) = cv.minMaxLoc(cv.matchTemplate(region, patch, cv.TM_CCOEFF_NORMED))
    return score, np.array((left + dx + w/2, top + dy + h/2))


def _scales(scales=None):
    data = Path(__file__).resolve().parent / "data"
    paths = data / "replay-ui.npz", data / "viewport-anchors.npz"
    if all(p.is_file() for p in paths):
        with np.load(paths[0], allow_pickle=False) as a, np.load(paths[1], allow_pickle=False) as b:
            ui, extra = dict(a), dict(b)
    else:
        from vision_reference import anchors
        ui = extra = anchors()
        if not ui:
            return []
    pairs = [
        ((402, 14), cv.cvtColor(ui["draft"], cv.COLOR_BGR2GRAY), (9, 7), extra["draft_back"]),
        ((3, 2), cv.cvtColor(ui["gear"], cv.COLOR_BGR2GRAY), (675, 448), extra["gear_button"]),
    ]
    models = []
    for xy, first, uv, second in pairs:
        a = np.array(xy) + np.array(first.shape[::-1])/2
        b = np.array(uv) + np.array(second.shape[::-1])/2
        for s in np.arange(.64, 1.011, .03) if scales is None else scales:
            patches = [cv.resize(t, None, fx=s, fy=s, interpolation=cv.INTER_AREA) for t in (first, second)]
            slack = np.array(SIZE) * (1-s)
            bounds = (*np.maximum(0, np.array(xy)*s-4), *(a*s + slack + np.array(first.shape[::-1])*s/2 + 5))
            models.append((s, bounds, *patches, a, b))
    return models


def _estimate(gray, models, bounds=FULL, min_scale=.63):
    best = None
    for scale, search, first, second, a, b in models:
        if bounds != FULL:
            x, y, w, h = bounds
            search = (max(search[0],x),max(search[1],y),min(search[2],x+w),min(search[3],y+h))
        score, p = _match(gray, first, search)
        if score < .63:
            continue
        guess = p + scale*(b-a)
        radius = np.array(second.shape[::-1])/2 + 13
        check, q = _match(gray, second, (*(guess-radius), *(guess+radius+1)))
        if check < .75 or max(score, check) < .85 or (scale < .55 and min(score,check) < .72):
            continue
        actual_scale = float(np.dot(q-p, b-a) / np.dot(b-a, b-a))
        if not min_scale <= actual_scale <= 1.012 or np.linalg.norm(q-p-actual_scale*(b-a)) > 3.5:
            continue
        origin = (p+q-actual_scale*(a+b))/2
        size = actual_scale*np.array(SIZE)
        lo = np.asarray(bounds[:2])
        if (origin < lo-3).any() or (origin+size > lo+np.asarray(bounds[2:])+3).any():
            continue
        merit = min(score, check)
        if best is None or merit > best[0]:
            best = merit, np.concatenate([origin, size])
    return best


def detect_viewport(frames, count):
    """Independent pairs of UI elements must agree across distinct sampled frames."""
    manifest = frames/"frames.json"
    meta = json.loads(manifest.read_text("utf-8")) if manifest.is_file() else {}
    source_size = (meta["width"],meta["height"]) if meta.get("width") and meta.get("height") else SIZE
    canvas_bounds = source_canvas_rect(source_size)
    standard = legacy_aspect(source_size)
    largest = min(canvas_bounds[2]/SIZE[0], canvas_bounds[3]/SIZE[1])
    # For small embedded views use paired UI anchors at the actual displayed scale.
    # Very small UI artwork loses the structure needed to distinguish game controls.
    floor = .63 if standard else max(.25,.63*largest)
    scales = None if standard else np.unique(np.r_[np.arange(max(.26, .64*largest),largest,.025), largest])
    models = _scales(scales) if largest >= .26 else []
    estimates = []
    for index in np.unique(np.linspace(0, count-1, min(count, 96), dtype=int)):
        frame = read_frame(frames, index)
        result = _estimate(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), models,canvas_bounds,floor)
        if result is not None:
            estimates.append((int(index), result[1]))
    if len(estimates) >= 3:
        runs = []
        for index, bounds in estimates:
            if not runs or np.max(np.abs(runs[-1][-1][1]-bounds)) > 4:
                runs.append([])
            runs[-1].append((index, bounds))
        segments = []
        last_match = None
        for run in runs:
            if len(run) < 3:
                continue
            xywh = np.rint(np.median([bounds for _, bounds in run], axis=0)).astype(int)
            origin = np.maximum(xywh[:2], 0)
            size = np.minimum(xywh[2:], np.array(SIZE)-origin)
            rect = tuple(map(int, (*origin, *size)))
            if np.max(np.abs(np.array(rect)-FULL)) <= 2:
                rect = FULL
            boundary = 0 if last_match is None else (last_match + run[0][0])//2
            segments.append({"start_frame": boundary, "xywh": list(rect), "support": len(run),
                             "first_anchor": run[0][0], "last_anchor": run[-1][0]})
            last_match = run[-1][0]
        if segments:
            view = {"xywh": segments[0]["xywh"], "segments": segments, "support": sum(s["support"] for s in segments),
                    "matched": len(estimates), "method": "paired_ui_anchors"}
            if not standard:
                view["registration"] = viewport_status(view,source_size)
            return view
    if not standard:
        view = {"xywh": list(FULL), "support": 0, "matched": len(estimates), "method": "unregistered_aspect_canvas"}
        view["registration"] = viewport_status(view,source_size)
        return view
    return {"xywh": list(FULL), "support": 0, "matched": len(estimates), "method": "full_frame_fallback"}
