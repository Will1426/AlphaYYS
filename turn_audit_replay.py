"""Freeze a local video sample from the live readers. No session, advisor search or archive."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import cv2 as cv
import numpy as np


def frames(video, crop, start, stop, hz, *, rail_reader=None):
    cap = cv.VideoCapture(str(video))
    try:
        x, y, w, h = crop
        fps = cap.get(cv.CAP_PROP_FPS)
        if not cap.isOpened() or fps <= 0 or not (0 <= start < stop):
            raise ValueError("录像打不开或时间范围无效")
        if (min(crop) < 0 or min(w, h) == 0 or x+w > cap.get(3) or y+h > cap.get(4)):
            raise ValueError("游戏区域越界")
        index = round(start*fps)
        if index:
            cap.set(cv.CAP_PROP_POS_FRAMES, index)
        for tick in range(round(start*hz), round(stop*hz)):
            stamp = tick/hz
            target = round(stamp*fps)
            while index < target:
                if not cap.grab():
                    raise EOFError(stamp)
                if rail_reader and fps >= 12 and rail_reader.rail_witness.owner is not None:
                    from coach_blink import rail_crop
                    ok, intermediate = cap.retrieve()
                    if ok:
                        rail_reader.push_rail(rail_crop(intermediate[y:y+h,x:x+w]), index/fps)
                index += 1
            ok, image = cap.read()
            if not ok:
                raise EOFError(stamp)
            index += 1
            yield stamp, image[y:y+h, x:x+w]
    finally:
        cap.release()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def caption(image, stamp, width):
    small = cv.resize(image, (width, round(width*9/16)), interpolation=cv.INTER_AREA)
    cv.putText(small, f"{stamp:.2f}s", (5, 28), 0, .8, (0, 0, 0), 4)
    cv.putText(small, f"{stamp:.2f}s", (5, 28), 0, .8, (0, 255, 255), 2)
    return small


def contact(images, cols, path):
    images = list(images)
    images.extend(np.zeros_like(images[0]) for _ in range(-len(images) % cols))
    grid = np.vstack([np.hstack(images[i:i+cols]) for i in range(0, len(images), cols)])
    if not cv.imwrite(str(path), grid, [cv.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(path)


def freeze(out, key, video, crop, start, stop, *, warm_from=0, device="dml"):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or not (0 <= warm_from <= start < stop):
        raise ValueError("无效片段编号或时间")
    dest = out / (key + ".json")
    if dest.exists():
        raise FileExistsError("请选新编号，保留旧预测")
    if device=="dml":
        import replay_gpu
        replay_gpu.activate(Path(__file__).resolve().parent/replay_gpu.RUNTIME)
    from coach_vision import CoachReads
    from live_pipeline import Vision
    from draft_advisor import Advisor
    gear = {}
    for item in Advisor().pool:
        if item.soul:
            gear.setdefault(item.species, set()).add(item.soul)
    source_hash = digest(video)
    hz = 4
    vision = Vision(hz, (0, 0, 852, 480), source_hash, coach=CoachReads(gear), ocr_device=device)
    if vision.rec is None or vision.tracker is None or vision.reads is None:
        raise RuntimeError(vision.notices)
    if device=="dml":
        replay_gpu.check(vision.ocr.engine)
    out.mkdir(parents=True, exist_ok=True)
    data = dict(id=key, video=video.name, sha256=source_hash, crop=crop, hz=hz,
                start=start, stop=stop, warm_from=warm_from, ocr=vision.ocr.backend,
                notices=vision.notices, rows=[])
    thumbs = []
    keys = ("scene", "match_id", "turn", "phase", "actor", "side", "actor_slot", "timestamp",
            "panel", "command_count", "skill_paths", "button_check", "disabled_buttons",
            "orbs", "rail_front", "rail_front_slot", "countdown", "auto", "actions", "referee_laps", "referee_delta",
            "referee_seen","observed_states","icon_actor","panel_evidence","rail_blink","rail_disputes")
    # Default to the entire draft. Allow late title confirmations beyond the review boundary.
    for t, frame in frames(video, crop, warm_from, stop+3, hz, rail_reader=vision.coach):
        row = vision.step(frame, t)
        if t >= start-2:
            saved = {k: row[k] for k in keys if k in row}
            saved["slots"] = [{k: s.get(k) for k in ("slot", "unit", "registered", "hp", "shield", "identity", "conflict", "life", "icon_keys", "observed_states")}
                              for s in row.get("slots", ())]
            data["rows"].append(saved)
        if start <= t < stop and t.is_integer():
            thumbs.append(caption(frame, t, 368))
            if len(thumbs) == 20 or t == stop-1:
                contact(thumbs, 4, out/f"{key}_{int(t)-len(thumbs)+1:04d}.jpg")
                thumbs.clear()
        if int(t) == t and t % 30 == 0:
            print(key, t, flush=True)
    if device=="dml":
        data["providers"]=replay_gpu.check(vision.ocr.engine)
    with dest.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, default=lambda v: v.item())


if __name__ == "__main__":
    cv.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("key")
    p.add_argument("video", type=Path)
    p.add_argument("crop", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    p.add_argument("--warm-from", type=int, default=0, help="提前读帧起点，默认从录像开头读翻牌")
    p.add_argument("--device", choices=("dml","cpu"), default="dml")
    a = p.parse_args()
    freeze(a.out, a.key, a.video, tuple(a.crop), a.start, a.stop, warm_from=a.warm_from, device=a.device)
