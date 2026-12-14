"""Decode the complete local recording to timestamped analysis frames."""
import argparse
import hashlib
import json
from math import ceil, isfinite
from pathlib import Path
import subprocess
import os
import tempfile

import cv2
import imageio_ffmpeg

from replay_viewport import SIZE, legacy_aspect, source_canvas, source_canvas_rect


def _sample_aspect_canvas(video, staging, fps, frame_count, rate, size):
    """Sample identical frame indices and shared geometry to the OpenCV native decoder."""
    cap = cv2.VideoCapture(str(video))
    sample_count = ceil(frame_count*rate/fps)
    previous_index = -1
    try:
        for sample in range(sample_count):
            wanted = min(frame_count-1, round(sample*fps/rate))
            for _ in range(previous_index+1,wanted+1):
                if not cap.grab():
                    raise ValueError(f"Decode stopped before source frame {wanted}")
            ok, frame = cap.retrieve()
            if not ok or tuple(frame.shape[1::-1]) != size:
                raise ValueError(f"Missing frame or changed source dimensions at frame {wanted}")
            if not cv2.imwrite(str(staging/f"{sample:06d}.jpg"), source_canvas(frame),
                               [cv2.IMWRITE_JPEG_QUALITY,94]):
                raise OSError(f"Could not write sampled frame {sample}")
            previous_index = wanted
    finally:
        cap.release()


def extract(video, out, rate=2):
    if rate not in (1, 2, 4):
        raise ValueError("Supported sample rates are 1, 2 and 4 Hz")
    video = video.resolve()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Unable to open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not isfinite(fps) or fps <= 0 or frame_count <= 0:
        raise ValueError("Cannot determine the decoded frame count or frame rate")
    duration = frame_count/fps
    source_size = (width,height)
    standard = legacy_aspect(source_size)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "frames.json"
    with video.open("rb") as src:
        digest=hashlib.file_digest(src,"sha256").hexdigest()
    signature = dict(input_name=video.name, bytes=video.stat().st_size, mtime_ns=video.stat().st_mtime_ns,sha256=digest,
                     width=width, height=height, duration_s=duration, sample_hz=rate)
    if not standard:
        signature["canvas_transform"] = {"method": "aspect_fit_v1", "size": list(SIZE),
                                         "source_xywh": list(source_canvas_rect(source_size)),
                                         "sample_index": "round_time_times_source_fps"}
    if manifest.exists():
        old = json.loads(manifest.read_text("utf-8"))
        if all(old.get(k) == v for k, v in signature.items()) and len(list(out.glob("*.jpg"))) == old["frames"]:
            return old
    if list(out.glob("*.jpg")):
        raise ValueError("Choose a fresh output directory for a different or incomplete extraction")
    with tempfile.TemporaryDirectory(dir=out) as temp:
        staging = Path(temp)
        if standard:
            gpu_run=os.environ.get("ONMYOJI_ACTIVE_BACKEND")=="dml"
            decode=["-threads","1","-filter_threads","1"] if gpu_run else []
            encode=["-threads:v","1"] if gpu_run else []
            cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-xerror",
                   *decode, "-i", str(video), "-an", "-vf", f"fps={rate}:start_time=0,scale=852:480", *encode,
                   "-q:v", "3", "-start_number", "0", str(staging / "%06d.jpg")]
            subprocess.run(cmd, check=True)
        else:
            _sample_aspect_canvas(video,staging,fps,frame_count,rate,source_size)
        images = sorted(staging.glob("*.jpg"))
        if not images or abs(len(images) / rate - duration) > 1 / rate + .05:
            raise ValueError("Decoded timeline does not reach the recorded end")
        signature["frames"] = len(images)
        for frame in images:
            frame.replace(out / frame.name)
    manifest.write_text(json.dumps(signature, indent=2), "utf-8")
    return signature


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--hz", type=int, default=2)
    opts = parser.parse_args()
    print(extract(opts.video, opts.out, opts.hz))
