"""Resolve commanders from repeated pre-battle overview frames for post-match lineup labels."""
from collections import defaultdict
from pathlib import Path

import cv2 as cv

from decision_faceoff_art import DecisionFaceoffArt, faceoff_top


class LineupArt:
    def __init__(self):
        self.frames = defaultdict(list)
        self.art = None

    def observe(self, match_id, stamp, frame):
        if not match_id:
            return
        saved = self.frames[match_id]
        if len(saved) >= 2 or (saved and stamp <= saved[0][0]):
            return
        top = faceoff_top(frame)
        if top is None:
            return
        if saved and stamp - saved[0][0] > 2:
            saved.clear()
        saved.append((stamp, top, frame.copy()))

    def resolve(self, match_id, known_sides):
        frames = self.frames.get(match_id, ())
        if len(frames) < 2:
            return {}
        if self.art is None:
            base = Path(__file__).with_name("data")
            self.art = DecisionFaceoffArt(base / "lineup-public-art.json", base / "lineup-public-art.npz")
        result = {}
        for side in ("ally", "enemy"):
            if side in known_sides:
                continue
            reads = []
            for stamp, top, frame in frames:
                half = frame.shape[1] // 2
                region = frame[top:, :half] if side == "ally" else frame[top:, half:]
                hit = self.art._side(region)
                if hit:
                    reads.append({**hit, "time_s": stamp})
            if len(reads) == 2 and reads[0]["image_sha256"] == reads[1]["image_sha256"]:
                result[side] = {"unit": reads[0]["unit"], "method": "two_faceoff_art_reads", "reads": reads}
        return result
