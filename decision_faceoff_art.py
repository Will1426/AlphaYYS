"""Identify a commander using public artwork in the two-column prebattle overview."""
import argparse
import hashlib
import json
from math import atan2, degrees
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
import os

import cv2 as cv
import numpy as np


DATA = Path(__file__).resolve().parent / "data"
SOURCES = DATA / "public-faceoff-art.json"
ASSETS = DATA / "public-faceoff-art.npz"


def describe_public_image(raw):
    image = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3:
        raise ValueError("Expected a public color illustration")
    height, width = image.shape[:2]
    # Promotional sheets begin with the artwork. Exclude subsequent explanation and UI panels.
    if height > 2.5*width:
        image = image[:round(2.1*width)]
    if width > 640:
        image = cv.resize(image, (640, round(image.shape[0]*640/width)), interpolation=cv.INTER_AREA)
    mask = None
    if image.shape[2] == 4:
        mask = ((image[:, :, 3] >= 220)*255).astype(np.uint8)
    gray = cv.cvtColor(image[:, :, :3], cv.COLOR_BGR2GRAY)
    keys, desc = cv.SIFT_create(nfeatures=1300).detectAndCompute(gray, mask)
    if desc is None:
        raise ValueError("No usable public illustration descriptors")
    return np.asarray([k.pt for k in keys], np.float32), desc.astype(np.uint8)


def build_assets(sources, destination, read):
    arrays = {}
    for index, item in enumerate(sources):
        raw = read(item)
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"Public illustration changed; review its attribution: {item['page']}")
        points, descriptors = describe_public_image(raw)
        arrays[f"p{index}"] = points
        arrays[f"d{index}"] = descriptors
    arrays["sha256"] = np.asarray([r["sha256"] for r in sources])
    temp = None
    try:
        with NamedTemporaryFile(dir=destination.parent, mode="wb", delete=False) as stream:
            temp = Path(stream.name)
            np.savez_compressed(stream, **arrays)
        os.replace(temp, destination)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def faceoff_top(frame):
    """Find both groups of five graded cards and the tall divider below them."""
    if frame.shape[:2] != (480, 852):
        return None
    h, s, v = cv.split(cv.cvtColor(frame[97:164], cv.COLOR_BGR2HSV))
    purple = (h > 125) & (h < 175) & (s > 72) & (v > 90)
    y = int(purple[:, 50:802].mean(axis=1).argmax())
    strip = purple[max(0, y-2):y+3]
    for columns in ((90, 162, 235, 307, 380), (462, 535, 607, 680, 752)):
        if sum(strip[:, x-20:x+20].mean() > .38 for x in columns) < 4:
            return None
    seam = frame[167:410, 416:436].max(axis=2)
    if np.max((seam < 65).mean(axis=0)) < .87:
        return None
    return 97+y+12


def _geometry(src_points, src_desc, query_points, query_desc):
    matcher = cv.BFMatcher()
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(query_desc, src_desc)}
    pairs = [(m.queryIdx, m.trainIdx) for m, n in matcher.knnMatch(src_desc, query_desc, k=2)
             if m.distance < .74*n.distance and reverse.get(m.trainIdx) == m.queryIdx]
    if len(pairs) < 6:
        return None
    src, dst = np.asarray(pairs, np.intp).T
    transform, mask = cv.estimateAffinePartial2D(src_points[src], query_points[dst], method=cv.RANSAC,
                                                ransacReprojThreshold=2.8, maxIters=1500)
    if transform is None:
        return None
    scale = float(np.hypot(transform[0, 0], transform[1, 0]))
    if not .10 < scale < 3.8 or abs(degrees(atan2(transform[1, 0], transform[0, 0]))) > 14:
        return None
    matched = mask.ravel().astype(bool)
    points = query_points[dst[matched]]
    if len(points) < 6:
        return None
    area = cv.contourArea(cv.convexHull(points))
    spread = np.ptp(points, axis=0)
    if area < 1150 or min(spread) < 30:
        return None
    residuals = np.linalg.norm(src_points[src[matched]] @ transform[:, :2].T + transform[:, 2] - points, axis=1)
    return {"inliers": len(points), "mutual_pairs": len(pairs), "area_px": round(area),
            "median_error_px": round(float(np.median(residuals)), 2), "scale": round(scale, 3)}


class DecisionFaceoffArt:
    def __init__(self, sources=SOURCES, assets=ASSETS):
        self.sources = json.loads(Path(sources).read_text("utf8"))["sources"]
        with np.load(assets, allow_pickle=False) as cache:
            if cache["sha256"].tolist() != [s["sha256"] for s in self.sources]:
                raise ValueError("Public faceoff descriptors and sources disagree")
            self.refs = [(cache[f"p{i}"], cache[f"d{i}"].astype(np.float32)) for i in range(len(self.sources))]
        self.sift = cv.SIFT_create(nfeatures=1200)
        self.match_id = None
        self.history = {}
        self.confirmed = set()

    def _side(self, frame):
        ranked = []
        for flipped in (False, True):
            gray = cv.cvtColor(cv.flip(frame, 1) if flipped else frame, cv.COLOR_BGR2GRAY)
            keys, desc = self.sift.detectAndCompute(gray, None)
            if desc is None or len(desc) < 6:
                continue
            points = np.asarray([k.pt for k in keys], np.float32)
            for index, (source_xy, source_desc) in enumerate(self.refs):
                geometry = _geometry(source_xy, source_desc, points, desc)
                if geometry is not None:
                    ranked.append((geometry["inliers"], index, flipped, geometry))
        if not ranked:
            return None
        ranked.sort(key=lambda row: -row[0])
        top, index, flip, detail = ranked[0]
        source = self.sources[index]
        if (not source.get("owner") or top < 14 or top < .30*detail["mutual_pairs"]
                or detail["median_error_px"] > 1.8):
            return None
        other = next((count for count, i, *_ in ranked if self.sources[i].get("owner") != source["owner"]), 0)
        if top < other+7 or top < other*1.5:
            return None
        return {"unit": source["owner"], "skin": source.get("skin"), "source": source["page"],
                "image_sha256": source["sha256"], "flipped": flip, "other_owner_inliers": other, **detail}

    def observe(self, match_id, time_s, frame):
        if self.match_id != match_id:
            self.match_id = match_id
            self.history.clear()
            self.confirmed.clear()
        if match_id is None or len(self.confirmed) == 2:
            return []
        top = faceoff_top(frame)
        if top is None:
            return []
        out = []
        for side, left, right in (("ally", 1, 416), ("enemy", 436, 852)):
            if side in self.confirmed:
                continue
            hit = self._side(frame[top:475, left:right])
            previous = self.history.get(side)
            if not hit:
                continue
            if (previous and previous[1]["unit"] == hit["unit"] and previous[1]["image_sha256"] == hit["image_sha256"]
                    and .15 <= time_s-previous[0] <= 2.2):
                self.confirmed.add(side)
                out.append({"side": side, "method": "public_faceoff_art_geometry", **hit,
                            "first_seen_s": previous[0], "confirmed_s": time_s,
                            "first_inliers": previous[1]["inliers"]})
            self.history[side] = (time_s, hit)
        return out


if __name__ == "__main__":
    import requests

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", required=True)
    parser.add_argument("--lineup", action="store_true", help="Refresh the separate post-match commander artwork descriptors")
    args = parser.parse_args()
    sources = DATA / "lineup-public-art.json" if args.lineup else SOURCES
    assets = DATA / "lineup-public-art.npz" if args.lineup else ASSETS
    def fetch(item):
        url = item["image_url"]
        if urlsplit(url).scheme != "https":
            raise ValueError("Expected HTTPS public illustration URL")
        response = requests.get(url, allow_redirects=False, timeout=25)
        response.raise_for_status()
        return response.content
    build_assets(json.loads(sources.read_text("utf8"))["sources"], assets, fetch)
