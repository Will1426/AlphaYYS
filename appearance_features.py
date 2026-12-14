"""Match local costume details across camera zoom and partial occlusion."""
import math
from threading import local

import cv2 as cv
import numpy as np


class AppearanceFeatures:
    def __init__(self, examples):
        self.local = local()
        self.references = []
        for item, crop in examples:
            if item["scene"] != "draft":
                continue
            points, descriptors = self._describe(crop)
            if descriptors is not None and len(points) >= 6:
                self.references.append((item, crop.shape[:2], points, descriptors))

    def _describe(self, image):
        if not hasattr(self.local, "sift"):
            self.local.sift = cv.SIFT_create(nfeatures=220, contrastThreshold=.018)
            self.local.match = cv.BFMatcher(cv.NORM_L2)
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        points, descriptors = self.local.sift.detectAndCompute(gray, None)
        return np.float32([p.pt for p in points]), descriptors

    def check(self, image):
        points, descriptors = self._describe(image)
        if descriptors is None or len(points)<6:
            return None
        candidates = {}
        for item, (h,w), ref_points, ref_desc in self.references:
            pairs = self.local.match.knnMatch(ref_desc, descriptors, k=2)
            matches = sorted((a for a,b in pairs if a.distance < .72*b.distance), key=lambda m:m.distance)
            # SIFT can emit several orientations at the same point. Count each location once.
            src = []
            dst = []
            seen_ref = set()
            seen_target = set()
            for match in matches:
                a, b = ref_points[match.queryIdx], points[match.trainIdx]
                ka, kb = tuple(np.rint(a)), tuple(np.rint(b))
                if ka not in seen_ref and kb not in seen_target:
                    src.append(a)
                    dst.append(b)
                    seen_ref.add(ka)
                    seen_target.add(kb)
            if len(src) < 6:
                continue
            src = np.float32(src)
            transform, mask = cv.estimateAffinePartial2D(src, np.float32(dst), method=cv.RANSAC,
                                                         ransacReprojThreshold=2.7, maxIters=400)
            if transform is None:
                continue
            inliers = src[mask.ravel().astype(bool)]
            count = len(inliers)
            ratio = count/len(src)
            scale = np.linalg.norm(transform[0,:2])
            angle = abs(math.degrees(math.atan2(transform[1,0],transform[0,0])))
            if count<6 or ratio<.65 or not .5<=scale<=2.1 or angle>27:
                continue
            if (np.ptp(inliers, axis=0) < [.24*w,.24*h]).any():
                continue
            key = item["form"], item["skin"]
            evidence = (count,ratio,item["key"])
            if key not in candidates or evidence[:2] > candidates[key][:2]:
                candidates[key] = evidence
        ranked = sorted(candidates.items(), key=lambda v:v[1][:2], reverse=True)
        if not ranked or (len(ranked)>1 and ranked[0][1][0] < ranked[1][1][0]+2):
            return None
        (form,skin),(count,ratio,key) = ranked[0]
        return {"name":form,"skin":skin,"method":"sift_ransac","inliers":count,
                "inlier_ratio":round(ratio,3),"reference":key,"score":round(ratio,3)}
