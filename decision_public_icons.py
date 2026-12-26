import cv2 as cv
import numpy as np



def _vector(gray):
    cells = cv.resize(gray.astype(np.float32), (12, 12), interpolation=cv.INTER_AREA).ravel()
    cells -= cells.mean()
    return cells / max(np.linalg.norm(cells), 1e-6)



class PublicSkillIcons:
    @classmethod
    def bundled(cls, catalog):
        from vision_reference import skill_data
        rows, refs = skill_data()
        if not rows:
            return None
        obj = cls.__new__(cls)
        obj.catalog, obj.rows, obj.references = catalog, rows, refs
        obj.verified_bank = True
        return obj

    def _match(self, frames, button):
        x = button["x"]
        vectors = []
        for frame in frames:
            patch = cv.cvtColor(frame[433:464, x-15:x+16], cv.COLOR_BGR2GRAY)
            if patch.std() >= 8:
                vectors.append(_vector(patch))
        if len(vectors) < 2:
            return None
        # Match each native frame, allowing only small UI scale and alignment changes.
        scores = (self.references @ np.transpose(vectors)).max(axis=1)
        median = np.median(scores, axis=1)
        first, second = np.argsort(median)[-2:][::-1]
        support = int(np.count_nonzero((scores.argmax(axis=0) == first) & (scores[first] >= .82)))
        if median[first] < .85 or median[first]-median[second] < .10 or support < 2:
            return None
        row = self.rows[first]
        # Untranslated legacy art still competes for the runner-up margin.
        if not row.get("name") or not row.get("owner") or not row.get("source_skill_id") or not (row.get("sha256") or getattr(self, "verified_bank", False)):
            return None
        return {"slot": button["slot"], "owner": row["owner"], "name": row["name"], "type": row["type"],
                "score": round(float(median[first]), 3), "runner_score": round(float(median[second]), 3),
                "support_frames": support, "source_skill_id": row["source_skill_id"]}

    def identify(self, frames, panel, candidates):
        frames = [f for f in frames if f is not None and f.shape[:2] == (480, 852)]
        hits = [hit for b in panel if b.get("slot") and (hit := self._match(frames, b))]
        basic = next((h for h in hits if h["slot"] == 1 and h["type"] == "Normal"), None)
        if not basic or not basic["owner"] or basic["owner"] not in candidates:
            return None
        owner = basic["owner"]
        skills = self.catalog.skills.get(owner, ())
        base = {s["name"] for s in skills if s["slot"] == 1 and s["availability"] == "base"}
        if basic["name"] not in base:
            return None
        active = {s["name"] for s in skills if s["scope"] != "passive" and s["kind"] not in {"被动", "passive"}}
        named = [h for h in hits if h["owner"] == owner and h["name"] in active and h["type"] != "Passive"]
        if len({h["name"] for h in named}) < 2:
            return None
        return {"unit": owner, "method": "public_skill_art_on_multiple_preclick_buttons", "skills": named}
