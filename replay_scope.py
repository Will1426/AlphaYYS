"""Admission for modern training, collection and evaluation, with one pinned local compatibility clip."""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path


def recording_pin(key):
    path = Path(__file__).with_name("samples") / "local-pins.json"
    return json.loads(path.read_text("utf-8")).get(key, "") if path.is_file() else ""

CHINA = timezone(timedelta(hours=8))
START = datetime(2025, 6, 1, tzinfo=CHINA)
COMPAT_BVID = "BV13dC2YPEgQ"
COMPAT_CLIP = recording_pin("compatibility")


def modern_date(value):
    if value is None:
        return False
    if isinstance(value, (int, float)):
        instant = datetime.fromtimestamp(value, timezone.utc)
    else:
        instant = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=CHINA)
    return instant >= START


def admission(dates):
    published, recorded = dates.get("pubdate"), dates.get("recorded_at")
    if dates.get("source_bvid") and published is None:
        return "missing_publication_date"
    if published is None and recorded is None:
        return "missing_source_date"
    if published is not None and not modern_date(published):
        return "published_before_modern_period"
    if recorded is not None and not modern_date(recorded):
        return "recorded_before_modern_period"
    return "modern"


def check_source(dates, *, compatibility=False, video=None):
    reason = admission(dates)
    if reason == "modern":
        return reason
    if compatibility and dates.get("source_bvid") == COMPAT_BVID and video is not None:
        with video.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() == COMPAT_CLIP:
                return "compatibility_only"
    raise ValueError("Modern replay admission: " + reason + " (cutoff 2025-06-01 Asia/Shanghai)")



def reviewed_source(version, digest):
    """Attach dated subject evidence for reviewed clips even when the visual catalog omits them."""
    path=Path(__file__).parent/"data"/"replay-source-reviews.json"
    if not path.is_file():
        return version
    records=json.loads(path.read_text("utf8"))
    matches=[r for r in records if digest in r.get("media_sha256",()) or
             (version.get("source_bvid") and version["source_bvid"]==r["bvid"])]
    return {**version,"source_review":matches[0]} if len(matches)==1 else version
