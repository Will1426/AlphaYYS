"""Cache the public video-only stream served by Bilibili's normal web player."""
import argparse
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen


from replay_scope import check_source

ROOT = Path(__file__).resolve().parent
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36")


def copy_track(url, headers, dest):
    probe = Request(url, headers={**headers, "Range": "bytes=0-0"})
    with urlopen(probe, timeout=35) as res:
        if res.status == 200:
            with dest.open("wb") as f:
                shutil.copyfileobj(res, f, length=1024 * 1024)
            total = int(res.headers.get("Content-Length", dest.stat().st_size))
            if total <= 0 or dest.stat().st_size != total:
                raise IOError("Incomplete media response")
            return total
        header = re.fullmatch(r"bytes 0-0/(\d+)", res.headers.get("Content-Range", ""))
        if not header or res.read() == b"":
            raise IOError("Invalid range response")
        total = int(header[1])
    chunk = 8 * 1024 * 1024
    print(f"Reading {total:,} bytes in public playback ranges", flush=True)
    with dest.open("wb") as f:
        f.truncate(total)

    def copy_range(start):
        end = min(total, start + chunk) - 1
        rq = Request(url, headers={**headers, "Range": f"bytes={start}-{end}"})
        for attempt in range(3):
            try:
                with urlopen(rq, timeout=45) as response:
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                        raise IOError("Unexpected byte range")
                    data = response.read()
                if len(data) != end - start + 1:
                    raise IOError("Short media range")
                with dest.open("r+b") as out:
                    out.seek(start)
                    out.write(data)
                return len(data)
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)

    written = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(copy_range, pos) for pos in range(0, total, chunk)]
        for done in as_completed(jobs):
            written += done.result()
    if written != total:
        raise IOError("Incomplete media response")
    return written


def metadata(bvid):
    if not re.fullmatch(r"BV[0-9A-Za-z]{10}", bvid):
        raise ValueError("Expected one Bilibili video ID")
    page = f"https://www.bilibili.com/video/{bvid}/"
    headers = {"User-Agent": UA, "Referer": page, "Origin": "https://www.bilibili.com"}

    def body(url):
        with urlopen(Request(url, headers=headers), timeout=35) as resp:
            data = resp.read()
        return gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data

    html = body(page).decode("utf-8")
    marker = re.search(r"window\.__INITIAL_STATE__\s*=\s*", html)
    if not marker:
        raise ValueError("Public video metadata missing from the watch page")
    state = json.JSONDecoder().raw_decode(html[marker.end():])[0]["videoData"]
    if state["bvid"] != bvid:
        raise ValueError("Video ID mismatch")
    pubdate = int(state["pubdate"])
    if pubdate <= 0:
        raise ValueError("Invalid Bilibili publication timestamp")
    return state, headers, body, {"pubdate": pubdate, "published_utc": datetime.fromtimestamp(pubdate, timezone.utc).isoformat()}


def write_metadata(path, info):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    os.replace(f.name, path)


def fetch(bvid, out):
    state, headers, body, published = metadata(bvid)
    check_source({"source_bvid": bvid, "pubdate": published["pubdate"]})
    page = headers["Referer"]
    cid = int(state["pages"][0]["cid"])
    query = urlencode(dict(bvid=bvid, cid=cid, qn=80, fnval=16))
    play = json.loads(body("https://api.bilibili.com/x/player/playurl?" + query))
    if play.get("code") != 0:
        raise RuntimeError(f"Public playback unavailable ({play.get('code')})")
    tracks = play["data"]["dash"]["video"]
    track = max(tracks, key=lambda a: (a["height"], a["codecs"].startswith("avc"), a["bandwidth"]))
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{bvid}.mp4"
    meta = out / f"{bvid}.json"
    if dest.is_file() and meta.is_file():
        saved = json.loads(meta.read_text("utf-8"))
        if saved.get("cid") == cid and dest.stat().st_size == saved.get("bytes") and saved.get("height") == track["height"]:
            if any(saved.get(k) != v for k, v in published.items()):
                write_metadata(meta, {**saved, **published})
            print(f"Cached {dest}", flush=True)
            return dest
    urls = [track["baseUrl"], *(track.get("backupUrl") or [])]
    last = None
    for url in urls:
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=out, delete=False) as f:
                tmp = Path(f.name)
            copied = copy_track(url, headers, tmp)
            info = dict(bvid=bvid, cid=cid, page=page, title=state["title"], creator=state["owner"]["name"],
                        duration_s=state["pages"][0]["duration"], width=track["width"], height=track["height"],
                        codec=track["codecs"], bytes=copied, **published)
            os.replace(tmp, dest)
            write_metadata(meta, info)
            print(f"Cached {dest} ({copied:,} bytes)", flush=True)
            return dest
        except OSError as error:
            last = error
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Public stream transfer failed: {last}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bvid")
    parser.add_argument("--out", type=Path, default=ROOT / ".cache" / "media")
    args = parser.parse_args()
    fetch(args.bvid, args.out)
