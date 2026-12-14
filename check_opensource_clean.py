"""Fail closed on the Git index (including unchanged tracked blobs), or inventory a non-Git source tree."""
import argparse
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

from vision_reference import FILE, SIZE, DIGEST, verified

NAMES={FILE,"RELEASE-NOTES.md","offline-roster.json","BUILD.md",".gitignore","README.md","PUBLICATION.md","HANDOFF.md","requirements.txt","public-models.json",
       "public-defaults.json","ask_me.html","ask_me_review.js","test_ask_me_browser.cjs","启动快审台.cmd",
       "setup_live.cmd","live.cmd","coach.cmd","app.cmd","import_gear.cmd","SHIKIGAMI.md","calculator_join.cs"}
MODEL_MANIFEST="5306c8533bc56bf5ffe031e65bef0210f8bae38b424a328862398b109c671a35"
HISTORICAL_COMMIT="a324efcc821f8c70849a63b6f44c77156d7a0098"
HEX=re.compile(r"(?<![0-9a-z])(?:[0-9a-f]{64}|[0-9a-f]{40}|[0-9a-f]{32})(?![0-9a-z])",re.I)
B64=re.compile(r"[A-Za-z0-9+/]{64,}={0,2}")
MAGIC=(b"\x89PNG\r\n",b"\xff\xd8\xff",b"GIF89a",b"GIF87a",b"SQLite format 3",b"PK\x03\x04",
       b"\x93NUMPY",b"RIFF",b"\x1aE\xdf\xa3")
PRIVATE_VALUE=re.compile(r"""(?ix)["']?(?:account_(?:key|hash)|serverId|shortId|access_token|refresh_token|session_cookie)["']?\s*[:=]\s*["'](?:[a-z0-9_-]{16,}|\d{4,})["']""")
USER_PATH=re.compile(r"""(?i)(?:[a-z]:[\\/]+Users[\\/]+(?!Public[\\/])[^\\/\s"']+[\\/]|/[U]sers/[^/\s]+/)""")


def public_path(name):
    p=PurePosixPath(name)
    if len(p.parts)==2 and p.parts[0]=="shikigami":
        return "\\" not in name and p.suffix==".py" and p.stem.isidentifier()
    return len(p.parts)==1 and "\\" not in name and (name in NAMES or
           bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*\.py",name)))


def inspect(name,blob):
    if name == FILE:
        return None if verified(blob) else "识别特征文件与核验版本不一致"
    if len(blob)>2_000_000 or b"\0" in blob or blob.startswith(MAGIC) or blob[4:8]==b"ftyp":
        return "二进制、媒体或异常大文件"
    try:
        text=blob.decode("utf-8-sig")
    except UnicodeDecodeError:
        return "非 UTF-8 源文件"
    if text.startswith("version https://git-lfs.github.com/spec/") or re.search(r"data:(?:image|video)/[^;]+;base64,[a-z0-9+/]{12}",text,re.I):
        return "LFS 指针或内嵌媒体"
    if name=="public-models.json":
        if hashlib.sha256(text.replace("\r\n","\n").strip().encode()).hexdigest()!=MODEL_MANIFEST:
            return "公开模型清单与已核验版本不同"
        return None
    if PRIVATE_VALUE.search(text) or USER_PATH.search(text):
        return "个人字段值或用户目录"
    for token in HEX.findall(text):
        if name == "vision_reference.py" and token == DIGEST:
            continue
        if name=="check_opensource_clean.py" and token in (MODEL_MANIFEST,HISTORICAL_COMMIT):
            continue
        if name=="historical_skill_kits.py" and token==HISTORICAL_COMMIT:
            continue
        return "未登记的不透明哈希"
    # Covers base64 encoded crops inside otherwise valid source code.
    for match in B64.finditer(text):
        try:
            data=base64.b64decode(match[0][:64],validate=True)
        except ValueError:
            continue
        if data.startswith(MAGIC) or data[4:8]==b"ftyp":
            return "内嵌图像、视频或数据库"
    return None


def git(root,*args):
    return subprocess.run(["git","-C",str(root),*args],capture_output=True)


def scan(root,index_required=False):
    root=root.resolve()
    try:
        project=git(root,"rev-parse","--show-toplevel")
        in_git=project.returncode==0 and Path(project.stdout.decode().strip()).resolve()==root
    except FileNotFoundError:
        in_git=False
    errors=[]
    count=0
    if in_git:
        listing=git(root,"ls-files","--stage","-z")
        listing.check_returncode()
        for entry in listing.stdout.split(b"\0"):
            if not entry:
                continue
            header,path=entry.split(b"\t",1)
            name=path.decode("utf-8","surrogateescape")
            mode,oid,stage=header.split()
            count+=1
            if not public_path(name) or mode not in (b"100644",b"100755") or stage!=b"0":
                errors.append([name,"未准入的路径、链接或冲突项"])
                continue
            size=git(root,"cat-file","-s",oid.decode())
            if size.returncode or int(size.stdout) > (SIZE if name == FILE else 2_000_000):
                errors.append([name,"无法读取或异常大"])
                continue
            result=git(root,"cat-file","blob",oid.decode())
            why=inspect(name,result.stdout) if result.returncode==0 else "索引对象不可读"
            if why:
                errors.append([name,why])
    else:
        if index_required:
            raise ValueError("当前目录没有 Git 索引")
        candidates=list(root.iterdir())
        kit_dir=root/"shikigami"
        if kit_dir.is_symlink():
            errors.append(["shikigami","角色目录不能是链接"])
        elif kit_dir.is_dir():
            candidates.extend(kit_dir.iterdir())
        for path in sorted(candidates):
            name=path.relative_to(root).as_posix()
            if not public_path(name):
                continue
            count+=1
            why=("链接、非文件或异常大小" if path.is_symlink() or not path.is_file() or path.stat().st_size > (SIZE if name == FILE else 2_000_000)
                 else inspect(name,path.read_bytes()))
            if why:
                errors.append([name,why])
    if not count:
        errors.append(["","公开清单为空"])
    return {"mode":"git_index" if in_git else "public_candidates","files":count,"violations":errors}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--require-index",action="store_true")
    args=p.parse_args()
    try:
        report=scan(args.root,args.require_index)
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return int(bool(report["violations"]))


if __name__=="__main__":
    sys.exit(main())

