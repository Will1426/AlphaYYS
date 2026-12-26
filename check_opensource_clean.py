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
REGISTERED = {
    'DirectML-LICENSE-CODE.txt': (1093, '903df5512f7d02609fed0c780a9b704f5a3eeb6e4d84ebe42a29845c81899a3c'),
    'DirectML-LICENSE.txt': (10439, 'a05138e3a085ff60a44881eedfa58dccb03ecc1d7b1f6ae888418e8c2fec4b8d'),
    'DirectML-ThirdPartyNotices.txt': (4577, '2c95795c13ff48a58b6ed916f37901c23d964b5d9d601af422f17ad2172e7950'),
    'duel-guide.json': (68392, '1d07515a5298a985b184074d5a65754f0f12b0fecb12fec37f8a22b285a3555f'),
    'duel-rules.json': (107367, 'fc42b2025a0a46ff92b5e0d078ec0e1b8df160b9cf56531053a7226e2a2dd98c'),
    'duel-panel-model.json': (769449, '91282657e3da0a51ef2ef084210b93871a1bb5a3f539562a035e2d251d6d9efd'),
    'duel-badge-model.json': (14233, '397ee420177950123943364cbd0496e790caaef49348612eea76b12a31ac6448'),
    'duel-state-model.json': (972451, 'ec0ab2274a67702e9747ebc886bfc355d304f24c6392a55bc3e00911675f1c8d'),
    'skill-targets.json': (35515, 'b39a58295be8715bad6e5f75be0bddc77d5df82632f40a7d82f950228d325b17'),
    'state-icon-signatures.npz': (520210, 'd1c0c65b50bbaae0a3dcd2b09aedc8539c18928343968d4ba4097191b956ce27'),
}


def decision_files(data):
    """Read the reviewed shipping inventory. Replacing a live policy never calls this check."""
    records = json.loads(data)
    if not isinstance(records, list) or not records:
        raise ValueError("缺少决策程序文件登记")
    entries = {}
    for record in records:
        if not isinstance(record, list) or len(record) != 3:
            raise ValueError("决策程序文件登记格式不符")
        name, size, digest = record
        if (not isinstance(name, str)
                or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*\.(?:py|json|npz)|完成\.txt", name)
                or type(size) is not int or size <= 0
                or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
            raise ValueError("决策程序文件登记内容不符")
        entries['大脑/' + name] = (size, digest)
    if len({name.casefold() for name in entries}) != len(records) or '大脑/entry.py' not in entries:
        raise ValueError("决策程序入口未登记或文件名重复")
    return entries


INVENTORY = "decision-files.json"
POLICY_FILES = decision_files(Path(__file__).with_name(INVENTORY).read_bytes())
REGISTERED.update(POLICY_FILES)
NAMES.add(INVENTORY)
NAMES.update({'LICENSE', 'THIRD-PARTY.md', 'LICENSE.md', 'CHANGELOG.md'})
NAMES.update(REGISTERED)
FINGERPRINTS = {v[1] for v in REGISTERED.values()}
FORBIDDEN = ('combat_', 'simulate_', 'shikigami/', 'shikigami_registry', 'ladder_', 'training_', 'policy_',
             'strategy_', 'train_', 'match_sim', 'match_learner', 'draft_advisor', 'action_evaluator',
             'optimizer_', 'inventory_plans', 'test_alpha_release', 'shikigami.', 'replay_analyze', 'self_play')


def max_size(name):
    if name == FILE:
        return SIZE
    return REGISTERED[name][0] if name in REGISTERED else 2_000_000


def registered(name, blob):
    return name in REGISTERED and (len(blob), hashlib.sha256(blob).hexdigest()) == REGISTERED[name]


MODEL_MANIFEST="5306c8533bc56bf5ffe031e65bef0210f8bae38b424a328862398b109c671a35"
HISTORICAL_COMMIT="a324efcc821f8c70849a63b6f44c77156d7a0098"
HEX=re.compile(r"(?<![0-9a-z])(?:[0-9a-f]{64}|[0-9a-f]{40}|[0-9a-f]{32})(?![0-9a-z])",re.I)
B64=re.compile(r"[A-Za-z0-9+/]{64,}={0,2}")
MAGIC=(b"\x89PNG\r\n",b"\xff\xd8\xff",b"GIF89a",b"GIF87a",b"SQLite format 3",b"PK\x03\x04",
       b"\x93NUMPY",b"RIFF",b"\x1aE\xdf\xa3")
PRIVATE_VALUE=re.compile(r"""(?ix)["']?(?:account_(?:key|hash)|serverId|shortId|access_token|refresh_token|session_cookie)["']?\s*[:=]\s*["'](?:[a-z0-9_-]{16,}|\d{4,})["']""")
USER_PATH=re.compile(r"""(?i)(?:[a-z]:[\\/]+Users[\\/]+(?!Public[\\/])[^\\/\s"']+[\\/]|/[U]sers/[^/\s]+/)""")


def public_path(name):
    if name in REGISTERED:
        return True
    p=PurePosixPath(name)
    if len(p.parts)==2 and p.parts[0]=="shikigami":
        return "\\" not in name and p.suffix==".py" and p.stem.isidentifier()
    return len(p.parts)==1 and "\\" not in name and (name in NAMES or
           bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*\.py",name)))


def inspect(name,blob):
    if name in REGISTERED:
        if not registered(name,blob):
            return "已登记的文件长度或 SHA-256 不符"
        if name.endswith(".npz"):
            return None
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
    if name == "大脑/完成.txt":
        # The signed-off directory includes its own SHA-256 list. Only exact rows
        # for the other registered files are valid, with no duplicates or extras.
        expected = sorted(digest + "  " + path.removeprefix("大脑/")
                          for path, (_, digest) in POLICY_FILES.items() if path != name)
        if name in POLICY_FILES and expected and sorted(text.splitlines()) == expected:
            return None
        return "决策程序散列清单与登记内容不符"
    if name == INVENTORY:
        try:
            if decision_files(text) == POLICY_FILES:
                return None
        except (ValueError, RecursionError):
            pass
        return "决策程序登记与本次发布清单不符"
    if name=="public-models.json":
        if hashlib.sha256(text.replace("\r\n","\n").strip().encode()).hexdigest()!=MODEL_MANIFEST:
            return "公开模型清单与已核验版本不同"
        return None
    if PRIVATE_VALUE.search(text) or USER_PATH.search(text):
        return "个人字段值或用户目录"
    for token in HEX.findall(text):
        if name == "coach_icons_full.py" and token == REGISTERED["state-icon-signatures.npz"][1]:
            continue
        if name == "check_opensource_clean.py" and token in FINGERPRINTS:
            continue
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


def scan(root,index_required=False,*,release=False):
    root=root.resolve()
    in_git=False
    if not release and (root/".git").exists():
        try:
            project=git(root,"rev-parse","--show-toplevel")
            in_git=project.returncode==0 and Path(project.stdout.decode().strip()).resolve()==root
        except FileNotFoundError:
            pass
    errors=[]
    count=0
    if in_git and not release:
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
            if size.returncode or int(size.stdout) > max_size(name):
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
        for folder in ("shikigami","大脑"):
            kit_dir=root/folder
            if kit_dir.is_symlink() or kit_dir.is_junction():
                errors.append([folder,"目录不能是链接"])
            elif kit_dir.is_dir():
                candidates.extend(kit_dir.iterdir())
        if release:
            for name in sorted(set(REGISTERED) | {FILE, INVENTORY, "alpha_desktop.py", "LICENSE.md",
                    "README.md", "RELEASE-NOTES.md", "PUBLICATION.md", "THIRD-PARTY.md"}):
                if not (root/name).is_file():
                    errors.append([name,"发布目录缺文件"])
        for path in sorted(candidates):
            name=path.relative_to(root).as_posix()
            if name == "大脑" and path.is_dir():
                continue
            if release and (name.startswith(FORBIDDEN) or name == "shikigami"):
                errors.append([name,"发布目录不得包含对战模拟或训练工具"])
                continue
            if not public_path(name):
                if release or name.startswith("大脑/"):
                    errors.append([name,"发布目录中有未准入的文件或目录"])
                continue
            count+=1
            why=("链接、非文件或异常大小" if path.is_symlink() or not path.is_file() or path.stat().st_size > max_size(name)
                 else inspect(name,path.read_bytes()))
            if why:
                errors.append([name,why])
    if not count:
        errors.append(["","公开清单为空"])
    return {"mode":"release" if release else "git_index" if in_git else "public_candidates","files":count,"violations":errors}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--require-index",action="store_true")
    p.add_argument("--release",action="store_true", help="逐项检查全新源码发布目录，拒绝未登记目录")
    args=p.parse_args()
    try:
        report=scan(args.root,args.require_index,release=args.release)
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return int(bool(report["violations"]))


if __name__=="__main__":
    sys.exit(main())

