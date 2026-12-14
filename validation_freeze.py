"""Record and verify an evaluation revision independently of predictions and manual labels."""
import argparse
from datetime import datetime,timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

from catalog import ROOT
from replay_analyze import atomic_text


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def files():
    targets=sorted(set(ROOT.glob("*.py"))|set((ROOT/"data").rglob("*"))|{ROOT/"requirements.txt"})
    return {p.relative_to(ROOT).as_posix():digest(p) for p in targets if p.is_file()
            and p.suffix in {".py",".json",".sqlite",".npz",".onnx",".txt"}}


def verify(path):
    saved=json.loads(path.read_text("utf-8"))
    current=files()
    errors=sorted(k for k in set(saved["files"])|set(current) if saved["files"].get(k)!=current.get(k))
    if errors:
        raise ValueError("Frozen evaluation inputs changed: "+", ".join(errors))
    return saved


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--protocol",type=Path)
    p.add_argument("--seal",action="append",nargs=3,metavar=("ID","MEDIA_SHA256","REFERENCE_SHA256"))
    a=p.parse_args()
    if a.seal:
        if not a.protocol:
            p.error("A registered protocol is required for sealing")
        if a.manifest.exists():
            p.error("Use a new output name to preserve the earlier run")
        import re
        if any(not re.fullmatch("[0-9a-f]{64}",h) for _,media,ref in a.seal for h in (media,ref)):
            p.error("Invalid seal hash")
        atomic_text(a.manifest,json.dumps({"evaluation_frozen_utc":datetime.now(timezone.utc).isoformat(),
                    "protocol_sha256":digest(a.protocol),
                    "development":["BV19w6eBnEMx","BV1ZaPxzcEzm"], "compatibility_only":["BV13dC2YPEgQ"],
                    "min_pubdate":"2025-06-01T00:00:00+08:00",
                    "held_out":{key:{"media_sha256":media,"reference_sha256":ref} for key,media,ref in a.seal},
                    "python":sys.version,"packages":{n:version(n) for n in
                    ("opencv-python","numpy","rapidocr-onnxruntime","onnxruntime")},"files":files()},
                    ensure_ascii=False,indent=2))
    print("Verified",len(verify(a.manifest)["files"]),"frozen files",digest(a.manifest))

