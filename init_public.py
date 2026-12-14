"""Initialize a public-only checkout. Optional network operations are explicit."""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parent
MANIFEST=json.loads((ROOT/"public-models.json").read_text("utf8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def dino():
    entry=MANIFEST["dino"]
    directory=ROOT/"data/models"
    out=directory/"dinov2-small-quantized.onnx"
    directory.mkdir(parents=True,exist_ok=True)
    if not out.is_file() or digest(out)!=entry["sha256"]:
        url=entry["onnx_repository"]+"/resolve/"+entry["revision"]+"/"+entry["path"]
        tmp=None
        try:
            with tempfile.NamedTemporaryFile(dir=directory,delete=False) as dst:
                tmp=Path(dst.name)
                with urlopen(url,timeout=60) as response:
                    for block in iter(lambda:response.read(1<<20),b""):
                        dst.write(block)
            if digest(tmp)!=entry["sha256"]:
                raise ValueError("DINOv2 下载校验未通过")
            os.replace(tmp,out)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)
    (directory/"model-source.json").write_text(json.dumps(entry,ensure_ascii=False,indent=2),encoding="utf8")
    return out


def ocr_models():
    dist=metadata.distribution("rapidocr-onnxruntime")
    for name,expected in MANIFEST["ocr"].items():
        file=Path(dist.locate_file("rapidocr_onnxruntime/models/"+name))
        if not file.is_file() or digest(file)!=expected:
            raise ValueError(name+" 与已核验的 RapidOCR 1.4.4 权重不一致")
    return list(MANIFEST["ocr"])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps",action="store_true",help="安装 requirements.txt 并校验 OCR 权重")
    parser.add_argument("--catalog",action="store_true",help="从固定公开提交生成本地 SQLite")
    parser.add_argument("--dino",action="store_true",help="下载并校验可选 DINOv2 ONNX")
    parser.add_argument("--wgc",action="store_true",help="安装 Windows Graphics Capture 窗口后端")
    parser.add_argument("--directml",action="store_true",help="为实时参谋安装本机 GPU 文字识别后端")
    args=parser.parse_args(argv)
    if args.deps:
        subprocess.run([sys.executable,"-m","pip","install","-r",str(ROOT/"requirements.txt")],check=True)
    if args.wgc:
        if sys.platform!="win32":
            parser.error("WGC 仅适用于 Windows")
        subprocess.run([sys.executable,"-m","pip","install","windows-capture==2.0.1"],check=True)
    if args.directml:
        if sys.platform!="win32":
            parser.error("DirectML 仅适用于 Windows")
        from coach_ocr import DIRECTML_DIR
        subprocess.run([sys.executable,"-m","pip","install","--only-binary=:all:","--no-deps",
                        "--target",str(DIRECTML_DIR),"onnxruntime-directml==1.24.4"],check=True)
    if args.catalog:
        from catalog import DEFAULT_DB,update
        update(DEFAULT_DB,MANIFEST["catalog_revision"])
        print("公开目录："+str(DEFAULT_DB))
    if args.dino:
        print("已校验："+str(dino()))
    try:
        print("OCR 权重："+", ".join(ocr_models()))
    except metadata.PackageNotFoundError:
        print("OCR 尚未安装，需要时使用 --deps")
    return 0


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except (ValueError,OSError,subprocess.CalledProcessError) as exc:
        raise SystemExit(f"初始化失败：{exc}")

