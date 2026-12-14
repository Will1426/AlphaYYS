"""Run replay OCR on the project's isolated Windows DirectML runtime."""
import argparse
from collections import Counter
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile
import time

RUNTIME = ".cache/ocr-directml-1.24.4"
PROVIDER = "DmlExecutionProvider"
ENTRIES = ("replay_decisions", "attention_pipeline", "run_replay")


def limit_cpu():
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS",
                "OPENCV_FOR_THREADS_NUM","OPENCV_FFMPEG_THREADS"):
        os.environ[key]="1"
    os.environ["OMP_WAIT_POLICY"]="PASSIVE"
    if os.name=="nt":
        import ctypes
        process=ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(process,0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS


def analysis_workers(previous_default):
    return 1 if os.environ.get("ONMYOJI_ACTIVE_BACKEND")=="dml" else previous_default


def default_entry():
    """Select the installed project GPU before importing cv2, numpy or RapidOCR."""
    backend=os.environ.get("ONMYOJI_OCR_BACKEND","auto").lower()
    if backend not in ("auto","dml","cpu"):
        raise SystemExit("ONMYOJI_OCR_BACKEND must be auto, dml or cpu.")
    if backend=="cpu":
        os.environ["ONMYOJI_ACTIVE_BACKEND"]="cpu"
        return
    runtime=Path(__file__).resolve().parent/RUNTIME
    if backend=="auto" and not runtime.exists():
        return
    activate(runtime)
    print("Replay OCR: DirectML GPU. Decode and image worker defaults: 1.",file=sys.stderr)


def prepare(runtime):
    """Use RapidOCR's supported three per-model config flags in a GPU-only install."""
    import yaml
    if not (runtime/"onnxruntime").is_dir():
        raise SystemExit(f"Install onnxruntime-directml==1.24.4 into {runtime} with pip --no-deps --target first.")
    target=runtime/"rapidocr_onnxruntime"
    if not target.exists():
        source=Path(find_spec("rapidocr_onnxruntime").origin).parent
        with tempfile.TemporaryDirectory(dir=runtime) as tmp:
            staged=Path(tmp)/target.name
            shutil.copytree(source,staged,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
            config=staged/"config.yaml"
            settings=yaml.safe_load(config.read_text("utf8"))
            for key in ("Det","Cls","Rec"):
                settings[key]["use_dml"]=True
                settings[key]["use_cuda"]=False
            config.write_text(yaml.safe_dump(settings,allow_unicode=True,sort_keys=False),encoding="utf8")
            try:
                staged.rename(target)
            except FileExistsError:
                if not target.is_dir():raise
    settings=yaml.safe_load((target/"config.yaml").read_text("utf8"))
    if not all(settings[g].get("use_dml") for g in ("Det","Cls","Rec")):
        raise RuntimeError(f"Incomplete DirectML configuration in {target}")


def activate(runtime):
    limit_cpu()
    if not (runtime/"rapidocr_onnxruntime/config.yaml").is_file():
        raise SystemExit("Run replay_gpu.py prepare first to create the isolated GPU configuration.")
    if str(runtime) not in sys.path:sys.path.insert(0,str(runtime))
    # Child Python processes inherit the same model configuration and provider.
    paths=os.environ.get("PYTHONPATH","").split(os.pathsep)
    if str(runtime) not in paths:os.environ["PYTHONPATH"]=os.pathsep.join(x for x in (str(runtime),*paths) if x)
    import onnxruntime as ort
    import rapidocr_onnxruntime as rapid
    if not all(Path(m.__file__).resolve().is_relative_to(runtime) for m in (ort,rapid)):
        raise RuntimeError("ONNX Runtime or RapidOCR was already imported from another environment.")
    if PROVIDER not in ort.get_available_providers():
        raise RuntimeError(f"DirectML unavailable: {ort.get_available_providers()}")
    os.environ["ONMYOJI_ACTIVE_BACKEND"]="dml"
    return ort


def wrappers(engine):
    return {"detection":engine.text_det.infer,"recognition":engine.text_rec.session,"direction":engine.text_cls.infer}


def check(engine):
    status={key:w.session.get_providers() for key,w in wrappers(engine).items()}
    if not all(p and p[0]==PROVIDER for p in status.values()):
        raise RuntimeError(f"OCR session did not activate DirectML: {status}")
    return status


def benchmark(video, start, count, backend):
    """Time warmed-up detection + recognition on the same decoded development frames."""
    import cv2 as cv
    import numpy as np
    import onnxruntime as ort
    from rapidocr_onnxruntime import RapidOCR
    cv.setNumThreads(1)
    cap=cv.VideoCapture(str(video))
    if not cap.isOpened():raise OSError(video)
    fps=cap.get(cv.CAP_PROP_FPS)
    frame_ids=[round((start+i*.29)*fps) for i in range(count)]
    frames=[]
    try:
        for f in frame_ids:
            cap.set(cv.CAP_PROP_POS_FRAMES,f)
            ok,image=cap.read()
            if not ok:raise ValueError(f"Frame {f} unavailable")
            frames.append(cv.resize(image,(852,480),interpolation=cv.INTER_AREA))
    finally:cap.release()
    engine=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,rec_batch_num=32)
    stages=wrappers(engine)
    providers=check(engine) if backend=="dml" else {k:w.session.get_providers() for k,w in stages.items()}
    def read(image):
        polys,_=engine.text_det(image)
        if polys is None:return []
        crops=engine.get_crop_img_list(image,engine.sorted_boxes(polys))
        words,_=engine.text_rec(crops)
        return [w[0] for w in words]
    read(frames[0])
    elapsed=[]
    words=[]
    for image in frames:
        then=time.perf_counter()
        words.append(read(image))
        elapsed.append(time.perf_counter()-then)
    placements={}
    # Profile separately from timings. This inspects actual kernel dispatch
    # on the very model files that RapidOCR just used.
    with tempfile.TemporaryDirectory() as tmp:
        for key in ("detection","recognition"):
            wrapper=stages[key]
            model=wrapper.session._model_path
            options=ort.SessionOptions()
            options.enable_profiling=True
            options.profile_file_prefix=str(Path(tmp)/key)
            options.enable_mem_pattern=False
            options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
            options.intra_op_num_threads=options.inter_op_num_threads=1
            wrapper.session=ort.InferenceSession(model,sess_options=options,providers=providers[key])
            read(frames[0])
            path=Path(wrapper.session.end_profiling())
            trace=json.loads(path.read_bytes())
            placements[key]=dict(Counter(e["args"]["provider"] for e in trace if e.get("cat")=="Node"
                                         and e.get("args",{}).get("provider")))
            if backend=="dml" and not placements[key].get(PROVIDER):
                raise RuntimeError(f"No DirectML execution recorded for {key}: {placements[key]}")
    return {"backend":backend,"onnxruntime":ort.__version__,"providers":providers,"kernel_events":placements,
            "source":video.name,"frames":frame_ids,"ocr_text":words,"n_frames":len(words),
            "frame_sha256":[hashlib.sha256(im.tobytes()).hexdigest() for im in frames],
            "detection_recognition_seconds":elapsed,"total_seconds":sum(elapsed),
            "frames_per_second":len(frames)/sum(elapsed),"median_ms":float(np.median(elapsed)*1000)}


def main():
    root=Path(__file__).resolve().parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime",type=Path,default=root/RUNTIME)
    commands=p.add_subparsers(dest="command",required=True)
    commands.add_parser("prepare")
    commands.add_parser("check")
    bench=commands.add_parser("benchmark")
    bench.add_argument("video",type=Path)
    bench.add_argument("--start",type=float,default=0.)
    bench.add_argument("--frames",type=int,default=12)
    bench.add_argument("--backend",choices=("dml","cpu"),default="dml")
    bench.add_argument("--out",type=Path)
    for entry in ENTRIES:
        sub=commands.add_parser(entry,add_help=False)
        sub.add_argument("arguments",nargs=argparse.REMAINDER)
    args,unknown=p.parse_known_args()
    if unknown and args.command not in ENTRIES:p.error(f"Unexpected arguments {unknown}")
    runtime=args.runtime.resolve()
    if args.command=="prepare":
        prepare(runtime)
        return
    if args.command=="benchmark" and (args.frames<=0 or args.start<0):p.error("Use positive frame count and a non-negative start time.")
    if getattr(args,"backend","dml")=="dml":activate(runtime)
    if args.command=="benchmark":
        result=benchmark(args.video,args.start,args.frames,args.backend)
        output=json.dumps(result,ensure_ascii=False,indent=2)
        if args.out:args.out.write_text(output+"\n",encoding="utf8")
        else:print(output)
        return
    from rapidocr_onnxruntime import RapidOCR
    engine=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1)
    print(json.dumps(check(engine),ensure_ascii=False),file=sys.stderr)
    if args.command=="check":return
    del engine
    # Forward the original argument vector, preserving options before paths.
    index=sys.argv.index(args.command)
    sys.argv=[args.command+".py",*sys.argv[index+1:]]
    runpy.run_module(args.command,run_name="__main__",alter_sys=True)


if __name__=="__main__":
    main()
