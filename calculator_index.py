"""Exact integer-slot filters and bounded-memory meet-in-the-middle search."""
from functools import lru_cache
from itertools import product
from math import prod
import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def tighten(raw, groups, lo, hi):
    # Any signed linear combination supplies a necessary bound on every candidate.
    # Iterate to propagate one slot's reductions into the other five.
    span=np.maximum(np.ptp(np.vstack([raw[g] for g in groups]),axis=0),.001)
    unit=np.eye(4)
    directions=np.array([d for d in product((-1.,0.,1.),repeat=4) if next((x for x in d if x),0)==1.])
    axes=(directions/span if prod(map(len,groups))>5e8 else unit).T
    values=raw@axes
    low=lo@np.maximum(axes,0)+hi@np.minimum(axes,0)-1.e-7
    high=hi@np.maximum(axes,0)+lo@np.minimum(axes,0)+1.e-7
    for _ in range(5):
        minima=np.array([values[g].min(axis=0) for g in groups])
        maxima=np.array([values[g].max(axis=0) for g in groups])
        if np.any(minima.sum(axis=0)>high) or np.any(maxima.sum(axis=0)<low):return None
        trimmed=[]
        for i,g in enumerate(groups):
            ok=(values[g]>=low-maxima.sum(axis=0)+maxima[i]) & (values[g]<=high-minima.sum(axis=0)+minima[i])
            kept=g[ok.all(axis=1)]
            if not len(kept):return None
            trimmed.append(kept)
        if all(len(a)==len(b) for a,b in zip(trimmed,groups)):break
        groups=trimmed
    return groups


class RangeJoin:
    """Temporary native helper on Windows/Mono; reference enumeration remains portable."""
    def __enter__(self):
        self.temp=TemporaryDirectory(prefix="soul-card-join-")
        self.proc=None
        compiler=shutil.which("mcs")
        if os.name=="nt":
            compiler=str(Path(os.environ["WINDIR"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe")
        if compiler and Path(compiler).is_file():
            exe=Path(self.temp.name)/"range_join.exe"
            src=Path(__file__).with_name("calculator_join.cs")
            subprocess.run([compiler,"/nologo","/optimize+","/out:"+str(exe),str(src)],check=True,stdout=subprocess.PIPE)
            cmd=[str(exe)] if os.name=="nt" else ["mono",str(exe)]
            self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        return self

    def __exit__(self,kind,exc,tb):
        if self.proc:
            try:
                if exc is None:
                    self.proc.stdin.write(struct.pack("<i",0));self.proc.stdin.flush()
                else:self.proc.terminate()
            finally:
                self.proc.stdin.close();self.proc.stdout.close();self.proc.wait()
        self.temp.cleanup()

    def find(self,raw,groups,lo,hi):
        groups=tighten(raw,groups,lo,hi)
        if groups is None:return
        if not self.proc or prod(map(len,groups))<1500:
            for ids in product(*groups):
                total=raw[list(ids)].sum(axis=0)
                if np.all(total>=lo-1.e-7) and np.all(total<=hi+1.e-7):yield ids
            return
        payload=bytearray(struct.pack("<i8d",1,*lo,*hi))
        for g in groups:
            entries=np.empty(len(g),dtype=[("i","<i4"),("v","<f8",(4,))])
            entries["i"]=g;entries["v"]=raw[g]
            payload+=struct.pack("<i",len(g))+entries.tobytes()
        self.proc.stdin.write(payload);self.proc.stdin.flush()
        while True:
            first=self.proc.stdout.read(4)
            if len(first)!=4:raise RuntimeError("精确检索进程提前退出")
            i,=struct.unpack("<i",first)
            if i<0:break
            yield (i,*struct.unpack("<5i",self.proc.stdout.read(20)))
